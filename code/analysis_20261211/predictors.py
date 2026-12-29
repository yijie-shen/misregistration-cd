"""Model adapters for the new models (E1/E2), plugged into nrcd_rescore.build so that the existing scripts
(e0_run.py, run_b1b3.py) run them unchanged. Each adapter is an nn.Module with forward(xa, xb) taking float
images in [0, 1], shape (N, 3, H, W), and returning {"main_predictions": (N, 1, H, W)} with values 0/1
(the scripts threshold one-channel outputs at 0.5).

Names:  oc:<checkpoint stem>   an Open-CD model-zoo checkpoint (LEVIR-CD), e.g. oc:bit_r18_256x256_40k_levircd
Call install(base) once; base.build then dispatches "oc:" names here and everything else to the UCD builder.
"""
import hashlib
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

HOME = Path.home() / "nrcd_work"
NEWW = HOME / "new_weights"
OPENCD = HOME / "newcode" / "open-cd"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _stub_mmcv_ops():
    """mmcv-lite has no compiled ops; mmseg imports mmcv.ops at module level. Provide a stand-in module:
    CrissCrossAttention (pure PyTorch in mmcv) is loaded from its source file; any other op raises when used."""
    import importlib.util
    import types
    import mmcv
    try:
        import mmcv.ops  # noqa: F401
        return
    except Exception:
        pass
    ops = types.ModuleType("mmcv.ops"); ops.__path__ = []
    sys.modules["mmcv.ops"] = ops
    spec = importlib.util.spec_from_file_location("mmcv.ops.cc_attention", Path(mmcv.__file__).parent / "ops" / "cc_attention.py")
    cc = importlib.util.module_from_spec(spec); sys.modules["mmcv.ops.cc_attention"] = cc; spec.loader.exec_module(cc)
    ops.CrissCrossAttention = cc.CrissCrossAttention

    def missing(name):
        class _Missing:
            def __init__(self, *a, **k):
                raise RuntimeError(f"mmcv.ops.{name} needs compiled mmcv ops (not available)")

            def __call__(self, *a, **k):
                raise RuntimeError(f"mmcv.ops.{name} needs compiled mmcv ops (not available)")
        _Missing.__name__ = name
        return _Missing
    ops.__getattr__ = lambda name: missing(name) if not name.startswith("__") else (_ for _ in ()).throw(AttributeError(name))


class OpenCD(nn.Module):
    def __init__(self, stem, device, ckpt=None):
        super().__init__()
        _stub_mmcv_ops()
        sys.path.insert(0, str(OPENCD))
        import opencd  # noqa: F401  (registers modules)
        import opencd.models  # noqa: F401
        from mmengine.config import Config
        from mmengine.registry import init_default_scope
        from opencd.registry import MODELS
        init_default_scope("opencd")
        cfgs = [p for p in (OPENCD / "configs").rglob(stem + ".py")]
        if not cfgs:   # checkpoint and config names can differ in the schedule part
            key = stem.split("_256x256")[0]
            cfgs = sorted(p for p in (OPENCD / "configs").rglob(key + "_256x256*levircd.py"))
        assert len(cfgs) >= 1, f"no config for {stem}"
        self.cfg_path = cfgs[0]
        cfg = Config.fromfile(str(self.cfg_path))
        self.model = MODELS.build(cfg.model)
        ck = ckpt or NEWW / "likyoo" / "Open-CD_Model_Zoo" / "LEVIR-CD" / (stem + ".pth")
        self.digest = sha256(ck)
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        missing = [k for k in missing if "num_batches_tracked" not in k]
        if missing or unexpected:
            raise RuntimeError(f"{stem}: missing {missing[:5]} ({len(missing)}), unexpected {unexpected[:5]} ({len(unexpected)})")
        self.model.to(device).eval()

    @torch.no_grad()
    def forward(self, xa, xb):
        from mmseg.structures import SegDataSample
        n, _, h, w = xa.shape
        # Same arithmetic as opencd's DualInputSegDataPreProcessor in test mode (which refuses batches > 1):
        # images are loaded BGR by mmcv; with bgr_to_rgb the model sees RGB, otherwise BGR. Then (x - mean) / std.
        # 224 and 256 are multiples of the size_divisor 32, so no padding is needed.
        dp = self.model.data_preprocessor
        x = torch.cat([xa, xb], 1) * 255.0
        if not dp.channel_conversion:
            x = x[:, [2, 1, 0, 5, 4, 3]]
        if dp._enable_normalize:
            x = (x - dp.mean) / dp.std
        samples = [SegDataSample(metainfo=dict(img_shape=(h, w), ori_shape=(h, w), pad_shape=(h, w))) for _ in range(n)]
        out = self.model.predict(x, samples)
        p = torch.stack([o.pred_sem_seg.data[0] for o in out]).float()
        return {"main_predictions": p.unsqueeze(1)}


class _RepoCtx:
    """While active: `repo` is first on sys.path, other path entries that provide one of `tops` are hidden, and
    the repo's own modules for `tops` are in sys.modules under their real names (needed for imports done
    lazily inside functions). On exit they are moved aside and whatever was there before is put back."""

    def __init__(self, repo, tops):
        self.repo, self.tops, self.mine = Path(repo), tuple(tops), {}

    def _ours(self, k):
        return any(k == t or k.startswith(t + ".") for t in self.tops)

    def __enter__(self):
        import importlib
        self.saved = {k: sys.modules.pop(k) for k in [k for k in sys.modules if self._ours(k)]}
        sys.modules.update(self.mine)
        self.old_path = list(sys.path)
        hide = lambda p: str(p).startswith(str(HOME)) and any((Path(p) / t).exists() or (Path(p) / (t + ".py")).exists() for t in self.tops)
        sys.path[:] = [str(self.repo)] + [p for p in self.old_path if not hide(p)]
        importlib.invalidate_caches()
        return self

    def __exit__(self, *exc):
        sys.path[:] = self.old_path
        self.mine = {k: sys.modules.pop(k) for k in [k for k in sys.modules if self._ours(k)]}
        sys.modules.update(self.saved)
        return False


def _import_isolated(repo, modname, top, ctx=None):
    import importlib
    ctx = ctx or _RepoCtx(repo, [top])
    with ctx:
        return importlib.import_module(modname)


def _strip_module(sd):
    return {(k[7:] if k.startswith("module.") else k): v for k, v in sd.items()}


class CFNetA(nn.Module):
    """CFNet (wifiBlack/CFNet). Inputs as its dataset class: BGR (cv2), /255, per-dataset mean/std; output
    y_change thresholded at 0.5 as in its test.py."""
    STATS = {"levir": ([0.45028868, 0.44673658, 0.38134101], [0.17450373, 0.16485656, 0.15314709],
                       [0.34578751, 0.33841163, 0.28902323], [0.1292925, 0.12592704, 0.11870409]),
             "sysu": ([0.39659573, 0.52846194, 0.46540028], [0.20213536, 0.15811189, 0.15296702],
                      [0.40202362, 0.48766126, 0.39895686], [0.18235275, 0.15682769, 0.1543715])}

    def __init__(self, ds, device):
        super().__init__()
        mod = _import_isolated(HOME / "newcode" / "CFNet", "model.CFNet", "model")
        self.net = mod.CFNet(3, 3)
        ck = NEWW / "wifibk" / "CFNet" / {"levir": "levir-cd.pth", "sysu": "sysu-cd.pth"}[ds]
        self.digest = sha256(ck)
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        sd = _strip_module(sd.get("state_dict", sd) if isinstance(sd, dict) else sd.state_dict())
        self.net.load_state_dict(sd, strict=True)
        self.net.to(device).eval()
        self.dev = torch.device(device.type, device.index if device.index is not None else 0)
        ma, sa, mb, sb = self.STATS[ds]
        for k, v in (("ma", ma), ("sa", sa), ("mb", mb), ("sb", sb)):
            self.register_buffer(k, torch.tensor(v, device=device).view(1, 3, 1, 1), False)

    @torch.no_grad()
    def forward(self, xa, xb):
        a = (xa[:, [2, 1, 0]] - self.ma) / self.sa
        b = (xb[:, [2, 1, 0]] - self.mb) / self.sb
        y = self.net(a, b, self.dev)[0].float()
        y = y if y.dim() == 4 else y.unsqueeze(1)
        return {"main_predictions": (y > 0.5).float()}


class ELGC(nn.Module):
    """ELGC-Net (techmn/elgcnet). Inputs RGB, (x - 0.5) / 0.5; output = argmax of the last decoder map."""

    def __init__(self, ds, device):
        super().__init__()
        mod = _import_isolated(HOME / "newcode" / "elgcnet", "models.elgcnet", "models")
        self.net = mod.ELGCNet(dec_embed_dim=256)
        ck = NEWW / "mubashir04" / "elgcnet" / {"levir": "elgcnet_levir_ckpt.pt"}[ds]
        self.digest = sha256(ck)
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        self.net.load_state_dict(_strip_module(sd.get("model_G_state_dict", sd)), strict=True)
        self.net.to(device).eval()

    @torch.no_grad()
    def forward(self, xa, xb):
        out = self.net((xa - 0.5) / 0.5, (xb - 0.5) / 0.5)
        out = out[-1] if isinstance(out, (list, tuple)) else out
        return {"main_predictions": (out.argmax(1, keepdim=True) == 1).float()}


class DiffReg(nn.Module):
    """DiffRegCD (WACV 2026). Frozen SR3 DDPM features at t = 50, 100, 400 (decoder features), then the CD head.
    Inputs in [-1, 1], 256 x 256 only. warp=False follows the released test code (CD.test(): the change head
    sees unwarped features); warp=True applies the registration head's B->A flow to B's features first, as in
    training. The DDPM feature call is stochastic in the original (random noise level within the step and
    random noise); here the noise level and the noise image are drawn once from seed 2026 per (t, date) and
    shared by all images, so a prediction does not depend on the batch it is in."""

    def __init__(self, ds, device, warp=False, ddpmcd=False):
        super().__init__()
        import json as _json
        repo = HOME / "newcode" / ("ddpm-cd-HEAD" if ddpmcd else "DiffRegCD")
        txt = "".join(l.split("//")[0] + "\n" for l in open(repo / "config" / f"{ds}_test.json"))
        opt = _json.loads(txt)
        opt.update(phase="test", gpu_ids=None, distributed=False)
        self.ddpmcd = ddpmcd
        if ddpmcd:   # the released DDPM-CD DSIFN head is the t = 50, 100, 400 variant (its file name); the test
            opt["model_cd"]["t"] = [50, 100, 400]   # config lists 650 as well, which belongs to another head
        self._ctx = _RepoCtx(repo, ["model", "registration", "core", "misc", "losses", "data"])
        self._ctx.__enter__()
        try:
            self._build(opt, ds, device, warp)
        finally:
            self._ctx.__exit__(None, None, None)

    def _build(self, opt, ds, device, warp):
        import importlib
        nets = importlib.import_module("model.networks")
        self.netG = nets.define_G(opt)
        self.netCD = nets.define_CD(opt)
        if self.ddpmcd:
            w = NEWW / "wgcban" / "ddpm-cd"
            g, c = w / "diffusion-model-I190000_E97_gen.pth", w / f"cd-{ds}-50-100-400-best_cd_model_gen.pth"
        else:
            w = NEWW / "Anita1379m" / "DiffRegCD"
            g, c = w / "I200000_E3_gen.pth", w / ds / "best_cd_model_gen.pth"
        self.digest = sha256(c)
        # as DDPM.__init__ then main.py: schedule registered before loading (the checkpoint holds its buffers),
        # then the test schedule (identical numbers) set again
        self.netG.set_new_noise_schedule(opt["model"]["beta_schedule"]["train"], "cpu")
        self.netG.load_state_dict(torch.load(g, map_location="cpu"), strict=True)
        self.netCD.load_state_dict(torch.load(c, map_location="cpu"), strict=True)
        self.warp = warp
        if warp:
            r = w / ds / "best_reg_model_gen.pth"
            regm = importlib.import_module("registration.registration_module")
            self.utils = importlib.import_module("registration.utils256")
            self.netReg = regm.RegistrationModule()
            self.netReg.load_state_dict(torch.load(r, map_location="cpu"), strict=True)
            self.digest = self.digest + "+" + sha256(r)
        self.netG.set_new_noise_schedule(opt["model"]["beta_schedule"]["test"], device)
        self.ts = opt["model_cd"]["t"]
        self.to(device).eval()
        gen = np.random.default_rng(2026)
        tg = torch.Generator().manual_seed(2026)
        self.lev, self.noise = {}, {}
        for t in self.ts:
            for d in "AB":
                lo, hi = sorted((float(self.netG.sqrt_alphas_cumprod_prev[t - 1]),
                                 float(self.netG.sqrt_alphas_cumprod_prev[t])))
                self.lev[t, d] = float(gen.uniform(lo, hi))
                self.noise[t, d] = torch.randn(1, 3, 256, 256, generator=tg).to(device)

    def _feats(self, x, t, d):
        n = x.shape[0]
        a = torch.full((n, 1), self.lev[t, d], device=x.device)
        xn = self.netG.q_sample(x_start=x, continuous_sqrt_alpha_cumprod=a.view(-1, 1, 1, 1),
                                noise=self.noise[t, d].expand(n, -1, -1, -1))
        _, fd = self.netG.denoise_fn(xn, a, feat_need=True)
        return fd

    @torch.no_grad()
    def forward(self, xa, xb):
        assert xa.shape[-2:] == (256, 256), "DiffRegCD takes 256 x 256 inputs only"
        with self._ctx:  # in chunks of 8: the DDPM features of 32 images do not fit in 32 GB
            outs = [self._fwd(xa[i:i + 8], xb[i:i + 8])["main_predictions"] for i in range(0, xa.shape[0], 8)]
        return {"main_predictions": torch.cat(outs)}

    def _fwd(self, xa, xb):
        fa = [self._feats(xa * 2 - 1, t, "A") for t in self.ts]
        fb = [self._feats(xb * 2 - 1, t, "B") for t in self.ts]
        if self.warp:
            flow, _ = self.netReg(fa[0][11], fb[0][11])
            fb = self.utils.warp_features_all(fb, flow)
        cm = self.netCD(fa, fb)
        return {"main_predictions": (cm.argmax(1, keepdim=True) == 1).float()}


# JL1-CD (A5): MTKD "initial/" checkpoints (plain training) with Open-CD's configs/mtkd/step1 configs. FC-* have no
# JL1-CD config in Open-CD; their model definition is taken from the LEVIR-CD config (same architecture).
JL1 = {"BIT": "initial-bit_r18_512x512_200k_jl1cd", "CGNet": "initial-cgnet_512x512_200k_jl1cd",
       "ChangeFormer-mit-b0": "initial-changeformer_mit-b0_512x512_200k_jl1cd",
       "ChangeFormer-mit-b1": "initial-changeformer_mit-b1_512x512_200k_jl1cd",
       "Changer-mit-b0": "initial-changer_ex_mit-b0_512x512_200k_jl1cd", "Changer-mit-b1": "initial-changer_ex_mit-b1_512x512_200k_jl1cd",
       "Changer-r18": "initial-changer_ex_r18_512x512_200k_jl1cd", "Changer-s50": "initial-changer_ex_s50_512x512_200k_jl1cd",
       "FC-EF": "fc_ef_256x256_40k_levircd", "FC-Siam-Conc": "fc_siam_conc_256x256_40k_levircd",
       "FC-Siam-Diff": "fc_siam_diff_256x256_40k_levircd", "HANet": "initial-hanet_512x512_200k_jl1cd",
       "IFN": "initial-ifn_512x512_200k_jl1cd", "LightCDNet": "initial-lightcdnet_s_512x512_200k_jl1cd",
       "SNUNet": "initial-snunet_c16_512x512_200k_jl1cd", "STANet": "initial-stanet_base_512x512_200k_jl1cd",
       "TinyCD": "initial-tinycd_512x512_200k_jl1cd"}


def _jl1(folder, device):
    cks = sorted((NEWW / "circleLZY" / "MTKD" / folder / "initial").glob("*.pth"))
    assert len(cks) == 1, (folder, cks)
    return OpenCD(JL1[folder], device, ckpt=cks[0])


class ChangeFormerA(nn.Module):
    """ChangeFormerV6 (wgcban/ChangeFormer, release v0.1.0). Inputs RGB (PIL), (x - 0.5) / 0.5; prediction =
    argmax of the last output (its evaluator: net_G(img1, img2)[-1])."""

    def __init__(self, ds, device):
        super().__init__()
        repo = HOME / "newcode" / "ChangeFormer-HEAD"
        mod = _import_isolated(repo, "models.ChangeFormer", "models", ctx=_RepoCtx(repo, ["models", "utils", "misc", "datasets"]))
        self.net = mod.ChangeFormerV6(embed_dim=256)
        cks = sorted((NEWW / "wgcban" / "ChangeFormer").rglob("best_ckpt.pt"))
        cks = [c for c in cks if ds.upper() in str(c).upper()]
        assert len(cks) == 1, cks
        self.digest = sha256(cks[0])
        sd = torch.load(cks[0], map_location="cpu", weights_only=False)
        self.net.load_state_dict(_strip_module(sd["model_G_state_dict"]), strict=True)
        self.net.to(device).eval()

    @torch.no_grad()
    def forward(self, xa, xb):
        out = self.net((xa - 0.5) / 0.5, (xb - 0.5) / 0.5)[-1]
        return {"main_predictions": (out.argmax(1, keepdim=True) == 1).float()}


class SCanNetA(nn.Module):
    """SCanNet (ggsDing/SCanNet), SECOND weights supplied by the user (Baidu link from the repo README).
    Inputs RGB (skimage io.imread), per-date mean/std on 0-255 as its datasets/RS_ST.py; binary change =
    sigmoid(change logit) > 0.5, as its pred_SCD.py without flip TTA (its default flip=False)."""
    MA, SA = [113.40, 114.08, 116.45], [48.30, 46.27, 48.14]
    MB, SB = [111.07, 114.04, 118.18], [49.41, 47.01, 47.94]

    def __init__(self, ds, device):
        super().__init__()
        assert ds == "second"
        repo = HOME / "newcode" / "SCanNet-HEAD"
        self.mod = _import_isolated(repo, "models.SCanNet", "models", ctx=_RepoCtx(repo, ["models", "utils", "datasets"]))
        cks = sorted((NEWW / "ggsDing" / "SCanNet").glob("SCanNet_*.pth"))
        assert len(cks) == 1, cks
        self.digest = sha256(cks[0])
        sd = torch.load(cks[0], map_location="cpu", weights_only=False)
        self.sd, self.device, self.nets = _strip_module(sd.get("state_dict", sd)), device, {}
        for k, v in (("ma", self.MA), ("sa", self.SA), ("mb", self.MB), ("sb", self.SB)):
            self.register_buffer(k, torch.tensor(v, device=device).view(1, 3, 1, 1), False)
        self._net(512)

    def _net(self, size):
        # SCanNet fixes its token grid at build time (input_size // 4); no weight depends on it (strict load
        # at 512, 256 and 224 checked 17:15), so one build per input size shares the same checkpoint.
        if size not in self.nets:
            n = self.mod.SCanNet(3, 7, input_size=size)
            n.load_state_dict(self.sd, strict=True)
            self.nets[size] = n.to(self.device).eval()
        return self.nets[size]

    @torch.no_grad()
    def forward(self, xa, xb):
        a = (xa * 255 - self.ma) / self.sa
        b = (xb * 255 - self.mb) / self.sb
        assert xa.shape[-1] == xa.shape[-2]
        ch = self._net(xa.shape[-1])(a, b)[0]
        return {"main_predictions": (torch.sigmoid(ch) > 0.5).float()}


class BANA(OpenCD):
    """BAN (likyoo/BAN, HEAD) BANDON checkpoints. Built from the repo's own config with its opencd_custom
    modules; the CLIP and MiT init paths are pointed at local files only so the build does not fetch them
    (the checkpoint then overwrites every weight, strict check as in OpenCD). Test mode as its config
    (slide 512, stride 256); prediction = its binary change map pred_sem_seg."""

    def __init__(self, arch, device):
        nn.Module.__init__(self)
        _stub_mmcv_ops()
        repo = HOME / "newcode" / "BAN-HEAD"
        sys.path.insert(0, str(OPENCD)); sys.path.insert(0, str(repo))
        import opencd, opencd.models  # noqa: F401,E401
        from mmengine.registry import Registry
        orig = Registry._register_module
        # BAN's repo re-registers names Open-CD already has (its own copies); its versions win, as in its repo
        Registry._register_module = lambda self, module, module_name=None, force=False: orig(self, module, module_name, True)
        try:
            import opencd_custom  # noqa: F401  (registers DualSiamEncoderMultiDecoder, SCD heads)
        finally:
            Registry._register_module = orig
        from mmengine.config import Config
        from mmengine.registry import init_default_scope
        from opencd.registry import MODELS
        init_default_scope("opencd")
        stem = f"ban_vit-l14-clip_{arch}_512x512_40k_bandon-scd"
        self.cfg_path = repo / "configs" / "ban" / (stem + ".py")
        cfg = Config.fromfile(str(self.cfg_path))
        cfg.model.pretrained = None
        cfg.model.decode_head.ban_cfg.side_enc_cfg.init_cfg = None
        self.model = MODELS.build(cfg.model)
        ck = NEWW / "likyoo" / "BAN" / "checkpoint" / (stem + ".pth")
        self.digest = sha256(ck)
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        sd = sd.get("state_dict", sd)
        missing, unexpected = self.model.load_state_dict(sd, strict=False)
        missing = [k for k in missing if "num_batches_tracked" not in k]
        if missing or unexpected:
            raise RuntimeError(f"{stem}: missing {missing[:5]} ({len(missing)}), unexpected {unexpected[:5]} ({len(unexpected)})")
        self.model.to(device).eval()


def install(base):
    ucd_build = base.build

    def build(name, device):
        if name.startswith("oc:"):
            net = OpenCD(name[3:], device)
        elif name.startswith("jl1:"):
            net = _jl1(name[4:], device)
        elif name.startswith("cf:"):
            net = CFNetA(name[3:], device)
        elif name.startswith("elgc:"):
            net = ELGC(name[5:], device)
        elif name.startswith("drc:"):
            net = DiffReg(name[4:], device)
        elif name.startswith("drcw:"):
            net = DiffReg(name[5:], device, warp=True)
        elif name.startswith("ddpmcd:"):
            net = DiffReg(name[7:], device, ddpmcd=True)
        elif name.startswith("cfv6:"):
            net = ChangeFormerA(name[5:], device)
        elif name.startswith("scan:"):
            net = SCanNetA(name[5:], device)
        elif name.startswith("ban:"):
            net = BANA(name[4:], device)
        else:
            return ucd_build(name, device)
        return net, net.digest, False, {}
    base.build = build
