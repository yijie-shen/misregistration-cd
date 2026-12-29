#!/usr/bin/env python3
"""Re-scoring the geometric NRCD perturbations under the conventions P1, P2 and P3.

Exploratory and post hoc (planned after the course report was finished; nothing here was preregistered).

NRCD (Shan et al., IGARSS 2025, arXiv:2505.09939) transforms only the T2 image and keeps the label,
i.e. convention P1, and scores IoU on 256 px LEVIR-CD tiles. Its repository releases only the transform
script (no data, seeds or weights). We therefore
  * use the public UCD LEVIR-CD 256 weights (HZDR-FWGEL/UCD-LEVIRCD256-*) of four of its nine models,
  * re-implement its three geometric transforms with the parameters of its script:
      RR  torchvision RandomRotation(degrees=(-180, 180)), nearest, fill 0
      RP  torchvision RandomPerspective(distortion_scale=0.5, p=1), bilinear, fill 0
      OD  albumentations 1.x OpticalDistortion(distort_limit=0.3, shift_limit=0.05 -> 0 px), linear,
          BORDER_REFLECT_101 (the 1.x default)
    as explicit backward maps, so the identical map can be applied to A, B or the label;
  * draw one parameter set per tile (--level tile) or per 1024 px image, applied before tiling
    (--level image), seeded and shared by all conventions and models.

Per tile and transform T we run two forward passes, f(A, TB) and f(TA, B), and score
  P1  f(A, TB) vs Y        (NRCD)              P2  f(TA, B) vs Y        P3  f(A, TB) vs TY
on the whole tile ("full", NRCD style; P3 not defined there) and on V, the pixels whose source lies
inside the tile (all three conventions and the clean prediction, so losses share one region).
"""
import argparse
import hashlib
import importlib
import json
import os
import struct
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
# Paths can be redirected (e.g. to a folder outside iCloud) with NRCD_UCD, NRCD_WEIGHTS and NRCD_LEVIR.
UCD = Path(os.environ.get("NRCD_UCD", ROOT / "downloads" / "UCD"))
WEIGHTS = Path(os.environ.get("NRCD_WEIGHTS", ROOT / "downloads" / "weights"))
LEVIR = Path(os.environ.get("NRCD_LEVIR", ROOT.parent / "cd_misalign" / "data" / "levir_local" / "test"))
S = 256
TRANSFORMS = ("RR", "RP", "OD")
MODELS = ("BIT", "DMINet", "RDPNet", "ChangeFormer")
# score slots per tile: (prediction, target, region)
SLOTS = ("clean_full", "clean_V", "P1_full", "P2_full", "P1_V", "P2_V", "P3_V")


# ---------------------------------------------------------------- transforms (backward maps)
def grid(n):
    ys, xs = np.mgrid[0:n, 0:n].astype(np.float64)
    return xs, ys


def maps_from_forward_matrix(Hm, n):
    """Hm maps source -> destination (3x3); return float32 backward maps dest -> source."""
    inv = np.linalg.inv(Hm)
    xs, ys = grid(n)
    pts = np.stack([xs.ravel(), ys.ravel(), np.ones(n * n)])
    src = inv @ pts
    mx = (src[0] / src[2]).reshape(n, n).astype(np.float32)
    my = (src[1] / src[2]).reshape(n, n).astype(np.float32)
    return mx, my


def sample(kind, rng, S=S):
    """Return dict(mx, my, interp, border, params) for one S x S image (a tile, or the 1024 px image)."""
    if kind == "RR":
        angle = float(rng.uniform(-180.0, 180.0))
        M = cv2.getRotationMatrix2D(((S - 1) * 0.5, (S - 1) * 0.5), angle, 1.0)
        mx, my = maps_from_forward_matrix(np.vstack([M, [0, 0, 1]]), S)
        return dict(mx=mx, my=my, interp=cv2.INTER_NEAREST, border=cv2.BORDER_CONSTANT, params=[angle])
    if kind == "RP":   # torchvision.transforms.RandomPerspective.get_params, distortion_scale 0.5
        d, hw, hh = 0.5, S // 2, S // 2
        ri = lambda lo, hi: int(rng.integers(lo, hi))            # torch.randint: high exclusive
        tl = [ri(0, int(d * hw) + 1), ri(0, int(d * hh) + 1)]
        tr = [ri(S - int(d * hw) - 1, S), ri(0, int(d * hh) + 1)]
        br = [ri(S - int(d * hw) - 1, S), ri(S - int(d * hh) - 1, S)]
        bl = [ri(0, int(d * hw) + 1), ri(S - int(d * hh) - 1, S)]
        start = np.float32([[0, 0], [S - 1, 0], [S - 1, S - 1], [0, S - 1]])
        end = np.float32([tl, tr, br, bl])
        Hm = cv2.getPerspectiveTransform(start, end)                # start (source) -> end (output)
        mx, my = maps_from_forward_matrix(Hm, S)
        return dict(mx=mx, my=my, interp=cv2.INTER_LINEAR, border=cv2.BORDER_CONSTANT, params=end.ravel().tolist())
    if kind == "OD":   # albumentations 1.x functional.optical_distortion
        k = float(rng.uniform(-0.3, 0.3))
        cam = np.array([[S, 0, S * 0.5], [0, S, S * 0.5], [0, 0, 1]], np.float32)
        dist = np.array([k, k, 0, 0, 0], np.float32)
        mx, my = cv2.initUndistortRectifyMap(cam, dist, None, None, (S, S), cv2.CV_32FC1)
        return dict(mx=mx, my=my, interp=cv2.INTER_LINEAR, border=cv2.BORDER_REFLECT_101, params=[k])
    raise ValueError(kind)


def warp(img, t, nearest=False):
    return cv2.remap(img, t["mx"], t["my"], cv2.INTER_NEAREST if nearest else t["interp"],
                     borderMode=t["border"], borderValue=0)


def valid(t):
    n = t["mx"].shape[0]
    return (t["mx"] >= 0) & (t["mx"] <= n - 1) & (t["my"] >= 0) & (t["my"] <= n - 1)


# ---------------------------------------------------------------- models
def load_safetensors(path):
    """Minimal reader (no dependency): returns {name: np.ndarray}."""
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    header = json.loads(raw[8:8 + n])
    base = 8 + n
    dt = {"F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32, "BF16": None}
    out = {}
    for name, meta in header.items():
        if name == "__metadata__":
            continue
        if dt[meta["dtype"]] is None:
            raise ValueError(f"unsupported dtype {meta['dtype']} for {name}")
        a, b = meta["data_offsets"]
        out[name] = np.frombuffer(raw[base + a:base + b], dtype=dt[meta["dtype"]]).reshape(meta["shape"]).copy()
    return out, hashlib.sha256(raw).hexdigest()


def build(name, device):
    import torch
    sys.path.insert(0, str(UCD))
    cfg = json.loads((WEIGHTS / name / "config.json").read_text())
    cfg = cfg.get("config", cfg)
    nc = cfg.get("num_classes", 2)
    if name == "BIT":
        net = importlib.import_module("models.BIT.BIT_test").BASE_Transformer(
            input_nc=3, output_nc=nc, token_len=4, resnet_stages_num=4, with_pos="learned",
            enc_depth=1, dec_depth=8, decoder_dim_head=8)
    elif name == "DMINet":
        net = importlib.import_module("models.DMINet.DMINet").DMINet(num_classes=nc)
    elif name == "RDPNet":
        net = importlib.import_module("models.RDPNet.RDPNet").RDPNet(in_ch=3, out_ch=nc)
    elif name == "ChangeFormer":
        net = importlib.import_module("models.ChangeFormer.ChangeFormer").ChangeFormerV6(input_nc=3, output_nc=nc)
    # added 2026-12-07 for B1 (UCD models/__init__.py find_model_using_name, same constructor arguments)
    elif name == "A2Net":       # sigmoid head, 1 output channel (UCD forces output_nc=1)
        net = importlib.import_module("models.A2Net.model").BaseNet(input_nc=3, output_nc=1)
    elif name == "ICIFNet":
        mod = importlib.import_module("models.ICIFNet.ICIFNet")

        def _pe_forward(self, tensor):   # same math as UCD; .type('torch.mps.FloatTensor') fails on MPS
            batch_size, x, y, orig_ch = tensor.shape
            pos_x = torch.arange(x, device=tensor.device).to(self.inv_freq.dtype)
            pos_y = torch.arange(y, device=tensor.device).to(self.inv_freq.dtype)
            sx = torch.einsum("i,j->ij", pos_x, self.inv_freq)
            sy = torch.einsum("i,j->ij", pos_y, self.inv_freq)
            emb_x = torch.cat((sx.sin(), sx.cos()), dim=-1).unsqueeze(1)
            emb_y = torch.cat((sy.sin(), sy.cos()), dim=-1)
            emb = torch.zeros((x, y, self.channels * 2), device=tensor.device, dtype=tensor.dtype)
            emb[:, :, :self.channels] = emb_x
            emb[:, :, self.channels:2 * self.channels] = emb_y
            return emb[None, :, :, :orig_ch].repeat(batch_size, 1, 1, 1)
        mod.PositionalEncoding2D.forward = _pe_forward
        net = mod.ICIFNet(num_classes=nc)
        # MPS conv2d rejects the non-contiguous slices produced by torch.split in ConvRelPosEnc;
        # making conv inputs contiguous changes memory layout only, not values
        for m_ in net.modules():
            if isinstance(m_, torch.nn.Conv2d):
                m_.register_forward_pre_hook(lambda _m, inp: tuple(i.contiguous() for i in inp))
    elif name == "SiamUDiff":
        net = importlib.import_module("models.SiamUnet_diff").SiamUnet_diff(input_nbr=3, label_nbr=nc)
    else:
        raise ValueError(name)
    sd, digest = load_safetensors(WEIGHTS / name / "model.safetensors")
    prefix = "CD_model."
    sd = {k[len(prefix):] if k.startswith(prefix) else k: torch.from_numpy(v) for k, v in sd.items()}
    missing, unexpected = net.load_state_dict(sd, strict=False)
    if missing or unexpected:
        raise RuntimeError(f"{name}: missing {missing[:5]}... ({len(missing)}), unexpected {unexpected[:5]}... ({len(unexpected)})")
    normalize = "transform" in cfg and "normalize" in (cfg["transform"] or {})
    return net.to(device).eval(), digest, normalize, cfg


# ---------------------------------------------------------------- scoring
def counts(pred, y, region=None):
    if region is not None:
        pred, y = pred[region], y[region]
    tp = int(np.count_nonzero(pred & y)); fp = int(np.count_nonzero(pred & ~y)); fn = int(np.count_nonzero(~pred & y))
    return tp, fp, fn


def tiles_of(img):
    return [img[r * S:(r + 1) * S, c * S:(c + 1) * S] for r in range(4) for c in range(4)]


def run(name, args):
    import torch
    device = torch.device(args.device)
    net, digest, normalize, cfg = build(name, device)
    mean = torch.tensor([123.675, 116.280, 103.530], device=device).view(1, 3, 1, 1) / 255
    std = torch.tensor([58.395, 57.120, 57.375], device=device).view(1, 3, 1, 1) / 255

    def to_t(batch):
        x = torch.from_numpy(np.ascontiguousarray(np.stack(batch))).permute(0, 3, 1, 2).float().div_(255).to(device)
        return (x - mean) / std if normalize else x

    def predict(a, b):
        out = net(to_t(a), to_t(b))["main_predictions"]
        if out.shape[1] == 1:
            return (out[:, 0] > 0.5).cpu().numpy()
        return (out.argmax(1) == 1).cpu().numpy()

    names = sorted((LEVIR / "A").glob("*.png"), key=lambda p: int(p.stem.split("_")[1]))
    if args.limit:
        names = names[:args.limit]
    n_tiles = 16 * len(names)
    TR = tuple(args.transforms)
    C = np.zeros((len(TR), n_tiles, len(SLOTS), 3), np.int64)
    # seeds are tied to the position in TRANSFORMS, so a subset run draws the same parameters
    rngs = {k: np.random.default_rng([2026, TRANSFORMS.index(k)]) for k in TR}   # same draws for every model
    prngs = {k: np.random.default_rng([2027, TRANSFORMS.index(k)]) for k in TR}  # apply-or-not draws (--prob)
    params = {k: [] for k in TR}
    vfrac = {k: [] for k in TR}

    def maybe(t):
        """With probability 1 - args.prob replace t by the identity (torchvision/albumentations p)."""
        if args.prob >= 1 or prngs[kind_now[0]].uniform() < args.prob:
            return t
        n = t["mx"].shape[0]
        xs, ys = grid(n)
        return dict(t, mx=xs.astype(np.float32), my=ys.astype(np.float32), params=[float("nan")] * len(t["params"]))
    kind_now = [None]
    started = time.time()
    with torch.inference_mode():
        for i, p in enumerate(names):
            A = np.asarray(Image.open(LEVIR / "A" / p.name).convert("RGB"))
            B = np.asarray(Image.open(LEVIR / "B" / p.name).convert("RGB"))
            Y = np.asarray(Image.open(LEVIR / "label" / p.name).convert("L")) > 127
            tA, tB, tY = tiles_of(A), tiles_of(B), tiles_of(Y)
            clean = predict(tA, tB)
            for ti, kind in enumerate(TR):
                kind_now[0] = kind
                if args.level == "tile":     # one transform per 256 px tile
                    ts = [maybe(sample(kind, rngs[kind])) for _ in range(16)]
                    params[kind] += [t["params"] for t in ts]
                    TA = [warp(a, t) for a, t in zip(tA, ts)]
                    TB = [warp(b, t) for b, t in zip(tB, ts)]
                    TY = [warp(y.astype(np.uint8), t, nearest=True) > 0 for y, t in zip(tY, ts)]
                    V = [valid(t) for t in ts]
                else:                          # one transform of the 1024 px image, then tiled
                    t = maybe(sample(kind, rngs[kind], A.shape[0]))
                    params[kind] += [t["params"]] * 16
                    TA, TB = tiles_of(warp(A, t)), tiles_of(warp(B, t))
                    TY = tiles_of(warp(Y.astype(np.uint8), t, nearest=True) > 0)
                    V = tiles_of(valid(t))
                p1 = predict(tA, TB)            # f(A, TB): scored against Y (P1) and TY (P3)
                p2 = predict(TA, tB)            # f(TA, B): scored against Y (P2)
                for j in range(16):
                    k = 16 * i + j
                    vfrac[kind].append(float(V[j].mean()))
                    C[ti, k, 0] = counts(clean[j], tY[j])
                    C[ti, k, 1] = counts(clean[j], tY[j], V[j])
                    C[ti, k, 2] = counts(p1[j], tY[j])
                    C[ti, k, 3] = counts(p2[j], tY[j])
                    C[ti, k, 4] = counts(p1[j], tY[j], V[j])
                    C[ti, k, 5] = counts(p2[j], tY[j], V[j])
                    C[ti, k, 6] = counts(p1[j], TY[j], V[j])
            if (i + 1) % 16 == 0 or i + 1 == len(names):
                print(f"  {name}: {i + 1}/{len(names)} images, {time.time() - started:.0f} s", flush=True)
    meta = {"model": name, "weights_sha256": digest, "normalize": normalize, "images": len(names),
            "seconds": time.time() - started, "device": args.device, "precision": "fp32", "level": args.level, "prob": args.prob, "transforms": list(args.transforms),
            "mean_valid_fraction": {k: float(np.mean(v)) for k, v in vfrac.items()}}
    return C, params, meta, [p.name for p in names]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--output", type=Path, default=ROOT / "results")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--level", default="tile", choices=["tile", "image"])
    ap.add_argument("--transforms", nargs="+", default=list(TRANSFORMS), choices=list(TRANSFORMS))
    ap.add_argument("--prob", type=float, default=1.0, help="probability of applying each transform (NRCD script: 1)")
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for name in args.models:
        target = args.output / f"{name}.npz"
        if target.exists() and not args.limit:
            print(f"skip {name} (exists)")
            continue
        C, params, meta, names = run(name, args)
        if args.limit:
            target = args.output / f"{name}_limit{args.limit}.npz"
        np.savez_compressed(target, counts=C, slots=np.array(SLOTS), transforms=np.array(args.transforms),
                            names=np.array(names), **{f"params_{k}": np.array(v) for k, v in params.items()})
        target.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(json.dumps(meta))


if __name__ == "__main__":
    main()
