#!/usr/bin/env python3
"""E0 (PREREG_AMENDMENT_20261211.md, A1; details in PREREG_AMENDMENT_20261211_E0_IMPL_NOTE.md).

Integer shifts d in {4, 8, 16} of one date, boundary handled by zero fill / crop / reflect, label kept (Y) or
moved with the image (TY); every condition is predicted on the central 224 window and scored on the whole
window. GPU inference with the public UCD weights. Saves per-tile (tp, fp, fn) counts and packed predictions
(clean and d = 8 crop) per model.

usage: e0_run.py DATASET [--sanity] [--models ...] [--limit N]
"""
import argparse
import hashlib
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from PIL import Image

HOME = Path.home() / "nrcd_work"
os.environ.setdefault("NRCD_UCD", str(HOME / "code" / "UCD"))
sys.path.insert(0, str(HOME / "code" / "scripts"))
import nrcd_rescore as base  # noqa: E402
import run_conditions as rc  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parent))
import predictors  # noqa: E402
predictors.install(base)

DATA = {"levir": HOME / "levir_test", "egy": HOME / "egy_test", "sysu": HOME / "sysu_test",
        "jl1": HOME / "jl1_test", "dsifn": HOME / "dsifn_test", "second": HOME / "second_test", "bandon": HOME / "bandon_test",
        "clcd": HOME / "clcd_test", "gvlm": HOME / "gvlm_test"}   # jl1, dsifn: A5; second, bandon: A5b; clcd, gvlm: confirmation run (A5c)
WEIGHTS = {"levir": HOME / "weights", "egy": HOME / "weights_egy", "sysu": HOME / "weights_sysu",
           "jl1": HOME / "weights", "dsifn": HOME / "weights", "second": HOME / "weights", "bandon": HOME / "weights",
           "clcd": HOME / "weights_clcd", "gvlm": HOME / "weights_gvlm"}
RES = {k: HOME / "results" / "b1b3" / k for k in DATA}
MODELS = ("BIT", "ChangeFormer", "DMINet", "RDPNet", "A2Net", "ICIFNet", "SiamUDiff")
S, M0, W = 256, 16, 224
DS_ = (4, 8, 16)
SIDES = ("post", "pre")
BND = ("zero", "crop", "refl")
KS = (0, 16, 32, 64, 96)
DIRS = np.array([(1, 0), (-1, 0), (0, 1), (0, -1)])   # (dx, dy) unit vectors: right, left, down, up


def load_one(args):
    folder, name = args
    A = np.asarray(Image.open(folder / "A" / name).convert("RGB"))
    B = np.asarray(Image.open(folder / "B" / name).convert("RGB"))
    Y = np.asarray(Image.open(folder / "label" / name).convert("L")) > 127
    return rc.tiles(A), rc.tiles(B), rc.tiles(Y)


def load(ds, limit):
    assert ds in DATA, f"dataset {ds!r} refused"
    names = sorted(p.name for p in (DATA[ds] / "A").glob("*.png") if not p.name.startswith("._"))
    if limit:
        names = names[:limit]
    with Pool(12) as pool:
        out = pool.map(load_one, [(DATA[ds], n) for n in names], chunksize=16)
    A = np.stack([t for o in out for t in o[0]]); B = np.stack([t for o in out for t in o[1]])
    Y = np.stack([t for o in out for t in o[2]])
    tn = [f"{n}#{k}" for n, o in zip(names, out) for k in range(len(o[0]))]
    groups = [rc.group_of(n) for n, o in zip(names, out) for _ in range(len(o[0]))]
    return A, B, Y, tn, groups


def directions(n):
    return {d: np.random.default_rng([2026, zlib.crc32(f"E0:{d}".encode())]).integers(0, 4, size=n) for d in DS_}


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("ds")
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--out", type=Path, default=HOME / "e0")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")
    t0 = time.time()
    A, B, Y, tn, groups = load(a.ds, a.limit)
    N = len(tn)
    print(f"{a.ds}: {N} tiles loaded in {time.time() - t0:.0f}s", flush=True)
    base.WEIGHTS = WEIGHTS[a.ds]

    ar = torch.arange(W, device=dev)

    def refl_idx(shift):  # source index into the 224 window for output index u, reflect-101
        s = ar - shift
        s = torch.where(s < 0, -s, s)
        return torch.where(s > W - 1, 2 * (W - 1) - s, s)

    def make(I, dvec, bnd):
        """I: (n, C, 256, 256) or (n, 256, 256); dvec: (n, 2) int (dx, dy). Returns the shifted 224 window."""
        lab = I.dim() == 3
        X = I.unsqueeze(1) if lab else I
        out = torch.empty(X.shape[0], X.shape[1], W, W, dtype=X.dtype, device=dev)
        for dx, dy in {tuple(v) for v in dvec.tolist()}:
            sel = torch.from_numpy(np.where((dvec[:, 0] == dx) & (dvec[:, 1] == dy))[0]).to(dev)
            if bnd in ("crop", "zero"):
                w = X[sel][:, :, M0 - dy:M0 - dy + W, M0 - dx:M0 - dx + W].clone()
                if bnd == "zero":
                    if dx > 0: w[..., :, :dx] = 0
                    if dx < 0: w[..., :, W + dx:] = 0
                    if dy > 0: w[..., :dy, :] = 0
                    if dy < 0: w[..., W + dy:, :] = 0
            else:
                c = X[sel][:, :, M0:M0 + W, M0:M0 + W]
                w = c[:, :, refl_idx(dy)][:, :, :, refl_idx(dx)]
            out[sel] = w
        return out[:, 0] if lab else out

    def keep_mask(dvec, k):
        """(n, 224, 224) pixels at distance >= k from the zero-filled strip (k = 0: outside the strip)."""
        m = torch.ones(dvec.shape[0], W, W, dtype=torch.bool, device=dev)
        for i, (dx, dy) in enumerate(dvec.tolist()):
            if dx > 0: m[i, :, :dx + k] = False
            if dx < 0: m[i, :, W + dx - k:] = False
            if dy > 0: m[i, :dy + k, :] = False
            if dy < 0: m[i, W + dy - k:, :] = False
        return m

    def cnt(P, T, Mk=None):
        if Mk is not None:
            P = P & Mk; T = T & Mk
            fp = (P & ~T & Mk).sum((1, 2))
        else:
            fp = (P & ~T).sum((1, 2))
        return torch.stack([(P & T).sum((1, 2)), fp, (~P & T).sum((1, 2))], 1)

    dirs = directions(N)
    for model in a.models:
        fm = model.replace(":", "__")
        tgt = a.out / (f"sanity_{a.ds}_{fm}.json" if a.sanity else f"e0_{a.ds}_{fm}.npz")
        if tgt.exists():
            print("skip", tgt.name, flush=True); continue
        net, digest, normalize, _ = base.build(model, dev)
        assert not normalize

        def predict(xa, xb):
            o = net(xa, xb)["main_predictions"]
            return (o[:, 0] > 0.5) if o.shape[1] == 1 else (o.argmax(1) == 1)

        t1 = time.time()
        if a.sanity:
            fz = RES[a.ds] / f"{model}.preds.npz"
            z = np.load(fz if fz.exists() else a.out / f"sanity_ref_{a.ds}_{model}.npz")
            assert [str(x) for x in z["names"][:64]] == tn[:64]
            ref = np.unpackbits(z["clean"][:64], axis=1)[:, :S * S].reshape(64, S, S).astype(bool)
            with torch.inference_mode():
                xa = torch.from_numpy(A[:64]).to(dev).permute(0, 3, 1, 2).float().div_(255)
                xb = torch.from_numpy(B[:64]).to(dev).permute(0, 3, 1, 2).float().div_(255)
                p = torch.cat([predict(xa[i:i + 16], xb[i:i + 16]) for i in range(0, 64, 16)]).cpu().numpy()
            agree = float((p == ref).mean()); per = (p == ref).reshape(64, -1).mean(1)
            r = {"model": model, "ds": a.ds, "pixel_agreement": agree, "worst_tile": float(per.min()),
                 "weights_sha256": digest}
            tgt.write_text(json.dumps(r) + "\n"); print("SANITY", json.dumps(r), flush=True)
            continue
        C0 = np.zeros((N, 3), np.int64)
        C = np.zeros((N, len(DS_), 2, 3, 2, 3), np.int64)      # tile, d, side, bnd, frame(Y,TY), (tp,fp,fn)
        Z = np.zeros((N, len(DS_), 2, 2, len(KS), 3), np.int64)  # zero fill, masked by distance k
        Zc = np.zeros((N, len(DS_), len(KS), 3), np.int64)     # clean on the same masks
        PK_clean = np.zeros((N, W * W // 8), np.uint8); PK8 = np.zeros((N, 2, W * W // 8), np.uint8)
        with torch.inference_mode():
            for s0 in range(0, N, a.batch):
                sl = slice(s0, min(N, s0 + a.batch)); n = sl.stop - sl.start
                xa = torch.from_numpy(A[sl]).to(dev).permute(0, 3, 1, 2).float().div_(255)
                xb = torch.from_numpy(B[sl]).to(dev).permute(0, 3, 1, 2).float().div_(255)
                y = torch.from_numpy(Y[sl]).to(dev)
                aw, bw, yw = xa[..., M0:M0 + W, M0:M0 + W], xb[..., M0:M0 + W, M0:M0 + W], y[:, M0:M0 + W, M0:M0 + W]
                pc = predict(aw, bw)
                C0[sl] = cnt(pc, yw).cpu().numpy()
                PK_clean[sl] = np.packbits(pc.cpu().numpy().reshape(n, -1), axis=1)
                for di, d in enumerate(DS_):
                    dvec = DIRS[dirs[d][sl]] * d
                    masks = [keep_mask(dvec, k) for k in KS]
                    for ki, mk in enumerate(masks):
                        Zc[sl, di, ki] = cnt(pc, yw, mk).cpu().numpy()
                    for bi, bnd in enumerate(BND):
                        ty = make(y, dvec, bnd)
                        for si, side in enumerate(SIDES):
                            if side == "post":
                                p = predict(aw, make(xb, dvec, bnd))
                            else:
                                p = predict(make(xa, dvec, bnd), bw)
                            C[sl, di, si, bi, 0] = cnt(p, yw).cpu().numpy()
                            C[sl, di, si, bi, 1] = cnt(p, ty).cpu().numpy()
                            if bnd == "zero":
                                for ki, mk in enumerate(masks):
                                    Z[sl, di, si, 0, ki] = cnt(p, yw, mk).cpu().numpy()
                                    Z[sl, di, si, 1, ki] = cnt(p, ty, mk).cpu().numpy()
                            if bnd == "crop" and d == 8:
                                PK8[sl, si] = np.packbits(p.cpu().numpy().reshape(n, -1), axis=1)
        tmp = tgt.with_name(tgt.stem + ".part.npz")
        np.savez_compressed(tmp, C0=C0, C=C, Z=Z, Zc=Zc, pk_clean=PK_clean, pk_crop8=PK8,
                            dirs=np.stack([dirs[d] for d in DS_], 1), names=np.array(tn), groups=np.array(groups),
                            ds_=np.array(DS_), sides=np.array(SIDES), bnd=np.array(BND), ks=np.array(KS))
        tmp.replace(tgt)
        meta = {"model": model, "ds": a.ds, "tiles": N, "seconds": time.time() - t1, "weights_sha256": digest,
                "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "precision": "fp32",
                "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        tgt.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1) + "\n")
        iou = lambda c: c[0] / max(c[0] + c[1] + c[2], 1)
        print(f"DONE {a.ds} {model} {meta['seconds']:.0f}s clean IoU(224) {100 * iou(C0.sum(0)):.1f}", flush=True)


if __name__ == "__main__":
    main()
