#!/usr/bin/env python3
"""Frame-share scoring for arbitrary perturbation conditions and datasets (exploratory, post hoc).

Extends nrcd_rescore.py (same transforms, models and score slots) with
  * fixed-magnitude conditions for a magnitude sweep:
      T:m     translation by m px in a random direction (fill 0)
      RRf:m   rotation by +-m degrees (random sign), nearest, fill 0
      RPs:m   torchvision-style random perspective with distortion_scale m, bilinear, fill 0
      ODf:m   albumentations-1.x optical distortion with k = +-m (random sign), linear, reflect-101
    and the NRCD conditions RR, RP, OD (random magnitudes, as in nrcd_rescore.py);
  * datasets given as folders A/, B/, label/ of equally sized images. Images larger than 256 px are
    transformed whole and then cut into 256 px tiles (the protocol that best matched NRCD's numbers);
    256 px images are transformed as they are;
  * the mean displacement |map(p) - p| over valid pixels per tile, to put all families on one axis.
Seeds depend only on the condition string, so every model sees the same draws.
"""
import argparse
import json
import os
import sys
import time
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nrcd_rescore as base  # noqa: E402

S = 256
SLOTS = base.SLOTS


def sample_cond(cond, rng, n):
    kind, _, mag = cond.partition(":")
    if kind in ("RR", "RP", "OD"):
        return base.sample(kind, rng, n)
    m = float(mag)
    if kind == "T":
        a = rng.uniform(0, 2 * np.pi)
        dx, dy = m * np.cos(a), m * np.sin(a)
        H = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], float)
        mx, my = base.maps_from_forward_matrix(H, n)
        return dict(mx=mx, my=my, interp=cv2.INTER_LINEAR, border=cv2.BORDER_CONSTANT, params=[dx, dy])
    if kind == "Ti":   # integer, axis-aligned shift (no interpolation): diagnostic
        dx, dy = [(m, 0), (-m, 0), (0, m), (0, -m)][int(rng.integers(0, 4))]
        H = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], float)
        mx, my = base.maps_from_forward_matrix(H, n)
        return dict(mx=np.round(mx).astype(np.float32), my=np.round(my).astype(np.float32),
                    interp=cv2.INTER_NEAREST, border=cv2.BORDER_CONSTANT, params=[dx, dy])
    if kind == "RRf":
        ang = m * (1 if rng.uniform() < 0.5 else -1)
        M = cv2.getRotationMatrix2D(((n - 1) * 0.5, (n - 1) * 0.5), ang, 1.0)
        mx, my = base.maps_from_forward_matrix(np.vstack([M, [0, 0, 1]]), n)
        return dict(mx=mx, my=my, interp=cv2.INTER_NEAREST, border=cv2.BORDER_CONSTANT, params=[ang])
    if kind == "RPs":
        hw = n // 2
        ri = lambda lo, hi: int(rng.integers(lo, hi))
        e = int(m * hw)
        tl = [ri(0, e + 1), ri(0, e + 1)]; tr = [ri(n - e - 1, n), ri(0, e + 1)]
        br = [ri(n - e - 1, n), ri(n - e - 1, n)]; bl = [ri(0, e + 1), ri(n - e - 1, n)]
        start = np.float32([[0, 0], [n - 1, 0], [n - 1, n - 1], [0, n - 1]])
        end = np.float32([tl, tr, br, bl])
        mx, my = base.maps_from_forward_matrix(cv2.getPerspectiveTransform(start, end), n)
        return dict(mx=mx, my=my, interp=cv2.INTER_LINEAR, border=cv2.BORDER_CONSTANT, params=end.ravel().tolist())
    if kind == "ODf":
        k = m * (1 if rng.uniform() < 0.5 else -1)
        cam = np.array([[n, 0, n * 0.5], [0, n, n * 0.5], [0, 0, 1]], np.float32)
        mx, my = cv2.initUndistortRectifyMap(cam, np.array([k, k, 0, 0, 0], np.float32), None, None, (n, n), cv2.CV_32FC1)
        return dict(mx=mx, my=my, interp=cv2.INTER_LINEAR, border=cv2.BORDER_REFLECT_101, params=[k])
    raise ValueError(cond)


def tiles(img):
    n = img.shape[0] // S
    return [img[r * S:(r + 1) * S, c * S:(c + 1) * S] for r in range(n) for c in range(n)]


def group_of(name):
    """Bootstrap unit: the source image. LEVIR: the file itself; EGY-BCD 'City_r_c.png' tiles: 'City'
    region (row/col tiles of one scene are correlated)."""
    stem = Path(name).stem
    parts = stem.split("_")
    return "_".join(parts[:-2]) if len(parts) >= 3 and parts[-1].isdigit() and parts[-2].isdigit() else stem


def run(model, args):
    import torch
    base.WEIGHTS = args.weights
    device = torch.device(args.device)
    net, digest, normalize, _ = base.build(model, device)

    def predict(a, b):
        xa = torch.from_numpy(np.ascontiguousarray(np.stack(a))).permute(0, 3, 1, 2).float().div_(255).to(device)
        xb = torch.from_numpy(np.ascontiguousarray(np.stack(b))).permute(0, 3, 1, 2).float().div_(255).to(device)
        if normalize:
            raise RuntimeError("normalized models not expected here")
        out = net(xa, xb)["main_predictions"]
        return (out[:, 0] > 0.5).cpu().numpy() if out.shape[1] == 1 else (out.argmax(1) == 1).cpu().numpy()

    names = sorted(p.name for p in (args.data / "A").glob("*.png"))
    if args.names_file:
        names = [n for n in json.loads(args.names_file.read_text())]
    if args.limit:
        names = names[:args.limit]
    conds = args.conditions
    rngs = {c: np.random.default_rng([2026, zlib.crc32(c.encode())]) for c in conds}
    rows_counts, rows_disp, rows_group, rows_name = [], [], [], []
    started = time.time()
    batch = []

    def flush():
        if not batch:
            return
        tA = [b[0] for b in batch]; tB = [b[1] for b in batch]; tY = [b[2] for b in batch]
        clean = predict(tA, tB)
        C = np.zeros((len(batch), len(conds), len(SLOTS), 3), np.int64)
        D = np.zeros((len(batch), len(conds), 2))
        for ci, c in enumerate(conds):
            TA = [b[3][ci][0] for b in batch]; TB = [b[3][ci][1] for b in batch]
            p1 = predict(tA, TB); p2 = predict(TA, tB)
            for j, b in enumerate(batch):
                TY, V, dsum, dcnt = b[3][ci][2:]
                y = tY[j]
                C[j, ci, 0] = base.counts(clean[j], y); C[j, ci, 1] = base.counts(clean[j], y, V)
                C[j, ci, 2] = base.counts(p1[j], y); C[j, ci, 3] = base.counts(p2[j], y)
                C[j, ci, 4] = base.counts(p1[j], y, V); C[j, ci, 5] = base.counts(p2[j], y, V)
                C[j, ci, 6] = base.counts(p1[j], TY, V)
                D[j, ci] = (dsum, dcnt)
        rows_counts.append(C); rows_disp.append(D)
        batch.clear()

    with torch.inference_mode():
        for i, name in enumerate(names):
            A = np.asarray(Image.open(args.data / "A" / name).convert("RGB"))
            B = np.asarray(Image.open(args.data / "B" / name).convert("RGB"))
            Y = np.asarray(Image.open(args.data / "label" / name).convert("L")) > 127
            n = A.shape[0]
            xs, ys = base.grid(n)
            per_cond = []
            for c in conds:
                t = sample_cond(c, rngs[c], n)
                V = base.valid(t)
                disp = np.hypot(t["mx"] - xs, t["my"] - ys) * V
                per_cond.append((tiles(base.warp(A, t)), tiles(base.warp(B, t)),
                                 tiles(base.warp(Y.astype(np.uint8), t, nearest=True) > 0), tiles(V), tiles(disp)))
            tA, tB, tY = tiles(A), tiles(B), tiles(Y)
            for k in range(len(tA)):
                cond_tiles = [(pc[0][k], pc[1][k], pc[2][k], pc[3][k], float(pc[4][k].sum()), float(pc[3][k].sum()))
                              for pc in per_cond]
                batch.append((tA[k], tB[k], tY[k], cond_tiles))
                rows_group.append(group_of(name)); rows_name.append(f"{name}#{k}")
                if len(batch) == args.batch:
                    flush()
            if (i + 1) % args.log_every == 0 or i + 1 == len(names):
                print(f"  {model}: {i + 1}/{len(names)} images, {time.time() - started:.0f} s", flush=True)
        flush()
    meta = {"model": model, "weights_sha256": digest, "data": str(args.data), "images": len(names),
            "tiles": len(rows_name), "conditions": conds, "seconds": time.time() - started,
            "device": args.device, "precision": "fp32"}
    return np.concatenate(rows_counts), np.concatenate(rows_disp), rows_group, rows_name, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", default=["BIT", "DMINet", "RDPNet", "ChangeFormer"])
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=16)
    ap.add_argument("--names-file", type=Path, default=None)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for model in args.models:
        target = args.output / f"{model}.npz"
        if target.exists():
            print(f"skip {model} (exists)")
            continue
        C, D, groups, names, meta = run(model, args)
        np.savez_compressed(target, counts=C, disp=D, slots=np.array(SLOTS), conditions=np.array(args.conditions),
                            groups=np.array(groups), names=np.array(names))
        target.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        print(json.dumps({k: meta[k] for k in ("model", "tiles", "seconds")}))


if __name__ == "__main__":
    main()
