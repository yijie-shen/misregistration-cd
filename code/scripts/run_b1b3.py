#!/usr/bin/env python3
"""B1 + B3 (2026-12-08): run_conditions.py extended with frame-share counts and saved predictions.

Identical samplers, seeds, warps, tiling, valid masks and score slots as run_conditions.py (imported), so the
`counts` array is directly comparable with earlier runs (re-running an old model is a reproduction check).
Added per tile and condition, for the prediction P = f(A, TB):
    frame[..., 0] = n_B = |P & TY & ~Y & V|   (prediction in the B-only part of the symmetric difference)
    frame[..., 1] = n_A = |P & Y & ~TY & V|   (prediction in the A-only part)
    frame[..., 2] = |TY & ~Y & V|, frame[..., 3] = |Y & ~TY & V|   (region sizes, for normalisation)
phi_B = n_B / (n_B + n_A) pooled; see PREREG_B6_20261207.md.
Predictions are stored bit-packed (np.packbits over the 256x256 mask): clean f(A,B) and f(A,TB) per condition.
"""
import argparse
import json
import re
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nrcd_rescore as base  # noqa: E402
import run_conditions as rc  # noqa: E402

SLOTS = base.SLOTS


def resources(path):
    """(memory free %, swap used MB, disk free GiB) from macOS memory_pressure / sysctl."""
    mp = subprocess.run(["memory_pressure", "-Q"], capture_output=True, text=True).stdout
    free = int(re.search(r"free percentage: (\d+)%", mp).group(1))
    sw = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    used = float(re.search(r"used = ([\d.]+)M", sw).group(1))
    return free, used, shutil.disk_usage(path).free / 2**30


def guard(args, where):
    """Abort the current model at once (exit 4, nothing saved) if swap grew > 2 GB over its value when this
    process started, memory free < 20 % or disk < 8 GiB. The driver (b1b3_gate.sh) then reruns the model."""
    free, swap, disk = resources(args.output)
    if free < args.min_mem_free_pct or swap - args.swap_base > args.max_swap_delta_mb or disk < args.min_free_gib:
        print(f"ABORT_RESOURCES {where}: mem free {free}%, swap {swap:.0f} MB (base {args.swap_base:.0f}), "
              f"disk {disk:.1f} GiB", flush=True)
        sys.exit(4)


def run(model, args):
    import torch
    base.WEIGHTS = args.weights
    device = torch.device(args.device)
    net, digest, normalize, _ = base.build(model, device)
    if normalize:
        raise RuntimeError("normalized models not expected here")

    def predict(a, b):
        xa = torch.from_numpy(np.ascontiguousarray(np.stack(a))).permute(0, 3, 1, 2).float().div_(255).to(device)
        xb = torch.from_numpy(np.ascontiguousarray(np.stack(b))).permute(0, 3, 1, 2).float().div_(255).to(device)
        out = net(xa, xb)["main_predictions"]
        return (out[:, 0] > 0.5).cpu().numpy() if out.shape[1] == 1 else (out.argmax(1) == 1).cpu().numpy()

    names = sorted(p.name for p in (args.data / "A").glob("*.png"))
    if args.limit:
        names = names[:args.limit]
    conds = args.conditions
    rngs = {c: np.random.default_rng([2026, zlib.crc32(c.encode())]) for c in conds}
    rows_counts, rows_disp, rows_frame, rows_group, rows_name = [], [], [], [], []
    pk_clean, pk_p1 = [], []
    started = time.time()
    batch = []

    def flush():
        if not batch:
            return
        guard(args, f"{model} tile {len(rows_name)}")
        tA = [b[0] for b in batch]; tB = [b[1] for b in batch]; tY = [b[2] for b in batch]
        clean = predict(tA, tB)
        C = np.zeros((len(batch), len(conds), len(SLOTS), 3), np.int64)
        D = np.zeros((len(batch), len(conds), 2))
        F = np.zeros((len(batch), len(conds), 4), np.int64)
        P1 = np.zeros((len(batch), len(conds), rc.S * rc.S // 8), np.uint8)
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
                onlyB = TY & ~y & V; onlyA = y & ~TY & V
                F[j, ci] = (int((p1[j] & onlyB).sum()), int((p1[j] & onlyA).sum()), int(onlyB.sum()), int(onlyA.sum()))
                P1[j, ci] = np.packbits(p1[j].ravel())
        rows_counts.append(C); rows_disp.append(D); rows_frame.append(F)
        pk_clean.append(np.stack([np.packbits(c_.ravel()) for c_ in clean])); pk_p1.append(P1)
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
                t = rc.sample_cond(c, rngs[c], n)
                V = base.valid(t)
                disp = np.hypot(t["mx"] - xs, t["my"] - ys) * V
                per_cond.append((rc.tiles(base.warp(A, t)), rc.tiles(base.warp(B, t)),
                                 rc.tiles(base.warp(Y.astype(np.uint8), t, nearest=True) > 0), rc.tiles(V), rc.tiles(disp)))
            tA, tB, tY = rc.tiles(A), rc.tiles(B), rc.tiles(Y)
            for k in range(len(tA)):
                cond_tiles = [(pc[0][k], pc[1][k], pc[2][k], pc[3][k], float(pc[4][k].sum()), float(pc[3][k].sum()))
                              for pc in per_cond]
                batch.append((tA[k], tB[k], tY[k], cond_tiles))
                rows_group.append(rc.group_of(name)); rows_name.append(f"{name}#{k}")
                if len(batch) == args.batch:
                    flush()
            if (i + 1) % args.log_every == 0 or i + 1 == len(names):
                print(f"  {model}: {i + 1}/{len(names)} images, {time.time() - started:.0f} s", flush=True)
        flush()
    meta = {"model": model, "weights_sha256": digest, "data": str(args.data), "images": len(names),
            "tiles": len(rows_name), "conditions": conds, "seconds": time.time() - started,
            "device": args.device, "precision": "fp32", "script": "run_b1b3.py"}
    return (np.concatenate(rows_counts), np.concatenate(rows_disp), np.concatenate(rows_frame),
            np.concatenate(pk_clean), np.concatenate(pk_p1), rows_group, rows_name, meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--weights", type=Path, required=True)
    ap.add_argument("--conditions", nargs="+", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--device", default="mps")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=64)
    ap.add_argument("--min-free-gib", type=float, default=8.0)
    ap.add_argument("--min-mem-free-pct", type=float, default=20.0)
    ap.add_argument("--max-swap-delta-mb", type=float, default=2048.0)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    args.swap_base = resources(args.output)[1]
    print(f"swap baseline {args.swap_base:.0f} MB", flush=True)
    for model in args.models:
        target = args.output / (f"{model}.npz" if not args.limit else f"{model}_limit{args.limit}.npz")
        if target.exists():
            print(f"skip {model} (exists)", flush=True)
            continue
        guard(args, f"before {model}")
        C, D, F, PC, P1, groups, names, meta = run(model, args)
        tmp = target.with_name(target.stem + ".part.npz")
        np.savez_compressed(tmp, counts=C, disp=D, frame=F, slots=np.array(SLOTS), conditions=np.array(args.conditions),
                            groups=np.array(groups), names=np.array(names))
        np.savez_compressed(target.with_name(target.stem + ".preds.npz"), clean=PC, p1=P1,
                            conditions=np.array(args.conditions), names=np.array(names), shape=np.array([rc.S, rc.S]))
        tmp.replace(target)
        target.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
        print("DONE " + json.dumps({k: meta[k] for k in ("model", "tiles", "seconds")}), flush=True)


if __name__ == "__main__":
    main()
