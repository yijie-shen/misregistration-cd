#!/usr/bin/env python3
r"""J2 training-side control (amendment A7). Retrains UCD's BIT / A2Net on LEVIR-CD 256 (ericyu/LEVIRCD_Cropped256 train split)
with UCD's own recipe (Adam 1e-4, batch 16, x/255 input, CE for BIT, BCE for A2Net, no scheduler), plus one change per arm:

  arm N : no shift augmentation (UCD recipe as published)
  arm A : with prob 0.5, image B is translated by an integer (dx, dy) ~ U{-16..16}^2 \ {(0,0)}, zero fill; label stays Y (A's frame)
  arm B : same draw; label is translated with B (TY)
  arm F : as arm A, but the shift is always (dx, dy) = (+8, 0) (log entry L3, 2026-12-11)
In arms A, B and F the pixels of the zero-filled strip of B are excluded from the loss (same rule in both arms).

The last-epoch weights are written as <out>/<MODEL>/model.safetensors (+ config.json copied from the published weights),
so the locked run_b1b3.py evaluates them unchanged (--weights <out> --models <MODEL>).

usage: train_j2.py --model BIT|A2Net --arm N|A|B --seed S --epochs E --out DIR [--limit-iters K for the timing test]"""
import argparse, importlib, io, json, os, random, sys, time
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from PIL import Image

ROOT = Path(os.environ.get("NRCD_WORK", Path.home() / "nrcd_work"))
UCD = Path(os.environ.get("NRCD_UCD", ROOT / "code" / "UCD"))
TRAIN = ROOT / "train_levir" / "data" / "train-00000-of-00001-737f96f51caac8cd.parquet"


def build(name):
    sys.path.insert(0, str(UCD))
    if name == "BIT":   # same constructor arguments as scripts/nrcd_rescore.py build()
        return importlib.import_module("models.BIT.BIT_test").BASE_Transformer(
            input_nc=3, output_nc=2, token_len=4, resnet_stages_num=4, with_pos="learned",
            enc_depth=1, dec_depth=8, decoder_dim_head=8)
    if name == "A2Net":
        return importlib.import_module("models.A2Net.model").BaseNet(input_nc=3, output_nc=1)
    raise ValueError(name)


def load_split(path):
    t = pq.read_table(path).to_pylist()
    dec = lambda d, mode: np.asarray(Image.open(io.BytesIO(d["bytes"])).convert(mode))
    A = np.stack([dec(r["imageA"], "RGB") for r in t]); B = np.stack([dec(r["imageB"], "RGB") for r in t])
    Y = np.stack([dec(r["label"], "L") > 127 for r in t])
    return A, B, Y


def shift(x, dx, dy):
    """integer translation by (dx, dy) with zero fill; x: (..., H, W). Output[y, x] = input[y - dy, x - dx]."""
    out = torch.zeros_like(x); H, W = x.shape[-2:]
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    out[..., yd, xd] = x[..., ys, xs]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--arm", required=True, choices="NABF")
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--epochs", type=int, required=True)
    ap.add_argument("--out", type=Path, required=True); ap.add_argument("--limit-iters", type=int, default=0)
    ap.add_argument("--max-shift", type=int, default=16); ap.add_argument("--p-shift", type=float, default=0.5)
    a = ap.parse_args()
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    dev = torch.device("cuda")
    A, B, Y = load_split(TRAIN); n = len(A)
    net = build(a.model).to(dev).train()
    opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    g = torch.Generator().manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    log = []; it = 0; t0 = time.time()
    for ep in range(a.epochs):
        perm = torch.randperm(n, generator=g).numpy(); losses = []
        for i in range(0, n - 15, 16):                       # drop_last, batch 16
            idx = perm[i:i + 16]
            xa = torch.from_numpy(A[idx]).to(dev).permute(0, 3, 1, 2).float() / 255
            xb = torch.from_numpy(B[idx]).to(dev).permute(0, 3, 1, 2).float() / 255
            y = torch.from_numpy(Y[idx]).to(dev).long()
            valid = torch.ones_like(y, dtype=torch.bool)
            if a.arm in "ABF":
                for j in range(len(idx)):
                    if rng.random() < a.p_shift:
                        if a.arm == "F":
                            dx, dy = 8, 0
                        else:
                            while True:
                                dx, dy = rng.integers(-a.max_shift, a.max_shift + 1, 2)
                                if dx or dy: break
                        xb[j] = shift(xb[j], int(dx), int(dy))
                        valid[j] = shift(torch.ones_like(valid[j]), int(dx), int(dy))
                        if a.arm == "B": y[j] = shift(y[j], int(dx), int(dy))
            out = net(xa, xb)["main_predictions"]
            if a.model == "A2Net":                              # UCD: BCE on the sigmoid output
                p = out.squeeze(1).clamp(1e-7, 1 - 1e-7)
                loss = F.binary_cross_entropy(p[valid], y[valid].float())
            else:                                               # UCD: CrossEntropy on 2-class logits
                yt = y.clone(); yt[~valid] = 255
                loss = F.cross_entropy(out, yt, ignore_index=255)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            losses.append(loss.item()); it += 1
            if a.limit_iters and it >= a.limit_iters:
                torch.cuda.synchronize(); print(json.dumps({"timing_iters": it, "seconds": time.time() - t0})); return
        log.append({"epoch": ep, "loss": float(np.mean(losses)), "seconds": time.time() - t0})
        print(json.dumps(log[-1]), flush=True)
    # save in the layout scripts/nrcd_rescore.py build() reads (keys prefixed with CD_model., as in the UCD release)
    from safetensors.torch import save_file
    d = a.out / a.model; d.mkdir(parents=True, exist_ok=True)
    save_file({"CD_model." + k: v.detach().cpu().contiguous() for k, v in net.state_dict().items()}, str(d / "model.safetensors"))
    (d / "config.json").write_text((ROOT / "weights" / a.model / "config.json").read_text())
    (d / "train_log.json").write_text(json.dumps({"args": {k: str(v) for k, v in vars(a).items()}, "epochs": log}, indent=1))
    print("SAVED", d)


if __name__ == "__main__":
    main()
