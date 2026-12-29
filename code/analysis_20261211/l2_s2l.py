#!/usr/bin/env python3
"""Log entry L2, S2Looking part (PREREG_LOG.md 2026-12-11 14:05Z, details 2026-12-12 05:50Z).
BAN (publisher's S2Looking checkpoint, s2l_ban.py setting). Per pair one direction (seed [2026, crc32("L2:s2l:"+name)])
from right/left/down/up; Image2 (side post) or Image1 (side pre) translated by 8 px, zero fill. Scored only >= 24 px
from the image border. Classes: appear = label2 (new buildings, drawn on Image2), disappear = label1 (demolished,
drawn on Image1). phi = |P & TYc & ~Yc| / (|P & TYc & ~Yc| + |P & Yc & ~TYc|), TYc = Yc translated like the shifted image.
usage: l2_s2l.py <s2looking test dir> <out.json>"""
import json, sys, time, zlib
from pathlib import Path
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.argv, _args = sys.argv[:1] + ["/dev/null", "/dev/null"], sys.argv      # s2l_ban runs its main body on import:
import importlib.util                                                        # load only its class instead
spec = importlib.util.spec_from_file_location("s2lsrc", Path(__file__).resolve().parent / "s2l_ban.py")
src = open(spec.origin).read().split("\nroot, out = ")[0]
mod = type(sys)("s2lsrc"); mod.__file__ = spec.origin; exec(compile(src, spec.origin, "exec"), mod.__dict__)
sys.argv = _args
root, out = Path(sys.argv[1]), Path(sys.argv[2])
DIRS = [(1, 0), (-1, 0), (0, 1), (0, -1)]; D, M = 8, 24


def shift(x, dx, dy):
    o = np.zeros_like(x); H, W = x.shape[:2]
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    o[yd, xd] = x[ys, xs]
    return o


dev = torch.device("cuda")
net = mod.BANS2L(dev)
names = sorted(p.name for p in (root / "label").glob("*.png"))
acc = {s: {c: [0, 0] for c in ("appear", "disappear")} for s in ("post", "pre")}
t0 = time.time()
to_t = lambda a: torch.from_numpy(a.copy()).to(dev).permute(2, 0, 1)[None].float().div_(255)
with torch.inference_mode():
    for i, f in enumerate(names):
        A = np.asarray(Image.open(root / "Image1" / f).convert("RGB")); B = np.asarray(Image.open(root / "Image2" / f).convert("RGB"))
        Ys = {"appear": mod.lab(root / "label2" / f), "disappear": mod.lab(root / "label1" / f)}
        ux, uy = DIRS[np.random.default_rng([2026, zlib.crc32(("L2:s2l:" + f).encode())]).integers(0, 4)]
        dx, dy = ux * D, uy * D
        V = np.zeros(A.shape[:2], bool); V[M:-M, M:-M] = True
        for side in ("post", "pre"):
            a, b = (A, shift(B, dx, dy)) if side == "post" else (shift(A, dx, dy), B)
            P = net(to_t(a), to_t(b))["main_predictions"][0, 0].cpu().numpy() > 0.5
            for c, Y in Ys.items():
                TY = shift(Y, dx, dy)
                acc[side][c][0] += int((P & TY & ~Y & V).sum()); acc[side][c][1] += int((P & Y & ~TY & V).sum())
        if (i + 1) % 100 == 0:
            print(f"l2 s2l {i + 1}/{len(names)} {time.time() - t0:.0f}s", flush=True)
res = {"model": "ban:s2looking", "weights_sha256": net.digest, "shift": D,
       **{s: {c: {"phi_shifted": v[0] / max(sum(v), 1), "n_shifted_side": v[0], "n_unshifted_side": v[1]} for c, v in d.items()} for s, d in acc.items()}}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({s: {c: round(res[s][c]["phi_shifted"], 3) for c in ("appear", "disappear")} for s in ("post", "pre")}))
