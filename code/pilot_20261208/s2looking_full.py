"""S2Looking test, all 1000 pairs (exploratory): label-frame check and single-frame oracle bound.
Per pair: best integer shift (|d|<=16) aligning label1/label2 boundaries with Image1/Image2 gradients;
local Image1->Image2 displacement (DIS optical flow, median over a 61x61-dilated ring around changes);
oracle IoU of a perfect detector that outputs every change in one frame (label1 = demolished, drawn on Image1;
label2 = new, drawn on Image2; see S2LOOKING_NOTE.md) against the official merged label.
Pooled IoU = sum(intersection) / sum(union) over pairs."""
import json, sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
root, out = Path(sys.argv[1]), Path(sys.argv[2]); R = 16
def gray(p): return cv2.cvtColor(np.asarray(Image.open(p).convert("RGB")), cv2.COLOR_RGB2GRAY)
def grad(g): g = g.astype(np.float32); return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3))
def lab(p): a = np.asarray(Image.open(p)); return (a.max(-1) if a.ndim == 3 else a) > 0
def boundary(m):
    k = np.ones((3, 3), np.uint8); m8 = m.astype(np.uint8); return (cv2.dilate(m8, k) - cv2.erode(m8, k)) > 0
def best_shift(bd, G):
    ys, xs = np.nonzero(bd)
    if len(ys) < 50: return None
    H, W = G.shape; best = (-1, 0, 0); s0 = 1e-6
    for dy in range(-R, R + 1):
        for dx in range(-R, R + 1):
            y, x = ys + dy, xs + dx; ok = (y >= 0) & (y < H) & (x >= 0) & (x < W); s = G[y[ok], x[ok]].mean()
            if dx == 0 and dy == 0: s0 = max(s, 1e-6)
            if s > best[0]: best = (s, dx, dy)
    return [best[1], best[2], round(float(best[0] / s0), 3)]
def shift(m, dx, dy):
    M = np.float32([[1, 0, dx], [0, 1, dy]]); return cv2.warpAffine(m.astype(np.uint8), M, (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST) > 0
dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
rows = []; acc = {"B": [0, 0], "A": [0, 0]}
names = sorted(p.name for p in (root / "label").glob("*.png"))
for i, f in enumerate(names):
    l1, l2 = lab(root / "label1" / f), lab(root / "label2" / f); Y = lab(root / "label" / f)
    r = {"pair": f, "n1": int(l1.sum()), "n2": int(l2.sum()), "merged_is_union": bool(np.array_equal(Y, l1 | l2))}
    if r["n1"] + r["n2"] == 0: rows.append(r); continue
    g1, g2 = gray(root / "Image1" / f), gray(root / "Image2" / f); G1, G2 = grad(g1), grad(g2)
    flow = dis.calc(g1, g2, None)
    ring = cv2.dilate((l1 | l2).astype(np.uint8), np.ones((61, 61), np.uint8)) > 0
    dx, dy = float(np.median(flow[..., 0][ring])), float(np.median(flow[..., 1][ring])); r["flow"] = [round(dx, 2), round(dy, 2)]
    for nm, m in (("label1", l1), ("label2", l2)):
        bd = boundary(m); r[f"{nm}->Image1"] = best_shift(bd, G1); r[f"{nm}->Image2"] = best_shift(bd, G2)
    allB = l2 | shift(l1, dx, dy); allA = l1 | shift(l2, -dx, -dy)
    for k, P in (("B", allB), ("A", allA)):
        I, U = int((P & Y).sum()), int((P | Y).sum()); acc[k][0] += I; acc[k][1] += U; r[f"iou_{k}"] = round(I / max(U, 1), 4)
    rows.append(r)
    if i % 100 == 0: print(i, f, flush=True)
near = lambda v: v is not None and abs(v[0]) <= 2 and abs(v[1]) <= 2
has = lambda k: [r for r in rows if r.get(k) is not None]
summ = {
    "pairs": len(rows), "merged_is_union": sum(r["merged_is_union"] for r in rows),
    "label1_aligned_Image1": [sum(near(r["label1->Image1"]) for r in has("label1->Image1")), len(has("label1->Image1"))],
    "label1_aligned_Image2": [sum(near(r["label1->Image2"]) for r in has("label1->Image2")), len(has("label1->Image2"))],
    "label2_aligned_Image2": [sum(near(r["label2->Image2"]) for r in has("label2->Image2")), len(has("label2->Image2"))],
    "label2_aligned_Image1": [sum(near(r["label2->Image1"]) for r in has("label2->Image1")), len(has("label2->Image1"))],
    "flow_mag_median": float(np.median([np.hypot(*r["flow"]) for r in rows if "flow" in r])),
    "flow_mag_p90": float(np.percentile([np.hypot(*r["flow"]) for r in rows if "flow" in r], 90)),
    "flow_gt8_frac": float(np.mean([np.hypot(*r["flow"]) > 8 for r in rows if "flow" in r])),
    "oracle_pooled_iou_Bframe": acc["B"][0] / acc["B"][1], "oracle_pooled_iou_Aframe": acc["A"][0] / acc["A"][1],
    "both_types_pairs": sum(1 for r in rows if r["n1"] > 0 and r["n2"] > 0),
}
print(json.dumps(summ, indent=1)); json.dump({"summary": summ, "rows": rows}, open(out, "w"))
