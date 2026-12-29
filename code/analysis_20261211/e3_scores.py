#!/usr/bin/env python3
"""A6 section 3 (E3 of the 12-09 plan): alternative scorings side by side with S1/S2/S3, on saved b1b3 predictions.
Scoring code identical to l5_rank.py / e5_real.py (common.score_post / score_clean, identical transform streams).
Conditions RR, RP, T:8. Per model and convention: clean, perturbed and loss (IoU-type points); per condition and
convention: Kendall tau of the model ranking against the ranking by S3. Descriptive, plus the A6 cIoU criterion
(cIoU = S7 within 3 points of S3 under RR and RP for every model on LEVIR and EGY), evaluated by the caller.
usage: e3_scores.py DS OUT.json MODEL_DIR:MODEL[,MODEL...] [MODEL_DIR:...]"""

import json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from scipy.stats import kendalltau
import common as cm

ds, out = sys.argv[1], sys.argv[2]
for _d in ("jl1", "second", "dsifn", "clcd", "gvlm", "whu", "bandon"):
    cm.DATA.setdefault(_d, cm.HOME / f"{_d}_test")
SPEC = [(Path(a.split(":", 1)[0]), m) for a in sys.argv[3:] for m in a.split(":", 1)[1].split(",")]
CONDS = ("RR", "RP", "T:8"); S = cm.S
unp = lambda b: np.unpackbits(b)[:S * S].reshape(S, S).astype(bool)


def assemble(tiles, n):
    k = n // S; o = np.zeros((n, n), bool)
    for i, t in enumerate(tiles):
        r, c = divmod(i, k); o[r * S:(r + 1) * S, c * S:(c + 1) * S] = t
    return o


def pad(v):
    v = np.asarray(v); return np.pad(v, (0, 4 - len(v)))


def one(spec):
    d0, m = spec; t0 = time.time()
    z = np.load(d0 / f"{m}.preds.npz"); zc = np.load(d0 / f"{m}.npz")
    assert (z["names"] == zc["names"]).all()
    conds = [str(c) for c in z["conditions"]]; slots = [str(s) for s in zc["slots"]]
    tn = [str(x).split("#")[0] for x in z["names"]]; names = list(dict.fromkeys(tn))
    ZC, ZP, CT = z["clean"], z["p1"], zc["counts"]
    pert = np.zeros((len(CONDS), len(cm.CONV), 4), np.int64); clean = np.zeros_like(pert)
    rngs = {c: cm.cond_rng(c) for c in conds}
    row = 0
    for name in names:
        Y = cm.label(ds, name); n = Y.shape[0]; k = (n // S) ** 2; FY = cm.F(Y); bY = cm.band(Y)
        C = assemble([unp(ZC[row + j]) for j in range(k)], n)
        for c in conds:
            t = cm.rc.sample_cond(c, rngs[c], n)
            if c not in CONDS:
                continue
            ci, ki = conds.index(c), CONDS.index(c)
            g = cm.Geom(c, t, n); TY = g.warp(Y)
            Pm = assemble([unp(ZP[row + j, ci]) for j in range(k)], n)
            d = cm.score_post(Pm, Y, TY, g, FY, bY); e = cm.score_clean(C, Y, g, FY, bY)
            tp, fp, fn = CT[row:row + k, ci, slots.index("P2_V")].sum(0)
            d["S2"] = np.array([tp, tp + fp + fn])
            for vi, v in enumerate(cm.CONV):
                pert[ki, vi] += pad(d[v]); clean[ki, vi] += pad(e[v])
        row += k
    print(f"{ds} {m} {time.time() - t0:.0f}s", flush=True)
    return m, pert, clean


with Pool(6) as pool:
    res = pool.map(one, SPEC)
models = [m for m, _, _ in res]
score = {m: {c: {v: 100 * cm.value(v, p[ki, vi]) for vi, v in enumerate(cm.CONV)} for ki, c in enumerate(CONDS)} for m, p, _ in res}
cleanv = {m: {c: {v: 100 * cm.value(v, q[ki, vi]) for vi, v in enumerate(cm.CONV)} for ki, c in enumerate(CONDS)} for m, _, q in res}
loss = {m: {c: {v: cleanv[m][c][v] - score[m][c][v] for v in cm.CONV} for c in CONDS} for m in models}
tau = {c: {v: (float(kendalltau([score[m][c][v] for m in models], [score[m][c]["S3"] for m in models])[0]) if len(models) > 2 else None)
           for v in cm.CONV} for c in CONDS}
for c in CONDS:
    print(f"== {ds} {c}  loss per convention (clean - perturbed)")
    for m in models:
        print(f"  {m:40s} " + " ".join(f"{v} {loss[m][c][v]:6.1f}" for v in cm.CONV), flush=True)
    if len(models) > 2:
        print("  tau vs S3: " + " ".join(f"{v} {tau[c][v]:+.2f}" for v in cm.CONV))
json.dump({"ds": ds, "models": models, "score": score, "clean": cleanv, "loss": loss, "tau_vs_S3": tau}, open(out, "w"), indent=1)
