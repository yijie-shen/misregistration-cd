"""G3 arithmetic. Pooled pixel counts within a run, equal seed weights between runs."""
from fractions import Fraction
import zlib

import numpy as np

SEEDS = (2026, 2027, 2028)
ARMS = ("fixed", "moving")
CONDITIONS = ("right", "left", "random")
N = 2048
SIDE = 224
MARGIN = 16

N_HASH = {
    "BIT_N_s2026": "51a8432a22fd024509caa6b7e4924ed9f5adb266727fc802df9b5af5b7cef022",
    "BIT_N_s2027": "1eb92b5acfe20f045f62581873ffe3448c2192de7e2232a8bc7183fb3b64d0ee",
    "BIT_N_s2028": "254a03dffec9546a962b2c4f97b4430d0f4246f98a1aa44f1ed972e71a703cb7",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def offsets(n=N):
    """Shape (tile, condition, xy), matching e0_run.directions and DIRS at d=8."""
    out = np.empty((n, 3, 2), dtype=np.int64)
    out[:, 0] = (8, 0)
    out[:, 1] = (-8, 0)
    rng = np.random.default_rng([2026, zlib.crc32(b"E0:8")])
    out[:, 2] = np.array([(8, 0), (-8, 0), (0, 8), (0, -8)])[rng.integers(0, 4, size=n)]
    return out


def window(x, dx=0, dy=0):
    """Unpadded L3 test view for a shift (dx,dy); supports NumPy or PyTorch."""
    row, col = MARGIN - dy, MARGIN - dx
    return x[..., row:row + SIDE, col:col + SIDE]


def tp_fp_fn(pred, truth):
    require(pred.dtype == truth.dtype == bool and pred.shape == truth.shape, "invalid masks")
    tp = (pred & truth).sum((-2, -1))
    return np.stack([tp, pred.sum((-2, -1)) - tp, truth.sum((-2, -1)) - tp], axis=-1)


def shift_counts(pred, y, ty):
    """Last axis is TP_Y FP_Y FN_Y TP_TY FP_TY FN_TY n_A n_B."""
    a = (pred & y & ~ty).sum((-2, -1))
    b = (pred & ty & ~y).sum((-2, -1))
    return np.concatenate((tp_fp_fn(pred, y), tp_fp_fn(pred, ty),
                           a[..., None], b[..., None]), axis=-1)


def validate_counts(clean, shifted, n=N):
    require(clean.shape == (n, 3) and shifted.shape == (n, 3, 8), "incomplete tile counts")
    for arr in (clean, shifted):
        require(arr.dtype == np.int64 and arr.min() >= 0 and arr.max() <= SIDE**2, "bad counts")
    y, ty = shifted[..., :3], shifted[..., 3:6]
    for counts in (clean, y, ty):
        require((counts.sum(-1) <= SIDE**2).all(), "union too large")
    require(np.array_equal(y[..., 0] + y[..., 1], ty[..., 0] + ty[..., 1]), "prediction area")
    require(((clean[:, 0] + clean[:, 2])[:, None] == y[..., 0] + y[..., 2]).all(), "Y area")
    a, b = shifted[..., 6], shifted[..., 7]
    require(((a <= y[..., 0]) & (b <= ty[..., 0])).all(), "exclusive TP exceeds TP")
    require(((a <= ty[..., 1]) & (b <= y[..., 1])).all(), "exclusive TP exceeds other FP")
    require(np.array_equal(y[..., 0] - a, ty[..., 0] - b), "inconsistent exclusive counts")


def iou(c):
    # The L3 score uses 0 for an empty union. Keep the ratio exact for threshold tests.
    return Fraction(100 * int(c[0]), max(sum(map(int, c)), 1))


def run_scores(clean, shifted, n=N):
    validate_counts(clean, shifted, n)
    pooled_clean = clean.sum(0).tolist()
    c0 = iou(pooled_clean)
    out = {"tiles": n, "clean_counts": pooled_clean, "clean_iou_224": float(c0)}
    for condition, row in zip(CONDITIONS, shifted.sum(0).tolist()):
        y, ty, a, b = row[:3], row[3:6], row[6], row[7]
        out[condition] = {
            "counts_Y": y, "counts_TY": ty, "iou_Y": float(iou(y)), "iou_TY": float(iou(ty)),
            "L_Y_crop": float(c0 - iou(y)), "L_TY_crop": float(c0 - iou(ty)),
            "n_A": a, "n_B": b, "phi_B_crop": b / (a + b) if a + b else None,
        }
    return out


def validate_baselines(rows):
    require([r["tag"] for r in rows] == list(N_HASH), "need exactly three ordered BIT N rows")
    for r in rows:
        tag = r["tag"]
        require(r["model"] == "BIT" and r["tiles"] == N and r["shift"] == [8, 0], tag)
        require(r["weights"] == f"j2/runs/{tag}/weights" and r["weights_sha256"] == N_HASH[tag], tag)
        a, b = r["n_A"], r["n_B"]
        require(a >= 0 and b >= 0 and a + b and r["phi_B_crop"] == b / (a + b), tag)
        require(0 <= r["clean_iou_224"] <= 100, tag)


def decision(scores, baselines):
    """scores keyed by (arm, seed); malformed or missing inputs are errors, never a pass."""
    validate_baselines(baselines)
    require(set(scores) == {(a, s) for a in ARMS for s in SEEDS}, "missing/extra arm or seed")
    mean = lambda items: sum(items, Fraction()) / len(items)
    base = mean([Fraction(str(r["clean_iou_224"])) for r in baselines])
    undefined = []
    phi, matched, means = {}, {}, {}
    for (arm, seed), r in scores.items():
        require(r["tiles"] == N, "missing tiles")
        for cond in CONDITIONS:
            a, b = r[cond]["n_A"], r[cond]["n_B"]
            if a + b == 0:
                undefined.append([arm, seed, cond])
            if cond == "right":
                phi[arm, seed] = Fraction(b, a + b) if a + b else None
    for arm in ARMS:
        vals = [phi[arm, s] for s in SEEDS]
        means[arm] = mean(vals) if None not in vals else None
        label = "counts_Y" if arm == "fixed" else "counts_TY"
        matched[arm] = mean([iou(scores[arm, s]["right"][label]) for s in SEEDS])
    gaps = {str(s): (phi["moving", s] - phi["fixed", s]
                     if None not in (phi["fixed", s], phi["moving", s]) else None)
            for s in SEEDS}
    gates = {
        "no_undefined_phi": not undefined,
        "fixed_phi_le_0.30": means["fixed"] is not None and means["fixed"] <= Fraction(3, 10),
        "moving_phi_ge_0.70": means["moving"] is not None and means["moving"] >= Fraction(7, 10),
        "each_gap_ge_0.20": all(x is not None and x >= Fraction(1, 5) for x in gaps.values()),
        "fixed_iou_Y_ge_floor": matched["fixed"] >= base - 5,
        "moving_iou_TY_ge_floor": matched["moving"] >= base - 5,
    }
    floats = lambda d: {k: float(v) if v is not None else None for k, v in d.items()}
    return {
        "primary_condition": "right", "N_clean_iou_224_mean": float(base), "iou_floor": float(base - 5),
        "mean_phi_B_crop": floats(means), "moving_minus_fixed_phi": floats(gaps),
        "mean_matched_iou_224": floats(matched), "undefined_phi": sorted(undefined),
        "gates": gates, "supported": all(gates.values()),
    }
