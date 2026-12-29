"""Shared helpers for the 2026-12-11 analyses (A2 = E5 meta-evaluation, A3 = E6 output-frame measurement).
Registered in PREREG_AMENDMENT_20261211.md. LEVIR / EGY / SYSU; CLCD and GVLM only for the confirmation run (A5c); WHU-CD refused.
CPU only, no new inference: uses test labels and the saved binary predictions.
"""
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy import fft as sfft

HOME = Path.home() / "nrcd_work"
sys.path.insert(0, str(HOME / "scripts"))
import nrcd_rescore as base  # noqa: E402
import run_conditions as rc  # noqa: E402

S = rc.S
DATA = {"levir": HOME / "levir_test", "egy": HOME / "egy_test", "sysu": HOME / "sysu_test",
        "clcd": HOME / "clcd_test", "gvlm": HOME / "gvlm_test"}   # clcd, gvlm: confirmation run (A5c)
RES = {k: HOME / "results" / "b1b3" / k for k in DATA}
MODELS = ("BIT", "ChangeFormer", "DMINet", "RDPNet", "A2Net", "ICIFNet", "SiamUDiff")
R_CIOU = 40


def guard(ds):
    assert ds in DATA, f"dataset {ds!r} is not allowed in this analysis"


def label(ds, name):
    return np.asarray(Image.open(DATA[ds] / "label" / name).convert("L")) > 127


def names_of(ds):
    return sorted(p.name for p in (DATA[ds] / "label").glob("*.png"))


def cond_rng(c):
    return np.random.default_rng([2026, zlib.crc32(c.encode())])


def forward_matrix(c, t, n):
    """3x3 source -> destination matrix of the sampled transform (T, RR, RP only)."""
    kind = c.split(":")[0]
    if kind in ("T", "Ti"):
        dx, dy = t["params"][:2]
        return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], float)
    if kind in ("RR", "RRf"):
        M = cv2.getRotationMatrix2D(((n - 1) * 0.5, (n - 1) * 0.5), t["params"][0], 1.0)
        return np.vstack([M, [0, 0, 1]])
    if kind in ("RP", "RPs"):
        start = np.float32([[0, 0], [n - 1, 0], [n - 1, n - 1], [0, n - 1]])
        end = np.float32(t["params"]).reshape(4, 2)
        return cv2.getPerspectiveTransform(start, end).astype(float)
    raise ValueError(c)


def warp_mask(m, t):
    return base.warp(m.astype(np.uint8), t, nearest=True) > 0


def inverse_warp(m, c, t, valid):
    """Output remapping (S4): returns T^-1(m) and the region where it is defined."""
    n = m.shape[0]
    H = forward_matrix(c, t, n)
    mx, my = base.maps_from_forward_matrix(np.linalg.inv(H), n)
    inside = (mx >= 0) & (mx <= n - 1) & (my >= 0) & (my <= n - 1)
    back = cv2.remap(m.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    vback = cv2.remap(valid.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0
    return back, inside & vback


_K = {}


def disk(r):
    if r not in _K:
        _K[r] = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return _K[r]


def dil(m, r):
    return cv2.dilate(m.astype(np.uint8), disk(r)) > 0


def ero(m, r):
    return cv2.erode(m.astype(np.uint8), disk(r), borderValue=0) > 0


def band(m, d=5):
    """Boundary IoU band: mask pixels within d px of the mask contour."""
    return m & ~ero(m, d)


def iou_counts(p, y, v):
    return np.array([int((p & y & v).sum()), int(((p | y) & v).sum())], np.int64)


def relaxed_counts(p, y, v, r):
    """(tp_prec, n_pred, tp_rec, n_label) inside v."""
    yd, pd = dil(y, r), dil(p, r)
    return np.array([int((p & yd & v).sum()), int((p & v).sum()), int((y & pd & v).sum()), int((y & v).sum())], np.int64)


F = lambda a: sfft.rfft2(a.astype(np.float32), workers=2)  # noqa: E731


def _win(c, R):
    return np.round(np.roll(np.roll(c, R, 0), R, 1)[:2 * R + 1, :2 * R + 1])


def ciou_counts(p, y, v, R=R_CIOU, FY=None):
    """Counts (inter, union) at the IoU-maximising global shift of y within +-R, inside v; plus (dy, dx)."""
    pm = p & v
    FY = F(y) if FY is None else FY
    inter = _win(sfft.irfft2(F(pm) * np.conj(FY), s=p.shape, workers=2), R)
    cnt = _win(sfft.irfft2(F(v) * np.conj(FY), s=p.shape, workers=2), R) if not v.all() else np.full_like(inter, int(y.sum()))
    union = int(pm.sum()) + cnt - inter
    iou = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    j = (R, R) if inter.max() <= 0 else np.unravel_index(np.argmax(iou), iou.shape)
    return np.array([int(inter[j]), int(union[j])], np.int64), (j[0] - R, j[1] - R)


CONV = ("S1", "S2", "S3", "S4", "S5a3", "S5a8", "S5b", "S6", "S7")
PLAIN = ("S1", "S2", "S3", "S4", "S5b", "S6", "S7")           # two counts (inter, union); S5a* have four


class Geom:
    """Everything that depends only on (condition, sampled transform, image size)."""

    def __init__(self, c, t, n):
        self.c, self.t, self.n = c, t, n
        if c == "ID":
            self.V = np.ones((n, n), bool); self.V32 = self.V; self.W = self.V; self.back = None
            return
        self.V = base.valid(t) > 0
        self.V32 = self.V if self.V.all() else (cv2.distanceTransform(self.V.astype(np.uint8), cv2.DIST_L2, 5) >= 32)
        H = forward_matrix(c, t, n)
        mx, my = base.maps_from_forward_matrix(np.linalg.inv(H), n)      # original pixel x -> H x in the warped frame
        self.back = (mx, my)
        self.W = (mx >= 0) & (mx <= n - 1) & (my >= 0) & (my <= n - 1)

    def warp(self, m):
        return m if self.c == "ID" else warp_mask(m, self.t)

    def unwarp(self, m):
        if self.c == "ID":
            return m
        return cv2.remap(m.astype(np.uint8), self.back[0], self.back[1], cv2.INTER_NEAREST,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=0) > 0


def score_post(p, y, ty, g, FY=None, by=None):
    """Conventions that score the post-image-warp prediction p. Returns {conv: counts}."""
    by = band(y) if by is None else by
    return {"S1": iou_counts(p, y, g.V), "S3": iou_counts(p, ty, g.V), "S4": iou_counts(g.unwarp(p), y, g.W),
            "S5a3": relaxed_counts(p, y, g.V, 3), "S5a8": relaxed_counts(p, y, g.V, 8),
            "S5b": iou_counts(band(p), by, g.V), "S6": iou_counts(p, y, g.V32), "S7": ciou_counts(p, y, g.V, FY=FY)[0]}


def score_clean(p, y, g, FY=None, by=None):
    """Unperturbed prediction p scored in the regions of condition g (the clean baseline of every convention)."""
    by = band(y) if by is None else by
    a = iou_counts(p, y, g.V)
    return {"S1": a, "S2": a, "S3": a, "S4": iou_counts(p, y, g.W),
            "S5a3": relaxed_counts(p, y, g.V, 3), "S5a8": relaxed_counts(p, y, g.V, 8),
            "S5b": iou_counts(band(p), by, g.V), "S6": iou_counts(p, y, g.V32), "S7": ciou_counts(p, y, g.V, FY=FY)[0]}


def value(conv, cnt):
    """Score in [0, 1] from pooled counts."""
    cnt = np.asarray(cnt, float)
    if conv.startswith("S5a"):
        pr = cnt[0] / max(cnt[1], 1); rc_ = cnt[2] / max(cnt[3], 1)
        return 0.0 if pr + rc_ == 0 else 2 * pr * rc_ / (pr + rc_)
    return cnt[0] / max(cnt[1], 1)
