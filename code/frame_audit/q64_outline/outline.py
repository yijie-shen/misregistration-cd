"""Which image shows a changed object, and does the output follow that image? Post hoc description, no inference.

usage: outline.py regions OUT.npz    every labeled region of five test sets: area and edge strength along its outline in both images (JL1-CD images were not at hand)
       outline.py follow DS OUT.npz  every labeled region of DS under shifts of the later image by 8, 16, and 32 pixels (warp test): which part of it the output covers
       outline.py table OUT_DIR      prints the numbers used in the paper from the two stored files

Edge strength: Scharr gradient of the gray image after a 3 x 3 Gaussian filter, averaged over the outline of the region (2 pixels wide, image border left out). It is divided by
the mean over the bounding box plus 16 pixels (column 'box'); two other scales are stored: no division ('plain'), and division by a ring 2 to 6 pixels outside ('ring').
A region is shown more sharply by the later image if the value is larger there.
Follow test: regions of at least 200 pixels with at least 30 pixels in each of two parts, the pixels that only the unmoved region covers (old) and those that only the moved region covers (new).
An object counts if the clean map covers more than half of it. Its output clearly moved if it covers at least half more of the new part than of the old one, and clearly stayed in the reverse case.
Inputs under $NRCD_WORK (default ~/nrcd_work): {DS}_test/{A,B,label}, results/b1b3/{DS}/{MODEL}.preds.npz (stored outputs of the seven UCD detectors)."""
import os, sys, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np, cv2
from PIL import Image
sys.dont_write_bytecode = True; H = Path(os.environ.get('NRCD_WORK', Path.home() / 'nrcd_work')); cv2.setNumThreads(1)
SETS = ('levir', 'egy', 'gvlm', 'clcd', 'sysu'); SHIFTS = ('T:8', 'T:16', 'T:32'); SCALES = ('box', 'plain', 'ring'); K = lambda n: np.ones((n, n), np.uint8)


def edges(ds, side, name):
    g = cv2.GaussianBlur(cv2.cvtColor(np.asarray(Image.open(H / f'{ds}_test' / side / name).convert('RGB')).astype(np.float32), cv2.COLOR_RGB2GRAY), (3, 3), 0); return np.hypot(cv2.Scharr(g, cv2.CV_32F, 1, 0), cv2.Scharr(g, cv2.CV_32F, 0, 1))
def labeled(ds, name): return (np.asarray(Image.open(H / f'{ds}_test' / 'label' / name).convert('L')) > 127).astype(np.uint8)


def ratios(E, L, o, box):
    """log ratio, later over earlier image, of the edge strength along the outline of region o, for the three scales"""
    x, y, w, h = box; n, m = L.shape; s = np.s_[max(y - 16, 0):min(y + h + 16, n), max(x - 16, 0):min(x + w + 16, m)]; r = (L[s] == o).astype(np.uint8)
    line = (cv2.dilate(r, K(3)) - cv2.erode(r, K(3), borderValue=1)) > 0; ring = (cv2.dilate(r, K(13)) - cv2.dilate(r, K(5))) > 0; v = [(e[s][line].mean(), e[s].mean(), e[s][ring].mean() if ring.any() else np.nan) for e in E] if line.any() else [(np.nan,) * 3] * 2
    with np.errstate(divide='ignore', invalid='ignore'): a, b = np.array(v, float); return np.log((b[0] / b[1]) / (a[0] / a[1])), np.log(b[0] / a[0]), np.log((b[0] / b[2]) / (a[0] / a[2]))


def regions_of(a):
    ds, name = a; k, L, st, _ = cv2.connectedComponentsWithStats(labeled(ds, name), connectivity=8); E = [edges(ds, s, name) for s in 'AB'] if k > 1 else None
    return [(st[o, 4], *ratios(E, L, o, st[o, :4])) for o in range(1, k) if st[o, 4] >= 50]


def regions(dst):
    r = {}
    with Pool() as p:
        for ds in SETS:
            names = sorted(q.name for q in (H / f'{ds}_test' / 'label').glob('*.png') if not q.name.startswith('._')); x = p.map(regions_of, [(ds, n) for n in names], chunksize=16)
            r[ds] = np.array([v for q in x for v in q], np.float64); r[ds + '_image'] = np.concatenate([[i] * len(q) for i, q in enumerate(x)]).astype(np.int32)
    np.savez_compressed(dst, columns=['area', *SCALES], **r)


def follow_of(a):
    import blind as B
    ds, name, warps, C, P = a; Y = labeled(ds, name); n = len(Y); k, L, st, _ = cv2.connectedComponentsWithStats(Y, connectivity=8); r = []
    if k < 2: return r
    E = [edges(ds, s, name) for s in 'AB']; C = [B.whole([B.unp(t) for t in c], n) for c in C]
    for q, w in enumerate(warps):
        V = B.base.valid(w).astype(bool); O = [B.whole([B.unp(t) for t in p], n) for p in P[q]]
        for o in range(1, k):
            if st[o, 4] < 200: continue
            m = L == o; t = B.base.warp(m.astype(np.uint8), w, nearest=True) > 0; old, new = m & ~t & V, t & ~m & V
            if min(old.sum(), new.sum()) >= 30: r.append([q, st[o, 4], *ratios(E, L, o, st[o, :4]), *(v for c, p in zip(C, O) for v in (c[m].mean(), p[old].mean(), p[new].mean(), c[old].mean(), c[new].mean()))])
    return r


def follow(ds, dst):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'q56_blind')); import blind as B
    d, models = B.paths(ds); C, P = [], []
    for m in models:
        with np.load(d / f'{m}.preds.npz', allow_pickle=False) as z: c = [str(x) for x in z['conditions']]; C.append(z['clean']); P.append(z['p1'][:, [c.index(s) for s in SHIFTS]].copy()); tiles = [str(x).split('#')[0] for x in z['names']]
    rng = [np.random.default_rng([2026, zlib.crc32(s.encode())]) for s in SHIFTS]; jobs, row = [], 0                                                            # the random streams of the warp test
    for name in dict.fromkeys(tiles): n = len(labeled(ds, name)); k = (n // B.S) ** 2; jobs.append((ds, name, [B.rc.sample_cond(s, g, n) for s, g in zip(SHIFTS, rng)], [c[row:row + k] for c in C], [[p[row:row + k, q] for p in P] for q in range(len(SHIFTS))])); row += k
    with Pool() as p: x = p.map(follow_of, jobs, chunksize=8)
    np.savez_compressed(dst, data=np.array([v for q in x for v in q], np.float32), image=np.concatenate([[i] * len(q) for i, q in enumerate(x)]).astype(np.int32), models=models, shifts=SHIFTS, columns=['shift', 'area', *SCALES, *(f'{m}:{c}' for m in models for c in ('clean', 'output_old', 'output_new', 'clean_old', 'clean_new'))])


def moved(z, scale='box', clean=False):
    """[shift, detector] -> percent of the clearly moved or stayed objects that moved, for objects shown more sharply by the later and by the earlier image; share of found objects that clearly moved or stayed"""
    X, n = z['data'].astype(float), len(z['models']); r = np.zeros((3, len(SHIFTS), n)); g = X[:, 2 + SCALES.index(scale)]
    for q in range(len(SHIFTS)):
        for j in range(n):
            c, a, b, ca, cb = X[:, 5 + 5 * j:10 + 5 * j].T; d = cb - ca if clean else b - a; k = (X[:, 0] == q) & (c > .5); m, s = k & (d > .5), k & (d < -.5); r[:, q, j] = 100 * m[g > 0].sum() / max((m | s)[g > 0].sum(), 1), 100 * m[g < 0].sum() / max((m | s)[g < 0].sum(), 1), 100 * (m | s).sum() / k.sum()
    return r


def lowest(z, scale='box', B=1000):
    """smallest lower end of the 95% intervals of the difference between the two percentages, over shifts and detectors; images resampled"""
    X, g = z['data'].astype(float), None; n = len(z['models']); g = X[:, 2 + SCALES.index(scale)]; u, i = np.unique(z['image'], return_inverse=True); W = np.random.default_rng(20261225).multinomial(len(u), np.ones(len(u)) / len(u), size=B).astype(float); lo = []
    for q in range(len(SHIFTS)):
        for j in range(n):
            c, a, b = X[:, 5 + 5 * j:8 + 5 * j].T; k = (X[:, 0] == q) & (c > .5); m, s = k & (b - a > .5), k & (b - a < -.5); f = lambda h: 100 * (W @ np.bincount(i, m & h, len(u))) / np.maximum(W @ np.bincount(i, (m | s) & h, len(u)), 1); lo.append(np.quantile(f(g > 0) - f(g < 0), .025))
    return min(lo)


def table(d):
    d = Path(d)
    with np.load(d / 'regions.npz', allow_pickle=False) as z:
        for ds in SETS: x = z[ds]; print(ds, len(x), 'regions; percent of the changed area shown more sharply by the later image:', {s: round(100 * x[x[:, 1 + i] > 0, 0].sum() / x[np.isfinite(x[:, 1 + i]), 0].sum(), 1) for i, s in enumerate(SCALES)})
    for p in sorted(d.glob('follow_*.npz')):
        with np.load(p, allow_pickle=False) as z:
            for s in SCALES: r = moved(z, s); print(p.stem, s, *(f'{t}: later {r[0, q].min():.0f}-{r[0, q].max():.0f}, earlier {r[1, q].min():.0f}-{r[1, q].max():.0f};' for q, t in enumerate(SHIFTS)), f'lowest lower end {lowest(z, s):.0f}')
            r = moved(z, clean=True); print(p.stem, 'control, clean map in place of the output:', r[0].max().round(0), r[1].max().round(0), '; clear cases', moved(z)[2].min().round(0), moved(z)[2].max().round(0))


if __name__ == '__main__': {'regions': regions, 'follow': follow, 'table': table}[sys.argv[1]](*sys.argv[2:])
