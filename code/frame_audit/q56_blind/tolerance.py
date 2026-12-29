"""Q60(k): tolerance F1 on stored masks, LEVIR-CD, seven UCD detectors, whole-image shifts of 4 and 8 pixels (warp test).
The output f(A,TB) is scored against the fixed label Y and the moved label TY. Tolerance F1 at radius q: a predicted pixel is correct if a
label pixel lies within a disk of radius q, and a label pixel is found if a predicted pixel does (the definition of the check of 12/24).
Reads stored masks only; no inference. usage: tolerance.py  ->  out/tolerance.tsv
"""
import sys, zlib
import numpy as np, cv2
from multiprocessing import Pool
from pathlib import Path
from PIL import Image
sys.dont_write_bytecode = True
H = Path.home() / 'nrcd_work'; sys.path.insert(0, str(H / 'scripts'))
import nrcd_rescore as base, run_conditions as rc
ds = 'levir'; S = 256; CONDS = ('T:4', 'T:8'); R = (0, 2, 3, 5, 8); B1 = H / 'results' / 'b1b3' / ds
K = {r: cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1)) for r in R if r}
dil = lambda m, r: cv2.dilate(m.astype(np.uint8), K[r]) > 0 if r else m


def counts(p, y, v):
    r = [int((p & v).sum()), int((y & v).sum())]
    for q in R: r += [int((p & dil(y, q) & v).sum()), int((y & dil(p, q) & v).sum())]
    return np.array(r, np.int64)


def assemble(t, n):
    k = n // S; o = np.zeros((n, n), bool)
    for j, x in enumerate(t): r, q = divmod(j, k); o[r * S:(r + 1) * S, q * S:(q + 1) * S] = x
    return o


def one(m):
    cv2.setNumThreads(1)
    with np.load(B1 / f'{m}.preds.npz') as z:
        conds = [str(c) for c in z['conditions']]; PC = z['clean']; P1 = z['p1'][:, [conds.index(c) for c in CONDS]]
    with np.load(B1 / f'{m}.npz') as z: nm = [str(x).split('#')[0] for x in z['names']]
    names = list(dict.fromkeys(nm)); T = len(nm) // len(names)
    un = lambda b: np.unpackbits(b, axis=-1)[..., :S * S].reshape(-1, S, S).astype(bool)
    acc = np.zeros((len(CONDS), 3, 2 + 2 * len(R)), np.int64)             # condition, arm (clean, fixed label, moved label)
    for ci, c in enumerate(CONDS):
        rng = np.random.default_rng([2026, zlib.crc32(c.encode())])
        for i, name in enumerate(names):
            y = np.asarray(Image.open(H / f'{ds}_test' / 'label' / name).convert('L')) > 127; n = len(y)
            t = rc.sample_cond(c, rng, n); V = base.valid(t); ty = base.warp(y.astype(np.uint8), t, nearest=True) > 0
            p0, p1 = assemble(un(PC[i * T:(i + 1) * T]), n), assemble(un(P1[i * T:(i + 1) * T, ci]), n)
            acc[ci, 0] += counts(p0, y, V); acc[ci, 1] += counts(p1, y, V); acc[ci, 2] += counts(p1, ty, V)
    return m, acc


def f1(c, k):
    a, b, p, r = float(c[0]), float(c[1]), float(c[2 + 2 * k]), float(c[3 + 2 * k]); p, r = p / max(a, 1), r / max(b, 1)
    return 200 * p * r / (p + r) if p + r else 0.


if __name__ == '__main__':
    mods = sorted(f.name[:-10] for f in B1.glob('*.preds.npz'))
    with Pool(7) as pool: res = pool.map(one, mods, chunksize=1)
    out = Path(__file__).parent / 'out' / 'tolerance.tsv'; rows = ['dataset\tcond\tradius\tmodel\tclean\tloss_fixed_label\tloss_moved_label']
    for ci, c in enumerate(CONDS):
        for k, q in enumerate(R):
            L = np.array([[f1(a[ci, 0], k) - f1(a[ci, j], k) for j in (1, 2)] for _, a in res])
            rows += [f'{ds}\t{c}\t{q}\t{m}\t{f1(a[ci, 0], k):.3f}\t{f1(a[ci, 0], k) - f1(a[ci, 1], k):.3f}\t{f1(a[ci, 0], k) - f1(a[ci, 2], k):.3f}' for m, a in res]
            print(f'{c} radius {q}: median F1 loss, fixed label {np.median(L[:, 0]):5.2f}, moved label {np.median(L[:, 1]):5.2f}, difference median {np.median(L[:, 0] - L[:, 1]):5.2f}; fixed > moved in {int((L[:, 0] > L[:, 1]).sum())}/{len(L)}; fixed range {L[:, 0].min():.1f} to {L[:, 0].max():.1f}')
    out.write_text('\n'.join(rows) + '\n'); print('wrote', out.name, len(rows) - 1, 'rows')
