"""Q56. Blind baseline: the detector never sees a misregistered pair; its clean prediction C is carried along by the same warp T and
scored on the fixed label Y. Blind loss = J(C,Y) - J(TC,Y); measured loss = J(C,Y) - J(P,Y). Post hoc description, no inference.
usage: blind.py main DS OUT.npz     main pipeline (random streams of scripts/run_conditions.py), pooled on the valid region V
       blind.py window DS OUT.npz   window protocol of analysis_20261211/e0_run.py: integer shifts, crop, central 224 window
Inputs under $NRCD_WORK (default ~/nrcd_work): {DS}_test/label, results/b1b3/{DS}/{MODEL}.npz and .preds.npz."""
import os, sys, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np, cv2
from PIL import Image
H = Path(os.environ.get('NRCD_WORK', Path.home() / 'nrcd_work')); HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(H / 'scripts')); sys.dont_write_bytecode = True
import run_conditions as rc
base = rc.base; S = rc.S; cv2.setNumThreads(1)
MODELS = ('A2Net', 'BIT', 'ChangeFormer', 'DMINet', 'ICIFNet', 'RDPNet', 'SiamUDiff')
KEYS = ('C_Y', 'P_Y', 'TC_Y', 'P_TC', 'P_C', 'P_TY', 'TY_Y')          # each stored as (intersection, union)
unp = lambda b: np.unpackbits(b)[:S * S].reshape(S, S).astype(bool)
iu = lambda p, y, v: (int((p & y & v).sum()), int(((p | y) & v).sum()))

def paths(ds):
    d = H / 'results' / 'b1b3' / ds; return d, [m for m in MODELS if (d / f'{m}.preds.npz').exists()]
def label(ds, n): return np.asarray(Image.open(H / f'{ds}_test' / 'label' / n).convert('L')) > 127
def whole(t, n):
    k = n // S; o = np.zeros((n, n), bool)
    for i, x in enumerate(t): r, c = divmod(i, k); o[r * S:(r + 1) * S, c * S:(c + 1) * S] = x
    return o

def one_condition(a):
    ds, ci = a; d, ms = paths(ds); CL, PR = [], []
    for m in ms:
        with np.load(d / f'{m}.preds.npz', allow_pickle=False) as z:
            CL.append(z['clean']); PR.append(z['p1'][:, ci].copy()); tn = [str(x) for x in z['names']]; cond = str(z['conditions'][ci])
    img = [x.split('#')[0] for x in tn]; names = list(dict.fromkeys(img)); assert names == sorted(names)
    rng = np.random.default_rng([2026, zlib.crc32(cond.encode())]); out = np.zeros((len(ms), len(names), len(KEYS), 2), np.int64); row = 0
    for i, n in enumerate(names):
        Y = label(ds, n); s = Y.shape[0]; k = (s // S) ** 2; t = rc.sample_cond(cond, rng, s); V = base.valid(t)
        W = lambda x: base.warp(x.astype(np.uint8), t, nearest=True) > 0
        TY = W(Y)
        for j in range(len(ms)):
            C = whole([unp(CL[j][row + q]) for q in range(k)], s); P = whole([unp(PR[j][row + q]) for q in range(k)], s); TC = W(C)
            for q, (p, y) in enumerate(((C, Y), (P, Y), (TC, Y), (P, TC), (P, C), (P, TY), (TY, Y))): out[j, i, q] = iu(p, y, V)
        row += k
    return cond, names, out

def main_(ds, dst):
    d, ms = paths(ds)
    with np.load(d / f'{ms[0]}.npz', allow_pickle=False) as z: nc = len(z['conditions']); slots = [str(s) for s in z['slots']]
    with Pool(5) as p: R = p.map(one_condition, [(ds, c) for c in range(nc)], chunksize=1)
    conds = [r[0] for r in R]; names = R[0][1]; X = np.stack([r[2] for r in R], 1)       # model, condition, image, key, 2
    worst = 0
    for j, m in enumerate(ms):                                                            # against the archived per-tile counts
        with np.load(d / f'{m}.npz', allow_pickle=False) as z: A = z['counts'].astype(np.int64); nm = [str(x).split('#')[0] for x in z['names']]
        idx = {n: i for i, n in enumerate(names)}; g = np.array([idx[x] for x in nm])
        for key, slot in (('C_Y', 'clean_V'), ('P_Y', 'P1_V'), ('P_TY', 'P3_V')):
            a = A[:, :, slots.index(slot)]; iu_ = np.stack([a[..., 0], a.sum(-1)], -1); s = np.zeros((len(names),) + iu_.shape[1:], np.int64); np.add.at(s, g, iu_)
            worst = max(worst, int(np.abs(s.transpose(1, 0, 2) - X[j, :, :, KEYS.index(key)]).max()))
    P2 = np.zeros((len(ms), nc, len(names), 2), np.int64)                                 # earlier image warped: archived counts only
    for j, m in enumerate(ms):
        with np.load(d / f'{m}.npz', allow_pickle=False) as z:
            a = z['counts'][:, :, slots.index('P2_V')].astype(np.int64); np.add.at(P2[j].transpose(1, 0, 2), g, np.stack([a[..., 0], a.sum(-1)], -1))
    np.savez_compressed(dst, counts=X, earlier=P2, models=np.array(ms), conditions=np.array(conds), names=np.array(names), keys=np.array(KEYS))
    print(ds, 'main', X.shape, 'largest difference to archived counts', worst)

def window_(ds, dst):
    M0, W = 16, 224; DIR = np.array([(1, 0), (-1, 0), (0, 1), (0, -1)]); d, ms = paths(ds)
    with np.load(HERE / 'evidence' / 'e0a' / f'{ds}.npz', allow_pickle=False) as z:
        em = [str(x) for x in z['models']]; c = z['c'][:, :, :, :, 1].astype(np.int64); c0 = z['c0'].astype(np.int64); dirs = z['dirs']; grp = z['groups']
    names = sorted(p.name for p in (H / f'{ds}_test' / 'label').glob('*.png') if not p.name.startswith('._'))
    Y = np.concatenate([np.stack(rc.tiles(label(ds, n))) for n in names]); yw = Y[:, M0:M0 + W, M0:M0 + W]; n = len(Y)
    assert (c0[0, :, 0] + c0[0, :, 2] == yw.sum((1, 2))).all(), 'tile order'
    K = ('C_Y', 'P_Y', 'TC_Y', 'P2_Y', 'P_TY', 'C256_Y'); X = np.zeros((len(ms), 3, n, len(K), 2), np.int64); two = lambda a: np.stack([a[..., 0], a.sum(-1)], -1)
    pair = lambda p, y: np.stack([(p & y).sum((1, 2)), (p | y).sum((1, 2))], -1)
    for j, m in enumerate(ms):
        e = em.index(m)
        with np.load(d / f'{m}.preds.npz', allow_pickle=False) as z: C = np.unpackbits(z['clean'], axis=1)[:, :S * S].reshape(-1, S, S).astype(bool)
        cw = pair(C[:, M0:M0 + W, M0:M0 + W], yw)
        for q, px in enumerate((4, 8, 16)):
            dv = DIR[dirs[:, q]] * px; T = np.stack([C[i, M0 - dy:M0 - dy + W, M0 - dx:M0 - dx + W] for i, (dx, dy) in enumerate(dv)])
            for a, v in enumerate((two(c0[e]), two(c[e, :, q, 0, 0]), pair(T, yw), two(c[e, :, q, 1, 0]), two(c[e, :, q, 0, 1]), cw)): X[j, q, :, a] = v
    np.savez_compressed(dst, counts=X, models=np.array(ms), px=np.array((4, 8, 16)), groups=grp, keys=np.array(K)); print(ds, 'window', X.shape)

if __name__ == '__main__': {'main': main_, 'window': window_}[sys.argv[1]](sys.argv[2], sys.argv[3])
