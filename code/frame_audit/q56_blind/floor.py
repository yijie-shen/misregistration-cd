"""Q56a. Floor control for the blind baseline: score an unrelated clean map (another image of the same test set) on the same valid
region and the same fixed label. If the blind baseline is within three points of this floor, the test has bottomed out.
usage: floor.py DS OUT.npz     (inputs as in blind.py; no inference)"""
import sys
from multiprocessing import Pool
import numpy as np
from blind import MODELS, S, base, iu, label, paths, rc, unp, whole, zlib
CONDS = ('T:4', 'T:8', 'T:16', 'T:32', 'RR', 'RP'); DRAWS = 20

def derange(n):
    rng = np.random.default_rng([2026, 56]); out = []
    while len(out) < DRAWS:                                               # one random cycle through all images: no image keeps its own map
        c = rng.permutation(n); p = np.empty(n, int); p[c] = np.roll(c, -1); out.append(p)
    return np.array(out)
def one_model(a):
    ds, m = a; d, _ = paths(ds)
    with np.load(d / f'{m}.preds.npz', allow_pickle=False) as z: CL = z['clean']; img = [str(x).split('#')[0] for x in z['names']]
    names = list(dict.fromkeys(img)); n = len(names); Y = [label(ds, x) for x in names]; s = Y[0].shape[0]; k = (s // S) ** 2
    C = [whole([unp(CL[i * k + q]) for q in range(k)], s) for i in range(n)]; pi = derange(n)
    own = np.zeros((len(CONDS), n, 2), np.int64); oth = np.zeros((len(CONDS), DRAWS, n, 2), np.int64)
    for c, cond in enumerate(CONDS):
        rng = np.random.default_rng([2026, zlib.crc32(cond.encode())])
        for i in range(n):
            V = base.valid(rc.sample_cond(cond, rng, s)); own[c, i] = iu(C[i], Y[i], V)
            for r in range(DRAWS): oth[c, r, i] = iu(C[pi[r, i]], Y[i], V)
    return m, own, oth
if __name__ == '__main__':
    ds, dst = sys.argv[1:3]; _, ms = paths(ds)
    with Pool(min(7, len(ms))) as p: R = p.map(one_model, [(ds, m) for m in ms], chunksize=1)
    np.savez_compressed(dst, own=np.stack([r[1] for r in R]), other=np.stack([r[2] for r in R]).sum(3), models=np.array([r[0] for r in R]), conditions=np.array(CONDS)); print(ds, len(R), 'detectors')
