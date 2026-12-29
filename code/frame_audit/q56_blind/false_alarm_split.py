"""Planted false alarms under NRCD's rotation (same random streams as published.py): does v leave its range because some of them hit a label?
Adds (a) all warped false alarms, (b) only the pixels that miss the fixed and the moved label, and scores both on the valid pixels. No inference.
usage: false_alarm_split.py OUT.tsv   (inputs as in blind.py)"""
import sys
from multiprocessing import Pool
import numpy as np
from blind import S, base, label, paths, rc, unp, whole, zlib
from visible_share import half
SETS = ('levir', 'egy', 'clcd', 'sysu'); P = 9


def job(a):
    ds, part = a; d, ms = paths(ds); CL = []
    for m in ms:
        with np.load(d / f'{m}.preds.npz', allow_pickle=False) as z: CL.append(z['clean']); names = list(dict.fromkeys(str(x).split('#')[0] for x in z['names']))
    s = label(ds, names[0]).shape[0]; k = (s // S) ** 2; N = len(names); perm = np.random.default_rng([2026, 58]).permutation(N); other = np.empty(N, int); other[perm] = np.roll(perm, 1); R = np.random.default_rng([2026, zlib.crc32(b'RR')])
    C_ = lambda j, i: whole([unp(CL[j][i * k + q]) for q in range(k)], s); out = np.zeros((len(ms), 7, 2), np.int64); hit = np.zeros((len(ms), 4), np.int64)
    for i, n in enumerate(names):
        t = rc.sample_cond('RR', R, s)
        if i % P != part: continue
        Y = label(ds, n); o = int(other[i]); V = base.valid(t); w = lambda x: base.warp(x.astype(np.uint8), t, nearest=True) > 0; TY = w(Y)
        for j in range(len(ms)):
            C = C_(j, i); TC = w(C); F = w(half(C_(j, o), o)) & ~TC; free = F & ~Y & ~TY
            for q, (p, y) in enumerate(((C, Y), (TC, Y), (TC, TY), (TC | F, Y), (TC | F, TY), (TC | free, Y), (TC | free, TY))): out[j, q] += (int((p & y & V).sum()), int(((p | y) & V).sum()))
            hit[j] += (int((F & V).sum()), int((F & Y & V).sum()), int((F & TY & V).sum()), int((free & V).sum()))
    return ds, ms, out, hit


if __name__ == '__main__':
    A = {}
    with Pool(9) as pool:
        for ds, ms, o, h in pool.imap_unordered(job, [(ds, p) for ds in SETS for p in range(P)]): x = A.setdefault(ds, [ms, 0, 0]); x[1] = x[1] + o; x[2] = x[2] + h
    with open(sys.argv[1], 'w') as f:
        f.write('dataset\tmodel\tretained\tdamage_all\tvisible_all\tdamage_free\tvisible_free\tinside_fixed_label\tinside_moved_label\tfree_of_both\n')
        for ds in SETS:
            ms, o, h = A[ds]; J = 100 * o[..., 0] / np.maximum(o[..., 1], 1)
            for j, m in enumerate(ms):
                c, tc, tt, af, at, ff, ft = J[j]; f.write('\t'.join([ds, m, *(f'{x:.4f}' for x in (tc / c, tt - at, (tc - af) / (tt - at), tt - ft, (tc - ff) / (tt - ft), h[j, 1] / h[j, 0], h[j, 2] / h[j, 0], h[j, 3] / h[j, 0]))]) + '\n')
