"""Q56d. How much of a known damage does the fixed label show? Damage is added to the clean map, which is then carried along by the warp.
miss: each connected region of the clean map is deleted with probability one half (as in known_damage.py).
false alarm: the regions kept by that rule in the same detector's clean map of another image are added.
visible share v = drop against the fixed label / drop against the moved label;  retained score r = J(TC,Y) / J(C,Y).
usage: visible_share.py OUT.tsv   (inputs as in blind.py; no inference)"""
import sys
from multiprocessing import Pool
import numpy as np, cv2
from blind import S, base, iu, label, paths, rc, unp, whole, zlib
CONDS = ('T:4', 'T:8', 'T:16', 'T:32', 'RR', 'RP'); P = 6
def half(C, i):
    g, L = cv2.connectedComponents(C.astype(np.uint8), connectivity=8); k = np.random.default_rng([2026, 57, i]).random(g) < .5; k[0] = False
    return k[L]
def job(a):
    ds, m, part = a; d, _ = paths(ds)
    with np.load(d / f'{m}.preds.npz', allow_pickle=False) as z: CL = z['clean']; img = [str(x).split('#')[0] for x in z['names']]
    names = list(dict.fromkeys(img)); s = label(ds, names[0]).shape[0]; k = (s // S) ** 2; N = len(names); out = np.zeros((len(CONDS), 7, 2), np.int64)
    R = {c: np.random.default_rng([2026, zlib.crc32(c.encode())]) for c in CONDS}; perm = np.random.default_rng([2026, 58]).permutation(N); other = np.empty(N, int); other[perm] = np.roll(perm, 1)
    C_ = lambda i: whole([unp(CL[i * k + q]) for q in range(k)], s)
    for i, n in enumerate(names):
        T = [rc.sample_cond(c, R[c], s) for c in CONDS]
        if i % P != part: continue
        Y = label(ds, n); C = C_(i); o = int(other[i]); A = np.dstack([C, half(C, i), half(C_(o), o), Y]).astype(np.uint8)
        for c, t in enumerate(T):
            V = base.valid(t); TC, TH, TF, TY = (base.warp(A[..., q].copy(), t, nearest=True) > 0 for q in range(4)); TA = TC | TF
            for q, (p, y) in enumerate(((C, Y), (TC, Y), (TH, Y), (TA, Y), (TC, TY), (TH, TY), (TA, TY))): out[c, q] += iu(p, y, V)
    return ds, m, out
if __name__ == '__main__':
    todo = [(ds, m, p) for ds in ('levir', 'sysu', 'egy', 'clcd') for m in paths(ds)[1] for p in range(P)]; A = {}
    with Pool(9) as pool:
        for ds, m, o in pool.imap_unordered(job, todo): A[ds, m] = A.get((ds, m), 0) + o
    rows = []
    for (ds, m), o in sorted(A.items()):
        j = 100 * o[..., 0] / np.maximum(o[..., 1], 1)
        for c, cond in enumerate(CONDS):
            for kind, q in (('miss', 2), ('false_alarm', 3)): f, mv = j[c, 1] - j[c, q], j[c, 4] - j[c, q + 3]; rows.append((ds, cond, kind, m, j[c, 0], j[c, 1], f, mv, f / mv, j[c, 1] / j[c, 0]))
    with open(sys.argv[1], 'w') as f:
        f.write('dataset\tcond\tdamage\tmodel\tclean\twarped_clean_score\tdrop_fixed\tdrop_moved\tvisible\tretained\n'); [f.write('\t'.join([*r[:4], *(f'{x:.3f}' for x in r[4:])]) + '\n') for r in rows]
    for kind in ('miss', 'false_alarm'):
        for ds in ('levir', 'egy', 'clcd', 'sysu'):
            print(f'{kind:12s}{ds:6s}' + ' | '.join(f"{c} r {np.median([r[9] for r in rows if r[:3] == (ds, c, kind)]):.2f} v {np.median([r[8] for r in rows if r[:3] == (ds, c, kind)]):.2f} (sees {np.median([r[6] for r in rows if r[:3] == (ds, c, kind)]):.1f} of {np.median([r[7] for r in rows if r[:3] == (ds, c, kind)]):.1f})" for c in CONDS))
    new = [r for r in rows if r[2] == 'false_alarm' or r[1] in ('T:4', 'T:16', 'T:32')]; e = np.abs([r[8] - r[9] for r in new]); d = np.array([r[8] - r[9] for r in rows])
    print(f'registered prediction: {(e <= .10).sum()} of {len(e)} unseen cells within 0.10 ({100 * (e <= .10).mean():.1f}%, needed 90%); largest gap {e.max():.3f}; all {len(d)} cells: median v - r {np.median(d):+.3f}, range [{d.min():+.3f}, {d.max():+.3f}]')
