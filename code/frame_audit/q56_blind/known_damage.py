"""Q56b. Known damage: delete each connected region of the clean map with probability one half, carry the map along by the warp, and ask how
much each label position sees of that deletion. usage: known_damage.py OUT.tsv   (inputs as in blind.py; no inference)"""
import sys
from multiprocessing import Pool
import numpy as np, cv2
from blind import S, base, iu, label, paths, rc, unp, whole, zlib
CONDS = ('T:8', 'RR', 'RP')
def job(a):
    ds, m, part, parts = a; d, _ = paths(ds)
    with np.load(d / f'{m}.preds.npz', allow_pickle=False) as z: CL = z['clean']; img = [str(x).split('#')[0] for x in z['names']]
    names = list(dict.fromkeys(img)); s = label(ds, names[0]).shape[0]; k = (s // S) ** 2; out = np.zeros((len(CONDS), 5, 2), np.int64); R = {c: np.random.default_rng([2026, zlib.crc32(c.encode())]) for c in CONDS}
    for i, n in enumerate(names):
        T = [rc.sample_cond(c, R[c], s) for c in CONDS]
        if i % parts != part: continue
        Y = label(ds, n); C = whole([unp(CL[i * k + q]) for q in range(k)], s); g, L = cv2.connectedComponents(C.astype(np.uint8), connectivity=8)
        keep = np.random.default_rng([2026, 57, i]).random(g) < .5; keep[0] = False; H = keep[L]
        for c, t in enumerate(T):
            V = base.valid(t); W = lambda x: base.warp(x.astype(np.uint8), t, nearest=True) > 0; TC, TH, TY = W(C), W(H), W(Y)
            for q, (p, y) in enumerate(((C, Y), (TC, Y), (TH, Y), (TC, TY), (TH, TY))): out[c, q] += iu(p, y, V)
    return ds, m, out
if __name__ == '__main__':
    P = 4; todo = [(ds, m, p, P) for ds in ('levir', 'sysu', 'egy', 'clcd') for m in paths(ds)[1] for p in range(P)]; A = {}
    with Pool(10) as pool:
        for ds, m, o in pool.imap_unordered(job, todo): A[ds, m] = A.get((ds, m), 0) + o
    rows = []
    for (ds, m), o in sorted(A.items()):
        j = 100 * o[..., 0] / np.maximum(o[..., 1], 1)
        for c, cond in enumerate(CONDS): rows.append((ds, cond, m, j[c, 0], j[c, 1] - j[c, 2], j[c, 3] - j[c, 4]))
    with open(sys.argv[1], 'w') as f:
        f.write('dataset\tcond\tmodel\tclean\tdrop_fixed_label\tdrop_moved_label\n'); [f.write('\t'.join([*r[:3], *(f'{x:.2f}' for x in r[3:])]) + '\n') for r in rows]
    for ds in ('levir', 'egy', 'clcd', 'sysu'):
        for cond in CONDS:
            x = np.array([r[3:] for r in rows if r[0] == ds and r[1] == cond]); print(f'{ds:6s}{cond:4s} n={len(x)} half of the regions deleted: fixed label sees {np.median(x[:, 1]):5.1f} points, moved label sees {np.median(x[:, 2]):5.1f}, ratio {np.median(x[:, 1] / x[:, 2]):.2f}')
