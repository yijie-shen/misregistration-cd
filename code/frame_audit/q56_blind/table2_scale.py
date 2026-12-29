"""Q56o. Table II of the paper, two choices behind its NRCD and CAD rows: (a) LEVIR-CD cut into 256 px tiles before the warp instead of warping each 1,024 px image as a whole;
(b) NRCD's perspective and distortion applied to each image with probability one half (expected counts: every image enters half warped, half unwarped).
usage: table2_scale.py OUT.tsv   (inputs as in blind.py; no detector is run)"""
import sys
from multiprocessing import Pool
import numpy as np, cv2
from blind import S, base, label, paths, rc, unp, whole, zlib
from published import cad
cv2.setNumThreads(1); P = 16; W = ('RR', 'RP', 'OD', 'CAD')
def job(a):
    ds, part = a; d, ms = paths(ds); CL = []
    for m in ms:
        with np.load(d / f'{m}.preds.npz', allow_pickle=False) as z: CL.append(z['clean']); names = list(dict.fromkeys(str(x).split('#')[0] for x in z['names']))
    s = label(ds, names[0]).shape[0]; k = (s // S) ** 2; R = {c: np.random.default_rng([2026, zlib.crc32(c.encode())]) for c in W[:3]}; T = np.zeros((len(ms), 4, 2, 2), np.int64); H = np.zeros((len(ms), 2, 2, 2), np.int64)
    def add(o, C, Y, t):
        V = base.valid(t); TC = base.warp(C.astype(np.uint8), t, nearest=True) > 0; o[0] += (int((C & Y & V).sum()), int(((C | Y) & V).sum())); o[1] += (int((TC & Y & V).sum()), int(((TC | Y) & V).sum()))
    for i, n in enumerate(names):
        whole_t = {c: rc.sample_cond(c, R[c], s) for c in W[:3]}
        if i % P != part: continue
        Y = label(ds, n); C = [whole([unp(CL[j][i * k + q]) for q in range(k)], s) for j in range(len(ms))]
        for h, c in enumerate(('RP', 'OD')):
            for j in range(len(ms)): add(H[j, h], C[j], Y, whole_t[c]); same = (int((C[j] & Y).sum()), int((C[j] | Y).sum())); H[j, h] += same
        if s > S:
            for q in range(k):
                r, c = divmod(q, s // S); w = np.s_[r * S:r * S + S, c * S:c * S + S]
                for h, cond in enumerate(W):
                    rng = np.random.default_rng([2026, 65, h, i, q]); t = cad(rng, S) if cond == 'CAD' else rc.sample_cond(cond, rng, S)
                    for j in range(len(ms)): add(T[j, h], C[j][w], Y[w], t)
    return ds, ms, T, H
if __name__ == '__main__':
    A = {}
    with Pool(9) as pool:
        for ds, ms, T, H in pool.imap_unordered(job, [(ds, p) for ds in ('levir', 'sysu', 'egy', 'clcd') for p in range(P)]): x = A.setdefault(ds, [ms, 0, 0]); x[1] = x[1] + T; x[2] = x[2] + H
    r = lambda o: (o[..., 1, 0] / o[..., 1, 1]) / (o[..., 0, 0] / o[..., 0, 1])
    with open(sys.argv[1], 'w') as fh:
        fh.write('dataset\tvariant\twarp\tmodel\tretained\n')
        for ds, (ms, T, H) in A.items():
            for name, o, cs in (('tiles_256', T, W), ('half_of_images', H, ('RP', 'OD'))):
                if name == 'tiles_256' and ds != 'levir': continue
                v = r(o); [fh.write(f'{ds}\t{name}\t{c}\t{m}\t{v[j, h]:.4f}\n') for h, c in enumerate(cs) for j, m in enumerate(ms)]; print(ds, name, {c: f'{np.median(v[:, h]):.3f} ({v[:, h].min():.2f}-{v[:, h].max():.2f})' for h, c in enumerate(cs)})
