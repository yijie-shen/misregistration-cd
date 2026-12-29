"""Q60 (r). Retained fraction r = J(TC,Y)/J(C,Y) under the published warps for every detector of the six datasets of Table I that has a stored clean map (69 of 69).
Same random streams as published.py (NRCD, CAD, both axes) and cargo_region.py (CARGO, strongest level, five seeds). No detector is run.
usage: table2_all.py OUT.tsv   (inputs as in blind.py; clean maps of the detectors that Q57 added: $NRCD_Q57, default $NRCD_WORK/q57)"""
import io, os, sys, zipfile, zlib
from multiprocessing import Pool
from pathlib import Path
import numpy as np, cv2
from PIL import Image
from blind import H, S, base, label, paths, unp, whole
import published as pub, cargo_region as cr
cv2.setNumThreads(1); X = Path(os.environ.get('NRCD_Q57', H / 'q57')); P = 9
SETS = ('NRCD_rotation', 'NRCD_perspective', 'NRCD_distortion', 'CAD', 'PINF_8')
def files(ds):
    d, ms = paths(ds) if ds not in ('gvlm', 'jl1') else (None, []); r = {m: d / f'{m}.preds.npz' for m in ms}
    for p in sorted(X.glob(f'{ds}_*.npz')): r.setdefault(p.stem[len(ds) + 1:].replace('__', ':'), p)
    return r
def lab(ds, n, z=[None]):
    if ds != 'jl1': return label(ds, n)
    z[0] = z[0] or zipfile.ZipFile(X / 'jl1_labels.zip'); return np.asarray(Image.open(io.BytesIO(z[0].read(f'JL1-CD/test/label/{n}'))).convert('L')) > 127
def add(o, j, a, y, v): u = a & v; w = y & v; t = np.count_nonzero(u & w); o[j, 0] += t; o[j, 1] += np.count_nonzero(u) + np.count_nonzero(w) - t
def job(a):
    ds, part = a; f = files(ds); ms = list(f); CL = []; names = None
    for m in ms:
        with np.load(f[m], allow_pickle=False) as z: t = [str(x) for x in z['names']]; CL.append(z['clean']); assert names in (None, t), m; names = t
    img = list(dict.fromkeys(x.split('#')[0] for x in names)); s = lab(ds, img[0]).shape[0]; k = (s // S) ** 2; assert len(names) == k * len(img); reps = 3 if ds == 'levir' else 1; n = len(ms)
    out = {(c, q): np.zeros((n, 2), np.int64) for c in (*SETS, 'CARGO_3') for q in ('C', 'TC')}; seeds = np.zeros((5, n, 2, 2), np.int64); R = {c: np.random.default_rng([2026, zlib.crc32(pub.OLD[c].encode())]) for c in pub.OLD}
    for i, name in enumerate(img):
        old = {c: pub.draw(c, R[c], s) for c in pub.OLD}
        if i % P != part: continue
        Y = lab(ds, name); C = [whole([unp(CL[j][i * k + q]) for q in range(k)], s) for j in range(n)]; B = [sum(C[j].astype(np.uint8) << (j % 8) for j in range(b, min(b + 8, n))).astype(np.uint8) for b in range(0, n, 8)]   # eight maps per byte
        for c in SETS:
            for rep in range(1 if c in old else reps):
                t = old.get(c) or pub.draw(c, np.random.default_rng([2026, 59, pub.SET.index(c), i, rep]), s); v = base.valid(t); W = [base.warp(b, t, nearest=True) for b in B]
                for j in range(n): add(out[c, 'C'], j, C[j], Y, v); add(out[c, 'TC'], j, (W[j // 8] >> (j % 8) & 1).astype(bool), Y, v)
        if ds == 'levir':
            for seed in range(5):
                rng = np.random.default_rng([2026, 63, seed, i])
                for r in cr.N0:
                    for q in cr.N0:
                        t3 = rng.uniform(-25, 25, 2); s3 = rng.uniform(.8, 1.25); ok = np.ones((S, S), bool)
                        for l in (1, 2, 3):
                            z = 1 + (s3 - 1) * l / 3; sx, sy = cr.c0 + (cr.xx - cr.c0 - t3[0] * l / 3) / z, cr.c0 + (cr.yy - cr.c0 - t3[1] * l / 3) / z; ok &= (sx >= 0) & (sx <= S - 1) & (sy >= 0) & (sy <= S - 1)
                        my, mx = np.rint(sy).astype(int) + r, np.rint(sx).astype(int) + q; y = Y[r:r + S, q:q + S]; W = [b[my, mx] for b in B]
                        for j in range(n): add(seeds[seed, :, 0], j, C[j][r:r + S, q:q + S], y, ok); add(seeds[seed, :, 1], j, (W[j // 8] >> (j % 8) & 1).astype(bool), y, ok)
    return ds, ms, out, seeds
if __name__ == '__main__':
    DS = ('levir', 'egy', 'gvlm', 'clcd', 'jl1', 'sysu'); A = {}
    with Pool(P) as pool:
        for ds, ms, o, e in pool.imap_unordered(job, [(d, p) for d in DS for p in range(P)]):
            if ds not in A: A[ds] = [ms, o, e]
            else: A[ds] = [ms, {k: A[ds][1][k] + v for k, v in o.items()}, A[ds][2] + e]
    with open(sys.argv[1], 'w') as fh:
        fh.write('dataset\tsetting\tmodel\tclean_i\tclean_u\twarped_i\twarped_u\tretained\n')
        for ds in DS:
            ms, o, e = A[ds]; line = []
            for c in (*SETS, *((f'CARGO_3#{s}' for s in range(5)) if ds == 'levir' else ())):
                a, b = (o[c, 'C'], o[c, 'TC']) if '#' not in c else (e[int(c[-1]), :, 0], e[int(c[-1]), :, 1]); r = (b[:, 0] / b[:, 1]) / (a[:, 0] / a[:, 1]); line.append(f'{c} {np.median(r):.3f} [{r.min():.3f}, {r.max():.3f}]')
                for j, m in enumerate(ms): fh.write('\t'.join(map(str, (ds, c, m, *a[j], *b[j]))) + f'\t{r[j]:.6f}\n')
            print(ds, len(ms), '| ' + ' | '.join(line))
