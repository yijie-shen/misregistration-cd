"""Q56l. CARGO's three levels with CARGO's own crops and scoring region (its Sections 4.1.1 and 4.1.3); replaces the CARGO rows of published.py.
16 evenly spaced 256 px crops per 1,024 px image, at least 64 px from the edge; shift and scale about the crop center, drawn once per crop at level 3 and
scaled to one third and two thirds for levels 1 and 2; content comes from the whole image, so no border appears; scored: the pixels whose source lies
inside the crop at all three levels. No detector is run: stored clean maps of seven LEVIR-CD detectors, and the label itself as a perfect map.
usage: cargo_region.py OUT.tsv   (inputs as in blind.py)"""
import sys
from multiprocessing import Pool
import numpy as np, cv2
from blind import S, label, paths, unp, whole
from visible_share import half
from published import AND, OR
cv2.setNumThreads(1); P, SEEDS, N0 = 32, 5, np.round(np.linspace(64, 1024 - 64 - S, 4)).astype(int); yy, xx = np.mgrid[0:S, 0:S].astype(np.float32); c0 = (S - 1) / 2
def job(part):
    d, ms = paths('levir'); CL = []
    for m in ms:
        with np.load(d / f'{m}.preds.npz', allow_pickle=False) as z: CL.append(z['clean']); names = list(dict.fromkeys(str(x).split('#')[0] for x in z['names']))
    N = len(names); perm = np.random.default_rng([2026, 58]).permutation(N); other = np.empty(N, int); other[perm] = np.roll(perm, 1); out = np.zeros((len(ms) + 1, SEEDS, 3, 7, 2), np.int64)
    C_ = lambda j, i: label('levir', names[i]) if j == len(ms) else whole([unp(CL[j][i * 16 + q]) for q in range(16)], 1024)
    for i in range(part, N, P):
        Y = label('levir', names[i]); o = int(other[i]); A = [(C.astype(np.uint8) + 2 * half(C, i) + 4 * half(C_(j, o), o) + 8 * Y).astype(np.uint8) for j in range(len(ms) + 1) for C in (C_(j, i),)]
        for seed in range(SEEDS):
            rng = np.random.default_rng([2026, 63, seed, i])
            for r in N0:
                for c in N0:
                    t3 = rng.uniform(-25, 25, 2); s3 = rng.uniform(.8, 1.25); ok = np.ones((S, S), bool); M = []
                    for k in (1, 2, 3):
                        s = 1 + (s3 - 1) * k / 3; sx, sy = c0 + (xx - c0 - t3[0] * k / 3) / s, c0 + (yy - c0 - t3[1] * k / 3) / s
                        ok &= (sx >= 0) & (sx <= S - 1) & (sy >= 0) & (sy <= S - 1); M.append((np.rint(sy).astype(int) + r, np.rint(sx).astype(int) + c))
                    for j, a in enumerate(A):
                        q = a[r:r + S, c:c + S][ok]
                        for k, (my, mx) in enumerate(M):
                            w = a[my, mx][ok]; code = (q & 1) | (w & 1) << 1 | (w >> 1 & 1) << 2 | ((w | w >> 2) & 1) << 3 | (w >> 3) << 4 | (q >> 3) << 5; h = np.bincount(code, minlength=128); out[j, seed, k, :, 0] += (AND * h).sum(1); out[j, seed, k, :, 1] += (OR * h).sum(1)
    return ms, out
if __name__ == '__main__':
    with Pool(9) as pool: R = pool.map(job, range(P), chunksize=1)
    ms = [*R[0][0], 'LABEL']; O = sum(r[1] for r in R); J = 100 * O[..., 0] / np.maximum(O[..., 1], 1); F = 200 * J / (100 + J); rows = []
    for j, m in enumerate(ms):
        for s in range(SEEDS):
            for k in range(3):
                x = J[j, s, k]
                for kind, g in (('miss', 2), ('false_alarm', 3)): f, mv = x[1] - x[g], x[4] - x[g + 3]; rows.append((s, k + 1, kind, m, x[0], x[1], F[j, s, k, 0], F[j, s, k, 1], f, mv, f / mv, x[1] / x[0]))
    with open(sys.argv[1], 'w') as fh:
        fh.write('seed\tlevel\tdamage\tmodel\tclean\twarped_clean\tclean_f1\twarped_clean_f1\tdrop_fixed\tdrop_moved\tvisible\tretained\n'); [fh.write('\t'.join([*map(str, r[:4]), *(f'{x:.4f}' for x in r[4:])]) + '\n') for r in rows]
    n = len(ms) - 1
    for k in range(3):
        r = J[:, :, k, 1] / J[:, :, k, 0]; print(f'level {k + 1}: median r per seed {np.round(np.median(r[:n], 0), 3)}, mean {np.median(r[:n], 0).mean():.3f}; r by detector (seed mean) {np.round(r[:n].mean(1), 3)}; label itself F1 {F[n, :, k, 1].mean():.1f}; clean maps F1 {F[:n, :, k, 1].mean(1).min():.1f} to {F[:n, :, k, 1].mean(1).max():.1f} (clean {F[:n, :, k, 0].mean(1).min():.1f} to {F[:n, :, k, 0].mean(1).max():.1f})')
    for s in range(SEEDS):
        g = [r for r in rows if r[0] == s and r[3] != 'LABEL']; big = [r for r in g if r[9] >= 3]; d = np.array([r[10] - r[11] for r in big]); print(f'seed {s}: v <= r + 0.05 in {(d <= .05).sum()} of {len(big)} cells with a drop of at least 3 points; largest excess {d.max():+.3f}')
