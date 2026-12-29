"""Q56e. Retained score r and visible share v under the warps of published tests that move the later image and keep the label fixed.
No detector is run: the stored clean maps are warped with the published ranges (NRCD, CARGO, Compress-Align-Detect, PINF-RCAF).
usage: published.py OUT.tsv   (inputs as in blind.py)"""
import sys
from multiprocessing import Pool
import numpy as np, cv2
from blind import H, S, base, label, paths, rc, unp, whole, zlib
from visible_share import half
cv2.setNumThreads(1); P = 12
SET = ('NRCD_rotation', 'NRCD_perspective', 'NRCD_distortion', 'CARGO_1', 'CARGO_2', 'CARGO_3', 'CAD', 'PINF_2', 'PINF_4', 'PINF_8'); OLD = {'NRCD_rotation': 'RR', 'NRCD_perspective': 'RP', 'NRCD_distortion': 'OD'}
KEEP = ('C_Y', 'TC_Y', 'TH_Y', 'TA_Y', 'TC_TY', 'TH_TY', 'TA_TY')

def cad(rng, n):
    a, s = rng.uniform(-2, 2), rng.uniform(.97, 1.03); tx, ty = np.round(rng.uniform(-.02 * n, .02 * n, 2)); c = (n - 1) / 2
    A = np.vstack([cv2.getRotationMatrix2D((c, c), a, s), [0, 0, 1]]); A[0, 2] += tx; A[1, 2] += ty
    if rng.random() < .5:
        e = .05 * n / 2; d = rng.uniform(0, e, (4, 2)); p = np.float32([[0, 0], [n - 1, 0], [n - 1, n - 1], [0, n - 1]]); A = cv2.getPerspectiveTransform(p, np.float32(p + d * [[1, 1], [-1, 1], [-1, -1], [1, -1]])) @ A
    mx, my = base.maps_from_forward_matrix(A, n); return dict(mx=mx, my=my, border=cv2.BORDER_CONSTANT)
def pinf(rng, n, d):
    xs, ys = base.grid(n); sx, sy = rng.choice((-1, 1), 2); return dict(mx=(xs - sx * d).astype(np.float32), my=(ys - sy * d).astype(np.float32), border=cv2.BORDER_REFLECT_101)
def cargo(rng, n, k):
    """scored centers (128 px) of 256 px windows tile [128, 896); each window has its own shift and scale about its center"""
    xs, ys = base.grid(n); mx, my = xs.astype(np.float32), ys.astype(np.float32)
    for r in range(128, 896, 128):
        for c in range(128, 896, 128):
            tx, ty = rng.uniform(-25 * k / 3, 25 * k / 3, 2); s = rng.uniform(1 - .2 * k / 3, 1 + .25 * k / 3); q = np.s_[r:r + 128, c:c + 128]; cy, cx = r + 63.5, c + 63.5
            mx[q] = cx + (xs[q] - cx - tx) / s; my[q] = cy + (ys[q] - cy - ty) / s
    return dict(mx=mx, my=my, border=cv2.BORDER_CONSTANT, box=np.s_[128:896, 128:896])
def draw(name, rng, n):
    if name in OLD: return rc.sample_cond(OLD[name], rng, n)
    if name == 'CAD': return cad(rng, n)
    return pinf(rng, n, int(name[-1])) if name.startswith('PINF') else cargo(rng, n, int(name[-1]))

BIT = np.arange(128); on = lambda q: (BIT >> q & 1).astype(bool); PAIR = ((0, 5), (1, 5), (2, 5), (3, 5), (1, 4), (2, 4), (3, 4))   # bits: C TC TH TA TY Y inside
AND = np.stack([on(p) & on(y) for p, y in PAIR]); OR = np.stack([on(p) | on(y) for p, y in PAIR]); IN = on(6)
def job(a):
    """all detectors of one dataset share each warp; one histogram per warp holds every intersection and union"""
    ds, part = a; d, ms = paths(ds); CL = []
    for m in ms:
        with np.load(d / f'{m}.preds.npz', allow_pickle=False) as z: CL.append(z['clean']); names = list(dict.fromkeys(str(x).split('#')[0] for x in z['names']))
    if not ms: names = sorted(p.name for p in (H / f'{ds}_test' / 'label').glob('*.png') if not p.name.startswith('._'))
    s = label(ds, names[0]).shape[0]; k = (s // S) ** 2; N = len(names); ms = [*ms, 'LABEL']; out = np.zeros((len(ms), len(SET), 2, len(KEEP), 2), np.int64); reps = 3 if ds == 'levir' else 1
    perm = np.random.default_rng([2026, 58]).permutation(N); other = np.empty(N, int); other[perm] = np.roll(perm, 1); R = {c: np.random.default_rng([2026, zlib.crc32(OLD[c].encode())]) for c in OLD}
    C_ = lambda j, i: label(ds, names[i]) if ms[j] == 'LABEL' else whole([unp(CL[j][i * k + q]) for q in range(k)], s)
    for i, n in enumerate(names):
        old = {c: draw(c, R[c], s) for c in OLD}
        if i % P != part: continue
        Y = label(ds, n); o = int(other[i]); A = [(lambda C: C + 2 * half(C, i) + 4 * half(C_(j, o), o) + 8 * Y)(C_(j, i)).astype(np.uint8) for j in range(len(ms))]
        for q, c in enumerate(SET):
            if c.startswith('CARGO') and s < 1024: continue
            for rep in range(1 if c in old else reps):
                t = old.get(c) or draw(c, np.random.default_rng([2026, 59, q, i, rep]), s); inside = base.valid(t); box = t.get('box', np.s_[:, :]); base_code = (32 * Y + 64 * inside).astype(np.uint8)[box]
                for j, a_ in enumerate(A):
                    w = base.warp(a_, t, nearest=True)[box]; TF = w >> 2 & 1; code = (a_[box] & 1) | (w & 1) << 1 | (w >> 1 & 1) << 2 | ((w & 1) | TF) << 3 | (w >> 3 & 1) << 4 | base_code; h = np.bincount(code.ravel(), minlength=128)
                    for r, sel in enumerate((IN, slice(None))): out[j, q, r, :, 0] += (AND[:, sel] * h[sel]).sum(1); out[j, q, r, :, 1] += (OR[:, sel] * h[sel]).sum(1)
    return ds, ms, out

if __name__ == '__main__':
    todo = [(ds, p) for ds in ('levir', 'sysu', 'clcd', 'egy', 'gvlm') for p in range(P)]; A = {}
    with Pool(9) as pool:
        for ds, ms, o in pool.imap_unordered(job, todo):
            for j, m in enumerate(ms): A[ds, m] = A.get((ds, m), 0) + o[j]
    rows = []
    for (ds, m), o in sorted(A.items()):
        J = 100 * o[..., 0] / np.maximum(o[..., 1], 1); F = 2 * J / (100 + J) * 100
        for q, c in enumerate(SET):
            if not o[q, 0, 0, 1]: continue
            for w, reg in enumerate(('valid', 'whole')):
                j = J[q, w]
                for kind, g in (('miss', 2), ('false_alarm', 3)):
                    f, mv = j[1] - j[g], j[4] - j[g + 3]; rows.append((ds, c, reg, kind, m, j[0], j[1], F[q, w, 0], F[q, w, 1], f, mv, f / mv if mv else np.nan, j[1] / j[0]))
    with open(sys.argv[1], 'w') as fh:
        fh.write('dataset\tsetting\tregion\tdamage\tmodel\tclean\twarped_clean\tclean_f1\twarped_clean_f1\tdrop_fixed\tdrop_moved\tvisible\tretained\n'); [fh.write('\t'.join([*r[:5], *(f'{x:.4f}' for x in r[5:])]) + '\n') for r in rows]
    for reg in ('valid', 'whole'):
        print(f'== scored on {reg} pixels: median r (range) | median v deleted, v false alarms | clean F1 -> warped clean F1 | r of the label itself')
        for ds in ('levir', 'egy', 'clcd', 'sysu', 'gvlm'):
            for c in SET:
                g = lambda kind, real: [r for r in rows if r[:4] == (ds, c, reg, kind) and (r[4] != 'LABEL') == real]; a, b, l = g('miss', True), g('false_alarm', True), g('miss', False); med = lambda x, i: np.median([r[i] for r in x])
                if a: print(f"{ds:6s}{c:18s} r {med(a, 12):.2f} ({min(r[12] for r in a):.2f}-{max(r[12] for r in a):.2f}) | {med(a, 11):.2f} {med(b, 11):.2f} | {med(a, 7):.1f} -> {med(a, 8):.1f} | {l[0][12]:.2f}")
                elif l: print(f"{ds:6s}{c:18s} label only: r {l[0][12]:.2f}")
    new = [r for r in rows if r[2] == 'valid' and r[4] != 'LABEL' and r[1] not in ('NRCD_rotation', 'NRCD_perspective')]; big = [r for r in new if r[10] >= 3]; d = np.array([r[11] - r[12] for r in big])
    print(f'registered prediction: v <= r + 0.05 in {(d <= .05).sum()} of {len(d)} unseen cells with a drop of at least 3 points ({100 * (d <= .05).mean():.1f}%, needed 95%); v <= r in {(d <= 0).sum()}; largest excess {d.max():+.3f}; {len(new) - len(big)} cells below 3 points left out')
