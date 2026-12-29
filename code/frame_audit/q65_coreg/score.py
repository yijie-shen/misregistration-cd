"""Q65: counts per image from the output maps (CPU). Warps, valid pixels, and moved labels are drawn again here, not taken from the rented machine.
usage: python -B score.py MASKS_FOLDER [DATA_ROOT [DATASET]]      MASKS_FOLDER/<dataset>/<detector>.npz; DATA_ROOT/<dataset>_test (default ~/nrcd_work)
Writes counts/<dataset>/<detector>.npz (reused only if maps and scripts are unchanged) and coreg.tsv (complete test sets only), and compares with expected*.tsv:
up to 0.05 points off is normal (another card), up to 0.3 is printed as NOTE, more as OFF. Exit code 1 for OFF, for an incomplete test set (unless LIMIT is set), and if no file is found.
counts: [warp, image, pair, (tp, fp, fn)] on the valid pixels; pairs: clean map / label, output of the warped pair / warped label, output of the warped pair / warped clean map
later: [warp, image, (label, warped label), (tp, fp, fn)], only the later image warped (repeats the main run); reflect: [image, (label, warped label), (tp, fp, fn)], EGY-BCD rotated with reflected corners"""
import csv, hashlib, os, sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import arms as a
H = a.H; tsv = lambda p: list(csv.DictReader(open(p, encoding='utf-8'), delimiter='\t'))
unpack = lambda x: np.unpackbits(x, axis=-1).reshape(-1, 256, 256).astype(bool)
def whole(x): n = round(len(x) ** .5); return x.reshape(n, n, 256, 256).transpose(0, 2, 1, 3).reshape(n * 256, n * 256)
def tpf(p, y, v): p, y = p & v, y & v; t = np.count_nonzero(p & y); return t, np.count_nonzero(p) - t, np.count_nonzero(y) - t
iou = lambda c: 100 * c[..., 0] / np.maximum(c.sum(-1), 1)
def one(job):
    f, root = job; ds = f.parent.name; out = H / 'counts' / ds; done = out / f.name
    key = hashlib.sha256(b''.join(hashlib.sha256(p.read_bytes()).digest() for p in (f, a.H / 'arms.py', a.H / 'score.py'))).hexdigest()
    if done.exists():
        r = dict(np.load(done, allow_pickle=False))
        if str(r.get('key')) == key: return ds, str(r['detector']), len(r['names']), r
    z = dict(np.load(f, allow_pickle=False)); f_ = [str(x) for x in z['names']]; assert f_ == a.names(root, ds)[:len(f_)]
    n = len(f_); k = len(z['clean']) // n; side = 256 * round(k ** .5); assert [str(x) for x in z['warps']] == list(a.BOTH); early = [str(x) for x in z['shifts']] if 'shifts' in z else []
    c = np.zeros((4, n, 3, 3), 'i8'); area = np.zeros((4, n, 2), 'i8'); e = np.zeros((3, n, 3), 'i8'); p = np.zeros((3, n, 3, 3), 'i8'); l = np.zeros((3, n, 3), 'i8'); lat = np.zeros((4, n, 2, 3), 'i8'); ref = np.zeros((n, 2, 3), 'i8'); g = a.published() if 'tests' in z else None
    for i, (name, t) in enumerate(zip(f_, a.draws(n, side, (*a.BOTH, *(s for s in early if s not in a.BOTH))))):
        s = slice(i * k, (i + 1) * k); Y = a.label(root, ds, name); C = whole(unpack(z['clean'][s]))
        for q, w in enumerate(a.BOTH):
            V = a.base.valid(t[w]); m = a.warp(C.astype('u1') + 2 * Y.astype('u1'), t[w], nearest=True); TC, TY = m & 1 > 0, m & 2 > 0; P = whole(unpack(z['both'][q, s]))
            c[q, i] = tpf(C, Y, V), tpf(P, TY, V), tpf(P, TC, V); area[q, i] = np.count_nonzero(V), np.count_nonzero(TY & V)
            if 'later' in z: L = whole(unpack(z['later'][q, s])); lat[q, i] = tpf(L, Y, V), tpf(L, TY, V)
            if w == 'RR' and 'later_reflect' in z: L = whole(unpack(z['later_reflect'][s])); ref[i] = tpf(L, Y, V), tpf(L, TY, V)
        for q, w in enumerate(early): e[q, i] = tpf(whole(unpack(z['earlier'][q, s])), Y, a.base.valid(t[w]))
        for q, w in enumerate(a.PUB if g else ()):
            m, V = g.transform(w, i, C.astype('u1') + 2 * Y.astype('u1'), mask=True); TC, TY = m & 1 > 0, m & 2 > 0; P = unpack(z['both_published'][q, s])
            if w == 'CARGO_3': c0, y0 = unpack(z['crop'][s]), g.crops(Y)
            else: P, c0, y0 = whole(P), C, Y
            p[q, i] = tpf(c0, y0, V), tpf(P, TY, V), tpf(P, TC, V)
            if 'later_published' in z: L = unpack(z['later_published'][q, s]); l[q, i] = tpf(L if w == 'CARGO_3' else whole(L), y0, V)
    det = str(z['detector']); out.mkdir(parents=True, exist_ok=True); r = dict(key=key, detector=det, digest=str(z['digest']), names=f_, warps=list(a.BOTH), pairs=['C_Y', 'B_TY', 'B_TC'], counts=c, area=area)
    if g: r.update(tests=list(a.PUB), published=p); r.update({'later_published': l} if 'later_published' in z else {})
    if early: r.update(shifts=early, earlier=e)
    if 'later' in z: r['later'] = lat
    if 'later_reflect' in z: r['reflect'] = ref
    np.savez_compressed(done, **r); return ds, det, n, r
def main(folder, root, only=None):
    jobs = [(f, root) for f in sorted(Path(folder).glob(f'{only or "*"}/*.npz')) if '.part' not in f.name]; E = {(r['dataset'], r['detector'], r['warp']): r for r in tsv(H / 'expected.tsv')}; E2 = {(r['detector'], r['test']): r for r in tsv(H / 'expected_published.tsv')}; E3 = {(r['detector'], r['shift']): r for r in tsv(H / 'expected_earlier.tsv')}
    if not jobs: print('NO FILES in', folder); return 1
    bad = 0; rows = []; seen = set()
    def check(what, value, ref):
        nonlocal bad
        if ref in ('', None): return
        gap = abs(value - float(ref)); bad += gap > .3
        if gap > .05: print('OFF ' if gap > .3 else 'NOTE', *what, round(value, 3), 'expected', ref, flush=True)
    def add(ds, det, w, J, x): rows.append((ds, det, w, J[0], J[0] - J[1], J[0] - float(x['later_moved']) if x.get('later_moved') else None, J[2]))
    with ProcessPoolExecutor(int(os.environ.get('JOBS', 4))) as ex:
        for ds, det, n, r in ex.map(one, jobs):
            if n != a.SIZE[ds]: bad += 'LIMIT' not in os.environ; print('INCOMPLETE', ds, det, n, 'of', a.SIZE[ds], 'images: not compared, not in coreg.tsv', flush=True); continue
            seen.add((ds, det)); J = iou(r['counts'].sum(1))
            for q, w in enumerate(a.BOTH):
                x = E.get((ds, det, w), {}); add(ds, det, w, J[q], x); check((ds, det, w, 'clean'), J[q, 0], x.get('clean_V')); check((ds, det, w, 'both'), J[q, 0] - J[q, 1], x.get('both_loss'))
                if 'later' in r: L = iou(r['later'].sum(1))[q]; check((ds, det, w, 'later, label fixed'), L[0], x.get('later_fixed')); check((ds, det, w, 'later, label moved'), L[1], x.get('later_moved'))
            if 'published' in r:
                J = iou(r['published'].sum(1))
                for q, w in enumerate(a.PUB):
                    x = E2.get((det, w), {}); add(ds, det, w, J[q], x); check((ds, det, w, 'clean'), J[q, 0], x.get('clean_V'))
                    if 'later_published' in r: check((ds, det, w, 'later, label fixed'), iou(r['later_published'].sum(1))[q], x.get('later_fixed'))
            if 'earlier' in r:
                for q, w in enumerate(a.EARLY): check((ds, det, w, 'earlier'), iou(r['earlier'].sum(1))[q], E3.get((det, w), {}).get('earlier_fixed'))
            if 'reflect' in r: J0 = iou(r['counts'].sum(1))[0, 0]; L = iou(r['reflect'].sum(0)); print('REFLECTED corners', ds, det, 'loss, label fixed', round(float(J0 - L[0]), 2), 'label moved', round(float(J0 - L[1]), 2))
            print('SCORED', ds, det, flush=True)
    want = {k[:2] for k in E if only in (None, k[0])}; print('still missing:', ' '.join('/'.join(k) for k in sorted(want - seen)) or 'none')
    if not only: (H / 'coreg.tsv').write_text('dataset\tdetector\twarp\tclean_V\tboth_loss\tdamage\tagreement_with_moved_clean_map\n' + ''.join('\t'.join('' if v is None else v if isinstance(v, str) else f'{v:.3f}' for v in r) + '\n' for r in rows), encoding='utf-8')
    print(len(jobs), 'files,', bad, 'problems'); return bad
if __name__ == '__main__': sys.exit(1 if main(sys.argv[1], Path(sys.argv[2]) if len(sys.argv) > 2 else Path.home() / 'nrcd_work', sys.argv[3] if len(sys.argv) > 3 else None) else 0)
