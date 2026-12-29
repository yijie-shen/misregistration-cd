"""Q65, rented card: inference only. Writes packed output maps, no scores; score.py checks them against expected*.tsv.
env: WORK  folder with <dataset>_test/A, B, label (PNG, names as in the main run) and room for the staged arrays
     BACK  backup volume (code/UCD, newcode, new_weights, weights*); OUT  output folder
     BTC_WEIGHT, BTC_REPO  only for the detector BTC-B (adapter of Q53 on PYTHONPATH)
Run one detector per process, so that a failure does not stop the others.
usage: python -B infer.py stage DATASET            warp both images once, for all detectors
       python -B infer.py run DATASET DETECTOR ... one file per detector: OUT/masks/<dataset>/<detector, ':' as '__'>.npz
LIMIT=k stages only the first k images (test)."""
import os, random, sys, time
from pathlib import Path
import numpy as np
import arms as a
W = Path(os.environ['WORK']); O = Path(os.environ['OUT']); B = Path(os.environ.get('BACK', '/mnt/backup')); K = int(os.environ.get('LIMIT', 0))
UCD7 = ('A2Net', 'BIT', 'ChangeFormer', 'DMINet', 'ICIFNet', 'RDPNet', 'SiamUDiff'); FOLDER = dict(levir='weights', egy='weights_egy', gvlm='weights_gvlm', clcd='weights_clcd', sysu='weights_sysu')
file = lambda ds, key: W / 'staged' / ds / (key.replace(':', '') + '.npy')
def stage(ds):
    f = a.names(W, ds)[:K or None]; side = a.image(W, ds, 'A', f[0]).shape[0]; k = (side // 256) ** 2; n = len(f) * k; (W / 'staged' / ds).mkdir(parents=True, exist_ok=True)
    new = lambda key, m=2: np.lib.format.open_memmap(file(ds, key), mode='w+', shape=(n, m, 256, 256, 3), dtype='u1')
    out = {c: new(c) for c in ('clean', *a.BOTH)}; early = [c for c in a.EARLY if ds == 'sysu' and c not in a.BOTH]; out.update({'early_' + c: new('early_' + c, 1) for c in early})
    if ds == 'egy': out[a.REFLECT] = new(a.REFLECT, 1)
    if ds == 'levir': g = a.published(); out.update({c: new(c) for c in ('crop', *a.PUB)})
    for i, (name, t) in enumerate(zip(f, a.draws(len(f), side, (*a.BOTH, *early)))):
        s = slice(i * k, (i + 1) * k)
        for j, x in enumerate((a.image(W, ds, 'A', name), a.image(W, ds, 'B', name))):
            out['clean'][s, j] = a.tiles(x)
            for c in a.BOTH: out[c][s, j] = a.tiles(a.warp(x, t[c]))
            if j == 0:
                for c in early: out['early_' + c][s, 0] = a.tiles(a.warp(x, t[c]))
            if ds == 'egy' and j == 1: out[a.REFLECT][s, 0] = a.tiles(a.warp(x, a.reflected(t['RR'])))
            if ds == 'levir':
                out['crop'][s, j] = g.crops(x)
                for c in a.PUB: y = g.transform(c, i, x)[0]; out[c][s, j] = y if c == 'CARGO_3' else a.tiles(y)
    for v in out.values(): v.flush()
    print('STAGED', ds, len(f), 'images', n, 'tiles', flush=True)
def load_net(ds, m):
    if m == 'STUB': return (lambda x, y: np.abs(x.astype(int) - y).mean(-1) > 40), 'stub', 16      # local test only
    if m == 'BTC-B':
        from btc_adapter import load
        return load(os.environ['BTC_WEIGHT'], os.environ['BTC_REPO'], ds), 'checked by btc_adapter.py', 16
    import torch
    sys.path.insert(0, str(a.M / 'analysis_20261211')); import predictors
    a.base.UCD = B / 'code/UCD'; a.base.WEIGHTS = next((p for p in (W / FOLDER[ds], B / FOLDER[ds]) if p.is_dir()), None); assert a.base.WEIGHTS, f'no weights for {ds}: see sources.tsv'      # a download into WORK wins over the backup
    predictors.HOME = B; predictors.NEWW = B / 'new_weights'; predictors.OPENCD = B / 'newcode/open-cd'; predictors.install(a.base)
    torch.manual_seed(2026); np.random.seed(2026); random.seed(2026); net, digest, norm, _ = a.base.build(m, torch.device('cuda')); assert not norm
    @torch.inference_mode()
    def predict(x, y):
        x, y = [torch.from_numpy(np.array(t, copy=True, order='C')).permute(0, 3, 1, 2).float().div_(255).cuda() for t in (x, y)]
        v = net(x, y)['main_predictions']; return ((v[:, 0] > .5) if v.shape[1] == 1 else (v.argmax(1) == 1)).cpu().numpy()
    return predict, digest, 8 if 'stanet' in m or m.startswith('cf:') else 16
def run(ds, m):
    target = O / 'masks' / ds / (m.replace(':', '__') + '.npz'); target.parent.mkdir(parents=True, exist_ok=True)
    f = a.names(W, ds)[:K or None]
    if target.exists():
        if len(np.load(target)['names']) == len(f): print('KEPT', ds, m, flush=True); return
        print('REPLACED a file with another number of images', ds, m, flush=True)
    t0 = time.time(); predict, digest, size = load_net(ds, m); X = {}
    get = lambda key: X.setdefault(key, np.load(file(ds, key), mmap_mode='r'))
    def forward(first, second):
        (k1, j1), (k2, j2) = first, second; x, y = get(k1), get(k2); n = len(x); out = np.empty((n, 8192), 'u1')
        probe = m == 'drc:levir' and k1 == 'clean' and k2 == 'clean'
        if probe: begin = time.monotonic()
        for i in range(0, n, size):
            p = predict(np.asarray(x[i:i + size, j1]), np.asarray(y[i:i + size, j2])); out[i:i + size] = np.packbits(np.asarray(p).astype(bool).reshape(len(p), -1), axis=1)
            if probe and i == 3 * size:
                estimate = time.time() - t0 + (time.monotonic() - begin) * (5 * n - 4 * size) / (4 * size)
                print('DRC projected seconds', round(estimate), flush=True)
                if estimate > 900: raise SystemExit(75)
        return out
    r = dict(detector=m, digest=digest, names=f, clean=forward(('clean', 0), ('clean', 1)), warps=list(a.BOTH), both=np.stack([forward((c, 0), (c, 1)) for c in a.BOTH]))
    if m in ('BIT', 'STUB') or (ds, m) == ('egy', 'BTC-B'): r['later'] = np.stack([forward(('clean', 0), (c, 1)) for c in a.BOTH])      # repeats the main run, as a check of the staged images
    if ds == 'egy': r['later_reflect'] = forward(('clean', 0), (a.REFLECT, 0))
    if ds == 'levir' and m not in ('elgc:levir', 'drc:levir'):
        r.update(crop=forward(('crop', 0), ('crop', 1)), tests=list(a.PUB), both_published=np.stack([forward((c, 0), (c, 1)) for c in a.PUB]))
        if m in ('BIT', 'STUB'): r['later_published'] = np.stack([forward(('crop' if c == 'CARGO_3' else 'clean', 0), (c, 1)) for c in a.PUB])      # repeats Q59, as a check
    if ds == 'sysu' and m in (*UCD7, 'STUB'): r.update(shifts=list(a.EARLY), earlier=np.stack([forward((c if c in a.BOTH else 'early_' + c, 0), ('clean', 1)) for c in a.EARLY]))
    np.savez_compressed(target.with_suffix('.part.npz'), **r); target.with_suffix('.part.npz').replace(target); print('DONE', ds, m, round(time.time() - t0), 's', digest, flush=True)
if __name__ == '__main__':
    if sys.argv[1] == 'stage': stage(sys.argv[2])
    else: [run(sys.argv[2], m) for m in sys.argv[3:]]
