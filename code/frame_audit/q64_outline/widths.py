"""What the change labels alone say about a shift. For the test labels of six datasets:
mean width of the changed regions (mean run length of changed pixels along rows and columns) and the pooled
intersection and union of the label with a copy of itself shifted by d pixels along x or y (a perfect output that followed the moved image).
Usage: python widths.py ROOT JL1_LABELS.zip OUT.tsv      ROOT holds <dataset>_test/label/*.png"""
import csv, io, sys, zipfile
from multiprocessing import Pool
from pathlib import Path
import numpy as np
from PIL import Image
SHIFTS = (1, 2, 4, 8, 16, 32); SETS = ('levir', 'egy', 'gvlm', 'clcd', 'jl1', 'sysu')
def count(y):
    y = y.astype(np.int8); s = y.shape[0]; runs = int((np.diff(y, axis=1) == 1).sum() + y[:, 0].sum() + (np.diff(y, axis=0) == 1).sum() + y[0].sum()); o = [int(y.sum()), runs, y.size]
    for d in SHIFTS:
        a = [(y[:, d:], y[:, :s - d]), (y[d:], y[:s - d])]; o += [sum(int((p & q).sum()) for p, q in a), sum(int((p | q).sum()) for p, q in a)]
    return o
def one(a):
    d, f, inner = a
    if inner:
        with zipfile.ZipFile(f) as z: data = io.BytesIO(z.read(inner))
    else: data = f
    return count(np.asarray(Image.open(data).convert('L')) > 127)
if __name__ == '__main__':
    root, jl1, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); rows = []
    with Pool(8) as pool:
        for d in SETS:
            if d == 'jl1': jobs = [(d, jl1, n) for n in sorted(zipfile.ZipFile(jl1).namelist()) if n.lower().endswith('.png') and not Path(n).name.startswith('._')]
            else: jobs = [(d, p, '') for p in sorted((root / f'{d}_test' / 'label').glob('*.png')) if not p.name.startswith('._')]
            c = np.array(pool.map(one, jobs, chunksize=32), dtype=np.int64).sum(0); rows.append([d, len(jobs), *c.tolist()])
            print(f'{d:6s} n {len(jobs):4d} width {2 * c[0] / c[1]:.1f} | perfect map keeps', ' '.join(f'{s}: {c[3 + 2 * k] / c[4 + 2 * k]:.3f}' for k, s in enumerate(SHIFTS)))
    with out.open('w', newline='') as f: w = csv.writer(f, delimiter='\t', lineterminator='\n'); w.writerow(['dataset', 'images', 'changed', 'runs_xy', 'pixels'] + [f'{k}{s}' for s in SHIFTS for k in ('inter', 'union')]); w.writerows(rows)
