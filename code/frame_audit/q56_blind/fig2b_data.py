"""Data of Fig. 2(b): warp test, every detector of Table I (LEVIR-CD: 23). Clean IoU, IoU of the moved clean map, and the later image warped with the label fixed and moved.
usage: fig2b_data.py OUT.tsv   (reads counts/main_*.npz and ../q57_warped_clean/counts/*.npz; no detector is run)"""
import sys
from pathlib import Path
import numpy as np
H = Path(__file__).resolve().parent; CONDS = ('T:8', 'RP', 'RR'); KEYS = ('C_Y', 'TC_Y', 'P_Y', 'P_TY'); iou = lambda a: 100 * a[..., 0] / a[..., 1]
R = {}
for d in ('levir', 'egy', 'clcd', 'sysu'):
    with np.load(H / 'counts' / f'main_{d}.npz', allow_pickle=False) as z:
        k = z['keys'].tolist(); s = iou(z['counts'].sum(2).astype(float)); c = z['conditions'].tolist()
        for i, m in enumerate(z['models'].tolist()): R.update({(d, x, m): [s[i, c.index(x), k.index(q)] for q in KEYS] for x in CONDS})
for p in sorted((H.parent / 'q57_warped_clean' / 'counts').glob('*.npz')):
    with np.load(p, allow_pickle=False) as z:
        d = str(z['ds']); k = z['keys'].tolist(); s = z['counts'].sum(1).astype(float); c = z['conditions'].tolist()
        if d != 'dsifn': R.update({(d, x, str(z['model'])): [iou(s[c.index(x), k.index(q)]) for q in KEYS] for x in CONDS})
with open(sys.argv[1], 'w', encoding='utf-8') as f:
    f.write('dataset\tcond\tmodel\tclean\twarped_clean\tfixed\tmoved\n')
    for d in ('levir', 'egy', 'gvlm', 'clcd', 'jl1', 'sysu'):
        for x in CONDS: f.writelines('\t'.join((d, x, m)) + ''.join(f'\t{v:.4f}' for v in w) + '\n' for (a, b, m), w in R.items() if (a, b) == (d, x))
print(len(R), 'rows')
