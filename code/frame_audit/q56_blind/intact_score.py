"""Does an intact map keep its score when it moves together with its label? J(TC,TY) - J(C,Y), stored clean maps of the UCD detectors, valid pixels only.
usage: intact_score.py DS PARTS OUT.npz   (PARTS: comma list of 0..11, as in published.py)      intact_score.py report OUT.tsv IN.npz ..."""
import sys
import numpy as np
SET = ('NRCD_rotation', 'NRCD_perspective', 'NRCD_distortion', 'CARGO_3', 'CAD', 'PINF_8')
if sys.argv[1] == 'report':
    A = {}
    for f in sys.argv[3:]:
        with np.load(f, allow_pickle=False) as z: d = str(z['ds']); A[d] = (z['ms'].tolist(), A[d][1] + z['T'] if d in A else z['T'])
    with open(sys.argv[2], 'w') as g:
        g.write('dataset\twarp\tmodel\tclean\tintact_moved\tdifference\n')
        for d, (ms, T) in sorted(A.items()):
            for i, c in enumerate(SET):
                for j, m in enumerate(ms):
                    if m != 'LABEL' and T[j, i, 0, 0, 1]: a, b = (100 * T[j, i, 0, k, 0] / T[j, i, 0, k, 1] for k in (0, 4)); g.write(f'{d}\t{c}\t{m}\t{a:.4f}\t{b:.4f}\t{b - a:.4f}\n')
else:
    import published as p
    p.SET = SET; T = 0
    for q in map(int, sys.argv[2].split(',')): _, ms, o = p.job((sys.argv[1], q)); T = T + o
    np.savez(sys.argv[3], T=T, ms=ms, ds=sys.argv[1])
