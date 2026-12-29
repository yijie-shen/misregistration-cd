"""Draws example.pdf (Fig. 1) and arms.pdf (Fig. 2) from figs/data. No detector inference.
Run: python figs/make_figures.py   (needs numpy, matplotlib; set PREVIEW=DIR to also get PNG files)."""
import csv, os
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle
S, M, L = 7.5, 8, 8.5                                    # tick and note, label, title: points at print size
INK, SUB, GRID, LIGHT, DARK = '#142438', '#4A5A6B', '#E3E9EE', '#B4C1CC', '#22344A'
# one colour, one meaning, in both figures
OUTPUT = '#075E8F'                                       # what the detector outputs (the thing under test)
LABEL = '#E87722'                                        # the label (the thing we move)
POS = '#A9B5C0'                                          # position only: loss of an intact map that lies elsewhere
SETS = {'levir': ('LEVIR', '#075E8F'), 'egy': ('EGY', '#D75414'), 'gvlm': ('GVLM', '#2E7D4F'), 'clcd': ('CLCD', '#9460CF'), 'jl1': ('JL1', '#59697A'), 'sysu': ('SYSU', '#2B979F')}
mpl.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42, 'font.family': 'STIXGeneral', 'mathtext.fontset': 'stix', 'font.size': S, 'axes.labelsize': M, 'axes.labelcolor': INK, 'text.color': INK,
    'xtick.labelsize': S, 'ytick.labelsize': S, 'axes.linewidth': .6, 'axes.edgecolor': '#546477', 'xtick.color': '#354457', 'ytick.color': '#354457', 'xtick.major.size': 2.2, 'ytick.major.size': 2.2,
    'xtick.major.width': .6, 'ytick.major.width': .6, 'xtick.major.pad': 2, 'ytick.major.pad': 2, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True, 'hatch.linewidth': .6})
HERE = Path(__file__).resolve().parent; D = HERE / 'data'; OUT = HERE.parent / 'kitfig'; F = lambda q, k: float(q[k]); minus = lambda t: t.replace('-', '\u2212')
def rows(n):
    with (D / n).open(encoding='utf-8') as f: return list(csv.DictReader(f, delimiter='\t'))
def save(fig, name):
    fig.savefig(OUT / (name + '.pdf'), metadata={'CreationDate': None, 'ModDate': None}, dpi=400)
    if os.environ.get('PREVIEW'): fig.savefig(Path(os.environ['PREVIEW']) / (name + '.png'), dpi=200)
    plt.close(fig)

def example():
    """Fig. 1. Columns: the four scores of Eqs. (1) to (4). (a) to (c) one tile per score. (d) points lost against the clean map, whole test set; formulas are set by LaTeX in body.tex."""
    CHAIN = {'shift': (79.958, 52.712, 52.389, 78.146), 'bit': (66.346, 20.073, 17.771, 41.067), 'btc': (76.038, 20.888, 21.397, 68.899)}   # IoU x100: clean map, clean map moved, output, output with the label moved
    W, g = 3.485, .05; w = (W - 3 * g - .02) / 4; X = [.01 + k * (w + g) for k in range(4)]; steps = ('clean', 'moved', 'output', 'label'); im = {r: [plt.imread(D / f'{r}_{k}.png') for k in steps] for r in 'abc'}; h = w * im['a'][0].shape[0] / im['a'][0].shape[1]
    HEAD, CAP, PLOT, FOOT, GAP = .27, .14, .71, .13, .025; H = HEAD + 3 * (CAP + h + GAP) + CAP + PLOT + FOOT; fig = plt.figure(figsize=(W, H)); at = lambda x, y, t, **k: fig.text(x / W, y / H, t, **{'va': 'center', 'fontsize': S, **k})
    for x, t in zip(X, ('clean map', 'map moved', 'output', 'label moved')): at(x + w / 2, H - .065, t, ha='center')
    y = H - HEAD
    for r, t, s in (('a', '(a) Shift: 27 of 28 points are displacement', 'BIT, LEVIR-CD'), ('b', '(b) Rotation: displaced and damaged', 'BIT, EGY-BCD'), ('c', '(c) Rotation: displaced but nearly intact', 'BTC-B, EGY-BCD')):
        at(.01, y - CAP / 2, t, weight='bold', fontsize=L); at(W - .01, y - CAP / 2, s, ha='right', color=SUB); y -= CAP + h
        for x, a, v in zip(X, im[r], CHAIN[{'a': 'shift', 'b': 'bit', 'c': 'btc'}[r]]):
            q = fig.add_axes([x / W, y / H, w / W, h / H]); q.imshow(a, aspect='auto', interpolation='nearest'); q.axis('off')
            q.text(1, 0, f'{v:.1f}', transform=q.transAxes, ha='right', va='bottom', fontsize=S, bbox=dict(fc='white', ec='none', pad=1.1))
        y -= GAP
    at(.01, y - CAP / 2, '(d) Moving the label reverses the loss order', weight='bold', fontsize=L); at(W - .01, y - CAP / 2, 'points lost', ha='right', color=SUB); y -= CAP
    ax = fig.add_axes([0, (y - PLOT) / H, 1, PLOT / H]); ax.set(xlim=(0, W), ylim=(-70, 5)); ax.axis('off'); c = [x + w / 2 for x in X]; ax.plot([c[0], c[3]], [0, 0], color=GRID, lw=.8, zorder=0)
    for k, v in CHAIN.items():
        d = [z - v[0] for z in v]
        for a, col in ((0, POS), (1, INK), (2, LABEL)): ax.plot(c[a:a + 2], d[a:a + 2], color=col, lw=1.5, ls=(0, (2.6, 1.3)) if k == 'btc' else '-', solid_capstyle='round', zorder=3)
        ax.scatter(c, d, s=9, color=[INK, POS, INK, LABEL], zorder=4, lw=0)
    n = lambda k, i: f'{CHAIN[k][0] - CHAIN[k][i]:.0f}'; T = lambda x, y, t, **k: ax.text(x, y, t, **{'va': 'center', 'ha': 'center', 'fontsize': S, **k})
    T(c[0] - .06, 0, '0', ha='right'); T(c[2], -21.5, n('shift', 2)); T(c[2], -42.3, n('bit', 2)); T(c[2], -62.5, n('btc', 2)); T(c[3] + .035, 1.2, n('shift', 3), ha='left'); T(c[3] + .035, -8.8, n('btc', 3) + ' BTC-B', ha='left'); T(c[3] + .035, -25.3, n('bit', 3) + ' BIT', ha='left')
    for y, s in ((-21.3, 'BIT, shift'), (-41., 'BIT, rotation'), (-62.5, 'BTC-B, rotation')): T(c[1] + .02, y, s, ha='left')
    save(fig, 'example'); return W, H, c, X, w

def predict(ax):
    """Tile test, eight pixels, the 67 detectors of Table I. x: loss of the displaced clean map, computed without any shifted input; y: measured loss, later image shifted (filled) or earlier image shifted (open), label fixed."""
    r = rows('predicted.tsv'); assert len(r) == 67; ax.plot([-1, 33], [-1, 33], color=POS, lw=3.2, alpha=.55, zorder=1, solid_capstyle='round')
    for q in r:
        three = q['dataset'] in ('levir', 'egy', 'gvlm'); x = F(q, 'displaced_clean_map'); m, z = ('o', 13) if three else ('D', 7)
        ax.scatter([x], [F(q, 'earlier')], s=z, marker=m, facecolor='white', edgecolor=OUTPUT, lw=.7, zorder=3); ax.scatter([x], [F(q, 'later')], s=z, marker=m, c=OUTPUT, lw=.35, edgecolor='white', zorder=4)
    ax.set(xlim=(-2.6, 34), ylim=(-3.4, 34.5), xticks=(0, 10, 20, 30), yticks=(0, 10, 20, 30)); ax.set_xlabel('Loss if only the clean map shifts (points)', labelpad=1.5); ax.set_ylabel('Measured loss (points)', labelpad=2)
    ax.text(13.2, 21., 'later image\nshifted', ha='center', va='center', linespacing=1.05); ax.text(13.6, 4.7, 'earlier image\nshifted', ha='center', va='center', linespacing=1.05)
    ax.text(30.6, 24.4, 'LEVIR', ha='center', va='center', color=SUB); ax.text(11.4, 9.9, 'EGY, GVLM', ha='left', va='center', color=SUB); ax.text(-.9, 12.4, 'others', ha='left', va='center', color=SUB)
def rotation(ax):
    """Warp test, random rotation of the later image, means over the detectors of each dataset (LEVIR-CD 23, JL1-CD 17, SYSU-CD 8, others 7). One bar per dataset: displacement, shown damage, hidden damage. Filled part: the fixed-label loss; black and hollow part: the damage."""
    r = rows('split.tsv')
    for y, d in enumerate(SETS):
        q = [z for z in r if (z['cond'], z['dataset']) == ('RR', d)]; a, v, t = np.mean([(F(z, 'clean') - F(z, 'warped_clean'), F(z, 'warped_clean') - F(z, 'fixed'), F(z, 'clean') - F(z, 'moved')) for z in q], 0); s = max(v, 0.)
        ax.barh(y, t, .58, left=a, facecolor='white', edgecolor=INK, lw=.8); ax.barh(y, a, .58, color=POS, lw=0); ax.barh(y, s, .58, left=a, color=INK, lw=0)
        if d == 'levir': ax.text(a / 2, y, 'displacement', ha='center', va='center'); ax.text(a + t / 2, y, 'hidden', ha='center', va='center')
        if d == 'gvlm': ax.plot([a + s, a + t + 3], [y, y], color=INK, lw=.6); ax.text(a + t + 4.2, y - .02, 'shown damage', ha='left', va='center')
        if d == 'clcd': ax.text(a + t + 4.2, y - .02, 'filled: loss', ha='left', va='center', color=SUB)
    ax.set(xlim=(0, 106), ylim=(5.6, -.6), xticks=(0, 25, 50, 75, 100), yticks=range(6)); ax.set_yticklabels([SETS[d][0] for d in SETS]); ax.tick_params(axis='y', length=0, pad=2); ax.set_xlabel('IoU points, later image rotated', labelpad=1.5)
NAMED = {'RDPNet': ('RDP-Net', (3, -9), 'center'), 'BIT': ('BIT', (-4, -4), 'right')}
def orders(ax):
    """The 21 LEVIR-CD detectors, tile test, eight pixels: loss when the earlier or the later image shifts, label fixed. Dots: clean IoU of at least 80. The line joins one of the 66 pairs that swap order."""
    q = [r for r in rows('predicted.tsv') if r['dataset'] == 'levir']; assert len(q) == 21; at = {r['model']: (F(r, 'earlier'), F(r, 'later')) for r in q}; ax.plot(*zip(at['BIT'], at['RDPNet']), color=INK, lw=.9, ls=(0, (3, 2)), zorder=2)
    for r in q:
        top = F(r, 'clean') >= 80; ax.scatter(*[[v] for v in at[r['model']]], c=OUTPUT, marker='o' if top else 'x', zorder=3, **(dict(s=13, lw=.35, edgecolor='white') if top else dict(s=13, lw=1.)))
        if r['model'] in NAMED: t, o, ha = NAMED[r['model']]; ax.annotate(t, at[r['model']], xytext=o, textcoords='offset points', ha=ha, va='center')
    ax.set(xlim=(-.35, 5.9), ylim=(0, 34.5), xticks=(0, 2, 4), yticks=(0, 10, 20, 30)); ax.set_xlabel('Loss, earlier image (points)', labelpad=1.5); ax.set_ylabel('Loss, later image (points)', labelpad=2)
    ax.text(1.95, 31.2, 'dots: clean IoU at least 80', va='center'); ax.text(1.25, 17.2, 'crosses: below 80', va='center'); ax.text(1.25, 8.2, '66 of 89 pairs swap order,\ne.g., BIT and RDP-Net', va='center', linespacing=1.05)
def arms():
    W, H = 7.1, 1.98; fig = plt.figure(figsize=(W, H)); box = lambda x, w, b=.33, h=1.43: fig.add_axes([x / W, b / H, w / W, h / H]); head = lambda x, t: fig.text(x / W, 1 - .03 / H, t, fontsize=L, weight='bold', va='top')
    predict(box(.36, 2.02)); head(.02, '(a) Clean-map shift gives the later-image loss'); rotation(box(2.98, 1.72)); head(2.60, '(b) Rotation: the loss hides most damage'); orders(box(5.17, 1.88)); head(4.86, '(c) Later image shifted: the best lose most'); save(fig, 'arms')

if __name__ == '__main__':
    OUT.mkdir(exist_ok=True); arms()
    if (D / 'a_clean.png').exists(): example()
    else: print('Fig. 2 written to', OUT.name + '/arms.pdf; Fig. 1 skipped: its image crops are not part of this package')
