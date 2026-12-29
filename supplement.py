"""Recompute the numbers of SUPPLEMENT.md from the stored counts and compare them with that page.
usage: python -B supplement.py        (Python 3.10+, numpy; a few seconds, no GPU, no network)

The page lists numbers and statements that the text of the paper no longer prints. The checks use the functions, the rounding rule, and the output format of
check_paper.py (see its first lines). Exit code 1 if a check is not OK or if a number on the page has no check."""
import contextlib, io, sys
from pathlib import Path
H = Path(__file__).resolve().parent
PAGE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else H / 'SUPPLEMENT.md'
sys.argv[1:] = sys.argv[2:] or [str(H / 'paper' / 'body.tex')]      # check_paper.py takes the path of the paper when it is loaded
sys.path.insert(0, str(H))
from check_paper import *                                            # noqa: the functions that read the counts, and the list C of checks

C.clear()                                                            # the checks of the paper are run by check_paper.py; here only those of the page
ALLOW[:] = [(r'28 and 29 December 2026', 'dates'), (r'[Ee]ight[- ]pixels?', 'shift size of the main test'), (r'Fig\. 1\(d\)', 'number of a figure'), (r'J_8', 'symbol'),
            (r'By 16, without the six', 'name of a row of Table II'), (r'BANDON: C\. Pang.*?Art\. no\. 140306', 'reference')]


def joint_counts(w):
    """later loss against D minus the aligned loss: swapped, compared pairs"""
    x = rank_tests()[w]; j = joint('levir', w); return pairs(x[0] - x[1], x[0] - x[3] - np.array([j[str(k)] for k in e0a('levir')[0]]))


def studies():
    """the sixteen studies of the introduction (cites16.tsv): all, later image, label fixed, label moved, not the later image, earlier image, either, image not said, label not said"""
    T = tsv(find('frame_audit/q56_blind/cites16.tsv')); n = lambda c, v: sum(r[c] == v for r in T)
    return [('n', v) for v in (len(T), n('image_warped', 'later'), n('label', 'fixed'), n('label', 'moved'), len(T) - n('image_warped', 'later'), n('image_warped', 'earlier'), n('image_warped', 'either'), n('image_warped', 'unsaid'), n('label', 'unsaid'))]


pc = lambda w: 100 * float(np.divide(*swaps(w, 2)))                    # percent of the comparable pairs that the later-image loss orders against the earlier-image loss
OTHER = ['clcd', 'jl1', 'sysu']
# ---------------------------------------------------------------- loss order on LEVIR-CD at eight pixels
claim('rank-percent', f'The usual loss swapped {N} of {N} comparable pairs \\| {N}%', lambda: (lambda v: [('n', v[0]), ('n', v[1]), 100 * v[0] / v[1]])(reversals()[0]), e0)
claim('rank-near', f'Swapped pairs lie a median of {R} clean-IoU points apart\\. Of the {N} pairs within {W} points, {N} are at least one point apart in both losses, and {N} of these swapped', lambda: near_pairs(), e0)
claim('rank-others', f'Each swap involves one of {W} detectors \\| Among the other {N} detectors, {N} pairs are at least one point apart in both losses, and none swapped',
      lambda: (lambda s: [('n', int(s.sum())), ('n', int((~s).sum())), ('n', swaps('T8', 2, ~s)[1]), *holds(swaps('T8', 2, ~s)[0] == 0)])(six_mask()), e0)
claim('rank-elsewhere', f'none of {N} pairs swapped \\| At {N} pixels, {N} of {N} comparable pairs swapped on the other {W} datasets together',
      lambda: (lambda a, b: [('n', b[1]), ('def', 16), ('n', a[0]), ('n', a[1]), ('n', len(SIX) - 1), *holds(b[0] == 0 and bare('egy') == bare('gvlm') == 0 and b[1] == sum(bare(d) for d in ('clcd', 'jl1', 'sysu')))])(others16(), others8()), e0)
claim('rank-score', f'left the order almost unchanged \\| {N} of {N} pairs swapped', lambda: [*after_shift()[:2], *holds(after_shift()[2] > .8)], e0)

# ---------------------------------------------------------------- rotation
SRC = 'q65_coreg/counts, raw; ' + mn + '; q53_recent2, raw; ' + q17
claim('aligned-ucd', f"the UCD detectors lost a median of {R} points on LEVIR-CD and the tile test's others {R} \\| Median damage of the UCD detectors: {R} points\\. The others are {N} detectors",
      lambda: (lambda l: [l[0], coreg(False)[1], l[1], ('n', coreg(False)[0])])(joint_ucd('levir')), SRC)
claim('aligned-example', f"{R} of {N} points, but under a third of BTC-B's; subtracting it reverses their order \\| BTC-B: aligned loss {R} points, damage {N}\\. Damage minus aligned loss: {R} \\(BIT\\) and {R} \\(BTC-B\\)",
      lambda: (lambda a, b, j: [j['BIT'], a, j['BTC-B'], b, a - j['BIT'], b - j['BTC-B'], *holds(a > b and a - j['BIT'] < b - j['BTC-B'] and j['BIT'] > a / 2 and j['BTC-B'] < b / 3)])(
          (lambda v: v[0] - v[1])(bit('egy', 'RR', 'C_Y', 'P_TY')), (lambda v: v[0] - v[2])(btc('egy', 'RR')), joint('egy', 'RR')), SRC)
claim('aligned-order', f'order {N}% of the LEVIR-CD pairs differently, not {N}% \\| {N} of {N} pairs', lambda: [joint_order('RR'), 100 * float(np.divide(*swaps('RR', 3))), *(('n', v) for v in joint_counts('RR'))], 'q65_coreg/counts, raw; q59, raw; ' + q17)
claim('bound-random', f'at most r \\+ {R} in {N} of {N} cases \\| Also in all {N} cases with regions deleted or added at random',
      lambda: [('def', .05), ('n', bound57()[0][1] + bound59()[1]), ('n', bound57()[1][1] + bound59()[1]), ('n', bound_known()), *holds(bound_known() == 312)], 'q57, q59, raw; ' + o_ + 'published.tsv, cargo_region.tsv, summary')
claim('false-alarms', f'A fraction within {R} of r was predicted; it fell up to {R} below \\| The reason: false alarms that hit Y raise the fixed-label score\\. With those pixels left out, every case lies in the predicted range',
      lambda: [('def', .1), ('<=', lowest()), *holds(hits())], o_ + 'published.tsv, false_alarm_split.tsv, summary (NRCD rotation, SYSU-CD)')

# ---------------------------------------------------------------- where outputs lie
claim('overlap-earlier', f'was {N} when the later image shifted, against {N} with the unshifted one, and the reverse when the earlier did \\| Earlier image shifted: {N} with the shifted map, {N} with the unshifted one',
      lambda: [*overlap('levir'), *overlap('levir', 'pre')], 'q8/sealed, method self (medians over detectors, central 208 pixels)')
claim('retrain-before', f'{N}% \\(BIT\\) and {N}% \\(A2Net\\) of the output that fits only one label position still fit the moved one \\| Before retraining: {N}% and {N}%', lambda: (lambda v: [100 * v[1], 100 * v[3], 100 * v[0], 100 * v[2]])(retrained()),
      'analysis_20261211/j2/summary_all.txt, summary (three seeds each; eight pixels, warp test)')

# ---------------------------------------------------------------- estimating the share
claim('vote-abstained', f'Below {W} points, the vote answered {N} of {N} cases \\| It abstained in the other {N}', lambda: (lambda a, b: [('def', 3), b, a, ('n', a[1] - b[1])])(*false_answers()), 'all rows of Table III')
claim('random-peer', f'Mean absolute error of a random peer: {R} for shifts and for the other warps', lambda: [('all', [x[0] for x in single_peers()])], 'q15/sealed, raw; ' + q17)
claim('blind-mae', f'as low in blind estimates for newer detectors \\| At most {R}', lambda: [('<=', max(float(estimates(p, ALL)[7]) for p in ('nine', 'btc')))], 'q45_recent; q53_recent2')

# ---------------------------------------------------------------- other
claim('cargo-share', f'recovered most of the F1 loss \\| {N}%', lambda: [100 * cargo()['back']], ex)
claim('tile-others', f'{N} of the {N} detectors are in the tile test; {W} take other inputs or data \\| {W} accept only {N}-pixel inputs; the {W} is on DSIFN',
      lambda: (lambda n, t, f: [('n', n), ('n', t), ('n', t - n), ('n', f), ('def', 256), ('n', t - n), *holds(len(e0a('dsifn')[0]) == 1)])(count(SIX), sum(len(old(d)[0]) for d in SEVEN), sum(len(set(old(d)[0]) - set(e0a(d)[0])) for d in SEVEN)), e0 + '; ' + q17)
claim('studies', f'Of the {W} studies cited, {W} mainly warp the later image and {W} keep the label fixed; only {W} moves it \\| Of the other {W}, {W} warp the earlier image, {W} warps either, and {W} does not say which\\. {W} do not say whether the label moves',
      studies, 'cites16.tsv (read from text, figures, or code; not recomputed here)')

# ---------------------------------------------------------------- statements that the text no longer makes
claim('borders', f'raised the median damage on EGY-BCD from {R} to {R} points', lambda: [med(loss('egy', lab=1, fill=f)) for f in (1, 0)], e0)
claim('published', f"are within {W} points of our medians\\. For PINF-RCAF's shift, the DPP-Mamba study reports less than half our loss on LEVIR-CD and about twice our largest loss on SYSU-CD",
      lambda: (lambda c, p, x: [('def', 5), *holds(max(abs(a - b) for a, b in [*zip(cargo_iou(), c[1:3]), *((q, p[1]) for q in pinf())]) < 5 and max(dpp('levir')) < .5 * p[1] and 1.8 < min(dpp('sysu')) / (x[0] - x[1]).max() and max(dpp('sysu')) / (x[0] - x[1]).max() < 2.3)])(
          row2('CARGO_3'), row2('PINF_8'), q59('sysu', 'PINF_8')), 'values quoted from CARGO; Remote Sens. 18(22):3968, Table 8 and Fig. 19; Remote Sens. 18(23):4190, tables on both datasets, external; q59, raw')
claim('larger-regions', f'the shifted clean map lost little \\(medians of at most {R} points, against at least {R} on the other datasets\\), as changed regions are larger \\(higher J_8\\) or clean maps worse\\. On LEVIR-CD, EGY-BCD, and GVLM, the later-image loss thus mainly measures position',
      lambda: [('<=', max(shift_alone(OTHER))), ('>=', min(shift_alone(list(THREE)))), *holds(widths('levir')[1] < 60 and widths('sysu')[1] > 89 and min(widths(d)[0] for d in OTHER) > max(widths(d)[0] for d in THREE)), *holds(large_displacement() == list(THREE))],
      'q64_outline/widths.tsv (pixel counts of the test labels); counts/window_*, q57, raw; ' + e0)
claim('sysu-objects', f'for under half of the objects\\. Of these, {N}% to {N}% moved if sharper in the later image and {N}% to {N}% otherwise', lambda: [*outline_objects(), *holds(max(outline_clear()) < 50)], 'q64_outline/follow_sysu.npz (shifts of 8, 16, and 32 pixels; seven detectors)')
claim('rank-alike', f'ordered all comparable pairs alike \\({N} pairs are at least one point apart in both\\)', lambda: [('n', reversals()[2][1]), *holds(reversals()[2][0] == 0)], e0)
claim('rank-stronger', f"swapped fewer pairs: {N}% at eight pixels, {N}% at {N}, {N}% under CARGO's strongest warp, {N}% under NRCD's perspective, and {N}% under its rotation",
      lambda: [pc('T8'), pc('T16'), ('def', 16), pc('CARGO_3'), pc('RP'), pc('RR'), *holds(pc('T8') > pc('T16') > pc('CARGO_3') > pc('RP') > pc('RR'))], e0 + '; q59, raw; ' + q17)
claim('rank-among', f'the detectors other than the {W} swap among themselves too: at {N} pixels, {N} of {N} comparable pairs', lambda: (lambda s: [('n', int(s.sum())), ('def', 16), *(('n', v) for v in swaps('T16', 2, ~s))])(six_mask()), e0)
claim('rot-alike', f'{N} detectors that score {N} to {N} points against the rotated label all score {N} to {N} against the fixed one', lambda: (lambda x: [('n', len(x)), x[:, 2].min(), x[:, 2].max(), x[:, 1].min(), x[:, 1].max()])(old('levir')[1][0, :, 0]), q17)
claim('aligned-small', 'the aligned loss is small in the published tests \\(medians under one point\\)\\. It is a control, not a part of D: it exceeds D under perspective on SYSU-CD and GVLM, not on EGY-BCD and CLCD',
      lambda: (lambda d_: [*holds(max(med(list(joint('levir', w).values())) for w in ('PINF_8', 'CAD', 'CARGO_3', 'OD')) < .95), *holds(all(med(list(joint(d, 'RP', btc=False).values())) > d_(d) for d in ('sysu', 'gvlm'))),
                           *holds(all(med(list(joint(d, 'RP', btc=False).values())) < d_(d) for d in ('egy', 'clcd')))])(lambda d: med([x[0] - x[2] for x in old(d)[1][CO.index('RP'), :, 0]])), 'q65_coreg/counts, raw; q59, raw; ' + q17)
claim('bandon', f'the choice of image changed the losses of our {W} BAN detectors by under a point', lambda: [('n', len(e0a('bandon')[0])), *holds(abs(loss('bandon') - loss('bandon', side=1)).max() < 1 and e0a('bandon')[0] == ['ban:mit-b0', 'ban:mit-b2'])], e0)
claim('shift-metres', f'An eight-pixel shift is {N} m on LEVIR-CD, whose pixels are {R} m wide', lambda: [('def', 4), ('def', .5), *holds(8 * .5 == 4)], 'pixel size stated for LEVIR-CD')


class Page:
    """the page as the checker reads it: its rules were written for LaTeX, where a bare percent sign starts a comment"""
    def read_text(self, encoding='utf-8'): return PAGE.read_text(encoding=encoding).replace('%', r'\%')


if __name__ == '__main__':
    np.seterr(invalid='ignore', divide='ignore'); buf = io.StringIO()
    with contextlib.redirect_stdout(buf): bad = run(Page())
    t = '\n'.join(l for l in buf.getvalue().splitlines() if not l.startswith('earlier image under rotation')); print(t.replace(' claims, ', ' checks, '))
    sys.exit(1 if bad or 'no numeral without a claim' not in t else 0)
