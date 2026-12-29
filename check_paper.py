"""Recompute the numbers printed in the paper from the stored counts and compare them with the text.
usage: python -B check_paper.py paper/body.tex        (Python 3.10+, numpy; about 10 s, no GPU, no network)

One line per claim: status, id, printed values, recomputed values, source. Then every numeral that no claim covers, minus an allow-list with reasons.
Exit code 1 if a claim is not OK (MISMATCH, NOT FOUND, ERROR).
Rounding rule: a printed value with d decimals must be within half a unit of its last digit of the recomputed value (ties count as right).
"<=" marks bounds ("at most", "within", "up to"): right if the rounded bound holds and is not looser than one unit; "!" says that the unrounded value lies just outside.
Sources: raw = per-image counts; summary = stored table whose raw inputs are not in this package; external = text of another paper."""
import csv, json, os, re, sys, time, zlib
from functools import lru_cache
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent; D0 = H / 'data'; A = D0 / 'frame_audit'; WORK = D0 / 'nrcd_work'; ROOTS = [D0]
SIX = ['levir', 'egy', 'gvlm', 'clcd', 'jl1', 'sysu']; SEVEN = SIX + ['dsifn']; FOUR = ['levir', 'egy', 'clcd', 'sysu']
CO = ['RR', 'RP', 'OD', 'T:4', 'T:8', 'T:16', 'T:32']; SH, WA = CO[3:], CO[:3]; UCD = {'A2Net', 'BIT', 'ChangeFormer', 'DMINet', 'ICIFNet', 'RDPNet', 'SiamUDiff'}
med = lambda x: float(np.median(x)); RAWCHECK = set(); BODY = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None; REVIEW = Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else BODY and BODY.parent.parent


def find(rel):
    for r in ROOTS:
        if (r / rel).exists(): return r / rel
    raise FileNotFoundError(rel)


def tsv(p):
    with open(p, encoding='utf-8') as f: return list(csv.DictReader(f, delimiter='\t'))


def out(n): return tsv(D0 / 'frame_audit' / 'q56_blind' / 'out' / n)


# ---------------------------------------------------------------- scores from counts
def iou(a): a = np.asarray(a, float); s = a.sum(-1); return np.divide(100 * a[..., 0], s, out=np.zeros_like(s), where=s > 0)                    # (tp, fp, fn)


def j8(x):
    """(valid, |C|, |P|, |R|, |TR|, C&R, P&R, P&TR) -> clean, fixed label, moved label (IoU points)"""
    n, c, p, y, t, a, b, e = np.moveaxis(np.asarray(x, float), -1, 0); q = lambda i, u: np.divide(100 * i, u, out=np.zeros_like(i), where=u > 0)
    return np.stack([q(a, c + y - a), q(b, p + y - b), q(e, p + t - e)], -1)


def share(j):
    """recovered share from (clean, fixed, moved), nan where the loss is below three points"""
    L = j[..., 0] - j[..., 1]; ok = L >= 3 - 1e-9; return np.where(ok, (j[..., 2] - j[..., 1]) / np.where(ok, L, 1), np.nan)


def pairs(x, y, t=1.):
    """detector pairs at least t points apart in both x and y: (opposite order, all)"""
    i, j = np.triu_indices(len(x), 1); a, b = x[i] - x[j], y[i] - y[j]; k = (abs(a) >= t - 1e-9) & (abs(b) >= t - 1e-9); return int((k & (a * b < 0)).sum()), int(k.sum())


def tau(x, y): i, j = np.triu_indices(np.shape(x)[-1], 1); return (np.sign(x[..., i] - x[..., j]) * np.sign(y[..., i] - y[..., j])).mean(-1)


# ---------------------------------------------------------------- tile test (integer shifts of tiles): evidence/e0a (68 detectors, tiles, tp/fp/fn)
@lru_cache(None)
def e0a(d):
    with np.load(find(f'frame_audit/evidence/e0a/{d}.npz'), allow_pickle=False) as z: m, c0, c, g = z['models'].tolist(), z['c0'].astype(np.int64), z['c'].astype(np.int64), z['groups']
    if d == 'egy':
        with np.load(find('frame_audit/evidence/braw/egy.npz'), allow_pickle=False) as z: g = z['groups']                                       # 390 city blocks
    return m, c0, c, g


def loss(d, side=0, fill=1, lab=0, px=8, f=iou): m, c0, c, g = e0a(d); return f(c0.sum(1)) - f(c[:, :, (4, 8, 16).index(px), side, fill, lab].sum(1))   # side 0 later, 1 earlier; fill 0 zero, 1 crop, 2 reflect


@lru_cache(None)
def arms_ci(d, B=20000, chunk=2000):
    """median loss over detectors, later and earlier image moved, 95% interval; same units and seed as the run that made the printed table"""
    m, c0, c, g = e0a(d); u = np.unique(g, return_inverse=True)[1]; n = u.max() + 1; k = len(m)
    G = np.zeros((n, k, 2, 3)); np.add.at(G, u, np.moveaxis(c[:, :, 1, :, 1, 0], 1, 0)); G0 = np.zeros((n, k, 3)); np.add.at(G0, u, np.moveaxis(c0, 1, 0))
    rng = np.random.default_rng([4242, zlib.crc32(d.encode())]); o = []
    for _ in range(B // chunk):
        w = rng.multinomial(n, np.full(n, 1 / n), size=chunk).astype(np.float32); s = lambda a: (w @ a.reshape(n, -1).astype(np.float32)).reshape((chunk,) + a.shape[1:])
        o.append(np.median(iou(s(G0))[:, :, None] - iou(s(G)), 1))
    return np.percentile(np.concatenate(o), [2.5, 97.5], axis=0).T.tolist()


def table1(d):
    later, earlier, moved = loss(d), loss(d, side=1), loss(d, lab=1); s = share(np.stack([later * 0 + 100, 100 - later, 100 - moved], -1)); ok = np.isfinite(s); (a, b), (p, q) = arms_ci(d)
    w = rotation(d); c = iou(e0a(d)[1].sum(1)); return [('n', len(later)), med(c), c.min(), c.max(), med(later), a, b, med(earlier), p, q, med(moved), med(s[ok]) if ok.any() else None, ('n', int(ok.sum())), *w]


def rotation(d):
    """later/fixed and later/moved from the frozen counts; earlier/fixed from the stored per-detector table, checked against the raw counts of the UCD detectors"""
    x = old(d)[1][0, :, 0]; e = json.loads(find(f'analysis_20261211/e3/e3_{d}.json').read_text())['loss']; keep = [m for m in e if m not in ('drcw:levir', 'drcw:dsifn')]; s2 = [e[m]['RR']['S2'] for m in keep]
    assert len(keep) == len(x)
    for p in (WORK / 'results' / 'b1b3' / d).glob('*.npz'):
        if p.name.endswith('.preds.npz') or p.stem not in e: continue
        with np.load(p, allow_pickle=False) as z: s = [str(v) for v in z['slots']]; r = iou(z['counts'].astype(np.int64)[:, [str(v) for v in z['conditions']].index('RR')].sum(0)); assert abs(r[s.index('clean_V')] - r[s.index('P2_V')] - e[p.stem]['RR']['S2']) < (.02 if d == 'clcd' else 1e-6), p; RAWCHECK.add((d, p.stem))
    return med(x[:, 0] - x[:, 1]), med(s2), med(x[:, 0] - x[:, 2])


@lru_cache(None)
def levir_rank():
    m, c0, c, g = e0a('levir'); u = np.unique(g, return_inverse=True)[1]; n = u.max() + 1; G = np.zeros((n, len(m), 2, 2, 3)); np.add.at(G, u, np.moveaxis(c[:, :, 1, :, 1], 1, 0)); G0 = np.zeros((n, len(m), 3)); np.add.at(G0, u, np.moveaxis(c0, 1, 0))
    rng = np.random.default_rng([2026, 66]); w = np.stack([np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(2000)]).astype(float)                           # seed of two_tests.py
    s, s0 = np.tensordot(w, G, 1), iou(np.tensordot(w, G0, 1)); q = lambda v: np.quantile(v, (.025, .975)).tolist()
    clean = iou(c0.sum(1)); fixed, moved = loss('levir'), loss('levir', lab=1); return [float(tau(fixed, clean)), *q(tau(s0 - iou(s[:, :, 0, 0]), s0)), float(tau(moved, clean)), *q(tau(s0 - iou(s[:, :, 0, 1]), s0))]


def reversals(f=iou, t=1., drop=None):
    k = np.arange(21) != (-1 if drop is None else drop); a, b, c = (v[k] for v in (loss('levir', f=f), loss('levir', side=1, f=f), loss('levir', lab=1, f=f))); return pairs(a, b, t), pairs(a, c, t), pairs(b, c, t)


# ---------------------------------------------------------------- warp test: q17/frozen (72 detectors, truth / peers / self), newer panels
@lru_cache(None)
def old(d):
    with np.load(find(f'frame_audit/q17/frozen/{d}.npz'), allow_pickle=False) as z: assert z['conditions'].tolist() == CO; return z['models'].tolist(), j8(z['count'].sum(0, dtype=np.int64))    # [warp, detector, reference, (clean, fixed, moved)]


@lru_cache(None)
def newer(panel):
    r = {}
    if panel == 'nine':
        for d in ('levir', 'jl1', 'sysu'):
            with np.load(find(f'frame_audit/q45_recent/posthoc_bootstrap_20261220/counts/{d}.npz'), allow_pickle=False) as z: assert z['methods'].tolist() == ['truth', 'peers', 'self'] and z['conditions'].tolist() == CO; r[d] = (z['models'].tolist(), j8(z['count'].sum(0, dtype=np.int64)))
    else:
        for d in ('clcd', 'egy', 'gvlm', 'sysu'):
            with np.load(find(f'frame_audit/q53_recent2/reveal_b/{d}_btc_counts.npz'), allow_pickle=False) as t, np.load(find(f'frame_audit/q53_recent2/receipts/b_final/blind/{d}_btc_counts.npz'), allow_pickle=False) as b:
                assert t['conditions'].tolist() == b['conditions'].tolist() == CO and t['keys'].tolist() == b['keys'].tolist(); m = t['methods'].tolist() + b['methods'].tolist(); x = np.concatenate([t['counts'].sum(0), b['counts'].sum(0)], 1)
                r[d] = (['btc'], j8(x[:, [m.index(k) for k in ('truth', 'peers', 'self')]])[:, None])
    return r


@lru_cache(None)
def estimates(panel, warps):
    """answered / eligible, false / ineligible, dataset-mean MAE of the constant, the other detectors' median, the own clean map, the vote"""
    P = {d: old(d) for d in SEVEN} if panel == 'old' else newer(panel); n = [0] * 4; E = [{} for _ in range(4)]
    for d, (ms, x) in P.items():
        for c in (CO.index(w) for w in warps.split()):
            s = share(x[c]); pool = s if panel == 'old' else share(old(d)[1][c])
            for i in range(len(ms)):
                t, v, o = s[i]
                if not np.isfinite(t): n[3] += 1; n[2] += np.isfinite(v); continue
                n[1] += 1
                if not np.isfinite(v): continue
                n[0] += 1; q, a = (np.delete(pool, i, 0) if panel == 'old' else pool)[:, :2].T; q, a = q[np.isfinite(q)], a[np.isfinite(a)]
                for k, e in enumerate((.5, np.median(q) if len(q) else np.nan, o, v)):
                    if np.isfinite(e): E[k].setdefault(d, []).append(abs(e - t))
    return [('n', int(v)) for v in n] + [float(np.mean([np.mean(v) for v in e.values()])) for e in E]


SHIFTS, WARPS, ALL = ' '.join(SH), ' '.join(WA), ' '.join(CO)


def recovered():
    m, x = old('levir'); x = x[CO.index('T:8'), :, 0]; s = share(x); i = m.index('drc:levir'); o = np.delete(s, i); return [('n', int((o > s[i]).sum())), ('n', len(m)), o.min(), o.max(), s[i], x[i, 0] - x[i, 2], x[i, 0] - x[i, 1]]


# ---------------------------------------------------------------- displaced clean maps: counts/main_*.npz (27 UCD detectors), out/*.tsv for the published warps
@lru_cache(None)
def main(d):
    with np.load(D0 / 'frame_audit' / 'q56_blind' / 'counts' / f'main_{d}.npz', allow_pickle=False) as z:
        j = lambda v: 100. * v[..., 0] / v[..., 1]; r = dict(zip([str(k) for k in z['keys']], np.moveaxis(j(z['counts'].sum(2)), -1, 0))); r['P2_Y'] = j(z['earlier'].sum(2)); return z['models'].tolist(), [str(c) for c in z['conditions']], r


def mc(d, key, c): m, co, r = main(d); return r[key][:, co.index(c)]
def kept(d, c): return mc(d, 'TC_Y', c) / mc(d, 'C_Y', c)


def bound_known():
    """cells of the registered prediction v <= r + 0.05: published warps without CARGO, plus CARGO with the corrected scoring region (worst seed)"""
    f = lambda r: float(r['visible']) - float(r['retained']) <= .05 + 1e-9; big = lambda r: r['model'] != 'LABEL' and float(r['drop_moved']) >= 3
    a = [r for r in out('published.tsv') if r['region'] == 'valid' and big(r) and not r['setting'].startswith('CARGO') and r['setting'] not in ('NRCD_rotation', 'NRCD_perspective')]; k = [r for r in out('cargo_region.tsv') if big(r)]
    return sum(map(f, a)) + min(sum(f(r) for r in k if r['seed'] == s) for s in {r['seed'] for r in k})


def lowest(): return max(float(r['retained']) - float(r['visible']) for r in out('published.tsv') if r['region'] == 'valid' and r['damage'] == 'false_alarm' and r['model'] != 'LABEL' and float(r['drop_moved']) >= 3)


def btc(d, c): return newer('btc')[d][1][CO.index(c), 0, 0]
def bit(d, c, *k): i = main(d)[0].index('BIT'); return [float(mc(d, q, c)[i]) for q in k]


# ---------------------------------------------------------------- other experiments


def retrained():
    t = find('analysis_20261211/j2/summary_all.txt').read_text(); g = lambda m, a: float(np.mean([float(x) for x in re.findall(rf'## {m}_{a}_s\d+\n.*\n.*?T:8 ([\d.]+)', t)])); return [g('BIT', 'N'), g('BIT', 'A'), g('A2Net', 'N'), g('A2Net', 'A')]


def minenet():
    f = a = 0
    for r in tsv(find('frame_audit/gpu/observed/g1/record/results/scores.tsv')):
        if (r['method'], r['group']) != ('vote', 'shift'): continue
        v = {k: int(r[k]) for k in ('n', 'c', 'p', 'z', 'tz', 'cz', 'pz', 'ptz', 'y', 'ty', 'cy', 'py', 'pty')}; t, z = (share(j8([v[k] for k in ('n', 'c', 'p', *ks)])) for ks in (('y', 'ty', 'cy', 'py', 'pty'), ('z', 'tz', 'cz', 'pz', 'ptz'))); a += np.isfinite(z); f += np.isfinite(z) and not np.isfinite(t)
    return [('n', int(f)), ('n', int(a)), ('def', 15)]


def spacenet():
    with np.load(find('frame_audit/q44_scene/cloud_1219/receipts/sn7_verified04/counts.npz'), allow_pickle=False) as z: d = z['domains'].tolist().index('local') if 'local' in z['domains'].tolist() else 1; c = [CO.index(k) for k in SH]; t = j8(z['truth'].sum(0)[d]); s = share(t[c]); v = share(j8(z['proxy'].sum(0)[d, d][c][:, :, 0]))
    k = np.isfinite(s) & np.isfinite(v); return [('<=', float(t[..., 0].max())), float(abs(v - s)[k].mean()), ('def', .5), float(abs(.5 - s)[k].mean())]


def external():
    r = []
    for d in ('whu', 'fot'):
        with np.load(find(f'frame_audit/q36/receipts/{d}/blind.npz')) as b, np.load(find(f'frame_audit/q36/receipts/{d}/truth.npz')) as t:
            g = lambda a: share((lambda q: q[..., [2, 0, 1]])(100. * a[..., 0] / np.maximum(a[..., 1], 1))); T, V = g(t['count'].astype(np.int64).sum(0)[:, :, 0]), g(b['count'].astype(np.int64).sum(0)[:, :, 3]); c = t['clean'].sum(1); k = np.isfinite(T) & np.isfinite(V)
        r.append((float((100. * c[:, 0] / c[:, 1]).max()), float(abs(V - T)[k].mean()), float(abs(.5 - T)[k].mean())))
    return [('<=', r[0][0]), ('<=', r[1][0]), r[0][1], r[1][1], r[0][2], r[1][2]]


@lru_cache(None)
def cargo():
    q = json.loads((D0 / 'cargo_quoted.json').read_text(encoding='utf-8')); return {k: tuple(v) if k != 'warp' and isinstance(v, list) else v for k, v in q.items() if k != 'source'}      # quoted, not recomputed


def offs():
    """distance from the published IoU of the Open-CD models that miss it by more than two points (registered rule)"""
    d = [abs(float(r['ours']) - float(r['published'])) for r in tsv(D0 / 'opencd_reproduction.tsv')]; d = [x for x in d if x > 2]; assert len(d) == 4; return [min(d), max(d)]


@lru_cache(None)
def split6(d, c):
    """warp test, every detector of Table I: clean score, moved clean map, later image warped with the label fixed and with the label moved"""
    r = {m: v for m, *v in zip(main(d)[0], *(mc(d, k, c).tolist() for k in ('C_Y', 'TC_Y', 'P_Y', 'P_TY')))} if d in FOUR else {}
    r.update({k[1]: [v[0], v[4], v[1], v[3]] for k, v in q57().items() if k[0] == d and k[2] == c}); return r


def parts(d, c): a = np.array(list(split6(d, c).values())); return [float(x.mean()) for x in (a[:, 0] - a[:, 1], a[:, 1] - a[:, 2], a[:, 0] - a[:, 3], a[:, 0] - a[:, 2])] + [len(a)]      # means: displacement, shown damage, damage, loss

# ---------------------------------------------------------------- added for draft v7
def taub(x, y):
    i, j = np.triu_indices(len(x), 1); a, b = np.sign(np.subtract(x[i], x[j])), np.sign(np.subtract(y[i], y[j])); return float((a * b).sum() / np.sqrt((a != 0).sum() * (b != 0).sum()))


UNREPRODUCED = r'fc_ef|fc_siam_conc|fc_siam_diff|stanet'


def six_and_eleven():
    """LEVIR-CD, cropped eight-pixel shift: every pair reversed between the later image (fixed label) and either test without displacement includes one of the six detectors with the largest earlier-image loss; their ranges, and those of the detectors with a clean score of at least 80"""
    a, b, m, c = loss('levir'), loss('levir', side=1), loss('levir', lab=1), iou(e0a('levir')[1].sum(1)); six = np.zeros(len(a), bool); six[np.argsort(-b)[:6]] = True; i, j = np.triu_indices(len(a), 1); top = c >= 80; ok = not (six & top).any()
    for x in (b, m): r = (abs(a[i] - a[j]) >= 1 - 1e-9) & (abs(x[i] - x[j]) >= 1 - 1e-9) & ((a[i] - a[j]) * (x[i] - x[j]) < 0); ok &= bool((six[i] | six[j])[r].all())
    return [('n', 6 if ok else -1), b[six].min(), b[six].max(), c[six].min(), c[six].max(), a[six].min(), a[six].max(), ('n', int(top.sum())), ('def', 80), a[top].min(), a[top].max(), ('<=', b[top].max())]


def crop8():
    """the vote on the cropped eight-pixel shift (registered as Q8): answered, false, MAE of the constant, the other detectors, the own map, the vote"""
    j = json.loads(find('frame_audit/q8/observed/decision.json').read_text())['primary']; E = {}
    for d in ('clcd', 'egy', 'gvlm', 'jl1', 'levir', 'sysu', 'dsifn'):
        t = {v['model']: v['counts'] for v in json.loads(find(f'frame_audit/q8/truth/{d}.json').read_text()) if v['side'] == 'post' and v['method'] == 'truth'}; S = {k: float(share(j8(c))) for k, c in t.items()}
        for v in json.loads(find(f'frame_audit/q8/sealed/{d}.json').read_text()):
            if v['side'] != 'post' or v['method'] != 'peers' or v['share'] is None or not np.isfinite(S[v['model']]): continue
            o = [x for k, x in S.items() if k != v['model'] and np.isfinite(x)]
            if len(o): E.setdefault(d, []).append(abs(np.median(o) - S[v['model']]))
    return [('n', j['answers']), ('n', j['targets']), ('n', j['false_accept']), ('n', j['N'] - j['targets']), j['null_mae'], float(np.mean([np.mean(v) for v in E.values()])), j['own_mae'], j['mae']]


def blind2(name):
    """the two blind tests that failed, in the format of the estimate table, all seven warps"""
    if name == 'MineNetCD':
        Q = {}
        for q in tsv(find('frame_audit/gpu/observed/g1/record/results/scores.tsv')): Q.setdefault((q['condition'], q['model']), {})[q['method']] = q
        m = sorted({k[1] for k in Q}); t, v, o = (np.full((7, len(m)), np.nan) for _ in range(3))
        for (c, k), q in Q.items():
            i, l = CO.index(c), m.index(k)
            if q['vote']['target'] == 'True': t[i, l] = float(q['vote']['truth'])
            if q['vote']['status'] in ('answered', 'false_accept'): v[i, l] = float(q['vote']['share'])
            if q['self']['share']: o[i, l] = float(q['self']['share'])
    else:
        with np.load(find('frame_audit/q44_scene/cloud_1219/receipts/sn7_verified04/counts.npz'), allow_pickle=False) as z: t = share(j8(z['truth'].sum(0)[1])); p = share(j8(z['proxy'].sum(0)[1, 1])); v, o = p[:, :, 0], p[:, :, 1]
    e, a = np.isfinite(t), np.isfinite(v); k = e & a; n = np.full(t.shape, np.nan)
    for i, l in np.ndindex(*t.shape):
        q = np.delete(t[i], l); q = q[np.isfinite(q)]
        if len(q): n[i, l] = np.median(q)
    mae = lambda x: float(np.nanmean(abs(x - t)[k])) if np.isfinite(x[k]).any() else None; return [('n', int(k.sum())), ('n', int(e.sum())), ('n', int((a & ~e).sum())), ('n', int((~e).sum())), mae(np.full(t.shape, .5)), mae(n), mae(o), mae(v)]


def coreg(ucd): return (lambda q: (len(q), med([v['coreg'] for v in q]), med([v['L3'] for v in q])))([v for v in json.loads(find('results_final/l7_table.json').read_text()) if v['ds'] == 'levir' and v['cond'] == 'RR' and (v['model'] in UCD) == ucd])
def carried(): r = [q for f in ('Q36_shares.tsv', 'Q37_shares.tsv') for q in tsv(find(f'frame_audit/q36/observed/{f}'))]; return [('n', sum(int(q['extra']) for q in r)), ('n', sum(int(q['valid']) + int(q['extra']) for q in r)), ('n', len(r))]


R = r'(\d+(?:\.\d+)?)'; N = r'(\d+)'; W = r'(\w+)'; CELLS = ' & '.join([R] * 4); T3 = f' & {N}/{N} & {N}/{N} & {CELLS}'; STAR = r'(?:\^\*)?'
# ---------------------------------------------------------------- v8 (Q60): intervals, other datasets, named pair, tolerance, planted damage, external tables
@lru_cache(None)
def interval66(draws=2000, seed=20261224):
    """reversed fraction on LEVIR-CD at eight pixels: 95% intervals from resampling images, then detectors (review_ext.py, item f: same seed, same order of draws)"""
    m, c0, c, g = e0a('levir'); gid = np.unique(g, return_inverse=True)[1]; G = gid.max() + 1; rng = np.random.default_rng(seed); later, earlier = c[:, :, 1, 0, 1, 0], c[:, :, 1, 1, 1, 0]
    def frac(c0s, cl, ce, w=None):
        a, b = iou(c0s) - iou(cl), iou(c0s) - iou(ce); i, j = np.triu_indices(len(a), 1); da, db = a[i] - a[j], b[i] - b[j]; k = (abs(da) >= 1 - 1e-9) & (abs(db) >= 1 - 1e-9); ww = np.ones(len(i)) if w is None else w[i] * w[j]; return (ww * (k & (da * db < 0))).sum(), (ww * k).sum()
    onehot = np.zeros((G, len(gid))); onehot[gid, np.arange(len(gid))] = 1; r, q = [], []
    for _ in range(draws): w = rng.multinomial(G, np.ones(G) / G) @ onehot; x = frac(np.tensordot(c0, w, (1, 0)), np.tensordot(later, w, (1, 0)), np.tensordot(earlier, w, (1, 0))); r.append(x[0] / x[1])
    for _ in range(draws):
        w = rng.multinomial(len(m), np.ones(len(m)) / len(m)).astype(float); x = frac(c0.sum(1), later.sum(1), earlier.sum(1), w)
        if x[1] > 0: q.append(x[0] / x[1])
    return [100 * float(np.percentile(r, v)) for v in (2.5, 97.5)] + [100 * float(np.percentile(q, v)) for v in (2.5, 97.5)]


def after_shift():
    """LEVIR-CD, eight pixels, cropped borders: pairs ordered differently by the score after the later- and the earlier-image shift, and Kendall tau of the former with the clean score"""
    c = iou(e0a('levir')[1].sum(1)); a, b = c - loss('levir'), c - loss('levir', side=1); return [*(('n', v) for v in pairs(a, b)), float(tau(a, c))]


PINF = ((84.96, .6328), (87.65, .6494), (89.56, .7248))                                                                                               # LEVIR-CD validation images: clean IoU, F1 at eight pixels on both axes, three models
def pinf(): v = [c - 100 * f / (2 - f) for c, f in PINF]; return [min(v), max(v)]
def same_shift():
    """every detector is scored against the same label pixels in every tile, so all of them saw the same shifts"""
    for d in SIX:
        c = e0a(d)[2]; area = c[:, :, :, 0, 1, 0, 0] + c[:, :, :, 0, 1, 0, 2]; mov = c[:, :, :, 0, 1, 1, 0] + c[:, :, :, 0, 1, 1, 2]
        if not ((area == area[:1]).all() and (mov == mov[:1]).all()): return False
    return True
DPP = {'levir': ((82.21, 65.10), (83.76, 68.72), (85.21, 69.40)), 'sysu': ((69.35, 53.73), (70.42, 56.23), (72.38, 56.67))}                            # IoU at 0 and 8 pixels, three detectors
def dpp(d): v = [a - b for a, b in DPP[d]]; return [min(v), max(v)]


# ---------------------------------------------------------------- runs of 2026-12-24: q57 (intact maps), q59/q59b (published tests), q61 (LEVIR-CD+); counts are (intersection, union) per image
iu2 = lambda a: 100 * np.asarray(a, float)[..., 0] / np.asarray(a, float)[..., 1]


@lru_cache(None)
def q59(d, setting):
    """clean, later image warped, earlier image warped, later image warped with the label, warped clean map; valid pixels, one value per detector"""
    r = []
    for p in sorted((A / 'q59_published_tests' / 'counts' / d).glob('*.npz')):
        with np.load(p, allow_pickle=False) as z: k = z['keys'].tolist(); a = z['counts'][z['conditions'].tolist().index(setting), z['regions'].tolist().index('valid')].sum(0); r.append([iu2(a[k.index(x)]) for x in ('C_Y', 'P_Y', 'P2_Y', 'P_TY', 'TC_Y')])
    return np.array(r).T


@lru_cache(None)
def q61(px):
    with np.load(A / 'q61_levir_plus' / 'counts' / 'main_levirplus.npz', allow_pickle=False) as z: k = z['keys'].tolist(); q = z['conditions'].tolist().index(f'T:{px}'); a = z['counts'][:, q].sum(1); return np.stack([iu2(a[:, k.index('C_Y')]), iu2(a[:, k.index('P_Y')]), iu2(z['earlier'][:, q].sum(1)), iu2(a[:, k.index('P_TY')])]), len(z['names'])


@lru_cache(None)
def q57():
    """(dataset, detector, warp) -> clean, later image warped, earlier, later with label, warped clean map, clean score the warped map comes from (tile test: the 256 tile)"""
    r = {}
    for p in sorted((A / 'q57_warped_clean' / 'counts').glob('*.npz')):
        with np.load(p, allow_pickle=False) as z:
            k = z['keys'].tolist(); a = z['counts'].sum(1)
            for q, c in enumerate(z['conditions'].tolist()):
                if a[q, 0, 1]: v = {x: float(iu2(a[q, k.index(x)])) for x in ('C_Y', 'P_Y', 'P2_Y', 'P_TY', 'TC_Y', 'C256_Y') if a[q, k.index(x), 1]}; r[str(z['ds']), str(z['model']), c] = (v['C_Y'], v['P_Y'], v['P2_Y'], v['P_TY'], v['TC_Y'], v['C256_Y'] if c.startswith('crop') else v['C_Y'])
    return r


@lru_cache(None)
def table3():
    """median r over all detectors of Table I with a stored clean map: shift of the warp test from the raw counts, the rest from out/table2_all.tsv; NRCD's rotation and perspective are checked against the raw counts"""
    T = out('table2_all.tsv'); g = lambda d, k: [100 * float(r['warped_i']) / float(r['warped_u']) / (100 * float(r['clean_i']) / float(r['clean_u'])) for r in T if (r['dataset'], r['setting']) == (d, k)]
    raw = lambda d, c: [v[4] / v[5] for k, v in q57().items() if k[0] == d and k[2] == c] + (list(kept(d, c)) if d in FOUR else [])
    for d in SIX:
        for k, c in (('NRCD_rotation', 'RR'), ('NRCD_perspective', 'RP')): a, b = sorted(g(d, k)), sorted(raw(d, c)); assert len(a) == len(b) == len(old(d)[0]) and max(abs(np.subtract(a, b))) < 1e-4, (d, k)   # perspective: up to 45 border pixels round differently on the two machines (r changes by 5e-5 at most)
    t = {'8': [med(raw(d, 'T:8')) for d in SIX]}
    for n, k in (('NRCD', 'NRCD_rotation'), ('RP', 'NRCD_perspective'), ('OD', 'NRCD_distortion'), ('CAD', 'CAD'), ('PINF', 'PINF_8')): t[n] = [med(g(d, k)) for d in SIX]
    t['CARGO'] = [float(np.mean([med(g('levir', f'CARGO_3#{q}')) for q in range(5)]))]; return t


def bound57():
    q = [((v[4] - v[1]) / (v[0] - v[3]), v[4] / v[5]) for v in q57().values() if v[0] - v[3] >= 3]; return [('n', sum(v <= r + .05 for v, r in q)), ('n', len(q)), ('n', len({k[:2] for k in q57()}))]
def bound59():
    n = [0, 0]
    for k in ('CARGO_3', 'CAD', 'PINF_8'): c, p, e, m, t = q59('levir', k); D = c - m; b = D >= 3; n[0] += int(((t - p)[b] / D[b] <= (t / c)[b] + .05).sum()); n[1] += int(b.sum())
    return ('n', n[0] if n[0] == n[1] else -1)
def holds(ok): assert ok; return []
def quiet(): return [pairs(loss(d, px=p), loss(d, side=1, px=p)) for p in (8, 16) for d in ('clcd', 'jl1', 'sysu')]                             # order reversals on the three datasets with small losses


def hits():
    """planted false alarms under rotation: with the pixels that hit a label left out, every case lies in the range"""
    q = [[float(r[k]) for k in ('retained', 'visible_all', 'visible_free')] for r in out('false_alarm_split.tsv')]; assert len(q) == 27 and abs(max(r - v for r, v, _ in q) - lowest()) < 1e-3
    return all(r * (1 + r) / 2 - 1e-3 <= f <= r + 1e-3 for r, _, f in q)


def sn7_levir():
    """LEVIR-CD detectors on SpaceNet 7 (same receipt as the blind test): false answers, answers"""
    with np.load(find('frame_audit/q44_scene/cloud_1219/receipts/sn7_verified04/counts.npz'), allow_pickle=False) as z: d = z['domains'].tolist().index('LEVIR'); t = share(j8(z['truth'].sum(0)[d])); v = share(j8(z['proxy'].sum(0)[d, d])[:, :, 0])
    a = np.isfinite(v); return int((a & ~np.isfinite(t)).sum()), int(a.sum())


def gap(px): return [abs(loss(d, px=px) - loss(d, side=1, px=px)).max() for d in ('clcd', 'jl1', 'sysu')]                                                 # largest change of a loss by the choice of image


# ---------------------------------------------------------------- functions added for v17: loss order against the damage, all published warps, which image shows the object, agreement with the vote
def e3_levir(q):
    """warp test, NRCD's rotation (RR) or perspective (RP), whole LEVIR-CD images, the 21 detectors of Table I: clean score, later image warped, earlier image warped, later image warped with the label. The first, second, and fourth agree with the raw counts of q17/frozen"""
    d = json.loads(find('analysis_20261211/e3/e3_levir.json').read_text(encoding='utf-8')); m = e0a('levir')[0]; c = np.array([d['clean'][k][q]['S1'] for k in m]); x = np.stack([c] + [c - np.array([d['loss'][k][q][s] for k in m]) for s in ('S1', 'S2', 'S3')])
    o, y = old('levir'); y = y[CO.index(q), [o.index(k) for k in m], 0]; assert abs(x[[0, 1, 3]].T - y).max() < 1e-6, abs(x[[0, 1, 3]].T - y).max(); return x


@lru_cache(None)
def rank_tests():
    """every row of Table II: clean score, later image, earlier image, later image with label; all for the same 21 detectors, in the order of e0a (q59, q61: checked by the clean score)"""
    c = iou(e0a('levir')[1].sum(1)); t = {f'T{p}': np.stack([c, c - loss('levir', px=p), c - loss('levir', side=1, px=p), c - loss('levir', lab=1, px=p)]) for p in (4, 8, 16)}
    f = []
    for p in sorted((A / 'q59_published_tests' / 'counts' / 'levir').glob('*.npz')):
        with np.load(p, allow_pickle=False) as z: f += [str(k) for k in z['models']]
    m = [str(k) for k in e0a('levir')[0]]; assert sorted(m) == sorted(f), 'names of q59'; o = [f.index(k) for k in m]
    for k in ('PINF_8', 'CAD', 'CARGO_3'): t[k] = q59('levir', k)[:4, o]
    with np.load(A / 'q61_levir_plus' / 'counts' / 'main_levirplus.npz', allow_pickle=False) as z: n = [str(k) for k in z['models']]
    t['OD'], t['RP'], t['RR'] = od_levir(), e3_levir('RP'), e3_levir('RR'); t['plus'] = q61(8)[0][:, [n.index(k) for k in e0a('levir')[0]]]; return t


def swaps(k, against, keep=None):
    """(swapped, compared) pairs of test k: loss with the later image and fixed label against the earlier image (2) or against the damage (3)"""
    x = rank_tests()[k]; x = x if keep is None else x[:, keep]; return pairs(x[0] - x[1], x[0] - x[against])


WARPS6 = ('PINF_8', 'CAD', 'CARGO_3', 'OD', 'RP', 'RR')
def against_damage(): v = [100 * np.divide(*swaps(k, 3)) for k in WARPS6]; return [min(v), max(v)]
def six_mask(): b = loss('levir', side=1); s = np.zeros(len(b), bool); s[np.argsort(-b)[:6]] = True; return s
def best(): return iou(e0a('levir')[1].sum(1)) >= 80


def outline_objects():
    """SYSU-CD, shifts of 8, 16, and 32 pixels, seven detectors: percent of the objects whose output clearly moved or stayed that moved; outline sharper in the later image, in the earlier image (smallest and largest of the 21 cases)"""
    with np.load(A / 'q64_outline' / 'follow_sysu.npz', allow_pickle=False) as z: X, n, s = z['data'].astype(float), len(z['models']), z['shifts'].tolist()
    assert s == ['T:8', 'T:16', 'T:32'] and n == 7; r = [[], []]
    for q in range(3):
        for j in range(n):
            c, a, b = X[:, 5 + 5 * j:8 + 5 * j].T; k = (X[:, 0] == q) & (c > .5); m, t = k & (b - a > .5), k & (abs(b - a) > .5)
            for i, h in enumerate((X[:, 2] > 0, X[:, 2] < 0)): r[i].append(100 * m[h].sum() / t[h].sum())
    return [min(r[0]), max(r[0]), min(r[1]), max(r[1])]


# ---------------------------------------------------------------- functions added for v17, second part: prediction from the clean map, label geometry, real offsets, external tables
@lru_cache(None)
def predicted(px=8):
    """tile test: (dataset, detector) -> clean IoU, loss with the later and with the earlier image shifted, loss with the label moved, loss of the displaced clean map (no shifted input); counts/window_*.npz for the UCD models, q57 for the others"""
    r = {}
    for d in FOUR:
        with np.load(D0 / 'frame_audit' / 'q56_blind' / 'counts' / f'window_{d}.npz', allow_pickle=False) as z:
            k = [str(x) for x in z['keys']]; a = z['counts'][:, z['px'].tolist().index(px)].astype(np.int64).sum(1); s = {x: iu2(a[:, k.index(x)]) for x in k}
            for i, m in enumerate(z['models']): v = {x: float(s[x][i]) for x in k}; r[d, str(m)] = (v['C_Y'], v['C_Y'] - v['P_Y'], v['C_Y'] - v['P2_Y'], v['C_Y'] - v['P_TY'], v['C256_Y'] - v['TC_Y'])
    r.update({k[:2]: (v[0], v[0] - v[1], v[0] - v[2], v[0] - v[3], v[5] - v[4]) for k, v in q57().items() if k[2] == f'crop:{px}' and k[0] in SIX}); assert len(r) == count(SIX)
    assert max(max(abs(v[1] - loss(d, px=px)[(i := e0a(d)[0].index(m))]), abs(v[2] - loss(d, side=1, px=px)[i]), abs(v[3] - loss(d, lab=1, px=px)[i])) for (d, m), v in r.items()) < .02; return r


THREE = ('levir', 'egy', 'gvlm')
def off_line(first): return [abs(v[1] - v[4]) for (d, _), v in predicted().items() if (d in THREE) == first]                                            # |measured - predicted| loss, points
def widths(d): r, = [r for r in tsv(A / 'q64_outline' / 'widths.tsv') if r['dataset'] == d]; return [2 * int(r['changed']) / int(r['runs_xy']), 100 * int(r['inter8']) / int(r['union8'])]      # mean run (rows and columns together), J_8
def r_warp(d, c): return med([v[1] / v[0] for v in split6(d, c).values()])
def table1b(d): t = table1(d); return [t[0], *widths(d), *t[1:13], r_warp(d, 'RR'), *t[13:]]
def row2(k):
    """a row of Table II: r (median of 23 detectors, warp test), median losses, swapped percent and compared pairs against the earlier image and against the damage"""
    x = rank_tests()[k]; L = x[0] - x[1:]; e = np.isfinite(L[1]).all(); pc = lambda q: [100 * q[0] / q[1], ('n', q[1])]
    q = None if k == 'plus' else r_warp('levir', 'T:' + k[1:]) if k[0] == 'T' else table3()[{'PINF_8': 'PINF', 'CARGO_3': 'CARGO', 'RR': 'NRCD'}.get(k, k)][0]; return [q, med(L[0]), med(L[1]) if e else None, med(L[2]), *(pc(swaps(k, 2)) if e else [None]), *pc(swaps(k, 3))]


def fig2():
    """largest difference between the figure data files and the counts, points; and what the headings of Fig. 2 say"""
    D = H / 'figs' / 'data'; f = float; e = [0.]; P = tsv(D / 'predicted.tsv'); assert len(P) == 67
    for r in P: e += [abs(f(r[k]) - v) for k, v in zip(('clean', 'later', 'earlier', 'later_label_moved', 'displaced_clean_map'), predicted()[r['dataset'], r['model']])]
    R = tsv(D / 'split.tsv'); assert len(R) == 3 * sum(len(split6(d, 'RR')) for d in SIX) == 207
    for r in R: e += [abs(f(r[k]) - x) for k, x in zip(('clean', 'warped_clean', 'fixed', 'moved'), split6(r['dataset'], r['cond'])[r['model']])]
    assert loss('levir')[best()].min() > loss('levir')[~best()].max() and best().sum() == 11 and hides_most(); return [('0.00', max(e))]


def hides_most(): return all(parts(d, 'RR')[1] < .5 * parts(d, 'RR')[2] for d in SIX)                                                                    # rotation: of the mean damage, less than half is shown, on every dataset


def cargo_iou():
    """losses of CARGO's detector on LEVIR-CD, F1 converted to IoU: later image, earlier image"""
    j = lambda F: 100 * F / (200 - F); c = cargo(); a, b = c['levir']; return [j(a) - j(b), j(a) - j(c['earlier'])]


@lru_cache(None)
def outline_clear():
    """SYSU-CD, the 21 cases of outline_objects: percent of the detected objects whose output clearly moved or stayed (smallest, largest)"""
    with np.load(A / 'q64_outline' / 'follow_sysu.npz', allow_pickle=False) as z: X = z['data'].astype(float)
    o = []
    for q in range(3):
        for j in range(7): c, a, b = X[:, 5 + 5 * j:8 + 5 * j].T; k = (X[:, 0] == q) & (c > .5); o.append(100 * (k & (abs(b - a) > .5)).sum() / k.sum())
    return [min(o), max(o)]


def label_layers():
    """S2Looking, 1000 test pairs (pilot_20261208/s2looking_full.json): percent of the pairs in which the integer shift that best aligns a label outline with the image edges is at most two pixels on each axis; own image (label 2, label 1), other image (label 2, label 1)"""
    R = json.loads(find('pilot_20261208/s2looking_full.json').read_text(encoding='utf-8'))['rows']; g = lambda k: (lambda v: 100 * np.mean([max(abs(x[0]), abs(x[1])) <= 2 for x in v]))([r[k] for r in R if r.get(k)])
    return [float(g(k)) for k in ('label2->Image2', 'label1->Image1', 'label2->Image1', 'label1->Image2')]


@lru_cache(None)
def real_offsets():
    """S2Looking, pairs with an estimated offset of one to eight pixels, three detectors: official score minus the score with the label moved by the estimated offset (to image 1, to image 2), and the same after turning the offset by 90, 180, and 270 degrees"""
    with np.load(find('frame_audit/gpu/observed/g2/counts/counts.npz'), allow_pickle=False) as z: main_, a = z['main'], z['counts'][z['main']].sum(0)
    with np.load(find('frame_audit/q11/result/frozen/counts.npz'), allow_pickle=False) as z: b = z['counts'][main_].sum(0)
    s = np.stack([iou(x) for x in (*a, b)]); drop = s[:, :1] - s[:, 1:]; to, turned = drop[:, :2], drop[:, 2:].reshape(3, 3, 2).mean(1); assert abs(to - turned).max() < .2 and to.min() > 0; return ('n', int(main_.sum())), ('n', len(s)), float(to.min()), float(to.max())


@lru_cache(None)
def shuffled(draws=5000, seed=2026):
    """Kendall tau of loss and clean IoU on LEVIR-CD (eight pixels) if the relative losses are dealt out to the detectors at random, mean over the draws"""
    c = iou(e0a('levir')[1].sum(1)); q = loss('levir') / c; g = np.random.default_rng(seed); return float(np.mean([taub(c * g.permutation(q), c) for _ in range(draws)]))


def peers(): n = [len(old(d)[0]) - 1 for d in SEVEN] + [len(old(d)[0]) for d in newer('nine')]; return [('n', min(n)), ('n', max(n))]


def sn7_models():
    with np.load(find('frame_audit/q44_scene/cloud_1219/receipts/sn7_verified04/counts.npz'), allow_pickle=False) as z: return z['truth'].sum(0)[1].shape[1]


def shift_alone(ds): return [med([v[4] for (d, _), v in predicted().items() if d == q]) for q in ds]                                              # median loss of the clean map shifted by eight pixels, per dataset
def others16(): p = [pairs(loss(d, px=16), loss(d, side=1, px=16)) for d in SIX if d != 'levir']; return [sum(q[0] for q in p), sum(q[1] for q in p)]     # order reversals at 16 pixels outside LEVIR-CD


def ucd_off():
    """largest distance of the 35 UCD models from the IoU published in the framework's README: whole tiles for the 27 with stored whole-tile counts; the other eight without the pixels that a 4-pixel shift exposes"""
    g = []
    for r in tsv(find('frame_audit/q56_blind/ucd_published.tsv')):
        p = WORK / 'results' / 'b1b3' / r['dataset'] / (r['detector'] + '.npz')
        if p.exists():
            with np.load(p, allow_pickle=False) as z: j = iou(z['counts'][:, 0, [str(v) for v in z['slots']].index('clean_full')].astype(np.int64).sum(0))
        else: m, x = old(r['dataset']); j = x[CO.index('T:4'), m.index(r['detector']), 0, 0]
        g.append((abs(float(j) - float(r['published'])), p.exists()))
    assert len(g) == 35 and sum(b for _, b in g) == 27 and max(v for v, b in g if b) < .1; return [('<=', max(v for v, _ in g))]


def cites16(m):
    """the studies counted in the introduction, from cites16.tsv (one row per study: image warped, label, where we read it); the reference keys in the sentence must be those of the table"""
    T = tsv(find('frame_audit/q56_blind/cites16.tsv')); g = lambda c, v: {r['key'] for r in T if r[c] == v}; keys = lambda x: set(x.replace(' ', '').split(',')); w = {v: g('image_warped', v) for v in ('later', 'earlier', 'either', 'unsaid')}; l = {v: g('label', v) for v in ('fixed', 'moved', 'unsaid')}
    assert sum(map(len, w.values())) == sum(map(len, l.values())) == len({r['key'] for r in T}) == len(T)
    assert [keys(m[k]) for k in (3, 4, 5, 6, 9)] == [w['later'], w['earlier'], w['either'], w['unsaid'], l['moved']], 'reference keys differ from cites16.tsv'
    return [(m[k], ('n', n)) for k, n in ((1, len(T)), (2, len(w['later'])), (7, len(l['fixed'])), (8, len(l['moved'])), (10, len(l['unsaid'])))]


def outline_three():
    """percent of the changed area whose outline is sharper in the later image, for three ways of normalizing the gradient; rows: LEVIR-CD, EGY-BCD, GVLM, CLCD, SYSU-CD"""
    with np.load(A / 'q64_outline' / 'regions.npz', allow_pickle=False) as z:
        assert z['columns'].tolist() == ['area', 'box', 'plain', 'ring']; return [[100 * x[x[:, k] > 0, 0].sum() / x[np.isfinite(x[:, k]), 0].sum() for k in (1, 2, 3)] for x in (z[d] for d in ('levir', 'egy', 'gvlm', 'clcd', 'sysu'))]


def s2l_pairs():
    """S2Looking, 1000 test pairs: those with an estimated offset, those with one of one to eight pixels"""
    f = [float(np.hypot(*r['flow'])) for r in json.loads(find('pilot_20261208/s2looking_full.json').read_text(encoding='utf-8'))['rows'] if r.get('flow')]; return ('n', sum(1 <= v <= 8 for v in f)), ('n', len(f))
def coreg_jl1():
    """JL1-CD, random rotation: number of detectors, median loss with both images and the label rotated (stored table), median damage (raw counts, as in Table I)"""
    q = [v for v in json.loads(find('results_final/l7_table.json').read_text()) if (v['ds'], v['cond']) == ('jl1', 'RR')]; D = table1('jl1')[-1]; assert abs(med([v['L3'] for v in q]) - D) < 1e-3; return [('n', len(q)), med([v['coreg'] for v in q]), D]
def rot_six():
    """random rotation, six datasets, means over the detectors: smallest share of the loss that is displacement, smallest share of the damage that the fixed label hides (percent)"""
    v = [parts(d, 'RR') for d in SIX]; return [('>=', min(100 * x[0] / x[3] for x in v)), ('>=', min(100 * (1 - x[1] / x[2]) for x in v))]
def off_panel():
    """LEVIR-CD, eight pixels, without the four detectors off their published IoU: swapped and compared pairs; how many of the six weaker detectors are among the four"""
    k = np.array([bool(re.search(UNREPRODUCED, str(x))) for x in e0a('levir')[0]]); return [('n', int(k.sum())), ('n', int((k & six_mask()).sum())), *(('n', v) for v in swaps('T8', 2, ~k))]
def false_answers():
    """all rows of Table III: cases with a true loss below three points, and how many of them received an estimate"""
    R = [estimates('old', SHIFTS), estimates('old', WARPS), crop8(), estimates('nine', ALL), estimates('btc', ALL), blind2('MineNetCD'), blind2('SpaceNet 7')]; return [('n', int(sum(e[3][1] for e in R))), ('n', int(sum(e[2][1] for e in R)))]
def large_displacement():
    """eight pixels, one yardstick for all six datasets: median later-image loss of at least three points, and median damage below half of it"""
    return [d for d in SIX if med(loss(d)) >= 3 and med(loss(d, lab=1)) < .5 * med(loss(d))]
@lru_cache(None)
def joint(d, w, btc=True):
    """loss (IoU points) when both images and the label get the same warp, per detector, from the counts of Q65"""
    o = {}
    for r in ROOTS:
        for p in sorted((r / 'frame_audit/q65_coreg/counts' / d).glob('*.npz')):
            with np.load(p, allow_pickle=False) as z:
                k, t = ('published', 'tests') if w in ('PINF_8', 'CAD', 'CARGO_3') else ('counts', 'warps')
                if k in z.files: c = iou(z[k][[str(x) for x in z[t]].index(w)].sum(0, dtype=np.int64)); o.setdefault(str(z['detector']), float(c[0] - c[1]))
    return {k: v for k, v in o.items() if btc or k != 'BTC-B'}
def joint_ucd(d): m, x = old(d); return [med([joint(d, 'RR')[k] for k in UCD]), med([x[CO.index('RR'), m.index(k), 0, 0] - x[CO.index('RR'), m.index(k), 0, 2] for k in UCD])]
def joint_order(w):
    """percent of the LEVIR-CD detector pairs that the later loss orders opposite to D minus the loss of the jointly warped pair"""
    x = rank_tests()[w]; j = joint('levir', w); return 100 * float(np.divide(*pairs(x[0] - x[1], x[0] - x[3] - np.array([j[str(k)] for k in e0a('levir')[0]]))))
def od_levir():
    """NRCD's optical distortion; the earlier image from the main run (raw counts for the UCD models, stored losses for the others)"""
    o, y = old('levir'); m = [str(k) for k in e0a('levir')[0]]; y = y[CO.index('OD'), [o.index(k) for k in m], 0]; J = json.loads(find('analysis_20261211/b1b3_new_levir_summary.json').read_text()); e = []
    for k in m:
        if k in J: e.append(J[k]['S2']['OD']); continue
        with np.load(WORK / 'results' / 'b1b3' / 'levir' / f'{k}.npz', allow_pickle=False) as z: t = iou(z['counts'][:, [str(v) for v in z['conditions']].index('OD')].sum(0, dtype=np.int64)); s = [str(v) for v in z['slots']]; e.append(float(t[s.index('clean_V')] - t[s.index('P2_V')]))
    return np.stack([y[:, 0], y[:, 1], y[:, 0] - np.array(e), y[:, 2]])


def favors():
    """LEVIR-CD, eight pixels: swapped pairs (later against earlier image, at least one point apart in both) in which the detector with the lower clean IoU loses less when the later image moves"""
    a, b, c = loss('levir'), loss('levir', side=1), iou(e0a('levir')[1].sum(1)); return sum((a[i] - a[j]) * (b[i] - b[j]) < 0 and (a[i] - a[j]) * (c[i] - c[j]) > 0 for i in range(len(a)) for j in range(i) if min(abs(a[i] - a[j]), abs(b[i] - b[j])) >= 1)


def aligned(d):
    """Table I: median loss when both images and the label rotate, over the detectors of the row (LEVIR-CD: 22 of 23, DiffRegCD not run)"""
    if d == 'jl1': return coreg_jl1()[1]
    j = joint(d, 'RR'); k = [m for m in old(d)[0] if m in j]; assert len(k) == len(old(d)[0]) - (d == 'levir'); return med([j[m] for m in k])


def sharper(d): v = dict(zip(('levir', 'egy', 'gvlm', 'clcd', 'sysu'), outline_three()))[d]; return [min(v), max(v)]
def tau_clean(k, keep=None): x = rank_tests()[k]; x = x if keep is None else x[:, keep]; return float(tau(x[0] - x[1], x[0]))


def without_six(k):
    """Table II row without the six detectors: median losses (later, earlier, D), tau, swapped percent and pairs against the earlier loss and against D"""
    s = ~six_mask(); x = rank_tests()[k][:, s]; a, b = swaps(k, 2, s), swaps(k, 3, s); return [*(med(x[0] - x[i]) for i in (1, 2, 3)), tau_clean(k, s), 100 * a[0] / a[1], ('n', a[1]), 100 * b[0] / b[1], ('n', b[1])]


def all_swaps():
    """ten tests of Table II: swapped pairs, later against earlier image; those in which the detector with the lower clean IoU loses less in the later-image test"""
    n = w = 0
    for x in rank_tests().values():
        a, b, c = x[0] - x[1], x[0] - x[2], x[0]
        for i in range(len(a)):
            for j in range(i):
                if min(abs(a[i] - a[j]), abs(b[i] - b[j])) >= 1 and (a[i] - a[j]) * (b[i] - b[j]) < 0: n += 1; w += (a[i] - a[j]) * (c[i] - c[j]) > 0
    assert len(rank_tests()) == 10; return [('n', w), ('n', n)]


def others8(): v = [pairs(loss(d), loss(d, side=1)) for d in SIX if d != 'levir']; return [sum(q[0] for q in v), sum(q[1] for q in v)]


def intact_shift():
    """change of an intact map's own score when it is warped with its label: largest absolute median over datasets and warps, without and with perspective"""
    q = {}
    for r in out('intact_score.tsv'): q.setdefault((r['dataset'], r['warp']), []).append(float(r['difference']))
    assert len(q) == 21 and all(len(v) >= 6 for v in q.values()); m = {k: abs(med(v)) for k, v in q.items()}; return max(v for k, v in m.items() if k[1] != 'NRCD_perspective'), max(v for k, v in m.items() if k[1] == 'NRCD_perspective')


def favored_are_the_six():
    """LEVIR-CD, eight pixels: in every swapped pair, the detector that loses less when the later image moves is one of the six"""
    a, b, s = loss('levir'), loss('levir', side=1), six_mask(); n = len(a)
    return all(s[i if a[i] < a[j] else j] for i in range(n) for j in range(i) if min(abs(a[i] - a[j]), abs(b[i] - b[j])) >= 1 and (a[i] - a[j]) * (b[i] - b[j]) < 0)


def fig1():
    """the four scores of each line of Fig. 1(c) in figs/make_figures.py, and what its headings say"""
    s = (H / 'figs' / 'make_figures.py').read_text(encoding='utf-8'); g = lambda k: re.search(rf"'{k}': \(([\d., ]+)\)", s)[1].split(', '); K = ('C_Y', 'TC_Y', 'P_Y', 'P_TY'); h, = [r for r in tsv(A / 'q56_blind' / 'out' / 'heldout.tsv') if (r['dataset'], r['cond']) == ('egy', 'RR')]
    t = btc('egy', 'RR'); X = {'shift': bit('levir', 'T:8', *K), 'bit': bit('egy', 'RR', *K), 'btc': [t[0], float(h['warped_clean']), t[1], t[2]]}; L, D = ([v[0] - v[i] for v in X.values()] for i in (2, 3))
    assert round(L[0]) == 28 and round(X['shift'][0] - X['shift'][1]) == 27 and L[1] < L[2] and D[1] > D[2] and D[0] < 2 < 25 < D[1]; return [(p, x) for k, v in X.items() for p, x in zip(g(k), v)]


# ---------------------------------------------------------------- functions added for v24: outputs against their own clean map, the two clean baselines, pairs of similar clean IoU, single peers
def overlap(d, side='post'):
    """tile test, eight pixels, central 208 pixels: medians over the detectors of Table I of the IoU (points) of the output with its own clean map, shifted with the moved image and unshifted (q8/sealed, method self: areas counted from the predictions alone, before any label was read)"""
    S = {(v['model'], v['side']): (v['follow'], v['fixed']) for v in json.loads(find(f'frame_audit/q8/sealed/{d}.json').read_text()) if v['method'] == 'self'}; a = np.array([S[str(m), side] for m in e0a(d)[0]]); return [med(a[:, 0]), med(a[:, 1])]
def follows():
    """all detectors of Table I: with the later image shifted, the output fits the shifted clean map better, relative to the unshifted one, than with the earlier image shifted"""
    n = 0
    for d in SIX:
        S = {(v['model'], v['side']): v['follow'] - v['fixed'] for v in json.loads(find(f'frame_audit/q8/sealed/{d}.json').read_text()) if v['method'] == 'self'}; n += sum(S[str(m), 'post'] > S[str(m), 'pre'] for m in e0a(d)[0])
    return n == count(SIX)
def off_window():
    """as off_line(True), but with the loss of the shifted clean map taken from the clean score of the 224-pixel window instead of the 256-pixel tile's, which leaves |J(TC,Y) - J(P,Y)|"""
    r = {}
    for d in FOUR:
        with np.load(D0 / 'frame_audit' / 'q56_blind' / 'counts' / f'window_{d}.npz', allow_pickle=False) as z:
            k = [str(x) for x in z['keys']]; a = z['counts'][:, z['px'].tolist().index(8)].astype(np.int64).sum(1)
            for i, m in enumerate(z['models']): r[d, str(m)] = abs(float(iu2(a[i, k.index('TC_Y')]) - iu2(a[i, k.index('P_Y')])))
    r.update({k[:2]: abs(v[4] - v[1]) for k, v in q57().items() if k[2] == 'crop:8' and k[0] in SIX}); assert len(r) == count(SIX); return [v for (d, _), v in r.items() if d in THREE]
def near_pairs(gap=5.):
    """LEVIR-CD, eight pixels: median clean-IoU gap of the swapped pairs; pairs of detectors within gap points of clean IoU, those of them at least one point apart in both losses, those swapped"""
    c = iou(e0a('levir')[1].sum(1)); a, b = loss('levir'), loss('levir', side=1); i, j = np.triu_indices(len(c), 1); dc = abs(c[i] - c[j]); da, db = a[i] - a[j], b[i] - b[j]; ok = (abs(da) >= 1 - 1e-9) & (abs(db) >= 1 - 1e-9); sw = ok & (da * db < 0); near = dc < gap
    return [med(dc[sw]), ('n', int(near.sum())), ('def', gap), ('n', int((ok & near).sum())), ('n', int((sw & near).sum()))]
def bare(d): return pairs(loss(d), loss(d, side=1))[1]                                                                                           # pairs at least one point apart in both losses, eight pixels
@lru_cache(None)
def single_peers():
    """warp test, the seven datasets of q17: MAE of the share estimated from one peer instead of the vote (q15/sealed), datasets weighted equally, for the shifts and for the other warps: (a peer drawn at random, on the cases that the vote also answers: mean over the answering peers; the worst peer of each dataset, on the cases that it answers)"""
    o = []
    for cols in (range(3, 7), range(3)):
        rnd, worst = [], []
        for d in SEVEN:
            models, x = old(d); s = share(x)
            with np.load(find(f'frame_audit/q15/sealed/{d}.npz'), allow_pickle=False) as z: assert z['models'].tolist() == models and z['conditions'].tolist() == CO; alt = share(j8(z['count'])); mi = z['mi']; meth = [str(q) for q in z['method']]
            a, b = [], {}
            for w in cols:
                for m in range(len(models)):
                    truth, vote = s[w, m, 0], s[w, m, 1]
                    if not np.isfinite(truth): continue
                    e = {int(q[4:]): abs(alt[k, w] - truth) for k, q in enumerate(meth) if mi[k] == m and q.startswith('one_') and np.isfinite(alt[k, w])}
                    for k, v in e.items(): b.setdefault(k, []).append(v)
                    if np.isfinite(vote) and e: a.append(np.mean(list(e.values())))
            rnd.append(np.mean(a)); worst.append(max(np.mean(v) for v in b.values()))
        o.append((float(np.mean(rnd)), float(np.mean(worst))))
    return o


e0 = 'evidence/e0a, raw'; q17 = 'q17/frozen, raw'; mn = 'q56_blind/counts/main_*, raw'; ex = 'CARGO.txt, external'; o_ = 'q56_blind/out/'
C = []; claim = lambda i, rx, fn, src, raw=False: C.append((i, rx, fn, src, raw))
T1 = {'LEVIR-CD': 'levir', 'EGY-BCD': 'egy', 'GVLM': 'gvlm', 'CLCD': 'clcd', 'JL1-CD': 'jl1', 'SYSU-CD': 'sysu'}
count = lambda s: sum(len(e0a(d)[0]) for d in s); three = lambda: ('n', sum(med(loss(d)) >= 3 and med(loss(d, side=1)) < med(loss(d)) / 2 for d in SIX))

claim('panel', f'{N} released detectors on {W} datasets', lambda: [('n', count(SIX)), ('n', len(SIX))], e0)
claim('abs-levir', f'on LEVIR-CD, the median loss is {R} intersection-over-union points for the later image and {R} for the earlier', lambda: [med(loss('levir')), med(loss('levir', side=1))], e0)
claim('abs-depends', f'On {W}, the loss is mainly displacement and depends on which image moves', lambda: [three(), *holds(large_displacement() == list(THREE))], e0)
claim('abs-pairs', f'about {W} in {W} comparable detector pairs change order', lambda: [('def', 3), ('def', 4), *holds(abs(reversals()[0][0] / reversals()[0][1] - .75) < .02)], e0)
claim('abs-hidden', 'Under random rotation, the fixed label hides most new errors', lambda: holds(hides_most()), mn + '; q57, raw (means over the detectors of each dataset)')
claim('abs-other', f'On the other {W}, losses are small, and no pair changes order', lambda: [('n', sum(max(med(loss(d, side=x)) for x in (0, 1)) < 3.35 for d in SIX if d != 'levir')), *holds(max(med(loss(d, side=s)) for d in ('clcd', 'jl1', 'sysu') for s in (0, 1)) < 3.35), *holds(sum(q[0] for q in quiet()) == 0)], e0 + ' (at eight and at 16 pixels)')
claim('mae-range', f'mean absolute error(?: \\(MAE\\))? of {R} to {R}', lambda: [estimates('old', SHIFTS)[7], crop8()[7]], q17 + '; q8/observed, summary')
claim('intro-bit', f'trained on LEVIR-CD \\[cite\\] drops from {R} to {R} intersection-over-union.{{0,60}}?If the earlier image shifts instead, it keeps {R}\\..{{0,220}}?by eight pixels already costs {N} points', lambda: (lambda c, p, e, t: [c, p, e, c - t])(*bit('levir', 'T:8', 'C_Y', 'P_Y', 'P2_Y', 'TC_Y')), mn)
claim('intro-egy', f"When EGY-BCD's \\[cite\\] later images are randomly rotated as in NRCD \\[cite\\], BIT loses {N} points and BTC-B \\[cite\\] {N}, so BIT looks more robust\\. Once the label rotates too, BTC-B loses {N} points and BIT {N} \\(Fig\\. \\(d\\)\\), mostly because BIT fails on rotated input", lambda: (lambda a, b: [a[0] - a[1], b[0] - b[1], b[0] - b[2], a[0] - a[2], *holds(joint('egy', 'RR')['BIT'] > .8 * (a[0] - a[2]))])(bit('egy', 'RR', 'C_Y', 'P_Y', 'P_TY'), btc('egy', 'RR')), mn + '; q53_recent2, raw; q65_coreg/counts, raw')
claim('fig1-drawn', None, fig1, 'figs/make_figures.py against ' + mn + '; q53_recent2, raw; out/heldout.tsv', True)
claim('fig2-data', None, fig2, 'figs/data/*.tsv against ' + e0 + '; ' + mn, True)
claim('fig2-line', f"{N} detectors, later \\(filled\\) or earlier image shifted \\(open\\)\\. Filled markers lie within {R} points of the diagonal on LEVIR-CD, EGY-BCD, and GVLM \\(median {R}; {R} with the window's clean score as baseline, as the shifted map is cut from the whole tile's output\\), {R} elsewhere", lambda: [('n', count(SIX)), ('<=', max(off_line(True))), med(off_line(True)), med(off_window()), ('<=', max(off_line(False)))], 'counts/window_*, raw; q57, raw')
claim('fig2-sysu', f"SYSU-CD's shown damage \\((-[\\d.]+)\\) is drawn as zero", lambda: [parts('sysu', 'RR')[1], *holds(all(parts(d, 'RR')[1] > 0 for d in SIX if d != 'sysu'))], mn + '; q57, raw')
claim('fig2-21', f'\\(c\\) The {N} LEVIR-CD detectors; all {N} swapped pairs, of {N} at least one point apart in both, include one of the {W} at right', lambda: [('n', count(['levir'])), *(('n', v) for v in reversals()[0]), ('n', int(six_mask().sum())), *holds(swaps('T8', 2, ~six_mask())[0] == 0)], e0)
claim('T1-head', r'Shift by (\d+) pixels \(tile test\) & Random rotation \(warp test\) \\\\ Dataset & n & J_8 & Sharper & Clean IoU \(range\) & Later image & Earlier image & D & Share s & Overlap & r & Later & Earlier & D & Aligned\\\\', lambda: [('def', 8)], 'order of the columns, as in the claims below')
for name, d in T1.items():
    claim('T1-' + d, f'{name} & {N} & {N} & ' + ('(--)' if d == 'jl1' else f'{N}--{N}') + f' & {R} & \\({N}--{N}\\) & {R} & \\[{R}, {R}\\] & {R} & \\[{R}, {R}\\] & {R} & ([\\d.]+|--) & \\({N}\\) & {N}/{N} & {R} & {R} & {R} & {R} & {R}', lambda d=d: (lambda t: [*t[:2], *(sharper(d) if d != 'jl1' else [None]), *t[2:14], *overlap(d), *t[14:], aligned(d)])([v for k, v in enumerate(table1b(d)) if k != 1]), e0 + '; widths.tsv; q64_outline/regions.npz; q65_coreg/counts, raw; q17/frozen, raw; earlier image under rotation: e3_scores table, summary (UCD part checked against NRCD_WORK)')
claim('T1-n-rot', f'\\(LEVIR-CD, rotation: {N}, aligned: {N}\\)', lambda: [('n', len(old('levir')[0])), ('n', len([m for m in old('levir')[0] if m in joint('levir', 'RR')])), *holds(len(split6('levir', 'RR')) == 23)], q17 + '; q65_coreg/counts, raw')
claim('T1-intact', f'Warping C and Y together changes J\\(C,Y\\) by a median of at most {R} points \\(perspective: {R}\\)', lambda: [('<=', intact_shift()[0]), intact_shift()[1]], o_ + 'intact_score.tsv, summary (27 UCD detectors, four datasets, six published warps)')
claim('T1-measures', f'with sharper outlines in the later image \\({W} measures\\)', lambda: [('n', 3)], 'q64_outline/outline.py')
claim('T1-overlap', f'Overlap: median IoU of the outputs with their own clean map, shifted with the later image/unshifted \\(central {N} pixels\\)', lambda: [('def', 208)], 'q8/sealed, method self')
claim('cites', r'Of the (\w+) cited, by text, figures, or code, (\w+) mainly warp the later image~?\\cite\{([^}]*)\}; the others warp the earlier~?\\cite\{([^}]*)\} or either one~?\\cite\{([^}]*)\}, or do not say~?\\cite\{([^}]*)\}\. (\w+) keep the label fixed, and only (\w+) moves it~?\\cite\{([^}]*)\}; (\w+) do not say\.', cites16, 'cites16.tsv (read from text, figures, or code; not recomputed here)', True)
claim('cargo-f1', f"cut a detector's F1 on LEVIR-CD from {R}% to {R}% \\(later image\\) or {R}% \\(earlier\\)", lambda: [*cargo()['levir'], cargo()['earlier']], ex)
claim('cargo-back', 'mapping outputs back recovered most of the F1 loss', lambda: holds(cargo()['back'] > .8), ex + '; ' + q17)
claim('contrib-three', f'On {W} of {W} datasets, the loss depends mainly on which image moves', lambda: [three(), ('n', len(SIX))], e0)
claim('contrib-pairs', f'On LEVIR-CD, this choice swaps the loss order of {N} of {N} detector pairs, each with one of {W} weaker detectors, which the later-image loss favors', lambda: [*(('n', v) for v in reversals()[0]), ('n', int(six_mask().sum())), *holds(favored_are_the_six()), *holds(favors() == reversals()[0][0])], e0)
claim('det-72', f'We test {N} released checkpoints.{{0,60}}?: {W} models of the UCD framework \\[cite\\]', lambda: [('n', sum(len(old(d)[0]) for d in SEVEN)), ('n', len(set.intersection(*[UCD & set(old(d)[0]) for d in SIX if d != 'jl1'])))], q17)
claim('det-ucd', f'The UCD models are within {R} points of their published IoU', lambda: ucd_off(), 'b1b3 (27 models) and q17/frozen (8), raw; README of the UCD repository, external')
claim('det-opencd', f'; {N} Open-CD \\[cite\\] models on LEVIR-CD;', lambda: [('n', sum(m.startswith('oc:') for m in old('levir')[0]))], q17)
claim('det-off', f'but {W} Open-CD models are {N} to {N} points off\\.', lambda: [('n', sum(bool(re.search(UNREPRODUCED, m)) for m in old('levir')[0])), *offs()], 'RESULTS.md, summary')
claim('det-jl1', f'; {N} JL1-CD', lambda: [('n', len(old('jl1')[0]))], q17)
claim('det-author', f'and {W} official checkpoints', lambda: [('n', sum(m not in UCD and not m.startswith('oc:') for d in ('levir', 'sysu', 'dsifn') for m in old(d)[0]))], q17)
claim('det-68', f'\\(Table : {N} of the {N}; {W} take other inputs or data\\)', lambda: [('n', count(SIX)), ('n', sum(len(old(d)[0]) for d in SEVEN)), ('n', sum(len(old(d)[0]) for d in SEVEN) - count(SIX)), *holds(len(e0a('dsifn')[0]) == 1 and sum(len(set(old(d)[0]) - set(e0a(d)[0])) for d in SEVEN) == 4)], e0 + '; ' + q17)
claim('det-window', f'central {N}-pixel window of every {N}-pixel tile. The window of the moved image is offset by {N}, {N}, or {N} pixels left, right, up, or down at random \\(the same for all detectors\\), exposing no border; {W} is the registration limit stated for S2Looking', lambda: [('def', v) for v in (224, 256, 4, 8, 16, 8)], 'definition of the tile test; S2Looking paper, Table 2 ("Registration Accuracy <=8 pixels"), external')
claim('det-same', 'left, right, up, or down at random \\(the same for all detectors\\)', lambda: holds(same_shift()), e0)
claim('borders', f'Zero-filled borders instead raised the median damage on EGY-BCD from {R} to {R} points\\.', lambda: [med(loss('egy', lab=1, fill=f)) for f in (1, 0)], e0)
claim('det-warps', f'images are shifted by {N} to {N} pixels \\(noninteger\\) in random directions, or warped by the random rotation \\(\\\\pm{N}\\^\\\\circ\\)', lambda: [('def', 4), ('def', 32), ('def', 180)], 'definition of the warp test; released script of NRCD, external')
claim('det-21', f"The tile test's {N} LEVIR-CD detectors also faced the warps of {W} other published tests", lambda: [('n', q59('levir', 'CAD').shape[1] if q59('levir', 'CAD').shape[1] == count(['levir']) else -1), ('n', 3)], 'q59, raw')
claim('sec-three', f'On {W} Datasets, It Matters Which Image Moves', lambda: [three()], e0 + ' (median loss of 3 points or more, less than half of it with the earlier image)')
claim('arms-35', f'On LEVIR-CD, EGY-BCD, and GVLM, all {N} detectors lost more from shifting the later image by {W} pixels than the earlier \\(Table \\)', lambda: [('n', sum(int((loss(d) > loss(d, side=1)).sum()) for d in THREE)), ('def', 8), *holds(all((loss(d) > loss(d, side=1)).all() for d in THREE))], e0)
claim('arms-offset', f'the pair was equally misregistered, yet no detector lost more than {R} points\\.', lambda: [('<=', max(max(loss(d, side=1).max(), loss(d, lab=1).max()) for d in THREE))], e0)
claim('low-sets', f'On the other {W} datasets, the median loss was at most {R} points for either image', lambda: [('n', 3), ('<=', max(med(loss(d, side=s)) for d in ('clcd', 'jl1', 'sysu') for s in (0, 1)))], e0)
claim('low-sets-meaning', f'On the first {W}, losses are therefore comparable only between tests that move the same image', lambda: [three()], e0)
claim('published-agree', f"On LEVIR-CD, the losses published for CARGO and PINF-RCAF \\[cite\\], converted from F1, are within {W} points of our medians \\(Table \\)\\. For PINF-RCAF's shift, the DPP-Mamba study \\[cite\\] reports less than half our loss", lambda: (lambda c, p, x: [('def', 5), *holds(max(abs(a - b) for a, b in [*zip(cargo_iou(), c[1:3]), *((q, p[1]) for q in pinf())]) < 5 and max(dpp('levir')) < .5 * p[1] and 1.8 < min(dpp('sysu')) / (x[0] - x[1]).max() and max(dpp('sysu')) / (x[0] - x[1]).max() < 2.3)])(row2('CARGO_3'), row2('PINF_8'), q59('sysu', 'PINF_8')), 'CARGO.txt, external; Remote Sens. 18(22):3968, Table 8 and Fig. 19; Remote Sens. 18(23):4190, tables on both datasets, external; q59, raw')
claim('sec-explain', f'On These {W}, Displacement Explains the Loss', lambda: [three()], e0)
claim('predicted-35', f'gave the later-image loss of these {N} detectors with a median error of {R} points \\(Fig', lambda: [('n', len(off_line(True))), med(off_line(True)), *holds(large_displacement() == list(THREE))], 'counts/window_*, raw; q57, raw')
claim('split-overlap', f'The outputs themselves moved: on LEVIR-CD, their median IoU with their own shifted clean map was {N} when the later image shifted, against {N} with the unshifted one, and the reverse when the earlier did \\(Table \\)', lambda: [*overlap('levir'), *holds(follows()), *holds(max(abs(a - b) for a, b in zip(overlap('levir'), overlap('levir', 'pre')[::-1])) < 1)], 'q8/sealed, method self (medians over detectors, central 208 pixels)')
claim('split-22', f'In the warp test, moving the label recovered at least {N}% of this loss for all LEVIR-CD detectors but DiffRegCD \\[cite\\] with registration off \\({N}%\\)', lambda: (lambda n, m, a, b, s, x, y: [('>=', 100 * a), 100 * (1 - x / y), *holds((n[1], m[1]) == (22, 23) and 100 * a >= 73)])(*recovered()), q17)
claim('j8', f'On the other {W}, the shifted map lost little, as changed regions are larger \\(higher J_8\\) or clean maps worse', lambda: [('n', 3), *holds(max(shift_alone(['clcd', 'jl1', 'sysu'])) < 2.2), *holds(widths('levir')[1] < 60 and widths('sysu')[1] > 89 and min(widths(d)[0] for d in ('clcd', 'jl1', 'sysu')) > max(widths(d)[0] for d in THREE) and max(shift_alone(['clcd', 'jl1', 'sysu'])) < min(shift_alone(THREE)))], 'q64_outline/widths.tsv (pixel counts of the test labels); counts/window_*, q57, raw')
claim('j8-three', f'On the first {W}, the later-image loss thus mainly measures position', lambda: [three(), *holds(large_displacement() == list(THREE))], e0)
claim('outline-sets', f'On LEVIR-CD, EGY-BCD, and GVLM, most of the changed area has sharper outlines in the later image; on SYSU-CD, just over half \\(Table \\)', lambda: holds(min(sharper(d)[0] for d in THREE) > 80 and 50 < sharper('sysu')[0] and sharper('sysu')[1] < 65), 'q64_outline/regions.npz (made by outline.py from the test images and labels)')
claim('outline-objects', f"On SYSU-CD, objects sharper in the later image moved with it more often than the others for every detector and shift \\(at least {N}% against under {N}% of the objects that clearly moved or stayed\\)", lambda: [outline_objects()[0], ('def', 50), *holds((lambda f: f(outline_objects()[0]) >= 59.95 and f(outline_objects()[3]) < 50)(lambda v: float(v[1]) if isinstance(v, tuple) else float(v))), *holds(max(float(v[1]) if isinstance(v, tuple) else float(v) for v in outline_clear()) < 50)], 'q64_outline/follow_sysu.npz (shifts of 8, 16, and 32 pixels; seven detectors)')
claim('retrain', f'The preference weakened but survived retraining with random shifts and fixed labels: on LEVIR-CD, {N}% \\(BIT\\) and {N}% \\(A2Net \\[cite\\]\\) of the output that fits only one label position still fit the moved one \\(predicted: at most {N}%\\)', lambda: (lambda v: [100 * v[1], 100 * v[3], ('def', 30), *holds(min(v[1], v[3]) > .3 and v[1] < v[0] and v[3] < v[2])])(retrained()), 'analysis_20261211/j2/summary_all.txt, summary (three seeds each; eight pixels, warp test); A7')
claim('s2l-layers', "S2Looking's real labels mostly follow the object already: they outline buildings in the image that shows them", lambda: holds(min(label_layers()[:2]) > 65 and max(label_layers()[2:]) < 6), 'pilot_20261208/s2looking_full.json (one row per test pair)')
claim('s2l-real', f"on {N} pairs with estimated offsets of one to eight pixels, aligning the label to either image cost {W} detectors {R} to {R} points, about as much as equal shifts in wrong directions", lambda: [s2l_pairs()[0], *real_offsets()[1:], *holds(s2l_pairs()[0] == real_offsets()[0])], 'pilot_20261208/s2looking_full.json; gpu/observed/g2/counts/counts.npz and q11/result/frozen/counts.npz, raw')
claim('T2-head', r'Median loss & & Swapped \(of pairs\) ?\\\\ Test \(shifts in pixels\) & r & Later & Earlier & D & \\tau & vs\.\\ earlier & vs\.\\ D\\\\', lambda: [], 'order of the columns, as in the claims below')
for n_, (lab_, key_) in {'4': ('Shift by 4', 'T4'), '8': ('Shift by 8', 'T8'), '16': ('Shift by 16', 'T16'), 'both': ('By 8, both axes \\[cite\\]', 'PINF_8'), 'cad': ('CAD \\[cite\\]', 'CAD'), 'cargo': ('CARGO \\[cite\\], strongest', 'CARGO_3'), 'od': ('NRCD \\[cite\\], distortion', 'OD'), 'rp': ('NRCD, perspective', 'RP'), 'rr': ('NRCD, rotation', 'RR'), 'plus': ('By 8, LEVIR-CD\\+ \\[cite\\]', 'plus')}.items():
    claim('T2-' + n_, f'{lab_} & ([\\d.]+|--) & {R} & ([\\d.]+|--) & {R} & {R} & ' + f'{N}% \\({N}\\)' + f' & {N}% \\({N}\\)', lambda key_=key_: (lambda r: [*r[:4], tau_clean(key_), *r[4:]])(row2(key_)), {'T': e0, 'p': 'q61, raw', 'O': q17, 'R': q17 + '; e3_levir.json, summary (checked against q17)'}.get(key_[0], 'q59, raw') + '; r: ' + mn + ', q57, raw, or ' + o_ + 'table2_all.tsv, raw')
claim('T2-n', f'{N} detectors \\(column r: {N}, warp test\\)', lambda: [('n', len(q61(8)[0][0]) if len(q61(8)[0][0]) == q59('levir', 'CAD').shape[1] == count(['levir']) else -1), ('n', len(split6('levir', 'T:8')))], 'q59, q61; ' + mn + '; q57')
claim('T2-shuffled', f'later loss against clean IoU \\(shift by {N}: {R} with the ratios of loss to clean IoU shuffled\\)', lambda: [('def', 8), shuffled()], e0)
claim('T2-six', f'By {N}, without the {W} & -- & {R} & {R} & {R} & {R} & {N}% \\({N}\\) & {N}% \\({N}\\)', lambda: [('def', 16), ('n', int(six_mask().sum())), *without_six('T16')], e0)
claim('T2-published', f'Published losses: CARGO, {N} and {N} \\(earlier\\); both axes, {N} to {N} \\[cite\\], {N} to {N} \\[cite\\]\\. LEVIR-CD\\+: {N} image pairs, none in LEVIR-CD', lambda: [*cargo_iou(), *pinf(), *dpp('levir'), ('n', q61(8)[1]), *holds(sum(int(r['excluded']) for r in tsv(A / 'q61_levir_plus' / 'overlap.tsv')) == 0)], 'CARGO.txt; Remote Sens. 18(22):3968, Table 8; Remote Sens. 18(23):4190, external (F1 converted to IoU); q61, raw')
claim('rank-rev', f'swapped {N} of {N} comparable detector pairs, those at least one point apart in both losses, against the earlier-image loss \\(95% interval over detectors: {N}% to {N}%; Fig\\. \\(c\\)\\)', lambda: [*(('n', v) for v in reversals()[0]), *interval66()[2:]], e0 + ' (2000 resamples of the detectors, seed 20261224)')
claim('rank-favors', 'Each time, it favored the detector with the lower clean IoU, because displacement costs a better map more', lambda: holds(favors() == reversals()[0][0]), e0)
claim('rank-tau', f'\\(Kendall {{\\\\tau={R}}}\\), whereas the damage is only weakly related to it \\({{\\\\tau=(-[\\d.]+)}}\\)', lambda: [levir_rank()[0], levir_rank()[3]], e0)
claim('rank-93b', 'The earlier-image loss and D ordered all comparable pairs alike', lambda: holds(reversals()[2][0] == 0), e0)
claim('rank-score', 'By score after the shift, the choice of image left the order almost unchanged, as scores mostly repeat the clean order', lambda: holds(after_shift()[0][1] <= .02 * after_shift()[1][1] and after_shift()[2] > .8), e0)
claim('rank-warps', f'Under all {W}, the loss again followed the clean IoU and ordered {N}% to {N}% of the pairs against the damage', lambda: [('n', len(WARPS6)), *against_damage()], 'q59, raw; ' + q17)
claim('rank-choice', 'Stronger warps, which also raise the earlier-image loss, swapped fewer pairs', lambda: holds(float(np.divide(*swaps('T8', 2))) > float(np.divide(*swaps('T16', 2))) > float(np.divide(*swaps('CARGO_3', 2))) > float(np.divide(*swaps('RP', 2))) > float(np.divide(*swaps('RR', 2)))), e0 + '; q59, raw; ' + q17)
claim('rank-plus', f'The effect recurs on LEVIR-CD\\+\\. Over the {W} tests, all but one of {N} swaps between images favored the lower clean IoU', lambda: [('n', len(rank_tests())), all_swaps()[1], *holds(all_swaps()[1][1] - all_swaps()[0][1] == 1), *holds(row2('plus')[4] > 50), *holds(sum(int(r['excluded']) for r in tsv(A / 'q61_levir_plus' / 'overlap.tsv')) == 0)], e0 + '; q59, q61, raw; ' + q17 + '; overlap.tsv (SHA-256 of 348 and 637 pairs)')
claim('rank-six', f'{W} detectors drive the swaps at eight pixels: each swap involves one of them \\(clean IoU: {N} to {N}\\)', lambda: [six_and_eleven()[0], *six_and_eleven()[3:5], *holds(swaps('T8', 2, ~six_mask())[0] == 0)], e0)
claim('rank-near', f'and similar detectors were rarely reordered \\({N} of the {N} comparable pairs within {W} clean-IoU points\\)', lambda: (lambda v: [v[4], v[3], v[2]])(near_pairs()), e0)
claim('rank-off', f'{W} of the {W} are among the {W} Open-CD models off their published IoU; without these {W}, {N} of {N} pairs still swapped', lambda: [off_panel()[1], ('n', int(six_mask().sum())), off_panel()[0], off_panel()[0], *off_panel()[2:]], e0)
claim('rank-without', 'At the largest shift, the others swap among themselves too \\(Table \\)', lambda: holds(swaps('T16', 2, ~six_mask())[0] > 0), e0)
claim('rank-low', f'The reordering is specific to LEVIR-CD and LEVIR-CD\\+: on CLCD, JL1-CD, and SYSU-CD, none of {N} pairs swapped, and EGY-BCD and GVLM have no comparable pair', lambda: (lambda a, b: [('n', b[1]), *holds(b[0] == 0 and bare('egy') == bare('gvlm') == 0 and b[1] == sum(bare(d) for d in ('clcd', 'jl1', 'sysu')))])(others16(), others8()), e0)
claim('rot-six', f'Under random rotation, a displaced clean map alone would account for at least {N}% of the mean loss on all {W} datasets, and the fixed label hides at least {N}% of the mean damage', lambda: [rot_six()[0], ('n', len(SIX)), rot_six()[1]], mn + '; q57, raw')
claim('rot-23', f'On LEVIR-CD, {N} detectors that score {N} to {N} points against the rotated label all score {N} to {N} against the fixed one', lambda: (lambda x: [('n', len(x)), x[:, 2].min(), x[:, 2].max(), x[:, 1].min(), x[:, 1].max()])(old('levir')[1][0, :, 0]), q17)
claim('rot-joint', f"on LEVIR-CD, the UCD detectors lost a median of {R} points and the tile test's others {R} \\(all detectors: Table \\)\\. This aligned loss accounts for most of BIT's damage in Fig\\. \\(d\\), {R} of {N} points, but under a third of BTC-B's; subtracting it reverses their order again", lambda: (lambda l, a, b: [l[0], coreg(False)[1], joint('egy', 'RR')['BIT'], a[0] - a[1], *holds(3 * joint('egy', 'RR')['BTC-B'] < b[0] - b[2] and 2 * joint('egy', 'RR')['BIT'] > a[0] - a[1]), *holds(a[0] - a[1] > b[0] - b[2] and a[0] - a[1] - joint('egy', 'RR')['BIT'] < b[0] - b[2] - joint('egy', 'RR')['BTC-B'])])(joint_ucd('levir'), bit('egy', 'RR', 'C_Y', 'P_TY'), btc('egy', 'RR')), 'q65_coreg/counts, raw; ' + mn + '; q53_recent2, raw; ' + q17)
claim('rot-without', f"With it subtracted from D, the usual loss and the damage order {N}% of the LEVIR-CD pairs differently instead of {N}%\\. Apart from NRCD's rotation and perspective, it is small in the published tests\\. It is a control, not a part of D\\.", lambda: [joint_order('RR'), 100 * float(np.divide(*swaps('RR', 3))), *holds(max(med(list(joint('levir', w).values())) for w in ('PINF_8', 'CAD', 'CARGO_3', 'OD')) < .95), *holds(all(med(list(joint(d, 'RP', btc=False).values())) > med([x[0] - x[2] for x in old(d)[1][CO.index('RP'), :, 0]]) for d in ('sysu', 'gvlm'))), *holds(all(med(list(joint(d, 'RP', btc=False).values())) < med([x[0] - x[2] for x in old(d)[1][CO.index('RP'), :, 0]]) for d in ('egy', 'clcd')))], 'q65_coreg/counts, raw; q59, raw; ' + q17)
claim('bound-second', f"As predicted \\({N}% of cases\\), the fraction of the damage shown was at most r\\+{R} in {N} of {N} cases \\(one detector, one warp, at least three points of damage\\)", lambda: [('def', 95), ('def', .05), ('n', bound57()[0][1] + bound59()[1]), ('n', bound57()[1][1] + bound59()[1]), *holds(bound57()[0][1] + bound59()[1] >= .95 * (bound57()[1][1] + bound59()[1])), *holds(bound_known() == 312)], 'q57, q59, raw; ' + o_ + 'published.tsv, cargo_region.tsv, summary (312 cases with regions deleted or added at random)')
claim('failed-three', f"{W} other predictions missed: a fraction within {R} of r \\(it fell up to {R} below, because false alarms that hit Y raise the fixed-label score\\), at least {N}% of pairs swapped under CARGO's warp \\({N}%\\), and a median LEVIR-CD\\+ loss of at least {N} points \\({R}\\)", lambda: (lambda c, q: [('def', 3), ('def', .1), ('<=', lowest()), ('def', 30), c, ('def', 20), q, *holds(c < 30 and q < 20), *holds(hits())])(100 * np.divide(*swaps('CARGO_3', 2)), row2('plus')[1]), 'PREREG_LOG.md: Q59, Q61, Q56d; q59, q61, raw; ' + o_ + 'published.tsv, summary (NRCD rotation, SYSU-CD)')
claim('T3-shifts', 'Warp test, shifts' + T3, lambda: estimates('old', SHIFTS), q17)
claim('T3-warps', 'Warp test, other warps' + T3, lambda: estimates('old', WARPS), q17)
claim('T3-crop', f'Tile test, {N} pixels' + T3, lambda: [('def', 8), *crop8()], 'q8/observed/decision.json, summary (47/47, 6/20, and three of the errors recomputed by hand from the counts in q8/truth and q8/sealed); q8, raw')
claim('T3-crop-window', f'tile test: without, central {N} pixels', lambda: [('def', 208)], 'registered definition of Q8 (both label positions must be defined)')
claim('T3-nine', f'{W} newer detectors' + T3, lambda: [('n', sum(len(v[0]) for v in newer('nine').values())), *estimates('nine', ALL)], 'q45_recent, raw')
claim('T3-btc', f'{W} BTC-B \\[cite\\]' + T3, lambda: [('n', len(newer('btc'))), *estimates('btc', ALL)], 'q53_recent2, raw')
claim('T3-minenet', f'{W} on MineNetCD \\[cite\\]' + T3, lambda: [('n', len({q['model'] for q in tsv(find('frame_audit/gpu/observed/g1/record/results/scores.tsv'))})), *blind2('MineNetCD')], 'gpu/observed/g1/record/results/scores.tsv, raw (pooled counts)')
claim('T3-sn7', f'{W} on SpaceNet 7 \\[cite\\] & {N}/{N} & {N}/{N} & {R} & (--|[\\d.]+) & {R} & {R}', lambda: [('n', sn7_models()), *blind2('SpaceNet 7')], 'q44_scene/cloud_1219/receipts/sn7_verified04, raw')
claim('T3-failed', f'Lower block: blind; its last {W} rows failed preset limits \\(MAE {R}; {N}% of answers false\\)', lambda: [('def', 2), ('def', .1), ('def', 15), *holds(blind2('SpaceNet 7')[7] > .1 and minenet()[0][1] > .15 * minenet()[1][1])], 'PREREG_LOG.md: error at most 0.10, false answers at most 15% (G1, Q44)')
claim('peers', f'trained on the same dataset \\({N} to {N} peers\\)', peers, q17 + '; q45_recent')
claim('est-false', f'Below {W} points, the vote should abstain, yet it answered {N} of {N} cases', lambda: (lambda a, b: [('def', 3), b, a])(*false_answers()), 'all rows of Table III')
claim('est-mae', f'MAE was {R} to {R} in our {W} tests and as low in blind estimates for newer detectors \\[cite\\] \\(distortion: {R}\\)', lambda: [estimates('old', SHIFTS)[7], crop8()[7], ('def', 2), estimates('old', 'OD')[7], *holds(max(float(estimates(p, ALL)[7]) for p in ('nine', 'btc')) <= float(crop8()[7]))], q17 + '; q8; q45_recent; q53_recent2')
claim('est-best', f'it was the most accurate of {W} estimators in {W} of {W} rows \\(Table \\)', lambda: (lambda E: [('def', 4), ('n', sum(float(e[7]) < min(map(float, e[4:7])) for e in E)), ('n', len(E))])([estimates('old', SHIFTS), estimates('old', WARPS), crop8(), estimates('nine', ALL), estimates('btc', ALL), blind2('MineNetCD'), blind2('SpaceNet 7')]), 'all rows of Table III')
claim('est-single', f'In the warp test, a random peer was as accurate, and the vote guards against a bad one \\({R} to {R}\\)', lambda: (lambda v: [min(x[1] for x in v), max(x[1] for x in v), *holds(all(x[0] < .04 for x in v))])(single_peers()), 'q15/sealed, raw; ' + q17 + ' (shifts and other warps)')
claim('est-carried', f'On {W} datasets not used in training \\(e\\.g\\., \\[cite\\]\\), {N} of {N} answers were false', lambda: (lambda c, q: [('n', c[2][1] + 1), ('n', c[0][1] + q[0]), ('n', c[1][1] + q[1])])(carried(), sn7_levir()), 'q36/observed, summary; q44_scene/cloud_1219/receipts/sn7_verified04, raw')
claim('est-sn7', f'The vote was worse than a constant guess on unseen SpaceNet 7 regions and on WHU-CD \\[cite\\] with LEVIR-CD detectors \\(MAE {R} against {R}\\)', lambda: [external()[2], external()[4], *holds(spacenet()[1] > spacenet()[3] and external()[2] > external()[4])], 'q44_scene/cloud_1219/receipts/sn7_verified04, raw; q36/receipts/whu, raw')
claim('concl-three', f'When the later image shifts by {W} pixels, that number is mainly displacement on {W} of {W} datasets', lambda: [('def', 8), three(), ('n', len(SIX)), *holds(large_displacement() == list(THREE))], e0 + ' (all six by one yardstick: median loss of 3 points or more, median damage below half of it)')
claim('concl-hid', f'Under random rotation, the fixed label hides most of the damage on all {W} datasets', lambda: [('n', len(SIX)), *holds(hides_most())], mn + '; q57, raw (means over the detectors of each dataset)')

ALLOW = [(r'(?:shifted|[Ss]hift) (?:of |by )?8 pixels|[Ee]ight[- ]pixels?|By 8,', 'shift size of the main test'), (r'\(1-r\)|100J|1-D/L|D>0|r\\leq1', 'formulas'), (r'J_8', 'symbol'),
         (r'\\thr=0\.03 \(three points\)|\\thr: three points|at least three points|below three points', 'the three-point threshold (definition)'), (r'Const\.: 0\.5', 'the constant guess (definition)'), (r'95% intervals?', 'interval level'), (r'into 256-pixel tiles', 'tile size'), (r'Shift by (?:4|8|16) &', 'rows of Table II'),
         (r'\b\d\) A ', 'list numbers'), (r'SpaceNet 7', 'name of a dataset'), (r'Of the \w+ cited, by text, figures, or code, \w+ mainly warp the later image \[cite\]; the others warp the earlier \[cite\] or either one \[cite\], or do not say \[cite\]\. \w+ keep the label fixed, and only \w+ moves it \[cite\]; \w+ do not say', 'checked by claim "cites"'), (r'\\makebox\[0pt\]', 'layout of a formula'),
         (r'Error of Four Estimators', 'the four columns of Table III'), (r'C-3PO', 'name of a method')]
WORDS = {w: i for q in ('zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen', '- first second third fourth fifth sixth seventh eighth ninth tenth') for i, w in enumerate(q.split())}


def norm(s):
    s = re.sub(r'(?<!\\)%.*', '', s); s = re.sub(r'\\begin\{(tabular|minipage|figure\*?|table\*?|equation|align)\}.*', ' ', s); s = re.sub(r'\\multicolumn\{\d+\}\{[^}]*\}\{([^}]*)\}', r' \1 ', s); s = re.sub(r'\\cite\{[^}]*\}', '[cite]', s)
    s = re.sub(r'\\(label|ref|includegraphics|vspace|cmidrule|setlength\{[^}]*\})(\([^)]*\))?(\[[^\]]*\])?\{[^{}]*\}', ' ', s); s = re.sub(r'\\phantom\{[^}]*\}', '', s)
    for _ in range(2): s = re.sub(r'\\(textbf|emph|textit)\{([^{}]*)\}', r'\2', s)
    for a, b in (('$', ''), ('~', ' '), (r'\%', '%'), (r'\,', ''), (r'\times', ' x ')): s = s.replace(a, b)
    return re.sub(r'\s+', ' ', re.sub(r'(?<=\d),(?=\d{3}(?!\d))', '', s))


def compare(s, v):
    """printed string against (mode, value); returns (right?, text of the recomputed value)"""
    if v is None or s == '--': return v is None and s == '--', '--'
    m, x = v if isinstance(v, tuple) else ('r', v); w = s.lower(); d = 0 if w in WORDS or '.' not in s else len(s.split('.')[1]); u = 10. ** -d; e = 1e-9
    try: p = float(WORDS.get(w, s))
    except ValueError: p = float('nan')                                                                          # not a number: never right
    if m == 'all': return all(abs(p - y) <= u / 2 + e for y in x), '/'.join(f'{y:.{d + 2}f}' for y in x)
    if m == 'near': return all(abs(p - y) <= .06 * max(p, 1) or abs(p - y) <= 3 for y in x[1]), '~' + '/'.join(f'{y:.2f}' for y in x[1])      # "about"
    if m in ('n', 'def'): return abs(p - x) < e, f'{x:g}' + ('' if m == 'n' else ' (def.)')
    t = f'{x:.{d + 2}f}'
    if m == '<': return x <= p + e, '<' + t                                                                      # a round bound, however loose
    if m == '<=': return x <= p + u / 2 + e and x > p - u - e, '<=' + t + ('!' if x > p + e else '')
    if m == '>=': return x >= p - u / 2 - e and x < p + u + e, '>=' + t + ('!' if x < p - e else '')
    return abs(p - x) <= u / 2 + e, t


def run(path):
    raw = path.read_text(encoding='utf-8'); T = norm(raw); cover = np.zeros(len(T), bool); bad = nv = 0
    for i, rx, fn, src, is_raw in C:
        try:
            if rx is None: hits = [(None, fn())]                                                                   # figure files: (printed, value) pairs
            elif is_raw: hits = [(m, fn(m)) for m in re.finditer(rx, raw)]
            else: hits = [(m, None) for m in re.finditer(rx, T)]; vals = fn() if hits else None; hits = [(m, list(zip(m.groups(), vals, strict=True))) for m, _ in hits]
        except Exception as x: print(f'ERROR      {i:14s} {type(x).__name__}: {x} [{src}]'); bad += 1; continue
        if not hits: print(f'NOT FOUND  {i:14s} [{src}]'); bad += 1; continue
        for m, q in hits:
            r = [compare(s, v) for s, v in q]; ok = all(a for a, _ in r); bad += not ok; nv += len(q)
            if m is not None and not is_raw:
                for g in range(1, len(m.groups()) + 1): cover[slice(*m.span(g))] = True
            print(f"{'OK' if ok else 'MISMATCH':10s} {i:14s} {' '.join(s for s, _ in q)} | {' '.join(t if a else '**' + t + '**' for a, t in r)} [{src}]")
    left, why = [], {}
    for rx, reason in ALLOW:
        for m in re.finditer(rx, T): why.setdefault(reason, []).append(m[0]); cover[slice(*m.span())] = True
    for m in re.finditer(r'(?<![A-Za-z\d.])\d+(?:\.\d+)?|\b(?:three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\b', T, re.I):
        if not cover[m.start()]: left.append(f'"{m[0]}" in "...{T[max(0, m.start() - 40):m.end() + 30]}..."')
    print(f'\n{len(C)} claims, {nv} printed values, {bad} not OK'); print('allowed without a claim: ' + '; '.join(f'{k} ({len(v)})' for k, v in why.items()))
    print(f'earlier image under rotation: {len(RAWCHECK)} detectors checked against raw counts in NRCD_WORK (CLCD within 0.02 points, the others exactly)' + ('' if RAWCHECK else ' (folder not found)'))
    print(f'{len(left)} numerals without a claim:' if left else 'no numeral without a claim'); [print('  ' + x) for x in left]
    return bad


if __name__ == '__main__':
    if BODY is None or not BODY.exists(): sys.exit(__doc__)
    t = time.time(); np.seterr(invalid='ignore', divide='ignore'); b = run(BODY); print(f'{time.time() - t:.0f} s'); sys.exit(1 if b else 0)
