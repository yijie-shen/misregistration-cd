"""Score a misregistration test of a change detector with the label left in place and with the label moved.

You need, for every image pair of the test set, three 0/1 maps of the same size and the warp that was applied:
    clean    output for the registered pair
    output   output after the image that shows the changes was warped (usually the later one)
    label    reference map of the registered pair
    warp     how the image was moved: shift(dx, dy) or remap(x, y), see below

    from misreg_scores import Test, shift
    test = Test()
    for clean, output, label, dx, dy in my_test_set:
        test.add(clean, output, label, shift(dx, dy))
    print(test)                 # or test.scores() for a dictionary

No labels? Pass vote([clean maps of other detectors trained on the same dataset]) as the label. The paper says when this fails.
Needs NumPy only. "python misreg_scores.py" checks the script on made-up maps with known answers.
"""
import numpy as np


def shift(dx, dy):
    """The image moved dx pixels to the right and dy pixels down (whole pixels; negative values move it left or up)."""
    def warp(m):
        h, w = m.shape; out = np.zeros_like(m); valid = np.zeros((h, w), bool)
        if abs(dx) < w and abs(dy) < h:
            to = np.s_[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)]; fro = np.s_[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
            out[to] = m[fro]; valid[to] = True
        return out, valid
    return warp


def remap(x, y):
    """Any other warp: pixel (row, col) of the warped image came from column x[row, col] and row y[row, col], as in cv2.remap."""
    x, y = np.rint(x).astype(int), np.rint(y).astype(int)
    def warp(m):
        h, w = m.shape; valid = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        return m[np.clip(y, 0, h - 1), np.clip(x, 0, w - 1)] & valid, valid
    return warp


def vote(maps):
    """Strict majority of several 0/1 maps."""
    maps = np.asarray(maps).astype(bool); return 2 * maps.sum(0) > len(maps)


class Test:
    """Adds up intersections and unions over the test set, then divides (pooled IoU, in points)."""
    PAIRS = ('clean', 'fixed', 'moved', 'displaced')

    def __init__(self, min_loss=3.0): self.n = np.zeros((4, 2), np.int64); self.min_loss = min_loss

    def add(self, clean, output, label, warp):
        c, p, y = (np.asarray(m).astype(bool) for m in (clean, output, label)); assert c.shape == p.shape == y.shape, 'maps differ in size'
        (ty, valid), (tc, _) = warp(y), warp(c)
        for k, (a, b) in enumerate(((c, y), (p, y), (p, ty), (tc, y))): self.n[k] += np.count_nonzero(a & b & valid), np.count_nonzero((a | b) & valid)

    def scores(self):
        s = {k: 100 * i / u if u else float('nan') for k, (i, u) in zip(self.PAIRS, self.n.tolist())}; clean = s['clean']
        s['loss'] = clean - s['fixed']                                      # what a test with a fixed label reports
        s['damage'] = clean - s['moved']                                    # what is left when the label moves with the image
        s['displacement'] = clean - s['displaced']                          # what an intact but displaced map would lose
        s['shown_damage'] = s['loss'] - s['displacement']; s['hidden_damage'] = s['damage'] - s['shown_damage']
        s['share'] = 1 - s['damage'] / s['loss'] if s['loss'] >= self.min_loss else None        # recovered share; undefined for tiny losses
        s['retained'] = s['displaced'] / clean if clean else float('nan')   # upper bound on the fraction of evenly spread damage that the fixed label shows
        return s

    def __str__(self):
        s = self.scores(); share = f"{s['share']:.2f}" if s['share'] is not None else f"none (loss below {self.min_loss:g} points)"
        return (f"clean IoU {s['clean']:.1f}\n"
                f"label fixed: IoU {s['fixed']:.1f}, loss {s['loss']:.1f} = displacement {s['displacement']:.1f} + shown damage {s['shown_damage']:.1f}\n"
                f"label moved: IoU {s['moved']:.1f}, damage {s['damage']:.1f} (hidden by the fixed label: {s['hidden_damage']:.1f})\n"
                f"recovered share {share}, retained fraction {s['retained']:.2f}")


def _check():
    y = np.zeros((200, 200), bool); y[50:90, 40:100] = True; y[120:160, 110:150] = True; w = shift(8, 0); moved = w(y)[0]
    a = Test(); a.add(y, moved, y, w); s = a.scores(); assert s['damage'] == 0 and s['share'] == 1 and abs(s['loss'] - s['displacement']) < 1e-9      # intact, displaced
    b = Test(); b.add(y, y, y, w); s = b.scores(); assert s['loss'] == 0 and s['share'] is None                                                       # output stays in place
    half = moved.copy(); half[100:] = False; c = Test(); c.add(y, half, y, w); s = c.scores()                                                         # one of two objects lost
    assert abs(s['loss'] - s['displacement'] - s['shown_damage']) < 1e-9 and 0 < s['shown_damage'] < s['damage']
    yy, xx = np.mgrid[:200, :200]; d = Test(); d.add(y, moved, y, remap(xx - 8, yy)); assert (d.n == a.n).all()                                        # both ways to give the warp agree
    assert (vote([y, y, ~y]) == y).all() and not vote([y, ~y]).any(); print(c); print('all checks passed')


if __name__ == '__main__': _check()
