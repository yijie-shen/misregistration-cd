# Supplementary numbers

Numbers and statements that stood in the text of earlier versions of the paper and left it on 28 and 29 December 2026: on the first date to make the text lighter, on the second to fit the page limit. In every table but the last, the statement that a number supports is still in the paper. The last table lists statements that the text no longer makes; the results behind them stand, and the tables and figures of the paper still show most of them.

```bash
python -B supplement.py
```

recomputes every number on this page from the stored counts, with the functions and the rounding rule of `check_paper.py`, and lists any number on this page that no check covers. The last column names the check in its output. Older removals are listed in `README.md` under "Results that the paper no longer prints".

## Loss order on LEVIR-CD at eight pixels (Section III-C)

| Statement in the paper | Numbers moved here | Check |
|---|---|---|
| The usual loss swapped 66 of 89 comparable pairs | 74% | `rank-percent` |
| Similar detectors were rarely reordered | Swapped pairs lie a median of 12.5 clean-IoU points apart. Of the 74 pairs within five points, 8 are at least one point apart in both losses, and 1 of these swapped | `rank-near` |
| Each swap involves one of six detectors | Among the other 15 detectors, 3 pairs are at least one point apart in both losses, and none swapped | `rank-others` |
| The reordering is specific to LEVIR-CD and LEVIR-CD+: on CLCD, JL1-CD, and SYSU-CD, none of 89 pairs swapped | At 16 pixels, 1 of 162 comparable pairs swapped on the other five datasets together | `rank-elsewhere` |
| By score after the shift, the choice of image left the order almost unchanged | 2 of 143 pairs swapped | `rank-score` |

## Rotation (Section III-D)

| Statement in the paper | Numbers moved here | Check |
|---|---|---|
| With both images and the label rotated, the UCD detectors lost a median of 31.5 points on LEVIR-CD and the tile test's others 1.8 | Median damage of the UCD detectors: 38.1 points. The others are 14 detectors | `aligned-ucd` |
| The aligned loss accounts for most of BIT's damage in Fig. 1(d), 21.9 of 25 points, but under a third of BTC-B's; subtracting it reverses their order | BTC-B: aligned loss 2.1 points, damage 7. Damage minus aligned loss: 3.3 (BIT) and 5.0 (BTC-B) | `aligned-example` |
| With the aligned loss subtracted from D, loss and damage order 13% of the LEVIR-CD pairs differently, not 49% | 23 of 178 pairs | `aligned-order` |
| The fraction of the damage shown was at most r + 0.05 in 281 of 285 cases | Also in all 312 cases with regions deleted or added at random | `bound-random` |
| A fraction within 0.10 of r was predicted; it fell up to 0.46 below | The reason: false alarms that hit Y raise the fixed-label score. With those pixels left out, every case lies in the predicted range | `false-alarms` |

## Where outputs lie (Section III-B)

| Statement in the paper | Numbers moved here | Check |
|---|---|---|
| On LEVIR-CD, the outputs' median IoU with their own shifted clean map was 95 when the later image shifted, against 56 with the unshifted one, and the reverse when the earlier did | Earlier image shifted: 56 with the shifted map, 95 with the unshifted one | `overlap-earlier` |
| After retraining with random shifts and fixed labels, 69% (BIT) and 56% (A2Net) of the output that fits only one label position still fit the moved one | Before retraining: 88% and 61% | `retrain-before` |

## Estimating the share (Section IV)

| Statement in the paper | Numbers moved here | Check |
|---|---|---|
| Below three points, the vote answered 28 of 128 cases | It abstained in the other 100 | `vote-abstained` |
| In the warp test, a random peer was as accurate as the vote | Mean absolute error of a random peer: 0.03 for shifts and for the other warps | `random-peer` |
| The vote's error was as low in blind estimates for newer detectors | At most 0.044 | `blind-mae` |

## Other

| Statement in the paper | Numbers moved here | Check |
|---|---|---|
| In CARGO, mapping outputs back recovered most of the F1 loss | 89% | `cargo-share` |
| 67 of the 72 detectors are in the tile test; five take other inputs or data | Four accept only 256-pixel inputs; the fifth is on DSIFN | `tile-others` |
| Of the sixteen studies cited, eleven mainly warp the later image and eleven keep the label fixed; only one moves it | Of the other five, three warp the earlier image, one warps either, and one does not say which. Four do not say whether the label moves | `studies` |

## Statements that the text no longer makes

| Statement, as it last stood in the text | Still shown in | Check |
|---|---|---|
| Zero-filled borders, in place of the tile test's window, raised the median damage on EGY-BCD from 0.1 to 11.8 points | – | `borders` |
| On LEVIR-CD, the losses published for CARGO and PINF-RCAF, converted from F1, are within five points of our medians. For PINF-RCAF's shift, the DPP-Mamba study reports less than half our loss on LEVIR-CD and about twice our largest loss on SYSU-CD | Note of Table II (published losses) | `published` |
| On CLCD, JL1-CD, and SYSU-CD, the shifted clean map lost little (medians of at most 2.1 points, against at least 5.8 on the other datasets), as changed regions are larger (higher J_8) or clean maps worse. On LEVIR-CD, EGY-BCD, and GVLM, the later-image loss thus mainly measures position | Table I (J_8, clean IoU) | `larger-regions` |
| On SYSU-CD, objects sharper in the later image moved with it more often than the others for every detector and shift. The output clearly moved or clearly stayed for under half of the objects. Of these, 60% to 89% moved if sharper in the later image and 20% to 49% otherwise | – | `sysu-objects` |
| The earlier-image loss and D ordered all comparable pairs alike (93 pairs are at least one point apart in both) | – | `rank-alike` |
| Stronger warps, which also raise the earlier-image loss, swapped fewer pairs: 74% at eight pixels, 51% at 16, 29% under CARGO's strongest warp, 10% under NRCD's perspective, and 8% under its rotation | Table II (swapped, vs. earlier) | `rank-stronger` |
| At the largest shift, the detectors other than the six swap among themselves too: at 16 pixels, 24 of 75 comparable pairs | Table II (row "By 16, without the six") | `rank-among` |
| Under random rotation on LEVIR-CD, 23 detectors that score 27 to 58 points against the rotated label all score 5 to 7 against the fixed one, which thus makes very different detectors look alike | – | `rot-alike` |
| Apart from NRCD's rotation and perspective, the aligned loss is small in the published tests (medians under one point). It is a control, not a part of D: it exceeds D under perspective on SYSU-CD and GVLM, not on EGY-BCD and CLCD | – | `aligned-small` |
| On BANDON, also of buildings, the choice of image changed the losses of our two BAN detectors by under a point | – | `bandon` |
| An eight-pixel shift is 4 m on LEVIR-CD, whose pixels are 0.5 m wide | – | `shift-metres` |
| Changes labelled: buildings (LEVIR-CD, EGY-BCD), landslides (GVLM), cropland (CLCD), various (JL1-CD, SYSU-CD) | – | from the datasets' papers |

BANDON: C. Pang, J. Wu, J. Ding, C. Song, and G.-S. Xia, "Detecting building changes with off-nadir aerial images," Sci. China Inf. Sci., vol. 66, no. 4, 2023, Art. no. 140306.
