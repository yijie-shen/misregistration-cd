# What Do Misregistration Benchmarks for Change Detection Measure?

Counts, scripts, and log behind the paper. Everything here is derived from predictions and labels; no image, weight, or label file is included.

| Path | Content |
|---|---|
| `misreg_scores.py` | Scores your own detector with both label positions (NumPy only) |
| `check_paper.py` | Recomputes every number printed in the paper |
| `paper/body.tex` | The text that the numbers are compared with |
| `SUPPLEMENT.md`, `supplement.py` | Numbers and statements that the text no longer prints, and the script that recomputes them |
| `checkpoints.tsv` | Source, SHA-256, and clean score of the 72 detectors |
| `data/` | Counts per image or tile, and a few stored summaries |
| `figs/` | Plotted values and the script that draws the figures |
| `code/` | The scripts that made the warps, the counts, and the votes |
| `LICENSE`, `LICENSE-DATA` | MIT License for the code; CC BY 4.0 for the counts, the log, and the documents |
| `LOG.md` | Predictions and blind tests with dates and outcomes, including those that failed |

Note, 29 December 2026: `paper/body.tex` is not in this repository yet, because the text of the paper is still being edited. `check_paper.py` needs it; `misreg_scores.py`, `supplement.py`, and `figs/make_figures.py` run without it.

## Score your own detector

For every test pair you need the output for the registered pair, the output after the later image was shifted or warped, the label, and the warp:

```python
from misreg_scores import Test, shift

test = Test()
for clean, output, label, dx, dy in my_test_set:      # three 0/1 maps of the same size; the later image moved dx pixels right and dy down
    test.add(clean, output, label, shift(dx, dy))
print(test)
```

It prints the clean IoU, the IoU against the label left in place and against the label moved with the image, the loss, the damage *D*, the recovered share *s*, the retained fraction *r*, and the split of the loss into displacement and shown damage. No extra run of the detector is needed. For other warps, use `remap(x, y)` with the maps that you passed to `cv2.remap`. Without labels, pass `vote([...])` of the clean maps of other detectors trained on the same dataset; "When the vote fails" below says when not to trust it. `python misreg_scores.py` checks the script on made-up maps.

## Check every number in the paper

```bash
python -B check_paper.py paper/body.tex
```

Python 3.10 or later with NumPy. It takes about ten seconds and needs no GPU and no network. The script recomputes each printed value from the stored counts or, for the items listed under "Values taken from stored summaries", from a stored table. It compares the result with the text at the printed precision and lists any number in the text that no check covers. Its exit code is 0 only if all checks pass.

Values quoted from other papers are compared with the quoted figures, not recomputed; the output marks them as `external`. Some source notes in the output name files that are not part of this package (the text of cited papers and the original log).

Numbers and statements that earlier versions of the text printed and the current one does not are on one page, `SUPPLEMENT.md`, with a check of their own:

```bash
python -B supplement.py
```

## Draw the figures

```bash
python -B figs/make_figures.py
```

This also needs Matplotlib. It writes Fig. 2 to `kitfig/`. Fig. 1 shows crops of LEVIR-CD and EGY-BCD images, which are not included, so the script skips it when the crops are absent.

## Where each result comes from

| Paper | Data | Content |
|---|---|---|
| Table I (tile test), Sections III-A and III-C | `data/frame_audit/evidence/e0a/<dataset>.npz` | 68 detectors, counts per tile. `bandon.npz` holds two BAN checkpoints on BANDON, which are not among the 68 and appear only in `SUPPLEMENT.md` |
| Table I (overlap), Section III-B | `data/frame_audit/q8/sealed/<dataset>.json`, records with method `self` | Tile test, eight pixels, central 208 × 208 pixels: IoU of each detector's output with its own clean map, shifted with the moved image (`follow`) and unshifted (`fixed`); counted from the predictions before any label was read |
| Table I (*J*₈) | `data/frame_audit/q64_outline/widths.tsv` | Pixel counts of the test labels: changed pixels, runs, and the overlap of each label with a copy of itself shifted by 1 to 32 pixels |
| Fig. 2(a), Section III-B (shifting only the clean map) | `figs/data/predicted.tsv`, `data/frame_audit/q56_blind/counts/window_<dataset>.npz`, `data/frame_audit/q57_warped_clean/counts/` (`crop:4` to `crop:16`) | 67 detectors: clean map, output, and displaced clean map in the tile test |
| Table I (rotation), Fig. 2(b), Section III-D | `data/frame_audit/q56_blind/counts/main_<dataset>.npz`, `data/frame_audit/q57_warped_clean/counts/` | The same comparison in the warp test, 27 and 45 detectors |
| Table I (rotation, earlier image) | `data/analysis_20261211/e3/`, `data/nrcd_work/results/b1b3/` | Stored losses of all detectors, and raw counts per tile for 27 of them, with which the script checks the stored losses |
| Table II (*r*) | the counts above, `data/frame_audit/q56_blind/out/table2_all.tsv`, `table2_scale.tsv` | Displaced clean maps of 69 detectors under each published warp; values for 256-pixel crops and for half of the pairs warped (`table2_scale.tsv`; it backs the 256-pixel values below, and neither check reads it) |
| Table II (three published tests), Sections III-A and III-C | `data/frame_audit/q59_published_tests/counts/<dataset>/<detector>.npz` | 21 LEVIR-CD and 8 SYSU-CD detectors, later or earlier image warped |
| Table II (LEVIR-CD+) | `data/frame_audit/q61_levir_plus/` | The tile test on 348 LEVIR-CD+ pairs with the 21 LEVIR-CD detectors, and the file hashes that show no overlap with LEVIR-CD |
| Table III (warp test), Sections III-B to IV | `data/frame_audit/q17/frozen/<dataset>.npz` | 72 detectors, counts per image with three references: the true label, the vote of the peers, and the detector's own clean map |
| Table III (tile test) | `data/frame_audit/q8/` | Estimated and true shares per detector, scored on the central 208 × 208 pixels of each tile, where both label positions are defined; DSIFN is not included. Table I uses the 224 × 224 window, so one CLCD detector is just below the three-point threshold there |
| Table III, newer detectors | `data/frame_audit/q45_recent/`, `data/frame_audit/q53_recent2/` | Estimates sealed before the labels were read, and the true values |
| Table III, MineNetCD and SpaceNet 7 | `data/frame_audit/gpu/observed/g1/`, `data/frame_audit/q44_scene/` | The two blind tests that failed their preset criteria |
| Section III-B, outlines; `SUPPLEMENT.md`, objects on SYSU-CD | `data/frame_audit/q64_outline/regions.npz`, `follow_sysu.npz` | Edge strength along the outline of every labeled region in both images; how far the outputs of seven SYSU-CD detectors followed each region under three shifts |
| Section III-B, retrained detectors | `data/analysis_20261211/j2/summary_all.txt` | BIT and A2Net retrained on LEVIR-CD, three seeds each, with random shifts in half the pairs (A7 in the log) |
| Section III-B, real offsets on S2Looking | `data/pilot_20261208/s2looking_full.json`, `data/frame_audit/gpu/observed/g2/counts/counts.npz`, `data/frame_audit/q11/result/frozen/counts.npz` | Alignment of the label outlines and estimated offset for 1,000 test pairs; counts per pair for two ChangeStar checkpoints and BAN with the label in nine positions |
| Section III-D, regions deleted or added at random | `data/frame_audit/q56_blind/out/published.tsv`, `cargo_region.tsv`, `false_alarm_split.tsv` | Regions deleted from or added to the clean maps of the UCD detectors: damage planted and damage shown by the fixed label |
| Section III-D, both images warped | `data/frame_audit/q65_coreg/counts/<dataset>/<detector>.npz` | Counts per image for 55 detectors when both images and the label get the same warp: NRCD's three warps and a shift by eight pixels, on LEVIR-CD also the three other published tests. The 17 JL1-CD detectors come from a stored table (`data/results_final/l7_table.json`) |
| One random or worst peer (below) | `data/frame_audit/q15/sealed/` | Estimates from a single peer instead of the vote |
| Section IV, detectors on a new dataset | `data/frame_audit/q36/`, `data/frame_audit/q44_scene/` | See "When the vote fails" |
| Section II-C, reproduction | `data/opencd_reproduction.tsv` | Clean IoU of the 13 Open-CD models: ours and published |
| Section I, the sixteen studies | `data/frame_audit/q56_blind/cites16.tsv` | Which image each study warps, where its label sits, and where we read it |
| Section I and Table II, CARGO | `data/cargo_quoted.json` | F1 values and warp parameters quoted from that paper |

`out/published.tsv` contains an early version of the CARGO rows in which the wrong border was left out of the score. The paper uses `cargo_region.tsv`.

## Retained fraction *r* for every test and dataset

Medians over all detectors (LEVIR-CD 23, EGY-BCD 7, GVLM 7, CLCD 7, JL1-CD 17, SYSU-CD 8), whole images, warp in every pair. The paper prints the LEVIR-CD column in Table II and the rotation row in Table I.

| Test | LEVIR-CD | EGY-BCD | GVLM | CLCD | JL1-CD | SYSU-CD |
|---|---|---|---|---|---|---|
| Shift by 4 pixels | 0.82 | 0.96 | 0.97 | 0.99 | 0.99 | 0.99 |
| Shift by 8 pixels | 0.65 | 0.88 | 0.93 | 0.96 | 0.97 | 0.98 |
| Shift by 16 pixels | 0.45 | 0.73 | 0.84 | 0.88 | 0.91 | 0.94 |
| Shift by 32 pixels | 0.23 | 0.50 | 0.72 | 0.76 | 0.80 | 0.85 |
| 8 pixels on both axes | 0.56 | 0.82 | 0.89 | 0.94 | 0.94 | 0.97 |
| CAD | 0.41 | 0.94 | 0.96 | 0.98 | 0.95 | 0.99 |
| CARGO, strongest | 0.38 | – | – | – | – | – |
| NRCD, distortion | 0.59 | 0.96 | 0.97 | 0.99 | 0.97 | 0.99 |
| NRCD, perspective | 0.14 | 0.54 | 0.74 | 0.76 | 0.67 | 0.85 |
| NRCD, rotation | 0.08 | 0.32 | 0.56 | 0.49 | 0.42 | 0.58 |

Where *r* is small, the recovered share understates displacement: under rotation on LEVIR-CD, its median is 0.59, although the intact clean map, displaced alone, would lose at least 98% as much as every detector did.

Under random rotation, displacement makes up most of the loss on every dataset, and the fixed label hides most of the damage. Means over the detectors, IoU points (Fig. 2(b)):

| | LEVIR-CD | EGY-BCD | GVLM | CLCD | JL1-CD | SYSU-CD |
|---|---|---|---|---|---|---|
| Loss, later image | 70.5 | 41.2 | 36.6 | 21.0 | 42.6 | 24.3 |
| of this, displacement | 70.3 (100%) | 36.8 (89%) | 32.0 (87%) | 18.8 (89%) | 33.5 (79%) | 25.3 (104%) |
| Damage *D* | 31.2 | 26.7 | 11.0 | 17.3 | 39.4 | 22.8 |
| of this, hidden | 99% | 84% | 58% | 87% | 77% | 104% |

For single detectors, the hidden part ranges from 18% (one on CLCD) to more than all of it. Under perspective, displacement is 99% of the mean loss on LEVIR-CD but 50% to 76% on the others, and 50% to 97% of the mean damage is hidden.

LEVIR-CD has images of 1024 × 1024 pixels, JL1-CD of 512 × 512, the others of 256 × 256. A rotation or a scale change moves the content of a large image further, so *r* depends on the image size as well as on the size of the objects.

## Which LEVIR-CD pairs swap

Pairs of detectors at least one point apart in both quantities whose order by the later-image loss is the opposite of their order by the earlier-image loss or by the damage *D*. "Without the six" leaves out ChangeFormer, DMINet, and RDP-Net of UCD and FC-EF, FC-Siam-conc, and STANet of Open-CD, whose clean IoU is 66 to 77; the last three are off their published IoU. Intervals: 95%, the 21 detectors resampled; resampling the test images instead gives 66% to 78% for the shift by eight pixels.

| Test | against the earlier image | without the six | interval | against *D* | without the six |
|---|---|---|---|---|---|
| Shift by 4 pixels | 22 of 28 | 0 of 0 | – | 27 of 36 | 0 of 0 |
| Shift by 8 pixels | 66 of 89 | 0 of 3 | 48% to 97% | 64 of 91 | 0 of 7 |
| Shift by 16 pixels | 80 of 158 | 24 of 75 | 29% to 73% | 78 of 155 | 22 of 72 |
| 8 pixels on both axes | 97 of 141 | 24 of 50 | 44% to 92% | 90 of 127 | 19 of 37 |
| CAD | 58 of 161 | 16 of 83 | 18% to 58% | 61 of 164 | 16 of 79 |
| CARGO, strongest | 48 of 164 | 14 of 83 | 13% to 51% | 49 of 160 | 14 of 81 |
| NRCD, distortion | 39 of 141 | 6 of 71 | – | 35 of 130 | 9 of 67 |
| NRCD, perspective | 18 of 175 | 7 of 86 | – | 39 of 167 | 10 of 81 |
| NRCD, rotation | 13 of 171 | 0 of 75 | – | 89 of 180 | 36 of 80 |
| LEVIR-CD+, 8 pixels | 60 of 98 | 18 of 41 | – | 55 of 93 | 17 of 41 |

**The two losses without displacement do not always agree.** The loss from the earlier image and *D* are both free of displacement. For shifts, CAD, CARGO, and LEVIR-CD+, they order every pair that is at least one point apart in both alike (93 of 93 pairs at eight pixels). Under NRCD's perspective, 14 of 166 pairs differ (without the six, 4 of 86); under its rotation, 73 of 184 (30 of 88). Under strong warps, the two are therefore not interchangeable, and both contain failures on warped input.

**Failure on warped input.** *D* also contains what a detector loses because it cannot read a warped image, however well the two images match. To measure this part, both images and the label were warped together, which keeps the pair aligned (21 LEVIR-CD detectors and 17 JL1-CD detectors, NRCD's three warps and a shift by eight pixels of whole images). On LEVIR-CD, the median loss was 3.6 points under rotation (31.5 for the seven UCD detectors, 1.8 for the others), 7.2 under perspective (14.3 and 5.6), 0.9 under distortion (1.2 and 0.8), and 0.5 for the shift (1.0 and 0.4). Subtracting it from *D* changes the pair counts as follows:

| Test (whole images) | later loss against *D* | without the six | later loss against *D* minus this part | without the six | earlier loss against *D* | against *D* minus this part |
|---|---|---|---|---|---|---|
| Shift by 8 pixels | 83 of 111 | 19 of 27 | 65 of 106 | 1 of 20 | – | – |
| NRCD, distortion | 35 of 130 | 9 of 67 | 30 of 140 | 2 of 71 | 0 of 127 | 0 of 132 |
| NRCD, perspective | 39 of 167 | 10 of 81 | 9 of 177 | 5 of 85 | 14 of 166 | 7 of 171 |
| NRCD, rotation | 89 of 180 | 36 of 80 | 23 of 178 | 6 of 81 | 73 of 184 | 11 of 181 |

On JL1-CD, no detector depends much on this part under rotation: the median loss was 1.3 points when both images were rotated (range: -0.8 to 3.1), but 43.3 when only the later image was, and *D* was 40.6. Medians for the other tests, in the order both images, later image, and *D*: perspective 3.3, 39.2, and 38.1; distortion 0.6, 5.8, and 5.0; shift by eight pixels 0.3, 3.8, and 2.8. Among the LEVIR-CD and JL1-CD detectors, large failures on rotated input are thus specific to the seven UCD ones; for the 31 other detectors, *D* is mostly damage from the misregistration itself.

**On the other datasets and tests** (added on 25 December 2026, GVLM on 26 December). Medians over the detectors of Table I, in points: loss when both images are warped, and *D*.

| Warp | EGY-BCD | CLCD | SYSU-CD | GVLM |
|---|---|---|---|---|
| Rotation | 23.8 and 26.6 | 5.4 and 18.1 | 12.6 and 22.9 | 4.5 and 8.1 |
| Perspective | 37.9 and 43.6 | 12.0 and 17.5 | 36.6 and 19.2 | 10.6 and 9.6 |
| Distortion | 1.2 and 1.1 | 0.4 and 0.2 | 0.2 and 1.3 | 0.2 and 0.2 |
| Shift by 8 pixels | 11.8 and 20.6 | 1.7 and 2.9 | 6.6 and 3.1 | 1.3 and 1.5 |

This loss is therefore not a part of *D*: it can exceed *D*, since both images are then distorted and have black corners. Subtracting it is a check, not a decomposition. For the other published tests on LEVIR-CD, it is small: 0.8 points for CARGO, 0.9 for CAD, 0.2 for eight pixels on both axes. Subtracted there, 49 of 168, 46 of 161, and 88 of 128 pairs are ordered opposite to *D*.

**The example of Fig. 1(d).** On EGY-BCD under rotation, *D* is 25.3 points for BIT and 7.1 for BTC-B; with both images rotated, they lose 21.9 and 2.1. After subtraction, BTC-B has the larger rest (5.0 against 3.3). The example shows that the fixed label hides a large difference in damage; it does not show that BIT is more sensitive to misregistration itself. With the corners of the rotated image filled by reflection instead of black, *D* is 20.4 and 7.7.

Other ways to count, against the earlier image:

- By score after the shift instead of loss, 2 of 143 pairs swap at eight pixels.
- Of the 89 pairs at eight pixels, eight have clean IoUs within five points of each other; one of them swaps. For 65 of the 66 swapped pairs, both gaps have 95% intervals that exclude zero (images resampled).
- Without the four Open-CD models that are off their published IoU (three of them among the six), 34 of 47 pairs swap at eight pixels, 46 of 103 at 16, 49 of 81 for eight pixels on both axes, and 36 of 64 on LEVIR-CD+; against *D*, 34 of 51, 44 of 100, 49 of 73, and 35 of 63.
- At eight pixels, leaving out these four or any one detector keeps at least 66% of the pairs swapped, as do minimum gaps of 0.5 to 3 points. The seven UCD detectors alone swap 4 of 14 pairs. For loss divided by clean IoU, 59% swap at eight pixels and 19% at 16.
- On the other datasets at eight pixels, 0 of 6 pairs swap on CLCD, 0 of 63 on JL1-CD, and 0 of 20 on SYSU-CD; EGY-BCD and GVLM have no pair at least one point apart in both. At 16 pixels: EGY-BCD 1 of 4, GVLM 0 of 2, CLCD 0 of 14, JL1-CD 0 of 119, SYSU-CD 0 of 23.
- Without a minimum gap, all 210 pairs count: 124 (59%) swap at eight pixels, 117 (56%) at four, and 106 (50%) at 16.
- With F1 instead of IoU, 42 of 61 pairs swap at eight pixels and 55 of 125 at 16. With the mean IoU of the 117 images that contain change instead of the pooled IoU, 70 of 104 and 51 of 143. The swaps at eight pixels therefore do not depend on the score, but at 16 pixels, they are fewer for both than for the pooled IoU (80 of 158).

## When the vote fails

- **MineNetCD.** False answers made this blind test fail: 4 of the 13 answers for shifts, with at most 15% allowed.
- **Small losses.** Answers for a true loss below three points are false by definition: 13 of 68 cases in the warp test and 6 of 20 in the tile test (Table III). Their shares were still close: the errors were at most 0.12.
- **Detectors on a dataset that they were not trained on:** 20 of 40 answers were false. FOTBCD 4 of 13, WHU-CD 0 of 11, S2Looking no answer, NJDS 9 of 9, TUE-CD no answer, SpaceNet 7 7 of 7. On the first five, the targets are BIT and A2Net retrained on LEVIR-CD without shifts, with random shifts and a fixed label, and with random shifts and a moved label (first seed), each under four shifts. On SpaceNet 7 they are BIT, A2Net, and DMINet trained on LEVIR-CD, under all seven warps.
- **How far off the shares were on new data.** On unseen SpaceNet 7 regions, the errors reached 0.34. The detectors were weak there and on WHU-CD: their clean IoU was at most 7 and at most 47.
- **Labels instead of a vote.** Labeling 32 image pairs of the test set and using them in place of the vote gives a mean absolute error of 0.08 to 0.09 in the warp test.
- **A warning sign that needs no labels** (found after the fact, so treat it as a hint): the IoU between the detector's own clean map and the vote. It was at least 40 in 441 of the 445 answered cases of the warp test and at most 34 in all 31 answers on FOTBCD, WHU-CD, and SpaceNet 7. It does not flag MineNetCD (41 to 47), and refusing all answers below 40 on the new datasets would also refuse 20 correct ones.
- **Threshold.** With a threshold of two points instead of three, the mean absolute error of the vote is 0.034 (shifts) and 0.040 (other warps), with 11 of 30 and 3 of 14 false answers; with five points, 0.028 and 0.027, with 11 of 68 and 5 of 35.
- **Order of detectors by damage.** On the six datasets other than LEVIR-CD (1,220 pairs at least one point of damage apart, 726 of them on JL1-CD), the vote misorders 9.2% and the fixed-label loss 3.7%. By dataset, the vote does better on GVLM (5.2% against 11.5%) and about as well on EGY-BCD (11.7% against 10.2%).
- **By warp:** 0.025 for rotation, 0.032 for perspective, and 0.100 for optical distortion.

## File formats

All counts are pixels. Scores are pooled: sum over images first, then divide. Warps are named `RR` (random rotation), `RP` (perspective), `OD` (optical distortion), and `T:4` to `T:32` (shifts in pixels).

| File | Array and axes |
|---|---|
| `evidence/e0a/<dataset>.npz` | `c0`: clean counts [detector, tile, (tp, fp, fn)]. `c`: [detector, tile, shift 4/8/16, later/earlier image moved, zero/crop/reflect border, fixed/moved label, (tp, fp, fn)]. `groups`: the image that each tile belongs to |
| `q17/frozen`, `q45_recent/.../counts` | `count`: [image, warp, detector, reference, 8 areas] |
| `q53_recent2/.../*_btc_counts.npz` | `counts`: [image, warp, reference, 8 areas] |
| `q15/sealed` | `count`: [estimate, warp, 8 areas]; `mi`: index of the detector; `method`: `one_k` uses only peer *k* |
| `q44_scene/.../counts.npz` | `truth`: [region, training set of the target, warp, target, 8 areas]. `proxy`: [region, training set of the target, training set of the voters, warp, target, vote/own map, 8 areas]. `LEVIR`: trained on LEVIR-CD; `local`: trained on other regions of SpaceNet 7 |
| `q56_blind/counts` | `main_*`: `counts` [detector, warp, image, pair of maps, (intersection, union)]; `earlier`: the same for the earlier image warped and a fixed label. `window_*`: the tile test, [detector, shift 4/8/16, tile, pair of maps, (intersection, union)] |
| `q57_warped_clean/counts` | `counts`: [warp, image, pair of maps, (intersection, union)]; `crop:4` to `crop:16` are the shifts of the tile test |
| `q59_published_tests/counts` | `counts`: [warp, scored region, image, pair of maps, (intersection, union)] |
| `q61_levir_plus/counts` | `counts`: [detector, shift, image, pair of maps, (intersection, union)]; `earlier` as above |
| `q64_outline/regions.npz` | One row per labeled region: area and log ratio of the edge strength, later over earlier image, for the three measures |
| `q64_outline/follow_sysu.npz` | One row per region and shift; per detector, the covered fraction of the region in the clean map, and of the parts that only the unmoved (`old`) or only the moved region (`new`) covers |
| `gpu/observed/g2/counts/counts.npz`, `q11/result/frozen/counts.npz` | `counts`: [pair, (detector,) label position, (tp, fp, fn)]; positions: official label, both parts moved to image 1, to image 2, and the same after turning the offset by 90, 180, and 270 degrees. `main`: the 573 pairs with an offset of one to eight pixels |
| `q36/receipts` | `count`: [image, target, shift 4/8/16/32, reference, fixed/moved/clean, (intersection, union)]; in `blind.npz`, reference 3 is the vote |
| `nrcd_work/results/b1b3` | `counts`: [tile, warp, slot, (tp, fp, fn)]; slot `clean_V` is the clean map and `P2_V` the output with the earlier image warped, both against the fixed label on valid pixels |
| `analysis_20261211/e3` | `loss`: per detector and warp, in points. `S1`: later image warped, fixed label. `S2`: earlier image warped, fixed label. `S3`: later image warped, moved label. The other keys are scores that the paper does not use |

The eight areas are, in this order: valid pixels, clean map, output, reference, moved reference, and the overlaps of clean map and reference, output and reference, and output and moved reference. Pairs of maps are named in `keys`: `C` clean map, `P` output with the later image warped, `P2` output with the earlier image warped, `TC` displaced clean map, `Y` fixed label, `TY` moved label, `C256` clean map of the whole 256-pixel tile.

## Detectors

Names without a prefix are models of the UCD framework (`SiamUDiff` is FC-Siam-diff). Prefixes: `oc:` Open-CD, `jl1:` JL1-CD, `cf:` CFNet, `elgc:` ELGC-Net, `drc:` DiffRegCD, `ddpmcd:` DDPM-CD, `cfv6:` the official ChangeFormer checkpoint.

`checkpoints.tsv` lists the source, the file, its SHA-256, the clean IoU in the warp test, and, where the authors report a comparable score, ours beside theirs. 26 checksums were recorded when the files were downloaded and equal those on the model pages on 25 December 2026; 44 are taken from the pages; for ChangeFormer and DDPM-CD on DSIFN we recorded none.

- **Published scores.** Nine of the 13 Open-CD models are within 1.3 points of their published IoU; FC-EF, FC-Siam-conc, FC-Siam-diff (5.5 to 8.7 points below), and STANet (6.2 above) are not. The 17 JL1-CD models are within 0.3 points of the published mean IoU, except LightCDNet (2.0 above). The 35 UCD models match the IoU in the README of that framework (`data/frame_audit/q56_blind/ucd_published.tsv`): 27 within 0.1 points on whole tiles; the other eight (GVLM, and ChangeFormer on CLCD), for which we stored only counts without a few border pixels, within 0.4. The three UCD models among the six weaker detectors are thus as weak as published.
- **Tile size.** The detectors were run on 256-pixel tiles. Fourteen of the 17 JL1-CD configurations were trained on 512-pixel images.
- **A2Net.** The UCD release returns the coarsest of its four output maps, which explains part of its low clean IoU (50 on LEVIR-CD).
- **DiffRegCD.** Rows named `drcw:` are DiffRegCD with its registration switched on. The released test code computes the registration but does not use it. Its clean IoU on LEVIR-CD then falls from 77 to 28, so these rows are not among the 72 detectors. Without registration, its output follows the later image like that of the others: 87% of the output that fits only one label position fits the moved one (other detectors: 78% to 89%). Its recovered share on LEVIR-CD is low (40%) because its damage is large, 23.8 of 39.4 points.

## Values taken from stored summaries

For these values the package holds a stored table, not the counts per image behind it:

- Table I, rotation, "Earlier", and the same column of Table II: 42 of 69 detectors (the other 27 are checked against raw counts).
- Table II: *r* for distortion, CAD, CARGO, and both axes (counts pooled over the test set) and the values for 256-pixel crops (below).
- Table III: the tile-test row and MineNetCD (counts pooled over the test set).
- Section III-B: the retrained detectors (69% and 56%; before retraining, 88% and 61%, on the supplementary page).
- Table I, "Overlap": one stored pair of values per detector (`q8/sealed`), not counts per tile.
- Section III-D: the 17 JL1-CD detectors with both images rotated (1.3 points). Table II, distortion with the earlier image warped: 14 of 21 detectors.
- Section III-D: regions deleted or added at random (the largest gap of 0.46; the 312 cases, on the supplementary page).
- Table I, note: the change of an intact map's own score when it is warped together with its label (`intact_score.tsv`, from `intact_score.py`; 27 UCD detectors, LEVIR-CD, EGY-BCD, CLCD, SYSU-CD, six published warps). The printed bound of 0.3 points is NRCD's distortion on EGY-BCD, and the 2.2 its perspective there. For CARGO, this script takes the early scoring region of `published.py` (see the note under the table above), not that of `cargo_region.py`; the median over its seven detectors is 0.06 points.
- NRCD's nine detectors (below): their losses are quoted from that paper; this package holds no file for them.
- Section IV: 33 of the 40 answers on other datasets.

## Results that the paper no longer prints

The numbers and statements that left the text on 28 and 29 December 2026 are in `SUPPLEMENT.md`, each with a check. The list below is older (25 December 2026); where an item also appears on that page, the page is the checked version. The first two speak, at least in part, against our own conclusions:

- **One random peer does as well as the vote.** In the warp test, the estimate from a single peer drawn at random has a mean absolute error of 0.03, as the vote does. The vote mainly protects against a bad peer.
- **Ordering detectors by damage.** In the warp test, the vote's estimate of the damage, *J*(*C*, *Z*) − *J*(*P*, *TZ*), misorders 0.8% of the LEVIR-CD pairs that are at least one point of damage apart, and the fixed-label loss 42%. On the other datasets, the vote does worse than the loss (9% against 4%).
- **Shifts of 16 pixels.** Moving the earlier image, or the later image with its label, costs each of the 35 detectors on LEVIR-CD, EGY-BCD, and GVLM at most 12.7 points (5.3 at eight pixels).
- **Width of the changed regions** (mean run of changed pixels along rows and columns): LEVIR-CD 24, EGY-BCD 38, GVLM 56, CLCD 57, JL1-CD 85, SYSU-CD 93.
- **Borders.** On EGY-BCD, reflected borders raise the median damage from 0.1 to 0.4 points; zero-filled ones raise it to 11.8.
- **Objects of SYSU-CD.** Over the seven detectors and three shifts, 20% to 42% of the detected objects gave a clear answer (moved or stayed).
- **After subtracting the loss of jointly warped pairs from *D*,** loss and damage disagree on 69% (eight pixels on both axes), 29% (CAD), 29% (CARGO), 21% (distortion), 5% (perspective), and 13% (rotation) of the LEVIR-CD pairs. Before, the shares were 71%, 37%, 31%, 27%, 23%, and 49%.
- **Joint rotation of both images, with the damage *D* in brackets** (medians, points): seven UCD detectors on LEVIR-CD 31.5 (38), EGY-BCD 23.8 (26.6), SYSU-CD 13.3 (22.1), CLCD 5.4 (18.1), GVLM 4.5 (8.1; A2Net alone: 32.1 and 30.3); 14 other LEVIR-CD detectors 1.8 (28.4); 17 JL1-CD detectors 1.3 (40.6).
- **Smaller images raise *r*.** On 256-pixel crops of LEVIR-CD, the *r* of NRCD's distortion, perspective, and rotation is 0.88, 0.29, and 0.19 (UCD detectors), against 0.59, 0.14, and 0.08 for whole images.
- **Parameters of the published warps.** CAD (from its code, whole images): rotation up to ±2°, shift ±2%, scale ±3%, perspective 0.05. CARGO, strongest: shift ±25 pixels, scale 0.80 to 1.25. NRCD: distortion ±0.3, perspective 0.5, rotation ±180°.
- **The shown fraction *v*** used in this file is the shown damage divided by the damage *D*, that is, [*J*(*TC*, *Y*) − *J*(*P*, *Y*)] / *D* for *D* > 0. The paper describes it in words.

Removed earlier:

- At eight pixels, the choice of the moved image changes no loss on CLCD, JL1-CD, or SYSU-CD by more than 1.9 points; at 16 pixels, the CLCD medians are 4.7 (later) and 1.8 (earlier). Shifting only the clean map costs a median of up to 2.1 points there.
- For eight pixels on both axes on SYSU-CD, DPP-Mamba's paper reports losses of 14 to 16 points; ours are at most 7.4.
- NRCD's published rotation losses are within 1.4 points of what *r* = 0.08 gives. They rank its nine detectors almost by clean IoU (Kendall 0.83); those for perspective (0.50) and distortion (0.67) less so.
- The seven UCD detectors swap 4 of 14 pairs. For loss divided by clean IoU, 59% swap at eight pixels and 19% at 16. On EGY-BCD and GVLM, 1 of 6 pairs swaps at 16 pixels.
- In the warp test, the loss misorders 4% of the pairs by damage outside LEVIR-CD, 11% on EGY-BCD and GVLM.
- **The bound.** Let damage delete the same fraction of the map everywhere or add false alarms outside both labels, let the moved clean map score against the moved label what the clean map scores against the label, let both labels have the same area, and let *r* be at most 1. Then *v* = *r* · U_mov / U_fix ≤ *r*, where U_mov and U_fix are the areas of the unions of the damaged map with the moved and the fixed label. Uneven damage, such as misses where the labels overlap, can break it.

## Choices that the paper does not spell out

- **Warps.** Images are resampled bilinearly, except under rotation (nearest neighbor, as in NRCD's script); labels and maps always by nearest neighbor. The shifts of the warp test are not whole pixels, those of the tile test are.
- **Borders of the three other published tests** follow their sources: reflected for eight pixels on both axes, zero-filled for CAD, and none for CARGO, whose crops are taken from larger images. Border pixels are never scored. In CAD's released code, the perspective has torchvision's default probability of one half, so we apply it to half of the pairs; rotation, shift, and scale go to all of them.
- **Intervals.** The unit that is resampled is a whole image for LEVIR-CD and JL1-CD, a cluster of neighboring tiles for EGY-BCD (390 clusters, `data/frame_audit/evidence/braw/egy.npz`), and a single 256-pixel tile for CLCD, GVLM, and SYSU-CD, whose tiles were cut from larger images. The intervals of these three may therefore be somewhat too narrow. Resampling blocks of 4, 16, and 50 consecutive tiles instead gives [0.9, 2.6], [4.9, 6.6], and [1.4, 1.9] for the later image.
- **Displaced clean map in the tile test.** The shifted window needs pixels from outside the clean window, so this map was cut from a prediction on the whole 256-pixel tile, and its loss is measured from the clean score of that same prediction. Measured from the clean score of the 224-pixel window instead, its loss differs from the later-image loss of the 35 detectors by a median of 0.98 points and at most 4.71 (with the tile's own clean score: 0.4 and 2.6; the caption of Fig. 2 gives both medians).
- **Shuffled ratios** (note of Table II; post hoc). Each detector's later-image loss at eight pixels is divided by its clean IoU, the 21 ratios are dealt out to the detectors at random, and Kendall's τ of the resulting losses with the clean IoU is averaged over 5,000 draws (0.62; measured: 0.86). A loss that is the same fraction of every clean score already gives a high τ; the measured one is higher.
- **Outlines** (post hoc). A region counts as sharper in the later image if the mean image gradient along its outline is larger there, by one of three measures: the gradient as it is (`plain`), divided by its mean over the bounding box plus 16 pixels (`box`), or divided by its mean over a ring just outside (`ring`). The paper gives the range over the three; the objects of SYSU-CD were split by `box`. JL1-CD is missing because its images were not at hand. Percent of the changed area with the sharper outline in the later image (`box`, `plain`, `ring`): LEVIR-CD 93.5, 81.7, 87.8; EGY-BCD 94.1, 99.8, 89.9; GVLM 98.7, 99.5, 96.7; CLCD 64.3, 82.9, 78.0; SYSU-CD 58.1, 52.7, 63.7.
- **Outputs that moved.** An object's output "clearly moved" if it covers at least half more of the part that only the moved region covers than of the part that only the unmoved region covers, and "clearly stayed" in the reverse case; objects whose outputs cover both parts or neither are left out. Counted over all detected objects instead, 12% to 38% of those sharper in the later image clearly moved, against 6% to 13% of the others. The ranges in the paper cover seven detectors and three shifts (8, 16, and 32 pixels). At eight pixels alone, 20% to 27% of the objects clearly moved or stayed, and the output moved for 60% to 81% of those sharper in the later image and 23% to 40% of the others.
- **Real offsets.** The offset of an S2Looking pair is the median of a dense optical flow (DIS) around the labeled changes, one vector per pair. The estimate is rough, and real offsets vary with height within a pair; the turned offsets are the control. Of the 1,000 test pairs, 2 have no usable estimate, 100 are below one pixel, 573 lie between one and eight (median 3.5), and 325 above (up to 238). The outlines of the two label layers fit the edges of their own image within two pixels on each axis in 69% and 74% of the pairs, and those of the other image in 4% and 6% (within two pixels in straight distance: 54% and 59% for their own image); a random position within the search range would do so in 2.3%.
- **CARGO's *r*** (0.38) is the mean over five random draws of the warp (0.378 to 0.392).
- **Retrained detectors** were scored with zero-filled borders, as in the warp test. With cropped borders, the fractions 69% and 56% become 85% and 60%. The fraction grows with the shift. BIT, before and after retraining: 80% and 62% at four pixels, 88% and 69% at eight, 92% and 72% at 16, 95% and 90% at 32; A2Net: 55% and 52%, 61% and 56%, 72% and 62%, 89% and 79%.
- **Median of the other detectors** (Table III, "Med."): used whenever at least one other detector loses three points or more.
- **Voters.** In MineNetCD, SpaceNet 7, and the tests on a new dataset, three fixed detectors vote (ChangeFormer, RDP-Net, FC-Siam-diff). The newer detectors were judged by the released detectors of the warp test and did not vote for each other.
- **Duplicates.** We compared every test pair with the training and validation pairs of its dataset, both by pixel hash and by the correlation of small gray copies. No exact or near copy was found for CLCD, EGY-BCD, GVLM, JL1-CD (training pairs only), LEVIR-CD, and SYSU-CD. One of the 19,355 MineNetCD test pairs is an exact copy of a training pair (test pair 14541, training pair 24484). WHU-CD and DSIFN were not checked. This does not exclude neighbors: the tiles of EGY-BCD come from four cities, and its 1,218 test tiles share 3,784 edges with training or validation tiles.
- **The sixteen studies in Section I** are the remote sensing studies with simulated misregistration that the paper cites, not a systematic survey. Read from their text, figures, or code: NRCD, CARGO, CAD, PINF-RCAF, AERNet-CD, Goudemant et al., ChangeJEPA, and DPP-Mamba warp the later image and keep the label fixed (CARGO also has one series with the earlier image warped); SEED and MatchCD warp the later image and do not say where the label sits; E2ECDNet (arXiv 2307.15128) warps the later image and moves the label with it; ChangeRD and DiffRegCD warp the earlier image and keep the label fixed; ChessMamba warps the earlier image and does not mention the label; Zhao et al. (arXiv 2401.05157) distort the later image of one scene and the earlier image of the other, with a fixed label; Morphing Through Time says neither. SemDINO (arXiv 2606.09772), found later, also shifts the later image (by 1 to 3 pixels) and is not counted.
- **Quoted results of CARGO.** With the earlier image warped, its detector on LEVIR-CD lost 7 points of IoU (our median: 12). Its recovered share is 89% in F1 and 85% after conversion to IoU. On WHU-CD and DSIFN, the choice of image made a smaller difference than on LEVIR-CD.
- **ChangeJEPA** shows the same contrast between datasets in its published scores: from two to eight pixels, both of its models lose 23 points on LEVIR-CD+ but only 3 and 5 on SYSU-CD.
- **Few and similar detectors.** PINF-RCAF and DPP-Mamba each compare three detectors within five points of clean IoU on LEVIR-CD. In both, the detector with the best clean score lost less than the one with the worst.
- **Quoted losses of PINF-RCAF.** Its clean scores, from which we convert the losses, are those on the validation images of LEVIR-CD; the paper does not say which images its shifted scores come from.
- **One fixed shift.** BIT trained and tested with the same shift in every pair, as in SEED (arXiv 2601.07805), lost 2 points in the tile test (three seeds, `code/frame_audit/gpu/g3/`; not in the paper); that paper reports 3 for its own detector. A shift that is the same everywhere can be learned; random shifts were not.
- **Two machines.** The CLCD outputs were made on two machines; scores of the same map differ by at most 0.025 points.

## Runs that the paper does not mention

- DiffRegCD with its registration step on LEVIR-CD, SYSU-CD, and DSIFN (see "Detectors").
- Two detectors trained on WHU-CD (DDPM-CD and DiffRegCD) in the tile test on 256-pixel tiles, eight pixels: losses of 23.7 and 17.0 points for the later image, 7.6 and −0.1 for the earlier, and *D* of 14.6 and 7.1. These two were not selected by the entry rule of a planned test on that dataset, which was not run for lack of eligible detectors.
- ChangeFormer on DSIFN, the 68th detector of the tile test, at eight pixels: losses of 5.2 points for the later and 1.9 for the earlier image, and *D* of 1.4.
- Regions deleted at random: if each region of the UCD detectors' clean maps on LEVIR-CD is deleted with probability one half and the map is then rotated, the fixed label shows a loss of 2 points and the rotated label one of 32.
- SCanNet on SECOND (entry L2 in the log).
- An object-level score: seven UCD detectors on LEVIR-CD, an object counts as found if the output covers at least half of it. Its F1 falls by 3, 9, and 52 points at 4, 8, and 16 pixels, where the pixel IoU falls by 11, 24, and 39. Small shifts therefore matter less to readers who count buildings.

## The scripts in `code/`

They are in their original folders and expect the images, the weights, and the saved predictions under `~/nrcd_work` (or `NRCD_WORK`), so they document the method but cannot be run from this package alone. Each is the last version that we ran; in a few, only default paths differ from the version on the rented machines. Comments may name files of the original project that are not included.

| Script | What it does |
|---|---|
| `code/scripts/nrcd_rescore.py`, `run_conditions.py`, `run_b1b3.py` | Warp test: NRCD's warps after its released script, random streams, valid pixels, counts per tile for either image warped |
| `code/analysis_20261211/e0_run.py` | Tile test |
| `code/analysis_20261211/predictors.py` | Loads the detectors outside UCD |
| `code/analysis_20261211/common.py`, `e3_scores.py`, `l2_s2l.py`, `train_j2.py` | Stored losses under rotation; the S2Looking split by visible image; retraining |
| `code/frame_audit/peer.py` | The vote and the share, with abstention, for your own masks. Its `offsets` are whole pixels (dx, dy), positive to the right and down |
| `code/frame_audit/q8/`, `q10/`, `q13/`, `q15/`, `q17/` | The vote in the tile test and in the warp test (estimates written before the labels are read), single peers, counts per image, intervals |
| `code/frame_audit/q56_blind/` | Displaced clean maps under every published warp; simulated damage |
| `code/frame_audit/q57_warped_clean/`, `q59_published_tests/`, `q61_levir_plus/` | Further displaced clean maps; the three published tests with either image warped; LEVIR-CD+ |
| `code/frame_audit/q65_coreg/` | Both images and the label warped alike: the warps (`arms.py`), inference on the rented card (`infer.py`), and the counts per image (`score.py`) |
| `code/frame_audit/q64_outline/` | Widths of the changed regions, labels against shifted copies of themselves, and which image shows an outline more sharply |
| `code/frame_audit/q11/`, `code/pilot_20261208/` | Labels moved by the estimated offsets on S2Looking; estimation of the offsets |
| `code/frame_audit/gpu/g3/` | Retraining with one fixed shift in every pair |

## Not included

Images and labels: please obtain them from the authors of the datasets. Weights: see `checkpoints.tsv`; the newer detectors come from the BAN, TTP, Changer, ChangeMamba, and BTC releases.

## License

- Code (every `.py` file): MIT License, see `LICENSE`.
- Counts, log, and documents (`data/`, `figs/data/`, `checkpoints.tsv`, `README.md`, `LOG.md`, `SUPPLEMENT.md`): Creative Commons Attribution 4.0 International, see `LICENSE-DATA`.
- `paper/body.tex` is the text of the paper and is included only for the check; neither license covers it.

Numbers quoted from other papers are those papers' results. The datasets, the published weights, and the code of the detectors are not part of this package and keep their own terms.
