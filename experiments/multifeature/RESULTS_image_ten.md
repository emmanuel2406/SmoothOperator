# The ten-class image run: do the two-class findings survive?

Experiment A, fourth image run. Script `image_ten.py`; report `out/image10_report.txt`; predictions
`out/image10_predictions.txt`; second route `image_ten_recheck.py` → `out/image10_recheck.txt`; figure
`out/figR8_images_ten.png` (`figures_image_ten.py`).

**Short answer.** All five predictions hold. The mechanism carries over unchanged. What changes is the size of the
window: with all ten classes in one list, the list as a whole behaves like the closest class pairs did on their own.

## Why

The three finished image runs (`history/REFRAME_3_alignment.md`, Section 10) each blended images of two classes. With all
ten classes every image has close neighbours in several classes, and nearest pairs cross classes far more often
(`history/RESULTS_fmnist_neighbours.md`). So the two-class results could have been a best case.

## What was run

- One list with all ten FashionMNIST classes, at 100, 300 and 1000 images per class (nested).
- Nearest-pair blending of whole images, same sampler, judge and weight tracking as the earlier runs.
- 11 onsets per list, $r_0 = c\,h_n$ for $c$ from 0.25 to 1.25, where $h_n$ is that list's own median half-distance
  to the nearest image.
- 25 start images per class, 8 noise draws each: 2000 samples per cell, 33 cells, the same starts and noise in
  every cell.
- Measures: $\beta$ = mean weight off the largest image (the amount of blending); $\chi$ = mean weight on
  other-class images (no judge); $\hat\chi$ = the same predicted at the onset from the nearest pair; the share of
  outputs judged to have changed class. "At blending 0.20" is the onset where a list's $\beta$ first reaches 0.20.

The predictions were committed at 23:09:49 (`e52c8ef`); the run's first file was written at 23:14:22. The pass
marks came from the two-class runs only (`out/image10_calibration.txt`), so they were indirect.

## The predictions

| | Prediction | Pass mark | Result |
|---|---|---|---|
| T1 | $\hat\chi$ tracks $\chi$ in every cell with $\chi \ge 0.05$ | $\hat\chi/\chi$ in 0.8 to 1.3 | **Holds.** 1.02 to 1.27 in 25 cells, median 1.10 |
| T2 | Judged class changes track $\chi$ in the same cells | ratio in 0.7 to 1.3 | **Holds.** 0.90 to 1.03, median 0.95 |
| T3 | At blending 0.20 and 1000 per class, $\chi$ is higher than for a middling pair but bounded | 0.04 to 0.15 | **Holds.** 0.067 (95% interval over starts 0.057 to 0.076) |
| T4 | At blending 0.20, $\chi$ falls from 100 to 300 to 1000 per class | falling; 1000 at most 0.75 of 100 | **Holds.** 0.101, 0.080, 0.067; ratio 0.66 (interval 0.58 to 0.745) |
| T5 | Upper-body classes (T-shirt, Pullover, Coat, Shirt) do the crossing, at blending 0.20 and 1000 per class | they carry at least 0.55 of the other-class weight; at least 0.65 of theirs stays among the four | **Holds.** 0.68 (0.60 to 0.75) and 0.85 (0.78 to 0.92) |

The two guesses that were not pass marks also came out: $\chi$ at $r_0 = h_n$ is 0.38, 0.37, 0.37 for the three
lists (guessed 0.30 to 0.45), and Trouser and Bag have 0.028 and 0.024 at blending 0.20 (guessed under 0.03).

Two of these held narrowly, and that should be said:

- **T1 depends on its cut-off.** The largest ratio, 1.27, is in a cell with $\chi = 0.0502$. In the eight cells
  under 0.05 the ratio is 1.24 to 1.52. The predictor is above $\chi$ in all 33 cells, by 0.006 to 0.017. It is an
  upper estimate that is about 0.015 too high everywhere, which matters in relative terms only where $\chi$ is small.
- **T4's interval reaches 0.745 against a mark of 0.75.**

## The four questions

**1. Does the mechanism carry over?** Yes. Per cell the share of judged class changes is within 0.024 of $\chi$,
and $\hat\chi$ is within 0.017. Per start class at blending 0.20, $\hat\chi$ and $\chi$ correlate at 0.998.

**2. Is there still a useful window?** A narrower one. At 1000 per class:

| Blending | $\chi$, ten classes | $\chi$, class pairs on their own | Judged invalid, ten classes |
|---|---|---|---|
| 0.15 | 0.040 | | 0.067 |
| 0.20 | 0.067 | 0.001 to 0.073 over ten pairs, median 0.024 | 0.109 |
| 0.25 | 0.108 | 0.008 to 0.087 over the four pairs of the third run | 0.162 |

So the ten-class list sits where the closest pairs sat (T-shirt/Shirt 0.066, Pullover/Coat 0.073). The left panel
of the figure shows this over the whole range of blending. It differs a lot by class: Shirt 0.168, Coat 0.137,
Pullover 0.101; the other seven are between 0.024 and 0.049. No class keeps the 0.001 to 0.004 that the far pairs
had on their own: Trouser has 0.028, almost all of it to Dress.

**3. Does a longer list still lower $\chi$ at equal blending?** Yes, by less than for far pairs. From 100 to 1000
per class the ratio is 0.66 at blending 0.20, 0.66 at 0.15 and 0.55 at 0.25. The two-class runs gave 0.10 to 0.25
for far pairs and 0.35 to 0.61 for close ones. At an onset in each list's own spacing ($r_0 = h_n$) the list size
makes no difference (0.379, 0.373, 0.369), as before.

**4. Which classes cross, and into which?** At blending 0.20 the weight moves inside two blocks (right panel of the
figure). Upper body: Shirt→Pullover 0.061, Coat→Pullover 0.058, Shirt→Coat 0.051, Pullover→Coat 0.051,
Shirt→T-shirt 0.043, Pullover→Shirt 0.043. Shoes: Sneaker→Sandal 0.037, Sandal→Sneaker 0.036. Dress exchanges
with T-shirt, Coat and Trouser (about 0.02 each). Between the blocks there is nothing above 0.01.

## What it changes for step 5 of the story

Step 5 said that blending whole examples is safe where examples have neighbours in their own group, that on
images this holds for classes that are far apart, and that more examples make a given amount of blending safer.

- **"Far apart" has to be read per class against every other class, not per pair.** Trouser and Bag were the far
  pair, yet in the full list each has a nearer class (Dress; Shirt). Every class loses at least 0.024 at blending
  0.20, and the three closest upper-body classes lose 0.10 to 0.17.
- **The safe window on the full dataset is narrower.** Keeping $\chi$ near 0.04 allows blending 0.15. For the
  far pairs on their own it allowed 0.25 and more.
- **More examples still help, at the rate of the close pairs** (a factor 1.5 from 100 to 1000 per class, not 4 to
  5).
- **Step 3's mechanism is unchanged**, and the onset predictor can be used as it is, as a slightly high estimate.

## Read after the results (post hoc)

None of this was predicted.

- **The pairs add up to less than their sum.** For the ten pairs that were run on their own, the weight the two
  classes pass to each other inside the ten-class list is 0.73 of the pair's own $\chi$ (0.207 against 0.284,
  summed; `out/image10_recheck.txt`). Seven pairs are lower, two are higher (Sandal/Sneaker 0.036 against 0.026,
  Trouser/Dress 0.019 against 0.012), and Trouser/Bag stays at zero. The 35 pairs never run on their own add 0.126,
  against my guess of 0.2. That is why 0.067 came out near the bottom of my estimate (0.057 to 0.10). The lists,
  seeds and onsets differ between the runs, so this is rough.
- **T2's agreement is partly errors that cancel.** At blending 0.20 and 1000 per class, 0.065 of outputs are
  judged to have changed class, but only 0.033 have most of their weight on another class. The judge misses 0.15
  of the outputs that are at least 0.9 other-class, and calls 0.02 of the outputs with no other-class weight a
  class change. Per start class the judged share is off by 0.020 at the median and up to 0.087 (Sandal is 0.048
  too high on average, Dress 0.039 too low). The judge's accuracy is 0.88 overall and 0.68 on Shirt. So T2 holds
  for the list as a whole; it is not shown per class.
- **The block pattern weakens at later onsets.** At $r_0 = h_n$ the upper-body share falls to 0.55 and the
  largest single flows include Sneaker→Sandal 0.211 and Trouser→Dress 0.195.

## Limits

- One dataset, one list seed, one judge. The evidence is 250 start images, not 33 cells: every cell shares the
  same starts and noise. The intervals resample starts within each class.
- 25 starts per class make the per-class figures noisy; read them to about $\pm 0.03$.
- "Per class at blending 0.20" uses the onset where the whole list reaches 0.20. Classes differ in their own
  blending there (Bag 0.13, Trouser 0.26).
- The largest list is 1000 per class. The two-class runs went to 3000.
- The comparison with class pairs uses the earlier runs' lists and seeds, not sub-lists of this one.
- The second route reads the per-cell summaries, which come from the same samples as the report. It checks the
  interpolation and the tables (largest difference $6 \times 10^{-8}$), not the sampler.

## Reproduce

```bash
.venv/bin/python experiments/multifeature/image_ten.py --stage report
```

```bash
.venv/bin/python experiments/multifeature/image_ten_recheck.py
```

```bash
MPLCONFIGDIR=$TMPDIR/mpl .venv/bin/python experiments/multifeature/figures_image_ten.py
```

The per-sample files (`out/image10_raw/`) and the judge (`out/image10_judge_ten.pt`) are committed, as for the
earlier runs. The recheck and the figure need only the JSON files.
