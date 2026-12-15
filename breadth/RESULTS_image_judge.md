# Check of the image judge on close class pairs

Written 2026-12-10. Script `image_judge_check.py`, raw output `out/image_judge_check.txt` (numbers also in
`out/image_judge_check.json`), criteria `out/image_judge_predictions.txt`. No sampler was run.

**Question.** For close class pairs the judge calls some outputs a change of class although they carry no weight
on other-class images. Is that the judge's error, or are the blended images really ambiguous?

**Answer.**

- **A clearly stronger judge cannot be had from the reserved images.** The planned test, whether the numbers
  shrink as the judge gets better, is therefore undecided for every pair.
- **T-shirt/Shirt, Pullover/Coat, Coat/Shirt: blending does not make these class changes.** Only 4% of the old
  judge's cases are ones a second judge repeats while reading all the real images involved as one class. About half
  are the old judge's alone. The rest sit on real images that the second judge also reads as the other class.
- **Sandal/Sneaker: the check could not decide.** There 37% of the old cases look made by blending, and the second
  judge calls more changes than the old one.
- **What stays open in every pair:** whether a real image that judges read as the other class is a judge error or
  a real look-alike. Only a stronger judge could tell, and there is none.

## Order of events

1. Judge design chosen on an inner split of the reserved training images (1000 / 200 per class). No list image
   and no blend was involved.
2. Old-judge reference values and the rebuild check computed. Script and criteria committed as `4393b70`
   (criteria file written 23:26).
3. New judges trained (from 23:29) and everything scored once.

One thing was seen before the criteria were committed, and the criteria file says so: in the script's self-test,
with the old judge standing in for the new one, 94% of the old T-shirt/Shirt cases already had real images the old
judge read apart. The rule for the second reading was written before that, but the outcome for that pair was
foreseeable.

## 1. The new judge is not materially stronger

New judge, per pair: the mean of 3 networks of the old architecture, 40 epochs (old: 10), with small shifts and
left-right flips, trained on the same 1200 reserved images per class. On the inner split this was the best of four
designs; one network trained on all ten classes was no better.

Accuracy on images no judge was trained on. $\rho$ is the new judge's error over the old judge's on the 6000 list
images; "materially stronger" was set beforehand as $\rho \le 0.8$ with $p < 0.01$.

| Pair | 600 reserved, old / new | 6000 list images, old / new | $\rho$ | $p$ (paired) | Materially stronger |
|---|---|---|---|---|---|
| T-shirt/Shirt | 0.855 / 0.865 | 0.861 / 0.861 | 1.00 | 0.92 | no |
| Pullover/Coat | 0.902 / 0.908 | 0.908 / 0.925 | 0.81 | $10^{-8}$ | no (just misses 0.8) |
| Coat/Shirt | 0.902 / 0.917 | 0.894 / 0.912 | 0.83 | $7 \times 10^{-7}$ | no |
| Sandal/Sneaker | 0.972 / 0.977 | 0.982 / 0.983 | 0.96 | 0.77 | no |
| Sandal/Dress (far) | 1.000 / 0.998 | 0.998 / 0.999 | | | |
| Bag/Ankle boot (far) | 0.997 / 0.995 | 0.998 / 0.997 | | | |

Two pairs improve by about 2 points, real but small; two do not improve at all. With 1200 images per class the
accuracy on T-shirt/Shirt stays near 0.86 whatever the recipe.

## 2. The rebuild of sampler outputs holds

Where the nearest pair never changed during a run, the output is $b + a_0 (x_0 - b)$ with
$b = \hat\lambda\, Y_{i_1} + (1 - \hat\lambda)\, Y_{i_2}$ and $x_0$ the noised start, regenerated from the run's seed.

- Largest pixel difference from the saved example outputs: 0.0006 (pixel range 2), over 261 to 359 examples per pair.
- The old judge on the rebuilt outputs repeats the saved verdicts in at least 0.9999 of samples.
- It covers 61 to 70% of all samples: 80 to 92% of the same-class blends, but only 30 to 57% of the outputs with
  high other-class weight. On the covered part the old judge's numbers match the full ones to within 0.02.

## 3. The two numbers, old judge against new

$A$ = share judged as changed among outputs with no other-class weight ($\chi < 0.01$) and weight 0.3 to 0.5 off
the largest image. $B$ = the same share among outputs with $\chi \ge 0.9$. Both judges on the same rebuilt samples;
brackets are 95% intervals from resampling the 200 start images.

| Pair | $A$ old | $A$ new | $A$ new / old | $B$ old | $B$ new | $(1-B)$ new / old |
|---|---|---|---|---|---|---|
| T-shirt/Shirt | 0.083 | 0.073 | 0.88 [0.69, 1.10] | 0.623 | 0.619 | 1.01 [0.85, 1.19] |
| Pullover/Coat | 0.066 | 0.051 | 0.77 [0.58, 1.02] | 0.804 | 0.817 | 0.94 [0.74, 1.19] |
| Coat/Shirt | 0.047 | 0.040 | 0.85 [0.55, 1.18] | 0.793 | 0.805 | 0.94 [0.60, 1.39] |
| Sandal/Sneaker | 0.027 | 0.040 | 1.47 [1.18, 1.95] | 0.917 | 0.880 | 1.45 [1.15, 1.93] |
| Sandal/Dress (far) | 0.000 | 0.001 | | 1.000 | 1.000 | |
| Bag/Ankle boot (far) | 0.001 | 0.000 | | 0.980 | 0.994 | |

The controls pass. Neither number moves much: a second judge of about the same strength gives about the same
$A$ and $B$. By the criteria the first reading is **undecided for all four close pairs**.

## 4. Where the old judge's cases come from

Each same-class blend the old judge called a change, under the new judge:

- **own**: the new judge calls no change.
- **real**: it calls a change and does not read the real images involved (the start and the two blended list
  images) as one class.
- **made**: it calls a change although it reads all those real images as one class.

| Pair | Old cases | own | real | made | New judge's "made" changes, share of all same-class blends | Agreement across seeds (one network's base rate) |
|---|---|---|---|---|---|---|
| T-shirt/Shirt | 260 | 0.44 | 0.52 | 0.04 | 0.010 | 0.66 (0.078) |
| Pullover/Coat | 199 | 0.52 | 0.44 | 0.04 | 0.008 | 0.73 (0.052) |
| Coat/Shirt | 559 | 0.61 | 0.35 | 0.05 | 0.008 | 0.59 (0.045) |
| Sandal/Sneaker | 424 | 0.29 | 0.35 | 0.37 | 0.026 | 0.70 (0.044) |
| far pairs | 2, 19 | | | 0.00 | 0.0002, 0.0004 | |

The same for $B$: outputs with $\chi \ge 0.9$ the old judge did **not** call a change. "real" here means the new
judge also calls none and reads the heavier of the two real images in the start's class.

| Pair | Old cases | own | real | made | Agreement across seeds |
|---|---|---|---|---|---|
| T-shirt/Shirt | 237 | 0.27 | 0.68 | 0.05 | 0.81 |
| Pullover/Coat | 170 | 0.31 | 0.61 | 0.08 | 0.86 |
| Coat/Shirt | 279 | 0.42 | 0.51 | 0.08 | 0.82 |
| Sandal/Sneaker | 120 | 0.25 | 0.30 | 0.45 | 0.71 |

Half blends of every image of the 1000-per-class list with its nearest same-class image show the same split
(part 2a of the raw output). The new judge calls a change in 0.069, 0.071, 0.073 and 0.035 of them. Of those,
0.86, 0.79, 0.88 and 0.44 are pairs whose two unblended images it already puts in different classes. It reads
10 to 13% of nearest same-class pairs apart in the three clothing pairs, 3% in Sandal/Sneaker, 0.2% in the far pairs.

## 5. Reading per pair, by the criteria

| Pair | First reading ($A$, $B$) | Second reading of $A$ | Second reading of $B$ | Across seeds, $A$ / $B$ | Write-up may say |
|---|---|---|---|---|---|
| T-shirt/Shirt | undecided | not made by blending | real other-class images read as the start's class | mixed / belongs to the image | same-class blends stay in class |
| Pullover/Coat | undecided | not made by blending | mixed | belongs to the image / same | same-class blends stay in class |
| Coat/Shirt | undecided | not made by blending | mixed | mixed / belongs to the image | same-class blends stay in class |
| Sandal/Sneaker | undecided | mixed | mixed | belongs to the image / same | the check could not decide |

The rule's wording for the first three pairs is "the earlier figure was judge error". That is too strong as it
stands, and the tables say why: the second judge's own $A$ is almost as high as the old one's. What the data show is
narrower. Blending makes few of these changes; the changes follow how a judge reads the real images.

## 6. What the write-up may now say about close classes

For T-shirt/Shirt, Pullover/Coat and Coat/Shirt: same-class blends are not made ambiguous by blending. A judge
calls 4 to 8% of them a change of class, but about half of those calls are not repeated by a second judge, and
nearly all the rest are blends in which the judge already reads one of the real images as the other class; changes
with all real images read alike are about 1% of same-class blends (0.02 to 0.04% in far pairs). So "an output is
invalid to the extent its weight sits on other-class images" holds for these pairs up to how a judge reads the
real images, which it gets wrong, by the labels, 7 to 14% of the time. The same holds from the other side: most
outputs that are almost wholly other-class images yet judged unchanged sit on real other-class images that both
judges put in the start's class. The write-up should not say that a better judge removes these cases: no
materially better judge could be trained from the reserved images, so whether such a real image is misread or
truly looks like the other class is open. For Sandal/Sneaker the claim should be left open: there a second judge
calls 2.6% of same-class blends a change while reading every real image involved as one class, the verdicts hold
across seeds, and this check cannot say whether those blends are ambiguous or the judges share an error.

## 7. Read after the results (post hoc)

- **The cases come from few start images.** In T-shirt/Shirt the old judge's 260 cases come from 87 of the 200
  starts and 20 starts hold 59% of them (new judge: 74 starts, 58%). The intervals above resample starts, so they
  already allow for this.
- **A judge's own boundary shows on unblended outputs.** In T-shirt/Shirt the new judge calls a change in 257 of
  15078 near-copies ($\beta < 0.01$); 230 of them come from three start images. The old judge does so in 19.
- **Sandal/Sneaker goes the other way from the clothing pairs,** with a judge that is no more accurate. One
  possible cause, not tested: the mean of two strappy sandals fills the gaps between straps and looks like a closed
  shoe. Looking at those blends would settle it faster than another judge.
- **A possible sharper statement, not tested:** count the weight on images *the judge reads* as the other class,
  instead of images labelled so. The split in section 4 suggests it would track judged class changes more closely
  for close pairs.

## Files

- Committed: `image_judge_check.py`, `out/image_judge_predictions.txt`, `out/image_judge_check.txt`,
  `out/image_judge_check.json`, this file.
- Not committed: the six new judges, `out/image_judge_check_judge_<pair>.pt` (1.1 MB each). With them present,
  `--stage all` reproduces the output without training.
