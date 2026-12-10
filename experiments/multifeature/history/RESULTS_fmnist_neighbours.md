> **Moved to `history/` on 2026-12-10. An older document.** The current account of Experiment A is [`REPORT_experiment_A.md`](../REPORT_experiment_A.md), and [`README.md`](../README.md) says what in this document still stands and what is out of date. It is kept as a record and has not been updated. File paths in it are written from `experiments/multifeature/`, one folder up.

# Nearest pairs on FashionMNIST: how often do they differ in class?

A check that ties S1 to the image experiments. Numbers are in `out/fmnist_neighbours.txt`, written by
`fmnist_neighbours.py` (numpy only, training set, no model).

## Why

Nearest-pair S-PL blends a noisy point's two nearest training points. In S1, on sparse lists of independent
features, 94–100% of those pairs differ in a coarse feature from $k = 16$ up, and the blend then leaves the data
(`RESULTS_S1_R2a.md`). The image pipeline (`experiments/fmnist/esf.py::spl_denoise`) uses the same smoother. Whether
the S1 failure carries over depends on one number: the share of nearest pairs that differ at the coarse level, which
on images is the class.

## What was measured

A training image plus noise $\sigma\varepsilon$ (pixels in $[-1, 1]$, 784 dimensions), its two nearest training
images, and whether those two differ in class. 2000 queries per row, so the standard error is at most $0.011$. The
smoother acts for $\sigma$ up to about $h_\text{fine}$, half the median distance to the nearest image of the same
class, which is $3.5$–$5.0$ here.

## Result

Share of nearest pairs that differ in class:

| Classes | Images per class | $\sigma = 0$ | $\sigma = 2$ | $\sigma = 4$ |
|---|---|---|---|---|
| Sandal, Sneaker, Ankle boot (`s3`) | 100 | 0.137 | 0.197 | 0.310 |
| | 6000 | 0.073 | 0.141 | 0.268 |
| Sandal, Sneaker | 100 | 0.130 | 0.225 | 0.255 |
| | 6000 | 0.057 | 0.128 | 0.204 |
| Trouser, Bag | 100 | 0.020 | 0.020 | 0.025 |
| | 6000 | 0.001 | 0.011 | 0.038 |
| All ten | 100 | 0.267 | 0.340 | 0.445 |
| | 6000 | 0.152 | 0.260 | 0.407 |

With groups declared (`s2c2`: Sneaker, Sandal | Shirt, Coat), pairs that differ in *group*: at most $0.013$ up to
$\sigma = 2$ and $0.044$–$0.050$ at $\sigma = 4$, at every data size.

## Reading

- **The S1 failure does not carry over at face value.** On images most nearest pairs stay inside one class: the
  share that crosses is 6–31% for similar classes and under 4% for dissimilar ones, against 94–100% in S1. S1's
  lists are a worst case, with independent features and random training points. Image neighbours are close in
  every feature at once.
- **It gives the reason nearest pair works on images:** the data are dense at the fine level, so the two nearest
  points usually differ only there. That is a property of the data, not of the smoother.
- **It says when to expect trouble:** more classes (15–45% with all ten), fewer images per class (the share roughly
  halves from 100 to 6000 per class at $\sigma = 0$), and later onsets (it rises with $\sigma$).
- **The two-level run is the safe case.** In `s2c2` the level to keep is the group and the level to mix is the
  class. Pairs cross groups in under 5% of cases, so nearest pair there mixes classes inside a group, which is the
  intended behaviour.

## Limits

- A pair that crosses classes is a precondition for an invalid blend, not a measurement of one. Two similar shoes
  of different classes can blend into a plausible shoe. This check does not look at the blended images.
- Queries are training images plus noise, not points on a sampling trajectory.
- Distances are in pixel space, as in the pipeline.
