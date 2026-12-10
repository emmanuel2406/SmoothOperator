> **Moved to `history/` on 2026-12-10. An older document.** The current account of Experiment A is [`REPORT_experiment_A.md`](../REPORT_experiment_A.md), and [`README.md`](../README.md) says what in this document still stands and what is out of date. It is kept as a record and has not been updated. File paths in it are written from `experiments/multifeature/`, one folder up.

# Experiment A: plan

**Superseded on 2026-12-09.** The current plan is Section 7 of `REFRAME_3_alignment.md`. This file is kept for
its metric definitions and run descriptions. No longer current: the "depth and width" frame, "$4^k$ modes" as
the count that matters (it is the $2^k$ patterns of the level to keep), R2b and R2c (dropped), the prediction
that the ball's rule (ii) tracks `box`, pass-mark windows ($P(f \ge c) \ge 1/2$) as the headline, the summary
grid, and the upper edge quoted as $A/\sqrt{2\ln(2k/\varepsilon)}$.

**The plan in one paragraph.** R1 is the baseline: $k$ features, a smoother that handles each feature on its own,
a training set with every combination, all features at one scale. There the onset window holds up to $k = 64$.
Each run below changes one of those conditions and asks the same question with the same measurements: does the
window still hold as $k$ grows?

Status: R1, S1, S1b and R2a are done (`README.md`, `RESULTS_S1_R2a.md`). R2b, R2c and R2d are in progress.
Outcomes stated for runs not yet done are predictions.

## Question and claim

**Question.** A sample has $k$ features. When smoothing starts at noise level $r_0$, does the sampler still produce
something new without producing something invalid, and what must the smoother know about the features for that to
hold as $k$ grows?

**Claim, if the runs go as predicted.** The onset decides which level of each feature is left free. The smoother
decides what is done with that freedom. Only a smoother that treats the features separately *and* smooths inside
each one gives both kinds of novelty, and it keeps doing so as $k$ grows. Smoothers that do not know the features
either copy the training set or blend whole training points.

## Proposed frame: depth and width of one tree

A proposal for the team (decision 1 at the end). The rest of this plan was written features-first and is still
worded that way; nothing in the runs changes.

**One structure.** The data are a tree of splits ordered by size. A split's size sets when it settles as the noise
falls, so a level of the tree is a size and an onset time. Smoothing at a level keeps every level above it, merges
that level and blurs what is below. The window is the range of onsets that fall after the level above has settled
and before this one has.

**Two directions the tree can grow.**

| | What it is | Who covers it |
|---|---|---|
| **Depth** | One split per level, many levels | The theory report (multilevel path theorem), `rerun/theory_tree.py` |
| **Width** | One level holding many splits of the same size, side by side | This experiment |

"Features" are the splits that sit side by side in one level. Features of clearly different sizes are not a third
case: they are two levels, which is depth. The toy here is a tree of two levels, the groups and the fine values,
each holding $k$ parallel splits.

**What width adds that depth does not.**

- The level has $4^k$ modes, so no training set covers it, and the nearest training points are further apart than
  the splits. This is why coverage is the axis that scaling forces.
- Neither the onset nor the width can pick among splits of one size. Doing anything to one of them and not another
  needs knowledge beyond size: which directions the features are.
- If the sub-splits repeat across branches, an unseen combination is meaningful, and new combinations become
  possible.

**Where each run sits.**

| Run | Question about a wide level |
|---|---|
| R1 | Does the window survive as the level gets wider? |
| S1, S1b | What if the training data covers little of the level? |
| R2a, R2b | What if the smoother does not know the splits and works on whole training points? |
| R2d | What if it knows them only approximately (tilted)? |
| R2c | How unequal can the sizes be before one level becomes two? The boundary between width and depth |
| R3 (optional) | The same questions one level up |

The four cells below remain the way to read the results inside a wide level.

## Baseline and axes

| Axis | Baseline (R1) | Changed to | Run (label) | Tier |
|---|---|---|---|---|
| Coverage of the training set | every one of the $4^k$ combinations | a random sample of $N$ of them | **Sparse data (S1)** | core |
| What the smoother knows | each feature separately | only the two nearest training points | Nearest pair (R2a) | core |
| | | one shared radius | Ball (R2b); ball on sparse data (S1b) | core |
| Scales across features | all equal | a mix of fine and coarse | Scales (R2c) | core |
| Direction of the features | lined up with the smoother | tilted by $\theta$ | Tilt (R2d) | core, reduced |
| Level of the new combination | fine values, coarse kept | coarse values, from noise | Coarse combinations (R3) | optional |
| Analytic or trained smoother | analytic | small trained networks | Trained networks (T1) | optional |

The report uses the plain names. The labels in brackets are the ones in file names and code.

**What the baseline smoother is given.** Which directions are the features, each feature's four values, and (for
`splw`) which gap separates the groups. It is not given which combinations are in the training list. That is a
lot of help: the tilt run takes away the first, and the nearest-pair and ball smoothers have none of it.

**Coverage is the axis that scaling forces.** With a fixed training-set size, every added feature multiplies the
number of possible combinations by four, so coverage collapses as $k$ grows. S1 is therefore what scaling up
actually looks like, and it runs first.

## How to read the results: four cells

A sample is $k$ features, each with a coarse value (its group) and a fine value inside the group. The training set
is a list of combinations. A sampler can leave that list in two ways:

- **In-between value:** one feature lands between two values seen in training.
- **New combination:** every feature takes a value seen in training, but the combination is not in the list.

These come from two independent properties of the smoother:

| | No smoothing inside a feature | Smoothing inside a feature |
|---|---|---|
| **Features treated together** (score over whole training points) | Exact empirical score: copies | Nearest-pair S-PL, ball average: blends between whole training points |
| **Features treated separately** (each feature has its own score) | Part-by-part denoiser: new combinations, every value a seen one | Per-feature `box` or `splw`: new combinations and in-between values |

This table is not a second plan. It says which smoothers should survive each change of axis, and why.

**What is known before any run.** The exact score copies (Chen). The part-by-part denoiser makes new combinations
(Davin's `RESULTS_composition.md`). The per-feature smoothers never see the training list, so on sparse data their
curves are R1's by construction. The open result is the top-right cell: how nearest pair and the ball behave as
coverage, $k$, scale spread and tilt change. The experiment is a controlled demonstration with that one unknown,
and the report should say so.

**Timing.** Noise of size $r_0$ erases what is finer than $r_0$ and keeps what is coarser. A switch between a
feature's fine scale $a$ and its coarse scale $A$ leaves fine values free and coarse values fixed. Both kinds of
novelty at the fine level need $r_0 \gtrsim a$ and share one window. A new combination of *coarse* values needs
$r_0 \gtrsim A$, which gives up the source's coarse values: that is Davin's setting and R3, a different target.

**The limit: new is not the same as right.** In this experiment the true data are every combination, so an unseen
combination is valid by construction. A training list cannot say whether a missing combination is possible but
unseen, or impossible. Any sampler that leaves the list is assuming which: the exact score assumes nothing unseen
is valid, and a per-feature smoother assumes the features are independent. Where features really depend on each
other, the same mechanism produces impossible combinations at the same rate, which is the mode-interpolation
account of hallucination (Aithal et al., cited in `EXPERIMENTS.md`). Coverage sets how sharp the trade-off is:
with dense data a missing combination is evidence that it is impossible, and with sparse data it is no evidence
at all. So the claim is conditional: treating features separately is right when they are independent. The weight
$\eta$ in the optional coarse-combinations run (R3) is the knob that would probe this; the core does not.

**Trained networks** are what the project is explaining, not a step here. The analytic smoothers are controlled
stand-ins for what training does to the score. The report links the cells to results the project already has:
Davin's plain U-Net makes new combinations and his U-Net with a global layer memorises, which are the two rows.

## Terms

| Term | Meaning |
|---|---|
| Feature | One coordinate, with values $\{\pm A \pm a\}$: coarse sign $\pm A$, fine offset $\pm a$, $a = 1$ |
| Onset $r_0$ | Noise level at which the smoother takes over from the exact score |
| Coverage | $N / 4^k$, the share of possible combinations in the training list |
| $f$ | Share of a sample's features that end interpolated, $\lvert z \rvert \le 0.5a$ from the group centre |
| Source loss | Some feature ends in the other coarse group |
| Validity loss | Some feature ends outside every group's hull by more than $0.1a$ |
| Window | Onsets where both losses are within budget and enough features interpolate |

**Which level is smoothed and which is kept.** The onset chooses: levels finer than about $r_0$ are smoothed,
coarser ones are kept. This experiment fixes the choice at "keep the coarse sign, smooth the fine offset", and
every metric scores that choice. A value between the two fine values of a group is the smoothing working as
intended; a value between groups is the smoothing reaching a level it was meant to keep. Fine and coarse are not
special. With more levels the same definitions apply relative to whichever level is targeted, one window per
level, and R3 is the same question asked one level up. What is assumed, not measured, is that the gap of size
$2a$ may be filled and the gap between groups is truly empty.

## Metrics

Every run reports the same quantities.

**Per feature**, with $z$ the offset from the source group's centre: on a training value (within $3\rho$),
interpolated ($\lvert z \rvert \le 0.5a$; also $0.95a$), in the other group, or off the data.

**Per sample:**

- **Source loss** and **validity loss**, kept separate, each with budget $\varepsilon = 0.05$. R1 found the same
  wrong-group rate $e(r_0)$ for all five smoothers: it is set by the onset alone, so the upper edge
  $A/\sqrt{2\ln(2k/\varepsilon)}$ is a critical-window fact about the exact score, not a result about smoothing.
  Validity loss is what a smoother adds. In 1D the flow preserves order, so a smoother cannot change source loss;
  in $\mathbb{R}^k$ a blind smoother can. One feature never counts toward both: it is a source loss only if it
  ends inside the other group (within $0.1a$ of its hull), and a validity loss if it stops between the groups.
  Counting by sign alone puts nearest-pair blends that stop mid-gap into source loss as well (review test,
  $k = 8$, $N = 1000$, $A = 3$, $r_0 = 1.54$: 0.24 by sign, 0.14 inside the other group).
- **Interpolation as a share of features:** $P(f \ge c) \ge 1/2$ with $c = 0.1$ as the headline. Also $E[f]$,
  $c = 0.25$, and R1's "at least one feature". R1's criterion gets easier as $k$ grows and cannot see a smoother
  that interpolates exactly one feature. A share is coarse at small $k$: $c = 0.1$ means at least 1 feature at
  $k = 6$ and $8$ (the same as R1's criterion), 2 at $k = 16$ and 7 at $k = 64$. So comparisons across $k$ on
  sparse data lead with $E[f]$, which has no such steps, and give the $c = 0.1$ window beside it.
- **Interpolation is counted on loss-free samples.** The criterion is $P(f \ge c \text{ and neither loss}) \ge 1/2$,
  and $E[f]$ is given over loss-free samples beside the overall figure. Otherwise a smoother is credited for
  in-between values in samples that are already invalid: for nearest pair at $k = 16$, $N = 4000$, $A = 10$,
  $r_0 = 5.4$ the review found $P(f \ge 0.1) = 0.41$ overall and $0.001$ on loss-free samples. Inside a passing
  window the two differ by at most the two budgets; summaries taken over all onsets are not protected.
- **Nearest pair, blends with a point in another group.** Such a blend can stop near one parent with every
  feature still inside a group, the straddling feature pulled part of the way toward the inner value. Position
  alone reads that as an in-between value, or at one exact fraction as a new combination. The run saves the final
  pair for each sample, so for nearest pair both counts are split by whether the final pair straddles groups, and
  only the non-straddling part is the headline. The ball has no such record; this is stated as a limit.
  *Revised:* in-between values now use the per-feature rule in "Rules for metrics and checks" below (a feature is in
  between only where the final pair differs inside one group); the non-straddling split remains for new
  combinations and as a cross-check.
- **Copy:** every feature on a training value, and the combination is in the list.
- **New combination:** decided by the settled features only, with no rounding. A feature is *settled* if it is
  within $0.05a$ of a training value; any other feature that is not off the data is *in between*. A sample is a
  new combination when no feature is off the data and no training point agrees with it on the group of every
  feature and on the fine value of every settled feature. An in-between feature is compatible with either fine
  value of its group, so it is counted as an in-between value and never as evidence of a new combination. A
  sample can be both. Example with $A = 10$: $(11, 10, -9)$ is a new combination only if the list holds neither
  $(11, 9, -9)$ nor $(11, 11, -9)$.

  Reported with it, because a test on four smoothers showed each is needed:
  - **Split by level.** *Coarse-level* new: no training point has the sample's pattern of groups. *Fine-level*
    new: the pattern of groups is in the list but the settled fine values match no point with that pattern.
    Coarse-level ones come from a feature changing group, which the onset causes for every smoother alike (6% for
    both per-feature exact and box at $k = 16$, $N = 4000$, $A = 10$, $r_0 = 3.6$), so they are not credited to
    smoothing.
  - **Tolerance.** The count is a lower bound: each in-between feature removes one feature's evidence. For a
    smoother that leaves many features in between it moves with the tolerance (box at $k = 8$, $N = 1000$,
    $A = 3$, $r_0 = 1.1$: 0.22, 0.24, 0.28, 0.37 at $0.03a$, $0.05a$, $0.1a$, $0.25a$), so it is given at $0.05a$
    and $0.25a$. Per-feature exact, nearest pair and exact-over-list do not move.
  - **Remainder.** Copy, new combination and "some feature interpolated" do not cover every valid sample: a
    feature can sit in the outer half of the gap, neither settled nor within $0.5a$ of the centre (15% of
    nearest-pair samples in the same test). The report gives this remainder so the shares add up.

  Two earlier definitions are kept as extra columns and not used as the headline. Rounding every feature to its
  nearest training value counts a blend that stops between two groups as new: in one test ($k = 16$, $N = 4000$,
  $A = 10$, $r_0 = 3.6$, nearest pair) it gave 26%, of which 90% had a feature off the data. Rounding with the
  validity condition still counts a blend between the two fine values of one group as new whenever rounding
  picks a mix of the two parents' values. The strict version, every feature settled, is also reported.

$c$ is a report-stage setting. Every run stores the full histogram of interpolated-feature counts, so the window at
any $c$ is computed afterwards. The headline $c = 0.1$ is fixed before the new results are seen.

What the choice of $c$ does to R1 at $k = 64$ (box, onset grid points):

| Criterion | $A = 3$ | $A = 5$ | $A = 10$ |
|---|---|---|---|
| at least one feature | [0.26, 0.62] | [0.26, 1.35] | [0.26, 2.97] |
| $c = 0.1$ | [0.45, 0.62] | [0.45, 1.35] | [0.45, 2.97] |
| $c = 0.25$ | empty | [1.03, 1.35] | [1.03, 2.97] |

With a fixed share the lower edge no longer depends on $k$ while the upper edge still falls like
$1/\sqrt{\log k}$, so the window narrows slowly with $k$ rather than staying open.

**Window edges are known only to the onset grid.** The new runs use about ten onsets in steps of about
$\times 1.4$, which puts upper edges about 10% low (R1 box at $k = 64$, $A = 10$, resampled on that grid: 2.98
becomes 2.64). Any comparison with R1 resamples R1 onto the same grid. If a conclusion turns on an edge, onsets
are appended near it; appending keeps the existing runs' starting points.

**Mixed scales (R2c): tolerances in each feature's own units.** Every tolerance is a multiple of that feature's own
$a_j$: settled within $0.05a_j$, off the data more than $0.1a_j$ outside its group's hull, in between within
$0.5a_j$ of the group centre, on a training value within $3\rho\,a_j$. The sampler still stops at the absolute width
$\rho$, so coarse features end tighter in their own units; that touches only the strict copy column. Losses stay per
sample, over all $k$ features. $E[f]$ and the window are given three ways: over all features, and separately for the
fine half and the coarse half. A half's $f$ is the share of its own 32 features in between, and the sample must still
be free of both losses in every feature. The halves are given because the prediction is about one radius failing one
of them. "Every scale interpolates" is the joint criterion $P(f_\text{fine} \ge c,\ f_\text{coarse} \ge c,\
\text{neither loss}) \ge 1/2$. Beside it is `r1_mixed_scale.py`'s criterion: at least one feature of each scale, over
all samples, with the two losses counted together.

**Tilt (R2d): scored in the data's own axes.** Final positions are rotated back by $-\theta$ in each coordinate pair
and then scored as in R1. Scoring on the smoother's axes would measure distances to values the data never takes. At
$\theta = 0$ the rotation is the identity, and the check confirms the metrics are identical. With $k = 64$ the
per-sample losses compound over 64 features, so the per-feature rates (off the data, in between) are given beside
them.

## Rules for metrics and checks

Added after two scoring faults in step 1 (`RESULTS_S1_R2a.md`, "What went against the plan").

- **One definition, in one place.** `simulator.feature_states` gives every feature one state: settled, in between,
  displaced, between the groups, off the data, or in the other group. Every table only counts these states. For
  nearest pair a feature is in between only if it is on its source's side, within $0.5a$ of its group's centre, and
  the sample's final pair differs in that feature inside one group. The count without that last condition is kept
  only as a column named "unrestricted".
- **Test a prediction on the quantity it is about,** not on yes/no labels compared within one sample. Example:
  all-or-nothing is tested on each fine feature's position $t = (x - y_2)/(y_1 - y_2)$ along the pair's line, not
  on which features are inside $0.5a$.
- **A verdict that rests on a threshold gives its margin in standard errors** ($n = 4000$). Within 2 SE it is
  "borderline", not held or failed.
- **A lower bound is never compared with a rate.** The settled new-combination count is a lower bound; the rate
  $1 - N/4^k$ is tested on samples whose features are all settled.
- **Every metric has hand-built test samples** in `--stage check` for each smoother family, including the
  lookalikes: a blend across groups that stops in a group's middle band, a blend stopped between groups, fine
  features at $0.5a$ plus or minus a hair, and the rounding lookalike for new combinations.
- **Identities are asserted on every run at report time** and fail loudly: the shares sum to 1, a restricted
  count never exceeds its unrestricted one, and nearest pair's headline equals the count over its final pair's
  fine features.

## Methods

Shared defaults: width $\rho = 0.01$, $a = 1$, noise-then-denoise from a training point, Heun on log-$\sigma$ at
100 steps per e-fold, $n = 4000$ samples.

### One simulator

Every run is the same thing: a training list, a smoother from one of the four cells, and an onset. One simulator
covers R2a, S1, R2c and R2d, with one data generator, one metrics function and one figure function. It reuses
`r1_product.py`'s integrator and scoring.

| Setting | Values | Run it serves |
|---|---|---|
| Training list | all $4^k$ (implicit) or $N$ listed combinations | R2a, S1 |
| Smoother | exact over the list, nearest-pair S-PL, per-feature `exact`, `box`, `splw` | all |
| $k$ | 4 to 64, each its own run | all |
| Per-feature scales | equal, or 32 fine and 32 coarse | R2c |
| Tilt $\theta$ | 0, or a rotation in disjoint coordinate pairs | R2d |

Rules:

- **One run per $k$.** R1 read every $k$ off the first $k$ columns of one run. That is valid only for a
  per-coordinate smoother.
- **About 10 onsets** per setting, spanning R1's window, instead of R1's 36–38.
- **Always save the raw final positions**, so a change of metric is a report-stage change.
- **First check:** reproduce three R1 grid points with the per-feature smoothers before any new run.
- **Step count:** 100, 200 and 400 steps per e-fold agree. Test 50 with `--stage check`.

### Engine for per-coordinate smoothers (not on the critical path)

When the smoother acts per coordinate, each coordinate's flow is a strictly increasing map (theory report,
Lemma 3.1), so every rate is a difference of Gaussian CDFs at the preimages of the thresholds (Theorem 3.2).
Checked on four R1 grid points: interpolation rates agree to within 0.001, in 0.1–0.3 s each against 30–78 s by
Monte Carlo. It is needed for the ball runs (R2b) and L2, and it removes sampling noise at the $k = 64$
edges. Validate all five smoothers on the full R1 grid, and check grid convergence for S-PL, before it replaces
R1's numbers.

### Hardware

Everything except T1 fits on a 10-core laptop CPU. S1 is the largest: timed at 126 s (exact over the list) and
80 s (nearest pair) per run on one core at $n = N = 4000$, $k = 16$, $r_0 = 1$, which puts its whole grid under
5 core-hours, about 30 minutes on 10 cores. The other run times are estimates of minutes each.

## Runs

### Baseline (R1; done)

- **Data:** $k$ features, all $4^k$ combinations, equal weights.
- **Smoothers:** `box`, `spl_k0.5`, `spl_k1.2`, `splw_k0.5`, `splw_k1.2`, each applied per coordinate.
- **Outcome:** per-feature loss $= e(r_0)$, losses compound independently, counts are binomial, and the upper edge
  matches $A/\sqrt{2\ln(2k/\varepsilon)}$ within 2%. S-PL on every gap has an empty window because of validity
  loss (5–22% per feature).
- **To do:** recompute the tables with the metrics above from `out/r1_runs.json`. The per-$k$ split into source
  and validity loss uses the independence formula R1 verified, since the raw positions were not saved.
- **Mixed scales** (`r1_mixed_scale.py`, done): one onset makes only the finest features interpolate; asking every
  scale to interpolate closes the window once scales spread by about $3\times$ ($R = 3$) to $13\times$ ($R = 10$).
  The README's remark that image features span far more than $10\times$ is an assumption: the only measured scales
  in the repo, SD's $r_\text{commit}$, span 1.6–3.7.

### Sparse data (S1; core, runs first)

- **Data:** $N$ combinations drawn at random without replacement from the $4^k$. $k \in \{6, 8, 16\}$,
  $N \in \{250, 1000, 4000\}$, $A \in \{3, 10\}$: 18 training lists.

  | Coverage $N/4^k$ | $N = 250$ | $N = 1000$ | $N = 4000$ |
  |---|---|---|---|
  | $k = 6$ (4096 combinations) | 6% | 24% | 98% |
  | $k = 8$ (65,536) | 0.4% | 1.5% | 6% |
  | $k = 16$ ($4.3 \times 10^9$) | $6 \times 10^{-8}$ | $2 \times 10^{-7}$ | $9 \times 10^{-7}$ |

  One setting ($k = 8$, $N = 1000$) is repeated on three random lists to measure list-to-list spread. One
  further setting, $k = 64$ with $N = 4000$ at both $A$, takes the sparse-data result to R1's largest $k$
  (about 20 runs, estimated at 3 core-hours).
- **Smoothers:** exact over the list; nearest-pair S-PL over the list; per-feature `exact`, `box` and `splw`.
  $\kappa = 0.5$. The ball over the list is run at one setting (S1b, below).
- **Measures:** the shared metrics. For nearest pair also the number of features in which the two points differ
  and how many of those straddle coarse groups.
- **Predictions:**
  - *Exact over the list:* copies at every onset.
  - *Per-feature exact:* no in-between values. A feature changes its fine value with probability about
    $\Phi(-a/r_0)$, and the result is a new combination at rate about $1 - N/4^k$.
  - *Per-feature `box`, `splw`:* the R1 curve at every coverage, plus new combinations as above.
  - *Nearest pair (the open one):* the scale at which it starts to interpolate moves from $a$ up to the distance
    between neighbouring training points. Near full coverage it matches R2a. At low coverage the two points differ
    in many features, some across groups: inside R1's window it mostly copies, and where it does interpolate it
    moves all differing features with one shared $\lambda$, so $f$ is all-or-nothing and the features that
    straddle groups become validity loss. No new combinations at any coverage.
- **Figure:** A7, a four-cell panel: copies, new combinations, $E[f]$ and validity loss against onset, one curve
  per coverage.

### Ball on sparse data (S1b; core, one setting)

In S1 nearest pair is the only "features together, with smoothing" smoother on sparse data. If it fails, that
could be read as a fault of nearest pair. The ball is the many-dimension form of the theory report's box score, so
one setting of it shows whether the failure belongs to the whole cell.

- **Setting:** $k = 8$, $N = 1000$, $A = 3$, on the same training list and onsets as S1.
- **Smoother:** the exact empirical score averaged over a ball of radius $w$ around the current point, with
  radius rule (ii), $w = h(v)\sqrt{(k+2)/3}$; rule (i) if time allows. By the divergence theorem the ball average
  of a gradient is a surface average,
  $$\frac{1}{\lvert B \rvert}\int_{B(x,w)} \nabla \log p_v \; = \; \frac{k}{w}\,\mathbb{E}_{u}\big[\,u\,\log p_v(x + w u)\,\big],$$
  with $u$ uniform on the unit sphere. Estimate it with $M$ antithetic pairs $\pm u$, which is the $k$-dimensional
  form of R1's box difference. Choose $M$ by doubling it until the results stop changing.
- **Known in advance:** its output is a weighted average of whole training points, so it cannot land on an unseen
  combination of groups.
- **Open:** whether inside R1's window it copies, blends or goes off the data, and whether that matches nearest
  pair.
- **Cost:** $M$ times an exact-score run. Estimated at 5–10 core-hours at $M = 32$, under an hour on 10 CPU cores.
  A GPU is worth it only if this is extended to the full S1 grid or to $k = 16$, $N = 4000$.
- **Figure:** an extra curve in the top-right panel of A7.

### Nearest pair, full coverage (R2a; core)

The same simulator with every combination present: nearest pair's best case, and the end point of S1's coverage
axis at larger $k$.

- **Smoother:** Chen's S-PL between the two nearest training points, as in `experiments/fmnist/esf.py`. With every
  combination present the list is never needed: the nearest point is the per-coordinate nearest, and the second
  flips the coordinate whose switch costs the least squared distance.
- **Grid:** $A \in \{3, 5, 10\}$, $\kappa \in \{0.5, 1.2\}$, $k \in \{4, 16, 64\}$.
- **Prediction:** the two points differ in one coordinate, so at most one feature interpolates at a time. The
  window is empty at $c = 0.1$ for $k > 10$ while still passing "at least one". The pair can switch mid-flow
  (theory report, Prop. 11.2) and lose the blend. When it straddles the coarse gap it adds validity loss.
- **Figure:** A4, window against $k$ for R1, R2a and R2b.

### Ball, full coverage (R2b; core, engine)

- **Smoother:** the exact score averaged over a ball of radius $w$ in $\mathbb{R}^k$ (`EXPERIMENTS.md` §1.2).
  With product data the exact score is separable, so the ball average equals a per-coordinate average with the
  ball's one-coordinate marginal kernel,
  $$K_k(u) \propto \left(1 - u^2/w^2\right)^{(k-1)/2}, \qquad \operatorname{Var} = \frac{w^2}{k+2}.$$
  At $k = 1$ it is R1's `box`.
- **Radius rules:** (i) $w = h(v)$, the box half-width; (ii) $w = h(v)\sqrt{(k+2)/3}$, matched to the box's
  per-coordinate variance.
- **Prediction:** with rule (i) interpolation fades like $1/\sqrt{k}$ (the FashionMNIST README's reason for not
  using a ball on images). With rule (ii) it tracks R1 `box`: at equal scales and full coverage, a shared radius
  costs nothing once it grows with $k$.

### Scales (R2c; core)

The subject is one level holding many features of about the same size (a level is a size is an onset). A large
size ratio makes a second level, which is the hierarchy question the theory report's multilevel theorem and
`rerun/theory_tree.py` already cover. So R2c asks: **how unequal can feature sizes be and still behave as one
level, and where does it turn into two?**

- **Data:** 32 fine features ($a = 1$) and 32 coarse features ($a = s$, $A = R\,a$), $s \in \{1, 1.5, 2, 3, 5, 10\}$,
  $R \in \{3, 5, 10\}$, the layout of `r1_mixed_scale.py`.
- **Smoothers:** nearest pair and per-feature `box` (simulator). The ball half is dropped, not deferred.
- **Prediction:** one radius cannot fit both scales: sized for the fine features it never interpolates the coarse
  ones, sized for the coarse ones it pushes the fine ones out of their groups. The shared window closes once $s$
  is about the single-level window's own width (upper edge over lower edge: about 1.5 at $A/a = 3$, about 6 at
  $A/a = 10$, R1 at $k = 64$). Nearest pair favours the features with the smallest margin, the fine ones.
- **Report:** lead with $s \le 3$: $E[f]$ and both losses per half against $s$, and the $s$ at which the shared
  window closes against the single-level width. $s = 5, 10$ in a sentence or two as "two levels".
- **Figure:** A5, per half against $s$, per smoother.

### Tilt (R2d; core, reduced)

Davin's tilt law (`rerun/theory_tilt_law.py`: half-collapse at $\theta \approx q \times$ small scale / large scale)
already establishes the mechanism for new combinations. This run confirms it for in-between values.

- **Data:** R1 data rotated by $\theta$ in disjoint coordinate pairs; each pair is an exact 16-point 2D problem.
- **Smoother:** per-coordinate `box` on the original axes, with its marginal posterior over the projected training
  values (the block-local construction in `rerun/theory_tilt.py`). The blind smoothers are rotation-invariant.
- **Grid:** $\theta \in \{0, 0.02, 0.05, 0.1, 0.2\}$ rad, $A \in \{3, 10\}$, three onsets inside each R1 window.
- **Prediction:** the coarse offset leaks $\theta A$ into the neighbouring coordinate, so interpolation breaks at
  $\theta^\star \propto a/A$. Test that $\theta^\star A$ is the same at both $A$.
- **Figure:** A6, $E[f]$ and both losses against $\theta A / a$.

### Optional

- **R3, new combinations of coarse values.** $k \le 6$; a random half of the $2^k$ coarse patterns unseen, with
  weight $\eta \in \{1, 0.3, 0.1, 0\}$; the full path from noise, exact above the switch $w$ and the smoother
  below, with one shared trajectory branched at each $w$. A bridge run puts R1's smoothers through this sampler at
  $\eta = 1$, since the sampler and the meaning of loss both differ from R1. Prediction: at $\eta = 0$ only the
  per-feature smoothers make unseen coarse patterns, at the posterior mass on unseen patterns at $w$ (Davin's
  switch prediction). About one day.
- **T1, trained denoisers.** One MLP over all coordinates and a per-coordinate MLP with shared weights, trained on
  S1 at $k = 8$, $N = 4000$ with Davin's `theory_learned.py` setup, scored with the S1 metrics and his coupling
  probe. Prediction: low coupling lands in the bottom row of the table, high coupling in the top row. About one
  day, and the only run that wants a GPU.

Without them, the report cites Davin's switch prediction and his trained-network results in their place.

### No simulation needed

- **L2, separation ratio toward 1:** an engine evaluation. At $k = 64$ the upper edge falls to $0.17a$ at
  $A/a = 1.5$ and $0.34a$ at $A/a = 2$; recompute against the lower edge at $c = 0.1$. One sentence in §8.
- **K1, theory check (Kitty):** a $k$-feature corollary of the coarse-loss theorem (theory report, Theorem 4.1)
  through the union bound. The theorem has no factor in the number of parents, so the union over features is the
  only place $k$ enters, which gives the $\ln(2k/\varepsilon)$. Can start now.

### Dropped

**G1** (simplex features) and **L1** (three levels per feature): both are about one feature, not about many. L1 is
covered by `rerun/theory_tree.py` and the theory report's multilevel path theorem.

## Report outline

| § | Section | Runs | Figure |
|---|---|---|---|
| 1 | Motivation: one feature works; does $k$? | none | none |
| 2 | Baseline, axes, the four cells, the metrics | none | the two tables, a schematic |
| 3 | The baseline (short) | R1 | A3 window vs $k$ and vs $c$ |
| 4 | Coverage: the four cells apart | S1, R2a | A7, A4 |
| 5 | A shared radius | R2b | A4 |
| 6 | Scales | R1 rescaled, R2c | A5 |
| 7 | Direction | R2d | A6 |
| 8 | Summary grid; the limit (new is not the same as right); trained networks; prior work | all; Davin's results; R3, T1 if run; L2, K1 | A10 summary grid |

**Summary grid (A10).** One picture of the whole experiment: smoothers down the side, axes across the top, and in
each cell whether the window holds, narrows or closes, with the number behind it (window width at $c = 0.1$).

| | More features | Sparse data | Mixed scales | Tilt |
|---|---|---|---|---|
| Exact over the list | R1 | S1 | not run | unchanged by symmetry |
| Nearest pair | R2a | S1 | R2c | unchanged by symmetry |
| Ball | R2b | S1b | dropped | unchanged by symmetry |
| Per-feature `exact` | R1 | S1 | R1 rescaled | not run |
| Per-feature `box`, `splw` | R1 | S1 | R1 rescaled | R2d |

Cells name the run that fills them. A second small panel shows which smoothers make new combinations.

**Points to possibly mention in the discussion.** None needs a new run.

- **Presence proves possible; absence proves nothing.** Any combination that appears in real data is possible. A
  combination that never appears is not shown to be impossible, least of all on sparse data. So a per-feature
  smoother is on firm ground when it raises combinations that are rare but present, which it samples at the rate
  independence predicts, more often than the data shows them. The open case is only the combinations with no data.
- **Grouping is where the belief is set.** Merging two dependent features into one makes separate treatment safe
  again, at the price of no new combinations inside the merged feature, a larger scale and possibly a new
  direction. Davin's `rerun/theory_granularity.py` measures both ends: merged parts give no new pairs, and a part
  cut in two gives broken parts. Cutting a part is the limit above in miniature: its pieces really do depend on
  each other, and treating them separately produces impossible outputs.
- **There is a dial between faithful and new.** Mixing a "features together" score with a "features separately"
  one moves between the two smoothly (Davin's coupling dose-response in `rerun/RESULTS_composition.md`).
- **Each kind of smoother is right for the opposite kind of data.** A synthesis of the team's results, not a
  finding of this experiment. The evidence differs by cell:

  | Data | Blending whole examples (nearest pair) | Smoothing each feature separately |
  |---|---|---|
  | Independent features | Fails: the two nearest points differ in a coarse feature in 94–100% of pairs from $k = 16$ up. **Measured** (S1) | Works at any coverage. **Measured** (S1) |
  | Dependent features (images) | The two nearest images differ in class in 6–31% of pairs for similar classes, under 4% for dissimilar ones. **Precondition measured** (`RESULTS_fmnist_neighbours.md`); the blends themselves were not examined | Can produce combinations that do not exist. **Not measured here**; Davin's split-part result (`rerun/theory_granularity.py`) is the evidence |

  Dependence between features is what keeps neighbours alike in everything, so it helps whole-example blending,
  and it is also what makes a new combination possibly wrong, so it hurts separate smoothing. The share of nearest
  pairs that cross the coarse level is the number that says which regime a dataset is in.
- **A shared width selects one band of sizes.** Reasoning from the one-feature theory, where the smoothing width
  must stay at the feature's own size $a$ to the end; **not measured yet**, R2c is the test. With one width $w$
  for every feature:
  - features of size about $w$ are interpolated. Features of similar size share a window, so they go together
    (a band is about a factor $1.5$ wide at $A/a = 3$ and $6$ at $A/a = 10$, from the R1 windows at $k = 64$);
  - larger features are left exact and land on training values. Valid, only not interpolated;
  - smaller features are blurred: once $w$ exceeds the distance between a feature's groups, the groups merge. The
    error is bounded by about $w$ in absolute terms, but it is a validity loss relative to that feature's own size.

  So only the smallest band can be interpolated with nothing damaged. Interpolating a larger feature while keeping
  the smaller ones sharp needs a width per feature, or an onset per feature (each feature switching when the noise
  reaches its own size, which for independent features is R1 at each scale and needs no run). Shrinking or growing
  the shared width over time does not get around this: it can choose when each size is smoothed, not hold two
  widths at once. This is the familiar blur of averaging whole images, and it is a reason to expect a network that
  interpolates large features without blur to be treating features separately.
- **Onset and width are one choice, and levels and features are one list of scales.** Reasoning, not a measurement.
  They are two numbers with a constraint, not two dials: the width (its final value, the size $a$ whose gap is
  filled) picks which size is merged, and the onset must then fall in that size's window, after the next coarser
  split is decided and before this one is. The window is the slack in the onset, set by how far apart this level and
  the level above are; it is not a second choice. A level is a size, and it may hold one split or many parallel
  splits of that size (features sharing an onset). Everything in a level merges together: neither the width nor the
  onset can pick among splits of one size. Blending one feature of a level and keeping another needs something
  beyond size, which is knowing the features.
  Smoothing at a scale keeps everything larger, merges what is at that scale and blurs everything smaller. A smoother
  with one shared width sees only distances between training points, so a coarse level of one feature and a fine
  level of a larger feature are just two entries in one list ordered by size. "The onset picks the level" and "the
  width picks the band" are the same statement. What differs is what lies below the chosen scale: nested inside
  what is being merged (losing it is the interpolation) or a separate smaller feature (losing it is damage).
- **One structure, a tree of splits, with two properties.** Reasoning, not a measurement. "Features" are not a
  second kind of data. A grid of independent features is a tree whose branches carry the same sub-splits.
  - *Do the sub-splits repeat across branches?* If they do, a branch missing from the data can be filled in from
    its copies. This is the only thing that makes an unseen combination meaningful.
  - *Are many splits the same size, so that they share an onset?* $k$ splits of one size give $4^k$ modes at one
    level. No training set covers that, so the two nearest training points are further apart than the splits
    themselves, and blending them (a blur at the nearest-neighbour distance) crosses gaps that should be kept. With
    splits of distinct sizes the nearest neighbours agree on everything large and the blend smears only what is
    smaller than their distance.

  S1 is the extreme of the second property: 16 or 64 splits of one size, sparsely sampled. The FashionMNIST
  neighbour check says images are far from that extreme. The tree with distinct sizes is covered by
  `rerun/theory_tree.py` and the theory report's multilevel path theorem.
- **Finishing with something other than the exact score.** Reasoning, **not measured**. Smooth in a window, then
  hand back for the low-noise steps. The exact score would sharpen the small features and also pull a large
  in-between feature back onto a training value. A trained network at low noise only cleans fine detail and
  leaves the large feature where it is. So the blur of a shared width can be repaired, but only by a finisher that
  is not the exact score. The Stable Diffusion gate experiment is where to look for this.

## Order and effort

| Step | Work | Effort | Gives |
|---|---|---|---|
| 0 | Merge `davin-rerun` into `main` (it only adds `rerun/`); commit `experiments/multifeature/` | 1 hour | shared code |
| 1 | Simulator and metrics; reproduce three R1 points; run S1 and R2a | 1.5 days | §4: the claim |
| 1b | S1b: the ball over the list at one setting | 2 hours, plus about an hour of compute | §4: the result is not specific to nearest pair |
| 2 | Scales and tilt as simulator settings: R2c nearest pair, R2d | half a day | §6 in part, §7 |
| 3 | Recompute R1 and mixed-scale tables with the new metrics from the saved runs | 2 hours | §3 |
| 4 | Engine; R2b, L2 | half a day | §5, §6 |
| 5 | Write §1–8 | half a day | draft for the team |

About 3 days. §1–2 depend on no results and can be written at any point. If time runs short, step 4 goes first,
then R2d.

## Decisions to confirm

1. **Frame:** depth and width of one tree as the report's organising picture ("Proposed frame" above): the theory
   report and Davin's tree script cover depth, this experiment covers width, and the four cells are how the results
   inside a wide level are read. Interpolation timing stays the main thread and new combinations the second
   consequence of the same smoother. This replaces the earlier proposal (the baseline-and-axes table plus the four
   cells alone). It affects how Davin's and Kitty's results are presented, so it is a team decision.
2. **Headline criterion:** $c = 0.1$, with "at least one" and $c = 0.25$ as sensitivity rows.
3. **S1 grid:** $k \in \{6, 8, 16\}$, $N \in \{250, 1000, 4000\}$, $\kappa = 0.5$, plus $k = 64$ at $N = 4000$;
   the ball over the list at one setting (S1b).
4. **Optional runs:** R3 and T1 left out unless time allows, replaced by citations of Davin's results.
5. **Hand-offs:** K1 to Kitty now; R2d and T1 use Davin's scripts and could go to him.
6. **Code home:** merge `davin-rerun` into `main` rather than copying its code across.
