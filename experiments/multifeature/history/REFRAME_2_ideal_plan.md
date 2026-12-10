> **Moved to `history/` on 2026-12-10. An older document.** The current account of Experiment A is [`REPORT_experiment_A.md`](../REPORT_experiment_A.md), and [`README.md`](../README.md) says what in this document still stands and what is out of date. It is kept as a record and has not been updated. File paths in it are written from `experiments/multifeature/`, one folder up.

# Experiment A: the ideal plan (review step 2 of 3)

Written 2026-12-09 as step 2 of a three-step review. It is the plan one would write starting today, from the frame
in `REFRAME_1_frame.md` alone. The experiment that already exists in this folder was not read. Numbers the frame
quotes from it are used only to size grids. Section 0 tells the plan in plain words. Section 1 maps those words to
the frame's terms, which the later sections use with their meaning unchanged. Terms added here are defined where
they first appear. Nothing in this file has been run.

**Status: this is not the plan to follow.** It was written without sight of the existing work. The current plan
is Section 7 of `REFRAME_3_alignment.md`. Superseded here, with the text left as written:

- Formula (F) as a predictor for a whole list. It fails on sparse lists; use the pair found at the onset, per
  sample.
- Prediction (a) and its stop rule ("$V = 0$ exactly; one exception is a bug"). False for $V$ judged by position.
- Corollary 1's premise, "$\rho$ between 1 and 2", and Figure 2 plotted with means.
- G-b ($r_{1/2}/h_s$ constant) and "the plateau stays".
- Run 1D, Run S at $k = 32$, the W2 sweep, check C5 and the ladder's sampler run: not needed.
- $\delta = 0.2a$ as the headline band and one label per sample: kept as a sensitivity column only.
- The cost: 4 days and 1.5 hours became 2.5 to 3 days and about 1 hour.

**How to read the labels.** *By construction*: follows from how the data or the smoother is built, so it gets a
check of the code, not a run. *To prove*: a short proof, sketched here, to be written out. *Predicted*: a stated
number or shape, with what would falsify it. *Open*: no confident prediction.

## 0. The plan on one page

This page can be read with no other file.

A diffusion sampler turns noise into a sample by removing the noise step by step. Done exactly, it returns one of
its training examples: it copies. To make anything new, its rule has to be smoothed, which means averaged over
nearby points. The project asks when smoothing should start and what it should do. Experiment A asks this for data
with many features. The story has five steps. Under each step is what tests it.

**1. Levels.** Data have splits of different sizes: a large one between groups, a small one between the values
inside a group. A split's size sets when it settles as the noise falls: the large one first, the small one later.
Start smoothing after the larger split has settled and before the smaller one has, and the sample keeps its group
and can end between two values inside it. This is the one-feature theory, and it carries over to many features
unchanged.

- *Tested by Q1:* checks C1 and C2, arithmetic, and Run 1D. True by construction. 2 minutes of compute.

**2. A level can be made of many independent features.** Each feature is its own two-way choice. With $k$ of them
there are $2^k$ patterns at that level. A list of $N$ training examples holds at most $N$ of those patterns.

- *Tested by:* nothing on its own. It sets up steps 3 to 5 (Q2, Q3, Q4).

**3. Blending whole examples needs two examples that match on the level above.** Call two such examples
*partners*. If they match on the level above, their blend is a valid in-between value. If they differ there, the
blend lands in a gap where no data lives. With many features, no realistic list has two examples with the same
pattern. So the smoother either blends across a gap, which is invalid, or reaches no neighbour at all, which gives
a copy.

- *Tested by Q2:* Proof P, with checks C3 and C4. The output of any such smoother is an average of training
  examples. So without partners it cannot fill in one level without moving the level above just as much. No
  compute.
- *Tested by Q3, the decisive run:* Run S, with check C5. The number of features and the list size stay fixed. The
  only change is whether an example has a partner. Predicted. 25 minutes.
- *Tested by Q4:* list analysis L and Run G. What decides whether a list has partners its smoother can use.
  Predicted, one part open. 20 minutes.

**4. Smoothing each feature on its own avoids this.** One feature alone takes only a few values, and any list
shows each of them many times. New combinations of features come as a by-product of treating the features
separately. In-between values come from the smoothing. The price: the smoother must be told the directions of the
features, and it assumes they are independent.

- *Tested by Q1* (the same checks and run as step 1), *and by Q6* for the price: an argument, no run.

**5. Real data need not be random.** A random list has no partners. Real examples often do: two images of one
class match at the class level. Where a group is well populated, blending whole examples is safe at that level.
Where a group is thin, the result is copies or invalid blends. And blending never reaches a group that has no
examples.

- *Tested inside Run S:* list S½, where half the examples have a partner and half have none, in one list.
- *Tested by Q5:* Run I on FashionMNIST. Does the weight a blend puts on non-partners predict which outputs are
  invalid? Open. 45 minutes.

**The claim in one line.** Timing says when to smooth; with many independent features the smoother also has to
know along which directions.

Most of this needs a proof and checks, not runs. Steps 1 and 4 hold by construction, and step 3 can be proved. The
runs test whether the proved cause is the one at work, what decides it, and whether it shows on real images.

| # | Question, short | Answered by | Label | Compute |
|---|---|---|---|---|
| Q1 | Does smoothing each feature on its own give the one-feature result, at any $k$ and $N$? | Checks C1, C2; arithmetic; Run 1D | by construction | 2 min |
| Q2 | What can blending whole examples reach at all? | Proof P; checks C3, C4 | to prove | none |
| Q3 | At fixed $k$ and $N$, do partners alone switch valid in-between values on and off? | Run S; check C5 | predicted | 25 min |
| Q4 | What decides whether a list has partners its smoother can use? | List analysis L; Run G | predicted, one part open | 20 min |
| Q5 | Does the weight on non-partners predict invalid outputs on real images? | Run I | open | 45 min |
| Q6 | What does smoothing each feature on its own pay? | Argument only | by construction | none |

Three sampler runs on test data, one 1D run, one image run. About 1.5 hours of compute on the laptop and about four
days of work.

## 1. Plain words to terms, and the sequence of questions

From Section 2 on, the plan uses the terms of the frame (`REFRAME_1_frame.md`). This table maps the words of
Section 0 to them.

| Plain words | Term used below | Symbol or label |
|---|---|---|
| feature | split: one choice between two sides, with a size and a direction | |
| independent features | crossed splits | |
| number of features in one level | width of the level | $k$ |
| level above, the one to keep | kept level; its features are kept splits | size $A$, number $k_A$ |
| level being filled in | target level; its features are target splits | size $a$, number $k_a$ |
| pattern at the level above | cell | |
| training examples the sampler may use | list | size $N$ |
| partner; an example that matches on the level above | sibling | |
| non-partner | non-sibling | |
| blending whole examples | whole-example smoother | W0 (exact, copies), W1 (blend of the nearest pair), W2 (neighbourhood average) |
| smoothing each feature on its own | per-split smoother | S |
| noise level at which smoothing starts | onset | $r_0$ |
| lands in a gap where no data lives | validity loss; the split is *in the gap* | $R_\text{gap}$, $P_\text{val}$ |
| ends in a different group than it started | source loss; the split is *switched* | $R_\text{switch}$, $P_\text{src}$ |
| ends between two values of the level being filled in, with the level above kept | in-between value | $P_\text{btw}$ |
| share of features that end validly in between | valid in-between share | $V$ |
| weight a blend puts on the starting example, on partners, on non-partners | weights; the last is non-sibling weight | $W_\text{start}$, $W_\text{sib}$, $W_\text{non}$ |
| share of its own gap a feature has moved | movement of a kept split, of a target split | $\epsilon_j$, $\theta_l$ |
| how close counts as being on a data value | tolerance | $\delta$ |
| half the distance to the nearest partner, non-partner, example of either kind | | $h_s$, $h_c$, $h_1$ |
| range of starting points that work | window | |

*Copy* and *new combination* mean the same in both. Rules R1 to R8 are the frame's.

The questions, in order. Each follows from the one before.

1. **Q1.** When the directions are given, does each feature under feature-by-feature smoothing behave exactly as
   in the one-feature theory, whatever $k$ and $N$?
2. **Q2.** If so, timing is not the problem; so what can a smoother without directions, one that blends whole
   training examples, reach at all?
3. **Q3.** The answer to Q2 is "only what its partners allow"; so at fixed $k$ and $N$, does giving examples
   partners, and nothing else, switch valid in-between values on, and taking them away switch them off?
4. **Q4.** If partners are the cause, what decides whether a list has partners its smoother can use: the number of
   features in the level above, their being equal in size, or the number of features being filled in?
5. **Q5.** The weight on non-partners can be measured on any dataset; does it predict which blends of whole images
   are invalid?
6. **Q6.** Smoothing each feature on its own escapes all of this; what does it pay?

Q3 is the decisive evidence named in the frame (Section 3, evidence for, item 3). Q2 closes the claim's weakest
side (evidence against, item 1) with a proof instead of more smoothers. Q5 is the addition the frame ranks highest.

## 2. Shared setup

### 2.1 Data

A data point has $d$ coordinates of three kinds.

- *Stacked* (four values): $x_i = \sigma_i A + \tau_i a$. It carries one kept split (size $A$) and one target split
  (size $a$) on the same line. This is the frame's test data and the theory report's four-point mixture.
- *Coarse-only* (two values): $x_i = \sigma_i A$. One kept split.
- *Fine-only* (two values): $x_i = \tau_i a$. One target split.

All signs are independent and uniform. $A = 10$, $a = 1$ throughout. The number of kept splits is $k_A$ and the
number of target splits is $k_a$. A layout uses $\min(k_A, k_a)$ stacked coordinates and fills the difference with
coarse-only or fine-only ones. The frame's data are the case $k_A = k_a = k$, all stacked. The extra kinds exist
only so that $k_A$ and $k_a$ can be varied apart (Section 5).

The target level is the fine level. The kept level is the coarse level. A *cell* is one pattern of the $k_A$
coarse signs.

### 2.2 Lists

Every list has $N = 4096$ distinct points. Where fewer than $N$ combinations exist, the list is all of them.
Three constructions are used.

- *Random*: $N$ points drawn uniformly from all combinations.
- *Sibling dial*: choose $C = N/m$ cells at random, and put $m$ points in each with random fine signs. $m$ is the
  number of siblings per cell. Coarse and fine marginals stay balanced, so a per-split smoother cannot see $m$.
- *Ladder* (Run G only): $K$ coarse-only coordinates with sizes $A_i = A\,q^{-(i-1)}$, $N$ random points. $q = 1$
  is one wide level. $q \ge 2$ is a deep tree of crossed splits.

### 2.3 Protocol and integrator

Noise-then-denoise, as in the proposal. A start $y^0$ is drawn from the list. The sample begins at
$x = y^0 + r_0 z$ with $z$ standard normal, and the smoother runs from noise level $r_0$ (the onset) down to
$r_\text{end} = 0.01$. Convention: $x_t = x_0 + \sqrt{t}\,z$, $r = \sqrt{t}$, and
$\mathrm{d}x/\mathrm{d}t = (x - D_t(x))/(2t)$, where $D_t$ is the smoother's denoiser.

Noise levels fall by a factor $0.93$ per step. One step is $x \leftarrow \rho x + (1 - \rho) D$ with
$\rho = r_\text{next}/r$. This is exact when $D$ is constant over the step. Starts and noise are shared across
every arm of a run, so arms differ only in what is being compared. Each cell of a grid uses 1000 samples.

### 2.4 Smoothers

*Whole-example* smoothers. The denoiser is $D_t(x) = \sum_n w_n(x,t)\,y_n$ with $w_n \ge 0$ and $\sum_n w_n = 1$.

- **W0, exact list score.** $w_n \propto \exp(-\lVert x - y_n\rVert^2/2t)$. The copying reference.
- **W1, nearest-pair blend,** strength $\kappa$. Take the two nearest list points $y_1, y_2$. Set
  $e = (y_1 - y_2)/2$, $h = \lVert e\rVert$, $u = \langle x - \tfrac{y_1+y_2}{2}, e\rangle/h^2$,
  $b = 1 - \kappa\sqrt{t}/h$. Then $D = \lambda y_1 + (1-\lambda) y_2$ with
  $\lambda = \tfrac12\bigl(1 + \operatorname{clip}(u/b, -1, 1)\bigr)$. Where $b \le 0$, use W0. Its width is read
  from the data. This is the smoother of the image experiments.
- **W2, neighbourhood average of the list score,** width $\omega$ per direction.
  $D = \frac{1}{M}\sum_{m=1}^{M} D^{\text{W0}}_t(x + \omega g_m)$ with $g_m$ standard normal, $M = 16$ in
  antithetic pairs. Its width is set by hand. In high dimension this is a ball average of radius $\omega\sqrt{d}$.

*Per-split* smoother **S**, half-width $h$. Along each coordinate $i$ it uses the list's one-dimensional marginal
$p^{(i)}_v$ (two or four atoms with the list's frequencies) and the theory report's box score
$S^h_v(x_i) = [\log p^{(i)}_v(x_i + h) - \log p^{(i)}_v(x_i - h)]/(2h)$. Coordinates do not interact. $h = 0$ is
"separate treatment, no smoothing".

### 2.5 One tolerance

A position counts as *on* a data value if it is within $\delta = 0.2a$ of it. That is 10% of the fine gap $2a$.
The same $\delta$ is used for every judgment. In shares of a gap it reads $\theta_\delta = \delta/2a = 0.1$ for a
target split and $\epsilon_\delta = \delta/2A = 0.01$ for a kept split. All rates are also reported at
$\delta = 0.05a$ and $0.4a$, once, to show what depends on it.

## 3. Metrics

Defined once, from the frame's five outcomes. Rates are primary. Windows are secondary.

### 3.1 Flags per split

For a stacked coordinate with output $x_i$, start signs $(\sigma^0_i, \tau^0_i)$, write $g_i = \operatorname{sign}(x_i)$
and $\xi_i = |x_i| - A$. The group's data values sit at $\xi = \pm a$.

- Kept split **in the gap**: $\xi_i < -(a + \delta)$. **Overshoot**: $\xi_i > a + \delta$. Both are off the data.
- Kept split **switched**: not off the data, and $g_i \ne \sigma^0_i$.
- Kept split **intact**: neither.
- Target split **in between**: the kept split is not off the data and $|\xi_i| < a - \delta$.
- Target split **on a side**: $\bigl||\xi_i| - a\bigr| \le \delta$.

A coarse-only coordinate is in the gap if $|x_i| < A - \delta$ and overshoots if $|x_i| > A + \delta$. A fine-only
coordinate is in between if $|x_i| < a - \delta$, on a side if $\bigl||x_i| - a\bigr| \le \delta$, and overshoots
beyond that. Overshoot of a target split is counted with validity loss, since it is also off the data.

### 3.2 One label per sample

The first that applies:

1. **validity loss**: some split is off the data;
2. **source loss**: some kept split switched;
3. **in-between value**: some target split is in between (every kept split is intact by now);
4. **copy**: every split is on a side and the sign pattern is in the list (sub-label: *of its start* or *of
   another list point*);
5. **new combination**: every split is on a side and the pattern is not in the list.

### 3.3 Rates (primary)

| Rate | Definition |
|---|---|
| $R_\text{gap}$ | share of kept splits off the data, over all samples and kept splits |
| $R_\text{switch}$ | share of kept splits switched |
| $V$, **valid in-between share** | mean over samples of [sample has no validity or source loss] $\times$ (target splits in between)$/k_a$ |
| $P_\text{val}, P_\text{src}, P_\text{btw}, P_\text{copy}, P_\text{new}$ | share of samples with each label |

$V$ is the headline number. It is a share of features, so it cannot be passed by moving one feature in $k$, and
it does not get easier as $k$ grows. Every rate carries a binomial 95% interval.

### 3.4 Weight accounting (whole-example smoothers only)

For these smoothers the output is exactly an average of list points (Lemma 1 below). The run tracks the weights by
applying the sampler's own update to label vectors: $\ell \leftarrow \rho\,\ell + (1 - \rho)\sum_n w_n\,\ell_n$.
With $\ell_n$ the signs of list point $n$ this gives, for each split, the share of its gap it has moved from the
start:

$$\epsilon_j = \text{weight on list points whose kept sign } j \text{ differs from the start's},\qquad
\theta_l = \text{the same for target sign } l .$$

With indicator labels it gives $W_\text{start}$, $W_\text{sib}$ and $W_\text{non}$: the weight on the start, on its
siblings, and on non-siblings. **Non-sibling weight** $W_\text{non}$ is the plan's sibling-shortage measure. The
output used for judging is the exact average $\hat{x} = \sum_n \bar{w}_n y_n$, which removes the last trace of
onset noise.

### 3.5 Windows (secondary)

The window of a smoother is the set of onsets with $P_\text{val} + P_\text{src} \le 0.05$ and $V \ge 0.1$. It is
reported after the rate curves and never alone. No pass mark of the form "with probability at least $1/2$" and no
"at least one feature" test is used, for the reasons in the frame's warning.

### 3.6 Tests and lookalikes

Each metric is tested on hand-built vectors before any run (check C0). With $A = 10$, $a = 1$, $\delta = 0.2$:

| Metric | Hand-built case and expected verdict | Lookalike it must not be fooled by |
|---|---|---|
| copy | output $(11, 9, -11)$, in the list $\to$ copy | the same pattern reached from a different start: still a copy, sub-label *of another list point*. If its kept signs differ from the start's it is source loss first |
| new combination | $(11, 9, -11)$, not in the list, all its values seen per coordinate $\to$ new combination | a list point other than the start (check the whole list by hashing sign patterns, not the start alone); a sample with one coordinate at $10.0$ (that is in between, not new) |
| in-between value | $(10.3, 9, -11)$ $\to$ in between, 1 of 3 target splits | unfinished denoising: W0 must give $V = 0$ exactly, and $r_\text{end}$ must be below $\delta/20$. A value at $12.5$ is overshoot, not in between |
| validity loss | $(7.5, 9, -11)$ $\to$ in the gap | $(8.85, \dots)$ is inside the widened group and is not a loss. $(-9, \dots)$ from a start at $+9$ has crossed fully: that is source loss |
| source loss | $(-9, 9, -11)$ from start $(9, 9, -11)$ $\to$ source loss | a copy of a list point in another cell is source loss, not copy. A change of a *fine* sign is never source loss |
| $V$ | 1000 samples, each with 1 of 32 target splits in between $\to V = 0.031$ | "share of samples with any in-between split" would read 1.0 here |
| valid in-between, stacked layout | start $(11, 9)$, weight $0.05$ on $(-11, -9)$: output $(9.9, 8.1)$. Coordinate 1 looks in between, coordinate 2 is in the gap $\to$ validity loss, $V$ contribution 0 | a kept split moved a little from an *outer* value lands between the fine values and looks like a target-level in-between. $V$ counts only samples with no loss, which removes it unless every moved kept split started at an outer value. The run counts those cases using $\epsilon_j$ from Section 3.4 and reports the count |
| $\epsilon_j$, $\theta_l$ | fixed weights $0.7$ on the start, $0.3$ on a point differing in kept split 1 and target split 2 $\to \epsilon_1 = \theta_2 = 0.3$, all others 0 | must equal the positions: $x_i = A\sigma^0_i(1 - 2\epsilon_i) + a\tau^0_i(1 - 2\theta_i)$ to $10^{-8}$ |

## 4. The questions in detail

### Q1. Per-split: timing carries over

*In plain words:* smoothing each feature on its own gives every feature the one-feature result, however many
features there are and however short the list. This is steps 1 and 4 of Section 0.

**Label: by construction.** The per-split field along coordinate $i$ depends only on $x_i$ and on the list's
marginal along $i$. So the path of coordinate $i$ is the same in a list of any width and any coverage, given the
same marginal. Two consequences need no run.

- *Switching is the same for every symmetric smoother.* A balanced marginal gives a field that is odd in $x_i$, so
  $x_i = 0$ is fixed and paths cannot cross it. The sign of $x_i$ at the end is its sign at the onset. Hence the
  share of kept splits ending on the wrong side is exactly
  $p_\text{wrong}(r_0) = \tfrac12\bigl[\Phi(-\tfrac{A-a}{r_0}) + \Phi(-\tfrac{A+a}{r_0})\bigr]$ for a stacked
  coordinate, at any $h$.
- *The window's edges are arithmetic.* A sample has every kept split on its starting side with probability
  $(1 - p_\text{wrong})^{k_A}$. Setting the loss to $\varepsilon$ gives rule R1's upper edge,
  $r_0^{\max} \approx (A - a)/\Phi^{-1}(1 - 2\varepsilon/k_A)$. It depends on $k_A$ only. The number of target
  splits in between is binomial with $k_a$ trials, so $V$ equals the one-feature rate at any $k_a$.

**What is run.**

- *Run 1D.* One coordinate, four atoms. Onset $r_0$: 24 values, log-spaced from $0.1$ to $20$. Half-width
  $h \in \{0, 0.25, 0.5, 1, 2, 4, 9\}$. $10^5$ samples per cell. Output: the one-feature curves $p_\text{gap}$,
  $p_\text{wrong}$, $p_\text{between}$, $p_\text{side}$ against onset for each $h$. These are the only measured
  numbers behind every per-split statement. The theory report proves a window exists (its Theorem 5.1 and
  Corollary 5.2); the curve gives its size at this $A/a$ and this $\delta$.
- *Check C1.* Run smoother S in $d$ dimensions at $k = 64$ and $k = 256$ on a random list, and at $k = 1$, with
  the same noise in coordinate 1 and balanced marginals. Coordinate 1 must agree to $10^{-10}$.
- *Check C2.* Smoother S on a random list with $N = 64$ and on the sibling-dial lists of Run S. Rates must match
  the Run 1D curve within sampling error. This is the frame's evidence against, item 3: any gap here is a failure
  of per-split smoothing at large $k$ for a reason other than R1.

**Falsifier.** C1 or C2 failing. That would mean a bug, or marginals too unbalanced at small $N$; report which.

### Q2. What a whole-example smoother can reach

*In plain words:* a smoother that blends whole examples can fill in a level only by blending partners, whatever
its width and whenever it starts. This proves step 3 of Section 0.

**Label: to prove.** This replaces "try more smoothers". The proof is short. It should be written out in full and
checked before any run, since Runs S and G are sized by it.

**Lemma 1 (outputs are averages).** For any denoiser $D_t(x) = \sum_n w_n y_n$ with $w_n \ge 0$, $\sum_n w_n = 1$,

$$x(t_1) = \sqrt{t_1/t_0}\;x(t_0) + \bigl(1 - \sqrt{t_1/t_0}\bigr)\sum_n \bar{w}_n\,y_n ,$$

where $\bar{w}$ is a time average of the weights along the path, with $\bar{w}_n \ge 0$ and $\sum_n\bar{w}_n = 1$.
*Sketch:* $\frac{\mathrm{d}}{\mathrm{d}t}\bigl(x/\sqrt{t}\bigr) = -D_t/(2t^{3/2})$; integrate. As $t_1 \to 0$ the
output is a weighted average of training examples. The weights may depend on anything. The discrete step of
Section 2.3 satisfies the same identity exactly.

**Lemma 2 (each split moves by the weight that disagrees there).** With $\epsilon_j$, $\theta_l$ as in Section 3.4,
the output along kept split $j$ sits at $A\sigma^0_j(1 - 2\epsilon_j)$ and along target split $l$ at
$a\tau^0_l(1 - 2\theta_l)$. Let $d^A_n$ and $d^a_n$ count the kept and target splits in which list point $n$
differs from the start. Then

$$\sum_j \epsilon_j = \sum_n \bar{w}_n\,d^A_n, \qquad \sum_l \theta_l = \sum_n \bar{w}_n\,d^a_n .$$

**Theorem (proportional movement).** Let $\bar\epsilon$ and $\bar\theta$ be the means of $\epsilon_j$ and
$\theta_l$, and let $\rho = \max_{n\ \text{not a sibling}} \dfrac{d^a_n/k_a}{d^A_n/k_A}$. Then

$$\bar\theta \;\le\; W_\text{sib}\cdot\max_{n\ \text{sibling}}\frac{d^a_n}{k_a} \;+\; \rho\,\bar\epsilon .$$

Without siblings, $\bar\theta \le \rho\,\bar\epsilon$: the target level cannot move by a larger share of its gap
than $\rho$ times the share by which the kept level moves. For a random list $\rho$ is between 1 and about 2. In
distance, the kept splits move about $A/a$ times as far as the target splits.

**Corollary 1 (no valid in-between values without siblings).** Suppose the start has no sibling and every other
list point differs from it in more than a share $a/A$ of the kept splits. Then no output has a target split moved
by at least $\delta$ while every kept split has moved by at most $\delta$, for any $\delta$. *Sketch:* a target
split moved by $\delta$ needs $W_\text{non} \ge \delta/2a$. Lemma 2 gives
$\max_j \epsilon_j \ge W_\text{non}\,d^A_{\min}/k_A > \delta/2A$.

**Corollary 2 (no new combinations).** If every split of the output is on a side, all the weight is on list points
with that exact pattern, so the output is a copy.

What this says in words. A whole-example smoother can separate two splits only through which list points it gives
weight to. Siblings are the list points that differ in target splits alone. Nothing here depends on sizes or on
distances: a smoother that was told the labels, but still had to output an average of whole examples, would be
bound the same way. Sizes enter only in which points a distance-based smoother picks (Q4). The mirror statement for
the per-split smoother: its output lies in the *product* of the one-dimensional ranges, which is rule R7.

**What it does not cover.** Smoothers whose output is not an average of training examples, such as a trained
network. Lists with many near-siblings (differing in fewer than a share $a/A$ of kept splits), where averaging many
of them can stay valid.

**Checks.**

- *C3.* In every whole-example run, the judged output must equal $\sum_n\bar{w}_n y_n$ to $10^{-8}$, and every
  sample must satisfy the theorem's inequality. One violation stops the work.
- *C4.* Before each run, compute for the list: siblings per start, $d^A_{\min}/k_A$, and $\rho$. This confirms
  the corollary's premise where it is used.

### Q3. The decisive test: siblings at fixed $k$ and $N$

*In plain words:* keep the number of features and the list size fixed, give some examples a partner and others
none, and see whether valid in-between values appear exactly where the partners are.

**Run S.** Stacked layout, $k_A = k_a = 32$, $N = 4096$. A random list at this $k$ has no siblings (expected
number of sibling pairs: $0.002$).

*Lists.* S0: random. S½: 1024 cells with two points each and 2048 cells with one, so half the starts have exactly
one sibling and half have none, inside one list. S4, S16, S64: sibling dial with $m = 4, 16, 64$. Three list seeds
for S0 and S½.

*Varied.* The list. Smoother: W1 with $\kappa \in \{0.25, 0.5, 1\}$; W2 with
$\omega \in \{1, 2, 4, 8, 16, 32\}$ on S0, S½ and S64. Onset: 14 values, log-spaced from $0.25$ to $64$ (8 of
them for W2).

*Fixed.* $k$, $N$, $A/a$, the coordinate marginals, the starts' noise, the integrator, $\delta$.

*Measured.* All rates of Section 3.3 and the weights of Section 3.4, split by whether the start has a sibling.

*Check C5, same distance, different relation.* Adding a sibling also brings the nearest neighbour closer. To
remove that confound, build two lists at $k_A = 32$, $k_a = 128$ in which every point has exactly one near
partner at distance exactly $20$. In list M-S the partner is a sibling differing in 100 target splits
($2a\sqrt{100} = 20$). In list M-X the partner differs in one kept split ($2A = 20$) and nothing else. Run W1 at
$\kappa = 0.5$, onsets $\{1, 2.5, 5, 10\}$. *By construction* the distribution of the partner's weight must be
the same in both lists, because a smoother that sees distances cannot tell them apart. Only the verdict differs:
valid in-between values in M-S, validity loss in M-X.

**Predictions.**

*(a) Starts without a sibling: no valid in-between values at any smoother, width or onset.* Proved (Corollary 1),
given C4. In exact terms: no output has $\max_j\epsilon_j \le \epsilon_\delta$ together with some
$\theta_l \ge \theta_\delta$. Judged by position, $V$ may still show the stacked-layout lookalike of Section 3.6;
it is counted, and expected in well under 1% of samples. What these starts do instead is predicted by the formula below with $h = h_1$, the half-distance to the nearest list point
(about 25 here; C4 gives the value): copies at low onset, then validity loss rising towards $\Phi(-\kappa)$.

*(b) Starts with a sibling under W1.* If the nearest pair is the start and one partner at half-distance $h$, and
stays so, the theory report's Theorem 11.1 gives the partner's final weight in closed form. With
$\zeta$ standard normal,

$$\beta = \frac{-(\zeta + \kappa)}{2\,(h/r_0 - \kappa)}\ \text{clipped to } [0,1], \qquad
\Pr(\beta \ge \beta_0) = \Phi\bigl(-\kappa - 2\beta_0\,(h/r_0 - \kappa)\bigr), \qquad r_0 < h/\kappa. \tag{F}$$

A sibling partner gives a valid in-between sample when $\theta_\delta \le \beta \le 1 - \theta_\delta$. With
$h = h_s \approx a\sqrt{16} = 4$ and $\kappa = 0.5$ that share is $0.01$ at $r_0 = 0.1h_s$, $0.21$ at $0.5h_s$
and $0.19$ at $h_s$. In such a sample the target splits that move are those in which the pair differs, about
40% of them, all by the same fraction (rule R6). So $V$ should plateau near $0.08$ at $\kappa = 0.5$ and near
$0.11$ at $\kappa = 0.25$, over onsets from about $0.3h_s$ up to where non-siblings enter the nearest pair.

*(c) The non-sibling case is the same formula with a different verdict.* A non-sibling partner makes the sample
invalid when $\beta \ge \epsilon_\delta$. With $h_1 = 25$, $\kappa = 0.5$: $0.006$ at $r_0 = 0.25$, $0.16$ at
$r_0 = 1$, $0.27$ at $r_0 = 4$, at most $0.31$. The frame's measured 15–29% is in this range.

*(d) More siblings.* Under W1 the curves shift to lower onset as the nearest sibling gets closer, and the plateau
stays. Under W2 more siblings fall inside the neighbourhood, so more target splits move and $V$ rises with $m$.
The second half is *open*: the frame reports that a ball average mostly copies.

*(e) Per-split smoother S.* The same on every list. By construction; C2 confirms it at two points.

**What would falsify the claim.**

- Any start without a sibling whose output has $\max_j\epsilon_j \le \epsilon_\delta$ and some
  $\theta_l \ge \theta_\delta$. That contradicts the proof: a bug in one of them.
- Starts with a sibling whose share of valid in-between samples stays under $0.05$ at every setting of both W1 and
  W2. Then the failure belongs to those smoothers, not to missing siblings (the frame's evidence against, item 2).
- C5 showing different weight distributions in M-S and M-X. Then the smoother is using more than distances.
- Formula (F) off by more than $0.05$ in absolute share where the nearest pair is stable. Then pairs switch during
  the run more than assumed (the theory report's Proposition 11.2), and the image predictor of Q5 must use the
  tracked weights instead of the formula.

### Q4. What decides whether a list has usable siblings

*In plain words:* what makes partners scarce or useless: many features in the level above, those features being
the same size, or many features in the level being filled in.

Three candidates: the number of kept splits $k_A$; their being equal in size; the number of target splits $k_a$.
The first two are mostly properties of the list, so they are answered by counting, with a sampler run to confirm.

**List analysis L** (no sampler, seconds per list). For each list: the share of starts with a sibling; the
half-distance to the nearest sibling $h_s$ and to the nearest non-sibling $h_c$; and the *disagreement profile*
$\pi_i$, the probability that a start and its nearest list point differ at split $i$.

**Run G, part 1: $k_A$ and $k_a$ apart.** Random lists, $N = 4096$,
$k_A \in \{4, 8, 12, 14, 16, 32\}$ by $k_a \in \{4, 16, 64, 256\}$. Smoother W1, $\kappa \in \{0.25, 0.5\}$.
Onsets as in Run S. Measured: $V$ and $P_\text{btw}$ against onset; their maxima $V_{\max}$ and $P_{\max}$; the
onset $r_{1/2}$ at which $P_\text{btw}$ first reaches half its maximum.

- *Predicted (G-a).* $P_{\max}$ depends on $k_A$ through the share of starts that have a sibling,
  $1 - e^{-N/2^{k_A}}$: that is $1.00$, $1.00$, $0.63$, $0.22$, $0.06$, $0$ for the six values of $k_A$.
  So $P_{\max}(k_A) \approx P_{\max}(4)\times$ that share, at every $k_a \le 64$. ($V_{\max}$ is reported beside it.
  It also depends on how many target splits the nearest sibling differs in, which analysis L gives.)
  *Falsifier:* $P_{\max}$ at $k_A = 16$ above a quarter of its value at $k_A = 4$, or a fall that tracks $k_a$
  and not $k_A$.
- *Predicted (G-b).* The onset scale of a whole-example smoother is the sibling distance, not the split size:
  $r_{1/2} \propto h_s$, with $h_s$ from analysis L. Once a cell holds far fewer points than fine patterns,
  $h_s \approx a\sqrt{k_a/2}$, so the scale grows like $\sqrt{k_a}$. *Test:* $r_{1/2}/h_s$ constant within 20%
  over every grid cell with $k_A \le 8$. This is absent from the frame and matters for images, where the onset of
  a whole-image blend is set by the distance between neighbouring images.
- *Open (G-c).* The frame says the width of the level being smoothed does no harm. Distance arithmetic says it
  does once $a\sqrt{k_a/2}$ approaches $A$: siblings are then no nearer than points of the next cell. That puts
  the limit near $k_a \approx 2(A/a)^2 = 200$. So at $k_A = 4$, where every cell is full, $P_{\max}$ should
  collapse between $k_a = 64$ and $256$. Either outcome is worth a sentence: it decides whether "the level above
  is well separated" means $A \gg a$ or $A \gg a\sqrt{k_a/2}$.

**Run G, part 2: equal sizes or many splits.** Ladder lists, $K = 24$ crossed splits, $N = 4096$,
$q \in \{1, 1.1, 1.2, 1.41, 2, 3\}$. Same number of splits, same number of cells, same list size. Only the sizes
change.

- *Predicted, from analysis L alone.* At $q = 1$ the profile $\pi_i$ is flat: the nearest list point differs in a
  random handful of splits, so no level is kept. At $q \ge 2$ it is a step: the nearest list point agrees on the
  top $L$ splits with probability $1 - e^{-N/2^L}$, which is above 95% down to $L = 10$, and it disagrees at
  random below about $L = 12$. Between $q = 1$ and $\sqrt{2}$ the step forms gradually.
- *Confirming run.* W1, $\kappa = 0.5$, at $q = 1$ and $q = 2$, 14 onsets. The profile of $\epsilon_i$ over
  blended samples must be $\pi_i$ times the blend weight (Lemma 2). At $q = 2$ there is a level, near rank 11,
  that the smoother merges while keeping every larger split. At $q = 1$ there is none.
- *Falsifier.* A step at $q = 1$, or none at $q = 3$.

This sharpens rule R5. Unequal sizes do not create siblings at the finest level. They let distance sort the
splits, so the list always has *some* level, about $\log_2 N$ from the top, at which nearest neighbours are
siblings. A wide level has no such level.

## 5. Which cells of the size-by-relation table, and varying the two counts apart

*In plain words:* which kinds of feature pairs the runs cover, and whether the number of features in the level
above and the number being filled in are changed separately.

| | Clearly different sizes | About equal sizes |
|---|---|---|
| **Nested** | Out. The theory report and a teammate's tree runs cover it | Out. Not this experiment's question; nested splits allow no unseen combinations |
| **Crossed** | **In, three ways.** Kept against target splits in every run. The ladder at $q \ge 2$. And by proof: see below | **In.** The main cell: Runs S and G part 1, and the ladder at $q = 1$ |

The ladder joins the two crossed cells with one dial, $q$, and so also covers the frame's "sizes that are close
but not equal" at no extra cost.

The frame's third case has one wish of its own: blend a large split and keep a small one in another direction
sharp. No run is needed. For a per-split smoother it holds by construction. For a whole-example smoother the
theorem of Q2 does not care which splits are called kept: it would need list points that agree on every small
split and differ in the large one. Those are $2A$ away, farther than any point differing in a few small splits,
so a distance-based smoother never picks them.

**Should $k_A$ and $k_a$ be varied apart? Yes for whole-example smoothers, in one small grid (Run G part 1). No
for per-split smoothers.** For per-split smoothers the answer is arithmetic (Q1): $k_A$ sets the upper edge,
$k_a$ sets nothing. For whole-example smoothers the two counts do different jobs. $k_A$ sets how many siblings
exist. $k_a$ sets how far away they are. Run with $k_A = k_a$ only, the second effect is invisible, because the
distance to non-siblings grows by the same factor.

## 6. The link to real images (Q5)

*In plain words:* where images have same-class partners, blending whole images should be safe, and the weight a
blend puts on non-partners should say which outputs go wrong. This is step 5 of Section 0, on real data.

**In. Designed here.** The frame asks for a sibling-shortage measure that predicts invalid outputs of a
whole-example smoother on images. The frame also reports that the obvious measure, the share of nearest pairs that
cross the kept level, does not predict alone. Lemma 2 says why and gives the right one. A kept split moves by the
*weight* on non-siblings, not by whether a non-sibling is nearby. At low onset the partner's weight is near zero
whatever its class. So the measure is **non-sibling weight**, and for the nearest-pair blend formula (F) predicts
it from the list before any sample is finished.

**Data.** FashionMNIST training set, from `.cache/datasets/fashion_mnist` (60000 images, 6000 per class; no test
files are cached). Pixels scaled to $[-1, 1]$, 784 dimensions. Per class, the last 1500 images are reserved for the
judge and never enter a list. The kept level is the class. Siblings are images of the same class.

**The two dials of the test data, on real data.**

- *Sibling dial:* images per class $n \in \{30, 100, 300, 1000, 3000\}$, as nested subsets. Starts are the 30
  images per class of the smallest list, with 8 noise draws each, so every list uses the same starts and noise.
- *Separation of the kept level:* class sets Trouser/Bag (far apart), Sneaker/Ankle boot and Pullover/Coat
  (close), and Sneaker, Sandal | Shirt, Coat, which has two kept levels (class and group).

That is 20 lists. Smoother W1, $\kappa \in \{0.5, 1\}$. Ten onsets, log-spaced from $0.02$ to $2$ times the median
nearest-neighbour half-distance at $n = 1000$. 400 cells in all.

**Three quantities per sample.**

- *Predictor, from the list and the onset only.* At the noised start find the nearest pair, take $\hat\lambda$
  from Theorem 11.1 with that pair fixed, and set $\hat\chi$ = the predicted weight on images whose class differs
  from the start's. Also keep $\hat\beta$, the smaller of the pair's two weights. No denoising, no judge.
- *Exact non-sibling weight* $\chi$, from the label update of Section 3.4 with class labels, during the full run.
- *Outcome.* A small classifier (the one in `experiments/fmnist/classifier.py`, run with
  `uv run --with torch`), trained on the reserved images. An output is *invalid* if its class differs from the
  start image's, or if its top probability is under $0.8$ where the start image's was not. The first is source
  loss, the second validity loss. Judging against the start image cancels the classifier's own errors.

**Calibration without the sampler.** For 1000 images per class set, blend each with its nearest same-class image
at partner weights $\beta \in \{0.05, 0.1, 0.2, 0.3, 0.4, 0.5\}$, and with its nearest other-class image at the
same weights and on up to $1$. Judge each blend. This gives two curves: $g_\text{same}(\beta)$ and
$g_\text{cross}(\beta)$.

**The test.** For each of the 400 cells, predict the invalid share as the mean over its samples of
$g_\text{cross}(\hat\chi)$ when the nearest pair contains an image of another class, and of
$g_\text{same}(\hat\beta)$ when it does not. Compare with the invalid share observed after the full run. Two baselines get the same data: the share of
nearest pairs that cross class, with a fitted scale; and onset alone, with a fitted monotone curve.

**Label: open.** What the frame predicts, stated before the run:

1. $g_\text{same}(0.5) \le 0.1$ and $g_\text{cross}(0.5) \ge 0.5$. Siblings blend validly; non-siblings do not.
2. Predicted and observed invalid shares agree with a median absolute error of at most $0.03$, and with less than
   half the error of each baseline, although the baselines are fitted and the predictor is not.
3. At equal exact weight $\chi$, the invalid share does not differ by more than a factor of 2 between lists.
4. At full size and far-apart classes $\chi$ is small at every useful onset. That is why whole-image blending
   works on images at the class level. Shrinking $n$ or choosing close classes raises $\chi$ and the invalid share
   together.

**What would count against.**

- $g_\text{same}$ as high as $g_\text{cross}$. Then validity at the class level is not about siblings; there
  is structure below the class that blends break.
- $g_\text{cross}$ flat for the close class sets. Then that class boundary has no gap, and the frame's notion of a
  split does not apply to it. This is the frame's own stated limit, "features without gaps", and would be worth
  reporting as such.
- Onset alone predicting as well as non-sibling weight. Then the measure adds nothing on images.
- $\chi$ small in every list. Then real data have siblings wherever one looks at this level (the frame's evidence
  against, item 4). The claim would stand and say little about images.

**What this cannot show.** Class is one many-way split, so its width is 1. The test checks the sibling rule on real
pixels. It does not show that images have wide levels. The judge sees only the class, so it measures validity at
the kept level and not realism. Section 9 names the next step.

## 7. The runner-up: dependent features (Q6)

*In plain words:* smoothing each feature on its own assumes the features are independent, and it produces
impossible combinations where they are not. This is the price named in step 4 of Section 0.

**Out as a run. In as one paragraph of the write-up.** The outcome is fixed by the data one builds, as the frame
says. A per-split smoother treats the data as the product of its one-dimensional marginals. Its invalid share is
the mass that product puts on impossible combinations, which is known before any run. A number that the data's
designer chose adds nothing.

The paragraph should give two ends and one caution.

- *Nested:* a fine split that exists on one side of a coarse split only. The product of marginals puts it on both
  sides, so half the outputs on the other side are impossible.
- *A constraint on many splits at once:* allow only patterns whose signs multiply to $+1$. Every pair and every
  triple of splits is independent, yet half of all combinations are impossible. If each sign flips with probability
  $p$, a share $\tfrac12\bigl(1 - (1 - 2p)^k\bigr)$ of outputs is invalid, which tends to one half.
- *Caution on rule R7.* "The list cannot check the assumption" holds for the second case and not for the first.
  Dependence between two splits shows in the list's two-way counts, which any list covers. Dependence that appears
  only among many splits does not. A careful per-split user can test pairs; that is all.

## 8. The figures

One per question.

1. **Q1.** One-feature rates against onset from Run 1D (in the gap, wrong side, in between, on a side) at the best
   $h$, with the upper edge for $k_A = 1, 16, 64, 256$ drawn as vertical lines from the formula, and the C1 and C2
   points on the curve.
2. **Q2.** The movement plane: kept movement $\bar\epsilon$ across, target movement $\bar\theta$ up, one dot per
   output of every whole-example smoother on list S0, with the proved line $\bar\theta = \rho\,\bar\epsilon$ and
   the empty corner where valid in-between values would sit; per-split outputs fill that corner.
3. **Q3.** Valid in-between share $V$ against onset on list S½, starts with a sibling against starts without, for
   W1 and W2, with formula (F) drawn over the W1 points; inset: the two weight histograms of check C5.
4. **Q4.** Left: the disagreement profile $\pi_i$ against split rank for each $q$, flat at $q = 1$ and a step at
   $q \ge 2$. Right: $P_{\max}$ on the $k_A$ by $k_a$ grid with the curve $1 - e^{-N/2^{k_A}}$ and the line
   $a\sqrt{k_a/2} = A$.
5. **Q5.** Predicted against observed invalid share for the 400 image cells, coloured by images per class, with
   the two baselines as small panels and the curves $g_\text{same}$, $g_\text{cross}$ as an inset.
6. **Q6.** No figure. A two-row table: the case, and the invalid share in closed form.

One table accompanies figure 2: copy, in-between and new-combination shares for {W0, W1, S with $h = 0$, S with
$h > 0$} on list S0 at one onset. It shows rule R8, and every entry is by construction or by Corollary 2.

## 9. What is deliberately left out

- **Coverage sweeps and large-$k$ sweeps for the per-split smoother.** By construction. C1 and C2 cover them.
- **The list of all combinations at small $k$.** That the nearest pair then differs in one split is by
  construction.
- **More whole-example smoothers.** The proof covers all of them. Two are run to show what happens, not to
  enlarge the sample.
- **Windows from pass marks as headline results.** See the frame's warning. Windows appear once, after the rates.
- **A sweep of $A/a$.** The corollary, formula (F) and the Q4 predictions state the dependence. One value is run.
- **The nested row of the table.** Covered by teammates.
- **Dependent features as a run.** Section 7.
- **Sampling from pure noise, and an exact-score prefix before the onset.** Starting from a noised training point
  fixes the source, which the outcomes need. The switch protocol would change rates, not the mechanism.
- **Trained networks, finding the directions, wrong directions, the finisher.** Each is a separate question, and
  teammates have results on the first three.
- **Unequal weights and features without gaps.** Outside the frame.
- **Width on real images.** The first thing to add if a day remains: collages of $k$ FashionMNIST tiles, each tile
  drawn independently from two classes, so the kept level has width $k$ with real within-class variation. Blend
  whole collages (W1) and blend tile by tile (per-split, with the directions given by the tile positions). Predict
  the share of ghosted tiles from non-sibling weight per tile. It is left out of the core because it is again data
  built to show the effect; Q5 comes first because its data are not.

## 10. Order of work and rough cost

Runs are launched by the user, each as one command. Everything fits on the laptop; no GPU is needed.

| Step | Work | Depends on | Work time | Compute |
|---|---|---|---|---|
| 1 | Write out Proof P (two lemmas, theorem, two corollaries) and formula (F) | nothing | half a day | none |
| 2 | Metrics and check C0 (hand-built cases, lookalikes) | nothing | 2 hours | seconds |
| 3 | Samplers: 1D per-split; whole-example with label tracking. Checks C1, C3 | 2 | most of a day | 1 min |
| 4 | Run 1D; arithmetic for edges; check C2; figure 1 | 3 | 2 hours | 2 min |
| 5 | List analysis L and check C4 for every list | 2 | 2 hours | 1 min |
| 6 | Run S and check C5; figures 2 and 3 | 1, 3, 5 | half a day | 25 min |
| 7 | Run G, both parts; figure 4 | 5, 6 | half a day | 20 min |
| 8 | Run I: judge, calibration blends, predictor, 400 cells; figure 5 | 1, 3 | a day to a day and a half | 45 min |
| 9 | Write-up, including the Q6 paragraph | all | half a day | none |

About four days. Sizes behind the compute column: 1000 samples per cell, about 120 steps per sample. Run S is 378
cells for W1 (nine lists, counting seeds) and 144 for W2 (three lists, one seed), and W2 costs 16 times as much per
step. Run G is 672 cells plus 28. Run I is 400 cells of 480 or 960 samples against lists of up to 12000 images. Times assume 10 processes.

**Stop rules.** If C3 fails, stop: the proof or the code is wrong and nothing after it can be read. If Run S shows
no valid in-between values even with siblings, do not run G; the claim becomes "these smoothers fail" and needs a
third smoother first. If formula (F) fails in Run S, Run I uses the exact weight $\chi$ as its predictor and says
that the prediction then needs the sampler.

Local Python has numpy only. Figures need `uv run --with matplotlib`, and the judge in Run I needs
`uv run --with torch`.

## 11. Where this plan goes beyond the frame

For step 3. Each item is reasoning made here and untested.

- R6 says outputs lie on lines between training examples. Lemma 1 says the general fact: they are averages of
  training examples, for any weights.
- The sibling rule (R5) becomes a theorem with a rate: without siblings the target level moves by at most $\rho$
  times the share the kept level moves.
- The sibling-shortage measure is non-sibling *weight*, not the share of neighbours that are non-siblings. This
  explains the frame's remark that the share does not predict alone.
- The frame says the width of the smoothed level does no harm. Run G part 1 tests a contrary prediction: it sets
  the sibling distance, $a\sqrt{k_a/2}$, and so the onset scale and a limit near $k_a \approx 2(A/a)^2$.
- R5's "distinct sizes do not cost siblings" is restated: unequal sizes give the list some level at which
  neighbours are siblings; they do not add siblings at the finest level.
- R7's "the list cannot check the assumption" is narrowed to dependence among many splits at once.
- One tolerance $\delta$ in distance is used for every judgment. In shares of a gap it is $A/a$ times stricter
  for a kept split than for a target split, which is what makes Corollary 1 hold for any $\delta$.
