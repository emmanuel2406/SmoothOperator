> **Moved to `history/` on 2026-12-10. An older document.** The current account of Experiment A is [`REPORT_experiment_A.md`](../REPORT_experiment_A.md), and [`README.md`](../README.md) says what in this document still stands and what is out of date. It is kept as a record and has not been updated. File paths in it are written from `experiments/multifeature/`, one folder up.

# Experiment A: existing work against the ideal plan (review step 3 of 3)

Written 2026-12-09. It compares what is in this folder at commit `cd13a23` with `REFRAME_2_ideal_plan.md`, and
says how to get from one to the other at least cost. Terms are those of `REFRAME_1_frame.md`, except in the
first section and in Section 8, which use plain words.

**Where the new numbers come from.** Tables marked *re-scored here* were computed from the saved samples in
`out/raw/s1/`, read-only, with no simulation. They use the ideal plan's flags with $\delta = 0.2a$ (the $0.8a$
band), nearest pair at $\kappa = 0.5$, about 4000 samples per onset. They were first made with three scratch
scripts. `report_reframe.py` (item 1 of the merged plan) now reproduces every one of them to the digits shown,
after its own hand-built checks, and agrees with the simulator's scorer on every run. Section 10 has the results
that came after this review.

**Two bands are in use; do not compare across them.** The re-scored tables count "in between" as within $0.8a$
of the group's centre. The existing figures quoted beside them in Sections 2, 5.4 and 6 (`box` $0.25$–$0.26$,
ball $0.049$) use the $0.5a$ band, which Section 3 keeps as the headline. The with-sibling against
without-sibling contrast does not depend on the band. Section 10 gives nearest pair and `box` at both bands.

## The story in plain words

This section and Section 8 use plain words. The other sections use the frame's terms, defined there.

**Claim in one line.** Timing says when to smooth; with many independent features the smoother also has to know
along which directions.

1. **Levels.** Data have splits of different sizes. A split's size sets when it settles as the noise falls. Start
   smoothing after the larger split has settled and before the smaller one has, and the sample keeps the larger
   and fills in the smaller. This is the one-feature theory, and it carries over to many features. *Rests on:*
   the team's theory, and the finished baseline run. Much of the baseline is true by construction.
2. **A level can be made of many independent features.** With $k$ of them there are $2^k$ patterns at that
   level. *Rests on:* how the test data are built.
3. **Blending whole examples needs two examples that match on the level above.** Call them partners. If the two
   match there, the blend is a valid in-between value. If they differ there, the blend lands in a gap where no
   data lives. With many features almost no realistic list has two examples with the same pattern. So the
   smoother either blends across a gap (invalid) or stays on its starting example (a copy). With every combination present
   the blend is valid, but it moves one feature in $k$, and a complete list cannot exist at large $k$ anyway.
   *Rests on:* a short proof, to be written out, and the saved samples. In one list of 4000 examples with 16
   features, a start with a partner ends with about 0.11 of its features validly in between and no invalid
   samples. A start without one has none, and 10 to 39 in 100 of its samples are invalid.
   One small exception, measured: a blend that is mostly the start and a little of an example from another group
   can leave a single feature on a valid in-between value. It is rare, it moves one feature at a time, and it
   comes with more invalid samples than valid ones.
4. **Smoothing each feature on its own avoids this,** because each feature alone is well covered by any list. New
   combinations appear as a by-product. They come from treating the features separately; in-between values come
   from the smoothing. The price: the smoother must be told the directions, and it assumes the features are
   independent. *Rests on:* finished runs, mostly true by construction. How exactly the directions must be known
   is one optional run. The cost of a wrong independence assumption is argued, not run.
5. **Real data need not be random, but grouping alone is not enough.** Where examples have partners (image
   classes; test lists built with full groups), blending whole examples can be valid. Two things decide it. The
   weight has to stay on partners: an output is invalid to the extent its weight sits on examples that differ at
   the level above, and that weight can be read off at the onset before sampling. And the groups have to be far
   apart compared with the spacing inside them: on images, far-apart classes blend safely and close ones do not.
   More examples per class move that ratio little (not at all for close classes), but they do make a given
   amount of blending safer: at equal blending the invalid share falls by a factor of 1.5 to 10 from 100 to 1000
   images per class, most for far-apart classes. A third image run confirmed this on new class pairs, with its
   predictions fixed in advance. Blending never reaches a group
   with no examples. *Rests on:*
   the saved samples split by how many examples share the start's group (Section 6), the weights tracked through
   the sampler (`proof_check.py`), and two image runs, the second with its predictions fixed in advance on class
   pairs the first did not use (Section 10). On images "invalid" mostly means the output switched to images of
   the other class, and the judge is weak for the closest classes. (Reworded twice on 2026-12-09. The first
   wording said blending is safe wherever a group is well populated; the first image run contradicted that. The
   second said more examples per class change nothing; the audit in Section 10 showed that came from measuring
   every list at the same onset in absolute units.)

**Two points of wording to carry into the write-up.**

- A level with several modes that does not factor into independent features (three points, or ten classes) is
  just that: one split with several sides. Do not call it a "poorly separated tree".
- Width means the number of independent features in a level, not the number of modes. Ten classes have width
  one. Ten independent two-way features have width ten and $2^{10}$ patterns.

## 0. Summary

- **Most of the ideal plan is already answered.** Q1 is done. Q3, the decisive test, is answered by splitting the
  saved S1 samples by whether the start has a sibling. No new run was needed for that.
- **The split is clean.** At $k = 16$, $N = 4000$, $A = 10$: starts with a sibling have $V = 0.11$ and no validity
  loss. Starts without one have $V = 0$ and validity loss $0.10$–$0.39$ over the same onsets.
- **The proof is right about weights and wrong about positions.** In this test data a kept split and a target
  split share one coordinate. A small blend with a non-sibling can then land on a valid in-between position. The
  ideal plan's own $V$ is not zero for starts without siblings. The existing scorer already handles this.
- **Formula (F) fails on sparse lists.** It holds for one isolated partner. With many candidate partners it
  under-predicts by up to a factor of two. A per-sample version (the pair found at the onset, held fixed) predicts
  the invalid share within $0.01$ at low onsets and $0.02$–$0.10$ high above them. It should replace (F).
- **Held runs:** S1c run as built (core). R2d run as built (optional). R2b drop. R2c drop.
- **New work:** one re-scoring script, the proof written out, a list count for unequal sizes, and the image run.
  About 1 hour of compute and 2.5 to 3 days of work, of which the image run is 1 to 1.5 days.

## 1. Ideal to existing

Status words: **answered** (existing results), **re-score** (existing raw samples), **held run**, **new**.

### Q1. Per-split: timing carries over

| Ideal item | Status | Evidence |
|---|---|---|
| Run 1D, one-feature curves | answered | R1: 555 runs, 256,000 feature samples per onset, 36–38 onsets. `box` in-between rate rises from 0 to a plateau of $0.25$–$0.26$ |
| $p_\text{wrong}(r_0)$ formula | answered | R1: median deviation 0.7% for all five smoothers |
| Upper edge is arithmetic on $k_A$ | answered | R1 edges against prediction: `splw` within 2%. `out/width_analysis.txt` part 2 gives edges for $k_\text{above}$ and $k_\text{this}$ separately up to 1024 |
| C1, coordinate 1 the same at any $k$ | answered | Simulator reproduces R1 exactly with R1's seed at $k = 64$. Per-feature rates differ across $k = 6, 8, 16, 64$ by at most $0.007$ |
| C2, same rates on sparse and sibling lists | answered, and S1c adds to it | S1: `box` sparse against full coverage, rms $z = 0.95$; against R1's curve, largest difference $0.008$. S1c carries `box` on the clustered lists |
| $h$ sweep, $k = 256$ | not needed | By construction |

One difference. The ideal per-split smoother uses the list's own one-dimensional frequencies. The existing ones
are handed the four true values with equal weights. They are blind to the list by construction, more strongly
than the ideal plan assumes. With $N \ge 250$ each value is seen $62 \pm 7$ times or more, so the gap is small.
Say it in the write-up. Do not run it.

### Q2. What a whole-example smoother can reach

| Ideal item | Status | What to do |
|---|---|---|
| Proof P | new, 2–3 hours | Write it out with the corrections of Section 5.1 |
| C3, output equals $\sum_n \bar w_n y_n$ | re-score, in part | Weights were not tracked. For nearest pair the saved final pair does the job where the pair never changed (75–98% of samples). There the measured partner weight equals the predicted one with correlation $1.000$ (re-scored here), and the all-or-nothing violation rate is $0.0000$ (`out/all_or_nothing_check.txt`) |
| C4, siblings per start, $d^A_{\min}$, $\rho$ | re-score | Counting on the saved lists `out/raw/s1/list_*.npz`. Seconds |
| Figure 2, movement plane | re-score | From final positions and final pairs. Plot the largest kept movement against the largest target movement, not the means (Section 5.1) |

### Q3. Siblings at fixed $k$ and $N$

| Ideal item | Status | What to do |
|---|---|---|
| Run S, list S0 (random, no siblings) | answered | S1 at $k = 64$: no start has a sibling |
| Run S, list S½ (half the starts with a sibling) | re-score, done here | S1 lists are random, so some cells hold two or more points by chance. $k = 8$, $N = 250$: 58% of starts have a sibling. $k = 16$, $N = 4000$: 5.7% (about 220 samples per onset) |
| Run S, lists S4, S16, S64 (sibling dial) | held run as built | S1c: $k = 16$, $N = 4000$, 4, 62 or 1000 points per cell |
| W1 at $\kappa = 0.25$ and $1$ | not needed | $\kappa = 0.5$ only. R2a has $\kappa = 1.2$ at full coverage |
| W2 (neighbourhood average) on these lists | not available | S1b is a ball at one radius on one list. See Section 2 |
| C5, same distance, different relation | not needed | By construction, as the ideal plan says itself |
| $k = 32$ | not needed | $k = 16$ with the split by sibling does the same job |

Re-scored here, $k = 16$, $N = 4000$, $A = 10$, one list. $V$ counts a target split only where the sample's final
pair are siblings ("sibling rule", Section 3).

| Onset $r_0$ | 0.33 | 0.74 | 1.10 | 1.64 | 2.44 | 3.63 |
|---|---|---|---|---|---|---|
| **No sibling** ($n \approx 3780$): validity loss | 0.103 | 0.209 | 0.244 | 0.297 | 0.392 | 0.493 |
| copy | 0.846 | 0.728 | 0.679 | 0.623 | 0.539 | 0.455 |
| $V$, sibling rule | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| $V$, position only | 0.003 | 0.004 | 0.006 | 0.007 | 0.006 | 0.004 |
| **With a sibling** ($n \approx 220$): validity loss | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.010 |
| samples with a valid in-between value | 0.048 | 0.146 | 0.248 | 0.232 | 0.233 | 0.110 |
| $V$ | 0.014 | 0.052 | 0.111 | 0.114 | 0.112 | 0.062 |

The same split at $k = 8$, $N = 250$ is in Section 6. The small in-between shares that `RESULTS_S1_R2a.md` reports
at $k = 16$ are the 6% of starts with a sibling. Starts without one contribute nothing under the sibling rule.

Predictions of the ideal plan:

- **(a)** $V = 0$ without siblings. Holds under the sibling rule, exactly, in every list and onset checked. Does
  not hold by position (Section 5.1).
- **(b)** plateau near $0.08$ with a sibling. Measured $0.11$ at $k = 16$, $0.11$–$0.14$ at $k = 8$. Close.
- **(c)** validity loss without siblings follows formula (F), at most $0.31$. Fails. Measured $0.39$ at
  $r_0 = 2.4$ and $0.82$ at $r_0 = 8$ (Section 5.2).
- **(d)** more siblings. S1c will show it.
- **(e)** per-split smoother the same on every list. Answered (Q1).

### Q4. What decides whether a list has usable siblings

| Ideal item | Status | What to do |
|---|---|---|
| List analysis L | re-score | Counting on saved lists |
| G-a, $V_{\max}$ follows the share of starts with a sibling | re-score, largely done | S1 has ten sparse lists with that share from $0.004$ to $1.0$. Among starts with a sibling $V$ peaks at $0.11$–$0.14$ at $k = 8$ and $k = 16$ alike. Among starts without one it is 0. So $V$ over all starts is the share times about $0.12$. S1c adds $m = 4, 62, 1000$ |
| G-b, onset scale follows the sibling distance | re-score, done here | Partly holds (Section 5.3) |
| G-c, limit near $k_a \approx 2(A/a)^2$ | new, half a day, optional | Needs coordinates that carry only a kept or only a target split. One sentence from existing $A = 3$ numbers covers it (Section 5.3) |
| Ladder, analysis L only | new, 1–2 hours, seconds of compute | Pure counting on random lists. No sampler |
| Ladder, confirming sampler run | not needed | Lemma 2 gives it from the count |

### Q5. The link to real images

| Ideal item | Status | What to do |
|---|---|---|
| Crossing share on FashionMNIST | answered | `RESULTS_fmnist_neighbours.md`: 6–31% for similar classes, under 4% for dissimilar. It is the precondition and one of the two baselines |
| Does crossing share predict alone? | answered: no | `out/width_analysis.txt` part 1: at a crossing share above $0.9$ the validity loss runs from $0.001$ to $0.88$ |
| Does the predictor work at all? | re-score, done here on the test data | Section 5.2: it predicts the invalid share within $0.01$ up to $r_0 \approx 0.5$ where the crossing share is flat at $0.94$ |
| Run I on images | new, 1 to 1.5 days | The smoother (`experiments/fmnist/esf.py`) and the judge (`experiments/fmnist/classifier.py`) exist. The blends, the predictor and the comparison do not |

### Q6. What the per-split smoother pays

Argument only in both documents. `PLAN.md` already has the paragraph "new is not the same as right". Add the
ideal plan's two closed forms (nested: half the outputs on the other side; parity constraint:
$\tfrac12(1 - (1-2p)^k)$) and its caution that pairwise counts can show dependence between two splits. No run.
The optional runs R3 and T1 in `PLAN.md` are not needed.

## 2. Existing to ideal

### Finished runs and analyses

| Item | Serves | Standing | Note |
|---|---|---|---|
| R1, per-feature baseline | Q1 | Essential as the reference curve | Independence, the binomial counts and the $k$ sweep are by construction (the README says so). The informative parts are the wrong-group rate, the edges, and S-PL on every gap (width too large: 5–22% of features leave their group, no window at any $k$). That last result is the only "wrong width" measurement and should stay |
| R1 mixed scales (`r1_mixed_scale.py`) | Frame's third case | Supporting, one sentence | Arithmetic on R1's curves |
| S1, nearest pair | Q3, Q4 | **Essential** | The one open cell. With the sibling split it answers the decisive question |
| S1, per-feature exact | R8 | Essential as one table row | New combinations with no in-between values, at rate $1 - N/4^k$ |
| S1, `box` and `splw` | Q1 (C2) | Supporting | Blind to the list by construction |
| S1, exact over the list | Reference | Supporting | Copies in 264 runs. Known in advance |
| S1b, ball on one sparse list | Q3 | Supporting, one row | Its radius is at most $1.83a$. On its list the nearest list point is $2.0$ to $5.7a$ away (median $3.5a$). So a ball centred on a list point never holds a second one, and it copies. That is "a width below the neighbour distance does nothing", close to true by construction. Do not present it as a second failure mode of equal weight |
| R2a, nearest pair, every combination | Reference | Supporting | One feature at a time is by construction. Keep one row and "never two" |
| FashionMNIST neighbour check | Q5 | Supporting | Precondition and baseline |
| All-or-nothing check | Q2 (C3) | Supporting | Shows outputs lie on the pair's line unless the pair changes |
| Width analysis | Q1, Q5 | Supporting | Part 1 shows crossing share does not predict alone. Part 2 is arithmetic |
| Engine checks and L2 (`out/engine_check.txt`, `out/l2_engine.json`) | Q1 | Supporting | Exact edges. L2: no window at $A/a \le 2$ for $k = 64$ |

### Held runs

| Run | Serves | Verdict | If it came out against prediction |
|---|---|---|---|
| **S1c**, clustered list | Q3, Q4, user's question | **Run as built. Core** | If lists with 4 to 1000 siblings per cell showed validity loss, or no in-between values, the sibling mechanism would be wrong and the claim would fall back to "these smoothers fail". The re-scored split makes that unlikely, but S1c is the only test where siblings are set by design and where groups are well populated at $k = 16$ |
| **R2d**, tilt | Frame R7: what the per-split smoother must know | **Run as built. Optional** | The claim says the smoother must know the directions. R2d says how well: predicted to break at $\theta \approx c\,a/A$, with $\theta A$ the same at both $A$. If it tolerated large tilts, "must know the directions" would be weaker than claimed. If $\theta A$ differed between $A = 3$ and $10$, the leak is not what a teammate's law says. Either changes a sentence of the claim. It is outside Q2–Q5, so optional |
| **R2b**, ball at full coverage | Nothing in the ideal plan | **Drop** | With every combination present the ball average is a per-coordinate smoother with a bell-shaped kernel. That is by construction, and the engine uses it. Rule (i) fading like $1/\sqrt{k}$ is the kernel's variance $w^2/(k+2)$. The outcome is already known from exact engine numbers: at $k = 64$, $A = 3$ rule (ii) reaches $E[f] = 0.049$ against `box` $0.186$ and has no window; rule (i) gives $0.000$. Spot checks give $0.057$–$0.076$ at $k = 16$ and $64$. So `PLAN.md`'s prediction "rule (ii) tracks `box`" is already known to be off by a factor of 3 to 4, and a full grid would add a curve, not a conclusion. Its one use, showing that a whole-example smoother can move a share of features when siblings are plentiful, is already shown by nearest pair on starts with a sibling ($V = 0.11$) |
| **R2c**, scales | Q4 part 2, but only in name | **Drop** | Both halves are by construction. `box` with each feature's own width is R1 rescaled; `r1_mixed_scale.py` already gives those windows and check (vii) confirms the code. Nearest pair with every combination present flips the cheapest coordinate, so it always picks a fine feature. Neither can come out against prediction except through a bug. The real question (does distance sort splits of unequal size on a sparse list?) is answered by the ladder count, which needs no sampler |

`report_r2c_r2d.py` reads both R2c and R2d. Check that it runs with R2c absent before relying on it.

## 3. Differences in definitions

| | Existing | Ideal plan |
|---|---|---|
| On a data value | within $0.05a$ | within $\delta = 0.2a$ |
| Off the data | more than $0.1a$ outside the group | more than $0.2a$ outside |
| In between | within $0.5a$ of the group's centre | within $0.8a$ of it |
| Headline | $E[f]$ on loss-free samples | $V$ |
| Nearest pair, lookalikes | a feature counts only where the final pair differs inside one group | tracked weights $\epsilon_j$ |
| Sample labels | shares that sum to 1, a sample can be new and in between | one label, fixed order |
| Window | each loss $\le 0.05$ and $P(f \ge 0.1, \text{no loss}) \ge 1/2$ | losses $\le 0.05$ and $V \ge 0.1$ |

**The two headlines are the same quantity.** `Ef_lf` in `simulator.score_raw` is the mean over samples of
[no loss] $\times$ (features in between)$/k$. That is the ideal plan's $V$ with a narrower band. Rename it $V$.

**Carry over unchanged.** Wrong-group rates and all upper edges (they depend on the sign only). Copy rates of the
exact list score. Crossing shares. "Never two features" in R2a. The all-or-nothing rates. New-combination rates on
settled samples. All loss-free $E[f]$ numbers, as $V$ at the $0.5a$ band.

**Need re-scoring, all from raw, no run.** The sibling split (new). $V$ at $\delta = 0.2a$ as a sensitivity
column: the band is wider, so `box` moves from about $0.26$ to about $0.40$ if samples are spread evenly over the
gap, as R1 found. R1 has no raw samples, but S1's full-coverage `box` runs do, and per-feature rates do not depend
on $k$.

**Recommendation.**

- **Thresholds: keep the existing ones as the headline, report $\delta = 0.2a$ beside them once.** The finished
  tables and figures stand. The central half is the stricter reading of "in between". The ideal plan asks for a
  sensitivity row anyway. One tolerance has one real advantage: every feature is on a side, in between or off, so
  there is no "remainder" column. Say that in a sentence.
- **Lookalikes: keep the existing pair rule, tightened to the sibling rule.** Count a target split as in between
  only where the final pair are siblings (differ in no group). Report the position-only count beside it. Tracked
  weights would need a re-run of S1 and are not worth it: for nearest pair the final pair gives the same answer
  wherever the pair never changed.
- **Labels: keep the existing shares table.** The fixed order would label almost every `box` sample "in-between
  value" and hide that the same samples are new combinations. The existing table shows both, which is rule R8.
- **Windows: demote, as both documents say.** Rate curves lead. Keep R1's edge table as a secondary result. Drop
  pass-mark windows for nearest pair, and drop the summary grid built from them.

No finished grid needs re-running.

## 4. Worth keeping that the ideal plan lacks

| Item | Keep? | Why |
|---|---|---|
| Complete-list reference (R2a) | Yes, one row | The best case for nearest pair. It anchors the coverage axis and gives the frame's R6 |
| Tilt (R2d) | Yes, optional | The only measurement of how well directions must be known |
| R1's measured edges | Yes, secondary table | The link to the theory report's loss bound. Quote the exact edge or $(A-a)/\Phi^{-1}(1-2\varepsilon/k)$, not $A/\sqrt{2\ln(2k/\varepsilon)}$ |
| S-PL on every gap | Yes | Shows the width must also respect the level above |
| Hand-built checks, lookalikes, identities, re-scoring from raw | Yes | They found the lookalike that breaks the ideal plan's prediction (a). The ideal plan lists it but under-rates it |
| $A = 3$ beside $A = 10$ | Yes | It shows how the lookalike grows as the level above gets closer (Section 5.1) |
| Three lists at one setting | Yes | List-to-list spread at most $0.017$ |
| Per-feature exact | Yes | The row that separates the two kinds of new |
| The "settled" new-combination count | Yes | The rounding count reached $0.83$ where the settled count is $0.0035$ |
| Engine | Yes, as a tool | Exact edges without sampling |
| Summary grid A10, R3, T1, $\kappa = 1.2$ | No | Pass-mark windows, or outside the question |

## 5. Where the two disagree on substance

### 5.1 The proof

**Lemma 1 is correct, and the existing integrator satisfies it exactly.** One Heun step is a weighted average of
$x$, $D(x)$ and $D(\tilde x)$ with positive weights that sum to 1. (The formula first printed here was for a step
in log-noise; the code steps in $r$. `PROOF_whole_example.md`, Section 2, has the exact form, checked against the
code.) So every saved output is a weighted average of training examples plus
a remainder of size about $\rho = 0.01$.

**Lemma 2 and the Theorem are correct.** They are statements about weights.

**Four corrections.**

1. **Positions are not weights.** In the test data one coordinate carries a kept split and a target split:
   $x_i = A\sigma^0_i(1 - 2\epsilon_i) + a\tau^0_i(1 - 2\theta_i)$. That is one equation in two unknowns. Take a
   start whose coordinate sits on an outer value, $A + a$, and blend in a non-sibling with weight $\beta$. The
   coordinate slides to $A + a - 2A\beta$. It stays inside its group until $\beta > (2a + \delta)/2A$, which is
   $0.11$ at $A = 10$ and $0.37$ at $A = 3$. For $\beta$ between $0.01$ and $0.09$ (at $A = 10$) it reads as a
   valid in-between value. Example: start $(11, 9, -11)$, weight $0.05$ on $(-9, 9, -11)$, output $(10, 9, -11)$.
   So the ideal plan's prediction "$V = 0$ exactly without siblings; one exception is a bug" is false for its own
   position-based $V$. Its stop rule would fire on a correct run. Measured, starts without a sibling:

   | List | Position-only $V$, largest | Samples labelled in between | $V$ of starts with a sibling |
   |---|---|---|---|
   | $k = 16$, $A = 10$ | 0.007 | 0.05–0.08 | 0.11 |
   | $k = 8$, $A = 10$ | 0.010 | 0.03–0.06 | 0.11–0.14 |
   | $k = 16$, $A = 3$ | 0.016 | 0.03–0.05 | 0.09–0.10 |
   | $k = 8$, $A = 3$ | 0.026 | 0.03–0.06 | 0.10–0.12 |

   The leak is small as a share of features and visible as a share of samples. It grows like $a/A$: 6–8% of
   the sibling value at $A/a = 10$ and 17–24% at $A/a = 3$. It cannot open a window, because the
   same blend from an inner value falls into the gap: each such sample comes with more invalid ones (validity
   loss $0.10$–$0.39$ against $0.05$–$0.08$ at $k = 16$).

   Who is right: the proof about weights, the existing scorer about what can be seen. The frame's rule R5 should
   read: *without siblings a whole-example smoother moves a target split in another coordinate by at most
   $(2a + \delta)\,a/A$; the only in-between positions it makes are kept splits sliding inward from an outer value,
   one coordinate at a time, as often invalid as valid.* "One coordinate at a time" needs the bound to sit below
   the in-between threshold. That is so at $A = 10$ ($0.21a$ against $0.5a$). At $A = 3$ the bound is $0.7a$, so
   target splits in other coordinates can also read as in between. The sibling rule in Section 3 gives exactly
   $0.0000$ in every list and onset checked.

2. **Corollary 2 has the same gap.** At $\beta = a/A$ the sliding coordinate lands on the group's other fine
   value. Position reads that as a new combination. This is the existing "at one exact fraction" lookalike:
   at most $0.0035$ at $0.05a$, and $0.001$–$0.005$ at $\delta = 0.2a$ (re-scored here).

3. **Corollary 1's premise is too strong and usually false in the existing lists.** It asks that every list point
   differ from the start in more than a share $a/A$ of the kept splits. At $k = 16$, $N = 4000$ a start has on
   average one list point that differs in exactly one kept split. So, by a Poisson estimate, the premise holds for about 38% of starts
   at $A = 10$ and for none at $A = 3$. Yet the conclusion holds in all of them. A premise that fits is the number
   $M$ of non-siblings that carry weight:
   $$\max_j \epsilon_j \;\ge\; W_\text{non}\cdot\max\!\Big(\frac{1}{M},\ \frac{d^A_{\min}}{k_A}\Big), \qquad \max_l \theta_l \le W_\text{non}.$$
   The heaviest non-sibling has weight at least $W_\text{non}/M$ and differs in some kept split. So the corollary
   holds whenever $M < A/a$ **or** $d^A_{\min}/k_A > a/A$. Nearest pair has $M = 1$ unless the pair changes. The
   ideal plan's own Run S at $k = 32$ would satisfy the original premise for 99.5% of starts, which is why step 2
   did not see the problem.

4. **$\rho$ is not "between 1 and about 2", and means hide the effect.** A list point that differs in one of 16
   kept splits and 8 of 16 target splits has ratio 8. The mean kept movement is then a sixteenth of the movement
   of the one split that matters. Figure 2 should plot the largest kept movement against the largest target
   movement, in distance. For one partner every point lies on the line "kept $= (A/a)\,\times$ target".

**One smoother is outside the proof as coded.** `simulator.Ball` estimates the ball average from $M = 16$ random
directions. Per call its denoiser is $\sum_m P_m \bar D_m$ with $P_m$ matrices that sum to the identity, not
numbers. Its expectation is a true average of training examples, but one call is not. The ideal plan's W2 is a
plain average and is inside. Say so if S1b is quoted under the proof.

**The existing measurements against the proof.**

- *All-or-nothing violations, 0.3–2.5%.* These are samples whose pair changed on the ramp, so three or more list
  points carry weight. They agree with Lemma 1. They show the frame's R6 ("outputs lie on lines between training
  examples") is the special case and Lemma 1 the general one.
- *Nearest-pair in-between shares on sparse lists* ($E[f] \le 0.002$ at $k \ge 16$; "in between only" $0.009$).
  These are the starts with a sibling: $0.057 \times 0.11 \approx 0.006$. Under the sibling rule the other 94%
  give $0.0000$.
- *The $0.045$ that the first version of the S1 report counted,* of which 80% were blends across groups stopping
  in a group's middle band, is correction 1 above. The existing team found it as a scoring fault. It is a property
  of the data layout.

**Verdict on proof against more smoothers.** The ideal plan is right: write the proof, do not add smoothers. But
state it in weights, use the premise $M < A/a$, and report the position leak as a measured result with its $a/A$
scaling. The existing work is right that the scorer must know which splits the partners differ in.

### 5.2 Formula (F)

The derivation is correct: with the pair fixed, $u/b$ is conserved along the ramp, and the partner's final weight
is $\beta = -(\zeta + \kappa)/\big(2(h/r_0 - \kappa)\big)$. Where the pair never changed, predicted and measured
$\beta$ agree with correlation $1.000$.

As a population formula with $h$ the start's nearest-neighbour half-distance, it fails on sparse lists. Starts
without a sibling, $k = 16$, $N = 4000$, $A = 10$ (re-scored here):

| Onset $r_0$ | 0.15 | 0.50 | 1.10 | 2.44 | 5.41 |
|---|---|---|---|---|---|
| Ever on a ramp | 0.37 | 0.39 | 0.46 | 0.58 | 0.83 |
| $P(\beta \ge 0.01)$, measured | 0.030 | 0.218 | 0.321 | 0.460 | 0.697 |
| $P(\beta \ge 0.01)$, formula (F) | 0.024 | 0.171 | 0.242 | 0.280 | 0.297 |

(F) caps at $\Phi(-\kappa) = 0.31$. The measured share passes it at every onset, because a start has many
partners at about the same distance and the noise picks the one it points towards. The ideal plan's falsifier
("off by more than $0.05$") is met from $r_0 \approx 0.7$. For starts with a sibling (F) is within $0.04$ when the
nearest sibling differs in 5 or more target splits (few candidates) and low by up to $0.14$ when it differs in one
(many candidates). The frame's "15–29% is in this range" was a coincidence of the window's onsets.

**What works instead** (re-scored here, no simulation: the noised starts are regenerated from the saved seeds).
Find the nearest pair at the noised start, hold it fixed, predict the final point.

| $k = 16$, $N = 4000$, $A = 10$: onset $r_0$ | 0.15 | 0.33 | 0.50 | 0.74 | 1.10 | 2.44 | 3.63 |
|---|---|---|---|---|---|---|---|
| Crossing share at the onset | 0.95 | 0.94 | 0.94 | 0.95 | 0.95 | 0.95 | 0.95 |
| Invalid share, predicted | 0.017 | 0.097 | 0.157 | 0.214 | 0.266 | 0.434 | 0.570 |
| Invalid share, measured | 0.018 | 0.097 | 0.153 | 0.198 | 0.230 | 0.371 | 0.468 |

The crossing share is flat while the invalid share runs from $0.02$ to $0.47$. The predictor follows it, within
$0.01$ up to $r_0 \approx 0.5$ and high by $0.02$–$0.10$ above (the pair changes in 10–21% of samples there). At
$k = 8$, $N = 250$ it is within $0.02$ up to $r_0 = 3.6$. At $k = 64$ it is high by up to $0.17$. This is the
frame's "decisive addition" tested on the test data, for free. The image run should use this per-sample predictor,
as the ideal plan's Section 6 in fact describes, and should not use (F) with a typical distance.

### 5.3 Does the width of the smoothed level set the onset scale?

The ideal plan predicts $r_{1/2} \propto h_s \approx a\sqrt{k_a/2}$. Starts with a sibling, $A = 10$, pooled over
nine S1 lists, grouped by the number $d^a$ of target splits in which the nearest sibling differs (re-scored here):

| $d^a$ | $h_s = a\sqrt{d^a}$ | Onset of half the peak, $r_{1/2}$ | $r_{1/2}/h_s$ | Peak $V$ | Onset of the peak |
|---|---|---|---|---|---|
| 1 | 1.00 | 0.44 | 0.44 | 0.098 | 1.1 |
| 2 | 1.41 | 0.45 | 0.32 | 0.135 | 1.1 |
| 3–4 | 1.87 | 0.46 | 0.25 | 0.151 | 1.1 |
| 5–6 | 2.35 | 0.52 | 0.22 | 0.174 | 1.6 |
| 7–10 | 2.92 | 0.70 | 0.24 | 0.131 | 2.4 |

- The curve does move to later onsets as the nearest sibling gets farther. The peak moves by a factor of 2.2.
- $r_{1/2}$ is proportional to $h_s$ only from $d^a \approx 5$ up. Below that, cells are dense, several siblings
  compete, and the start of the curve does not move. The ideal plan's test (constant within 20%) fails over this
  range.
- The distance that matters is to the **nearest** sibling, not a typical one. $a\sqrt{k_a/2}$ is the typical one.
  In S1c's lists the nearest neighbour is $2.8$, $4.0$ and $4.9$ away at 1000, 62 and 4 points per cell, against
  a typical $5.7$. So the scale depends on $k_a$ and on how full the cell is.
- Peak $V$ rises with $d^a$, because more target splits move together. The ideal plan says "the plateau stays".

The frame says the width of the smoothed level does no harm. That is right for validity while $A \gg a\sqrt{d^a}$.
It is wrong for the onset scale. On the limit near $k_a \approx 2(A/a)^2$: at $A = 3$ the limit is 18, and
$k = 16$ is next to it. There the half-distance to the nearest sibling is $2.8$ and to the nearest non-sibling $4.0$, and starts with
a sibling lose validity in 6–14% of samples near the peak, against $0.000$ at $A = 10$. That is enough for one
sentence. A dedicated run needs a new data layout and is optional.

**This verdict depends on the band** (found with item 1; numbers in Section 10). The table above is at the $0.8a$
band. At the $0.5a$ band the ideal plan's prediction holds: $r_{1/2}/h_s$ stays near $0.45$ and the peak does
not rise with $d^a$.

### 5.4 Smaller points

- **The complete list.** The ideal plan leaves it out as by construction. Right as a result, but R2a is run and
  earns one row. "Nearest pair moves one feature in $k$" is a property of the complete list (the nearest sibling
  is one flip away), not of nearest pair: on sparse lists with a sibling it moves a share of features, $V = 0.11$.
  This answers the frame's "evidence against, item 2" without R2b.
- **The ball.** The frame lists "a ball average mostly returns the training point" as a second way to fail. It is
  one radius, below the neighbour distance. Neither document says that `PLAN.md`'s prediction for the ball at full
  coverage is already contradicted by the engine's own numbers.
- **Compute.** The ideal plan budgets 25 minutes for Run S. Existing nearest-pair runs at $N = 4000$ took about
  190 s each on 10 processes, and the ball about 24 core-minutes each at $N = 1000$. Its W2 arm would take hours
  with the existing integrator. Not building it avoids the question.

## 6. Thin and well-populated groups

**The question.** When data are grouped, with some groups well populated and some thin, does blending whole
examples give anything new in the thin groups?

**Answer from existing samples: the expectation holds.** Re-scored here, $k = 8$, $N = 250$, $A = 10$, one random
list. A group is a cell (one pattern of coarse signs). $m$ is the number of list points in the start's cell.

| Onset $r_0$ | $m$ | Copy | Valid in-between sample | $V$ | Validity loss | Ends in an empty cell |
|---|---|---|---|---|---|---|
| 0.33 | 1 (alone) | 0.737 | 0.000 | 0.000 | 0.232 | 0.000 |
| | 2 | 0.934 | 0.066 | 0.027 | 0.000 | 0.000 |
| | 3 or more | 0.897 | 0.103 | 0.033 | 0.000 | 0.000 |
| 1.10 | 1 (alone) | 0.504 | 0.000 | 0.000 | 0.437 | 0.000 |
| | 2 | 0.784 | 0.216 | 0.108 | 0.000 | 0.000 |
| | 3 or more | 0.687 | 0.313 | 0.137 | 0.000 | 0.000 |
| 2.44 | 1 (alone) | 0.332 | 0.000 | 0.000 | 0.622 | 0.000 |
| | 2 | 0.851 | 0.149 | 0.080 | 0.000 | 0.000 |
| | 3 or more | 0.853 | 0.146 | 0.076 | 0.001 | 0.000 |

(In-between by the sibling rule. By position, starts alone in their cell also show the lookalike of Section 5.1 in
3–6% of samples.)

- A start with partners in its own group gets valid in-between values, more with more partners ($0.22$ of samples
  with one partner, $0.31$ with two or more, $0.37$ with four or more at $N = 1000$).
- A start alone in its group gets none. It copies at low onset and blends with another group, invalidly, more and
  more as the onset rises.
- No sample in any of the five lists checked ends in a group with no examples, at any onset, even at $r_0 = 12$
  where 45% of samples change group. They move to occupied groups. For nearest pair this is provable: a blend of
  two points that both lie outside a cell has a kept split at least half-way out of it.

**Which run answers it most cheaply.**

1. **Free:** the table above, for every S1 list. Random lists have unequal groups by chance: at $k = 8$,
   $N = 250$ the cells hold 1 to 5 points; at $N = 1000$, 1 to 10; at $k = 16$, $N = 4000$, 94% alone and 6% in
   pairs. This is the ideal plan's list S½ without building it.
2. **S1c as built** adds the well-populated end at $k = 16$: 4, 62 and 1000 points per cell. Note that its lists
   have **equal** groups. "Split by how many list points share the sample's group" gives one value per list. The
   contrast is across lists at fixed $k$ and $N$, with S1's random list as the thin end. That is enough.
3. A single list with both thin and full groups at $k = 16$ would need unequal group sizes in
   `make_clustered_list` (about 15 lines). Not needed unless the team wants the whole picture in one panel.

**Breakdown to report.** Rows: $m$ = 1, 2, 3–4, 5–63, 64 or more. Columns: copy; valid in-between sample (sibling
rule); $V$; validity loss; source loss; the position-only lookalike; ends in an empty group. At three onsets (low,
middle of the per-feature window, upper edge), with the per-feature smoother beside it, which gives $V \approx
0.26$ at every $m$. Its samples are the only ones that can end in an empty group, and only when a kept split
switches, which the onset causes ($0.1\%$ at $r_0 = 2.4$, $6\%$ at $r_0 = 3.6$, $k = 16$, $A = 10$). One curve of $V$ against onset per $m$ is the figure.

## 7. The merged plan

In order. "Work" is time at the keyboard. Compute assumes 10 processes.

| # | Item | Core? | Work | Compute |
|---|---|---|---|---|
| 1 | **Done (Section 10).** **Re-scoring script** `report_reframe.py`. From `out/raw/s1/` and, later, `out/raw/s1c/`: list counts (siblings per start, nearest sibling and non-sibling, $d^A_{\min}$); $V$ by the sibling rule, the pair rule and position only; the split by $m$; thresholds at the existing values and at $\delta = 0.2a$; the onset-pair predictor against the outcome; formula (F) against the outcome; largest kept against largest target movement. Start from the three scratch scripts in the notes folder. Add hand-built cases for the new flags to its own check | core | half a day | 2 min |
| 2 | **Done (`PROOF_whole_example.md`), not yet checked by the theory report's author.** **Proof P** written out with Section 5.1's corrections: weights not positions, premise $M < A/a$, the position bound $(2a+\delta)a/A$, Heun as a convex step | core | 2–3 hours | none |
| 3 | **Done (Section 10).** **S1c**, as built: 132 runs ($k = 16$, $N = 4000$, $A \in \{3, 10\}$, 3 lists, 10–12 onsets, nearest pair and `box`). Then `report_s1c.py` and item 1 | core | 1 hour | about 25 min |
| 4 | **Done (Section 10).** **Ladder count** (`ladder_count.py`, no sampler): 24 kept-only splits with sizes $A q^{-(i-1)}$, $q \in \{1, 1.1, 1.2, 1.41, 2, 3\}$, $N = 4096$ random points; for each split the probability that a start and its nearest list point differ there | core | 1–2 hours | seconds |
| 5 | **Done (Section 10): three of the four predictions fail; the confirmation run on new class pairs passes all five of its own as written, and an audit qualifies two of them (C3, C4).** **Image run, reduced** (new; uses `experiments/fmnist/esf.py` and `classifier.py`). 5a: blend each of 1000 images with its nearest same-class and nearest other-class image at six weights and judge them. 5b: three class sets $\times$ three list sizes $\times$ 8 onsets, $\kappa = 0.5$; per-sample predictor from the pair at the onset; compare with the judged outcome and with the crossing-share and onset-only baselines | core, largest item | 1 to 1.5 days (5a alone: 3 hours) | about 35 min |
| 6 | **R2d**, as built: 96 runs, then `report_r2c_r2d.py` (check it runs without R2c) | optional | 1–2 hours | 15–35 min |
| 7 | Ball at a radius that reaches the neighbours (S1b with a radius factor, about 5 lines) | optional | 1 hour | about 1 hour per radius |
| 8 | Layout with kept-only and target-only coordinates, for the $k_a$ limit | optional | half a day | 15 min |
| 9 | Figures (Section 8) and write-up, including the Q6 paragraph | core | half a day | none |

Launch commands, from the repo root. Nothing else is to be launched.

```bash
caffeinate -i python3 experiments/multifeature/simulator.py --stage s1c --resume
```

```bash
MPLCONFIGDIR=$TMPDIR/mpl uv run --no-project --with numpy --with scipy --with matplotlib python experiments/multifeature/report_s1c.py
```

The re-scoring report (20 seconds; `--check` runs only its hand-built checks):

```bash
python3 experiments/multifeature/report_reframe.py --jobs 4
```

Optional, R2d:

```bash
caffeinate -i python3 experiments/multifeature/simulator.py --stage r2d --resume
```

The S1c estimate comes from S1 at the same $k$ and $N$: 66 nearest-pair runs at about 190 s and 66 `box` runs at
about 13 s, on 10 processes. The R2d estimate is S1's `box` at $k = 64$ (55 s a run) times up to 4 for 16 values
per coordinate; it was not timed.

**Not done:** R2b, R2c, Run 1D, Run S at $k = 32$, check C5, the W2 sweep, the ladder's sampler run, R3, T1, the
summary grid, any re-run of a finished grid.

**Totals.** Core: about 1 hour of new compute (25 min test data, 35 min images) and 2.5 to 3 days of work. Without
the image run: 30 minutes of compute and about 1.5 days. Items 1, 2 and 4 need no launch and can start now. The
ideal plan asked for 1.5 hours and 4 days; the existing plan had about 1.5 days and 1.5 hours of compute left in
R2b, R2c and R2d.

**Stop rule.** At $A = 10$: if S1c at 62 or 1000 points per cell shows validity loss above $0.05$ at the onset
where its $V$ peaks, or a peak $V$ under $0.05$ (at the $0.8a$ band, the one behind the $0.11$ above), stop and
look before item 5: the mechanism would be in doubt. Read it from item 1's rate curves over all onsets.
`report_s1c.py` as built still picks its onsets from the per-feature pass-mark window and reports pass-mark
windows for nearest pair; Section 5.3 says the whole-example onset scale follows the nearest sibling's distance,
so those are secondary. The rule does not apply at $A = 3$, where some validity loss with siblings is already
expected (Section 5.3). **Outcome: it passes** (Section 10).

## 8. Report outline for Experiment A

One heading per step of the story. Plain words; a term is introduced once where it is needed.

| § | Heading | One sentence | Figure or table |
|---|---|---|---|
| 0 | Claim | Timing says when to smooth; with many independent features the smoother also has to know along which directions | none |
| 1 | Levels: when to smooth | A split's size sets when it settles, so smoothing that starts between two sizes keeps the larger split and fills in the smaller, and this holds unchanged with many features | Fig 1: for one feature, the shares of samples that keep their group, lose it, or end in between, against the noise level at which smoothing starts (the onset). Table: the latest safe onset for 1, 16, 64 and 256 features |
| 2 | A level made of many features | With $k$ independent features a level has $2^k$ patterns, and a list of $N$ examples holds at most $N$ of them | Table: $k$, $2^k$, and how many examples of a list of 4000 share each pattern (62 at $k = 6$, 16 at $k = 8$, almost none from $k = 16$). One line on how samples are judged: copy, valid in-between value, new combination, wrong group, in a gap |
| 3 | Blending whole examples needs partners | Two examples that match on the level above (partners) blend into a valid in-between value; two that differ there blend into a gap; and with many features a list has almost no partners | Fig 2: how far the level to keep moves against how far the level to fill moves, one dot per sample; whole-example blends lie on one line, per-feature smoothing fills the corner. Fig 3: share of features validly in between, and share of invalid samples, against onset, for starts with and without a partner. Table: the complete list as the best case (valid, one feature in $k$). Table: the small exception, and how it grows as the two levels get closer |
| 4 | Smoothing each feature on its own | Each feature alone is well covered by any list, so its smoothing works at every $k$ and $N$; new combinations come from treating features separately, in-between values from the smoothing; the price is knowing the directions and assuming independence | Table: copy, in-between and new-combination shares for the exact score, nearest-pair blending, the ball, features separately without smoothing, features separately with smoothing. Two-row table: the share of impossible outputs when features are not independent. Fig 6, if the tilt run is made: in-between share and losses against the error in the directions |
| 5 | Real data need not be random | Where examples have neighbours in their own group, blending whole examples can be valid, on two conditions: the weight stays on partners, and the groups are far apart compared with the spacing inside them. A longer list makes a given amount of blending safer. Thin groups copy or blend invalidly, and an empty group is never reached (reworded 2026-12-09 after the image runs; the earlier row said "is valid in well-populated groups") | Table of Section 6: outcomes by how many examples share the start's group, from 1 to 1000. Fig 4: left, when features differ in size, the nearest example agrees on the larger ones; right, share of features validly in between against the share of starts that have a partner, over all lists. Figs 5 and 6, images (first run and confirmation run): how much is blended, how much is judged invalid, and the invalid share against the other-class weight predicted at the onset. Fig 7, images (third run): other-class weight against the amount of blending, by list size |
| 6 | Limits | Test data in which every combination is valid; sampling starts from a noised training example; nearest-pair blending at one strength and the ball at one radius; an image class is a level of width one. Images: two classes at a time, pixel distance, one dataset, and a judge that is weak for the closest classes | none |

Where the detailed results go: the proof and its corrections (Section 5.1) under step 3; the predictor from the
pair at the onset (Section 5.2) under step 5, first on the test data and then on images; the onset scale against
the distance to the nearest partner (Section 5.3) under step 3 as one table. The complete list, the ball and the
exact score are reference rows, with no section of their own.

## 9. Decisions for the team

1. **Headline number.** Recommendation: $V$ = the existing loss-free $E[f]$, at the existing thresholds, with the
   sibling rule for whole-example smoothers; the position-only count and $\delta = 0.2a$ beside it once. Windows
   from pass marks become secondary.
2. **Held runs.** Recommendation: run S1c now; run R2d only if the tilt figure is wanted; drop R2b and R2c. This
   removes the "shared radius" and "scales" sections from the old outline. The ladder count replaces "scales".
3. **Proof in place of more smoothers.** Recommendation: yes, in the corrected form (weights; premise $M < A/a$;
   the position bound). Ask the theory report's author to check it, since it leans on Theorem 11.1. Report the
   position leak as a result, not as a caveat.
4. **Image run.** Recommendation: do 5a (blend curves, 3 hours) in any case. Do 5b if a day is free; it is the
   only part of Experiment A that is not test data built to show the effect. Use the per-sample predictor, not
   formula (F). It uses the team's FashionMNIST code, so agree who runs it.
5. **Wording.** Recommendation: tell the write-up in the five plain steps of the first section, in place of
   `PLAN.md`'s "depth and width". Say "examples that match on the level above" or "partners"; keep the frame's
   terms for the detailed tables only. Carry the two points of wording given there, one change to the frame's
   rule R5 (Section 5.1) and one to its "width of the smoothed level does no harm" (Section 5.3).

## 10. Results after this review

Added 2026-12-09. Items 1 and 3 of the merged plan are done. Everything here is from
`out/reframe_report.txt`, written by `report_reframe.py` from the saved samples.

**The script.** It scores every S1 and S1c nearest-pair and `box` run at both bands. Its hand-built checks cover
each flag, the three counts of $V$, the list counts, the predictor against the simulator's own integration on a
two-point list, and formula (F). At the $0.5a$ band its $V$ by the pair rule, its validity loss and its source
loss equal the simulator's scorer on all 330 nearest-pair runs. Every *re-scored here* table above was
reproduced. One figure moves: at $k = 64$ the predictor is high by up to $0.21$ over all onsets, not $0.17$.

**S1c: siblings set by design.** $k = 16$, $N = 4000$, nearest pair. $h_s$ and $h_c$ are the median
half-distances to the nearest sibling and non-sibling. Peak $V$ is by the sibling rule. "Safe up to" is the
largest grid onset at which validity loss and source loss are both at most $0.05$; for `box` it is $2.44$ at
$A = 10$ and $0.79$ at $A = 3$.

| $A$ | Points per cell | $h_s$ | $h_c$ | Peak $V$, $0.5a$ / $0.8a$ | At onset | Validity loss there | $r_{1/2}/h_s$, $0.5a$ / $0.8a$ | Safe up to |
|---|---|---|---|---|---|---|---|---|
| 10 | 1000 | 1.41 | 21.1 | 0.162 / 0.172 | 1.10 | 0.000 | 0.45 / 0.39 | 8.06 |
| 10 | 62 | 2.00 | 18.6 | 0.198 / 0.227 | 1.64 | 0.000 | 0.42 / 0.33 | 8.06 |
| 10 | 4 | 2.45 | 13.6 | 0.120 / 0.162 | 2.44 / 1.64 | 0.000 | 0.45 / 0.29 | 5.41 |
| 10 | about 1 (S1's random list) | 2.83 | 10.5 | 0.004 / 0.007 | 2.44 / 1.64 | 0.38 / 0.28 | | none |
| 3 | 1000 | 1.41 | 6.6 | 0.157 / 0.167 | 1.11 | 0.000 | 0.45 / 0.39 | 3.00, the grid's end |
| 3 | 62 | 2.00 | 5.1 | 0.205 / 0.232 | 1.54 | 0.003 | 0.43 / 0.35 | 2.15 |
| 3 | 4 | 2.45 | 4.1 | 0.092 / 0.145 | 1.54 | 0.07 | 0.40 / 0.28 | 1.11 |
| 3 | about 1 (S1's random list) | 2.83 | 4.0 | 0.002 / 0.006 | 1.54 | 0.59 / 0.57 | | none |

- **The stop rule passes.** At $A = 10$ with 62 and 1000 points per cell, validity loss is $0.000$ and peak $V$
  is $0.23$ and $0.17$ ($0.8a$ band).
- **Siblings alone switch valid in-between values on.** $k$, $N$, $A$ and the smoother are fixed. Only the
  list's grouping changes, and peak $V$ goes from $0.004$ to $0.12$–$0.20$.
- **Like for like with `box`.** At the $0.5a$ band `box` reaches $0.26$ on every list. Nearest pair reaches
  $0.12$–$0.20$ on the S1c lists and $0.08$–$0.12$ for S1 starts that have a sibling. At the $0.8a$ band `box`
  reaches $0.42$, against $0.16$–$0.23$ and $0.11$–$0.12$.

**Three changes to what this file says.**

1. **The onset scale (Section 5.3) depends on the band.** At the $0.5a$ band $r_{1/2}/h_s$ is $0.40$–$0.45$ on
   all six S1c lists, and $0.39$–$0.55$ on S1 starts grouped by $d^a$, with a flat peak of $0.08$–$0.11$. So
   the ideal plan's "$r_{1/2} \propto h_s$, within 20%" and "the plateau stays" hold at the headline band. They
   fail only at the $0.8a$ band, where a small partner weight already counts as in between. State the onset
   scale at the $0.5a$ band: a whole-example smoother starts to fill in at about $0.45\,h_s$.
2. **New: the upper limit of a whole-example smoother is set by the list, not by $A$.** On the S1c lists it
   stays within both loss budgets up to onsets 2 to 4 times later than `box`. Its neighbours in other cells are
   $h_c$ away, and $h_c$ is far above $A$ when few cells are occupied. This is the frame's rule R4 at both
   edges: the lower edge follows $h_s$ and the upper edge follows $h_c$. It is safe there, not productive: by
   $r_0 = 5.4$ ($A = 10$, 62 per cell) under $0.01$ of features are in between and $0.99$ of samples are copies.
   Step 1 of the story should therefore say that timing carries over unchanged for the per-feature smoother
   only.
3. **Thin cells at close separation lose validity even with siblings.** At $A = 3$ with 4 points per cell,
   validity loss is $0.07$ at the peak, and $0.06$–$0.15$ for S1 starts with a sibling. $h_s$ ($2.45$) is then
   close to $h_c$ ($4.1$). This confirms the one sentence Section 5.3 asked for.

**The ladder count (item 4).** `ladder_count.py`, results in `out/ladder_count.txt`. 24 crossed kept splits of
sizes $A q^{-(i-1)}$, 4096 random points, 5 lists per $q$, no sampler. $\pi_i$ is the share of list points whose
nearest neighbour differs from them at split $i$.

| $q$ | $\pi_i$, splits 1–8 | $\pi_i$, splits 17–24 | Nearest neighbour agrees on the top $L$ splits for 0.95 of points |
|---|---|---|---|
| 1 | 0.146 | 0.147 | $L = 0$ |
| 1.1 | 0.003 | 0.434 | $L = 8$ |
| 1.2 | 0.000 | 0.484 | $L = 10$ |
| 1.41, 2, 3 | 0.000 | 0.499 | $L = 10$ |

- **Both predictions hold.** At $q = 1$ the profile is flat: the nearest point differs in a random 3.5 of the 24
  splits, so no level is kept. From $q = 1.2$ up it is a step: the nearest point agrees on the ten largest splits
  and differs at random in the small ones. "Agrees on the top $L$" matches $1 - (1 - 2^{-L})^{N-1}$ to $0.007$ at
  every $L$. So a list resolves about $\log_2 N - 2$ splits from the top.
- **The step forms much faster than expected.** The ideal plan expected it to form gradually up to
  $q = \sqrt{2}$. A ratio of $1.1$ between neighbouring sizes already gives the top 8 splits. What matters is the
  spread over the whole set of splits ($1.1^{23} \approx 9$), not the ratio between neighbours. For the write-up:
  a wide level is a knife-edge case. Many features of *exactly* one size defeat whole-example blending; features
  whose sizes spread over a factor of about 10 do not, down to the level the list resolves.

**The proof (item 2).** `PROOF_whole_example.md`. It states the result in weights, uses a premise on the share of weight on the
heaviest non-partner ($\mu > a/A$; it replaces $M < A/a$, which fails as soon as one step uses the exact score),
gives the position bound, and adds two things this file did not have: the exact weighted-average form of the
coded Heun step, and a proof that the nearest-pair blend weight is fixed at the onset while the pair is fixed
(which is why the predictor works). It still needs a check by the theory report's author.

An independent review found the mathematics correct and the appendix equal to the report's Theorem 11.1, but two
of the "measured" rows true by construction. `proof_check.py` (`out/proof_check.txt`) replaces them: it tracks the
weight on every list point through the sampler, on four lists. For starts without a partner the premise
($\mu > a/A$) holds in every sample that moved, and no sample moved the target level by $0.2a$ without moving a
kept split more (smallest ratio $5.0$ at $A = 10$, $1.5$ at $A = 3$). For starts with partners the target level
moves alone in up to $0.94$ of samples, with at most $0.015$ of the weight off the partners.

**Figures for steps 1 to 5 of the story.** `figures_reframe.py` draws `out/figR1_one_feature.png` (step 1),
`figR2_movement.png` and `figR3_partners.png` (step 3) and `figR4_sizes.png` (step 5) from the results files. The
image runs are `figR5_images.png` (first run) and `figR6_images_confirm.png` (confirmation run).

**The image run (item 5).** `image_run.py`; report in `out/image_report.txt`, predictions fixed beforehand in
`out/image_predictions.txt`. Three class pairs of FashionMNIST (Trouser/Bag far apart; Sneaker/Ankle boot and
Pullover/Coat close), lists of 100, 1000 and 3000 images per class, 8 onsets from $0.02h$ to $2h$ ($h$ = median
half-distance to the nearest list image), 1600 samples per cell, 72 cells. A small classifier trained on held-out
images judges each output against its start image.

| Prediction | Outcome |
|---|---|
| 1. A half blend with the nearest same-class image is invalid at most 0.1 of the time; with the nearest other-class image, at least 0.5 | **Fails.** Same class: 0.008, 0.042, 0.129. Other class: 0.050, 0.170, 0.418 |
| 2. The predicted invalid share per cell is within 0.03 (median) and under half the error of both baselines | **Fails** on the second half: median 0.005, against 0.004 for the onset alone |
| 3. At equal other-class weight the invalid share is the same for every list size (within a factor of 2) | **Holds.** Largest ratio 1.75 |
| 4. Far-apart classes with 3000 per class keep the other-class weight under 0.05 at every useful onset; smaller lists and closer classes raise it | **Fails.** 0.167 at the last onset. Closer classes raise it; smaller lists do not |

What the run does show:

- **The invalid share is the weight on other-class images.** Per cell, the share of outputs judged to have changed
  class equals the mean weight the sampler put on other-class images to within $0.03$ (correlation $0.999$). Per
  sample, outputs with at least $0.8$ of their weight on the other class are judged invalid in $0.84$ to $0.99$ of
  cases, and the curve is the same for every list size (prediction 3).
- **That weight is known at the onset.** The pair nearest the noised start, held fixed, gives the other-class
  weight exactly where the pair did not change (70 in 100 samples) and with correlation $0.94$ where it did.
- **How close the classes are decides it; how many examples there are does not.** At $r_0 \approx h$ and 1000 per
  class the invalid share is $0.04$ for Trouser/Bag, $0.16$ for Sneaker/Ankle boot and $0.39$ for Pullover/Coat.
  Going from 100 to 3000 per class moves the other-class weight at the last onset from $0.13$ to $0.17$, $0.23$
  to $0.24$ and $0.41$ to $0.43$. *Corrected by the audit below:* this compares the lists at one onset in
  absolute units. The first half stands. The second half does not hold at equal blending.
- **More examples buy earlier blending, not safer blending.** For Trouser/Bag at $r_0 = 0.54h$ the weight off
  the largest image is $0.14$, $0.22$, $0.25$ at 100, 1000, 3000 per class, with the invalid share at most $0.003$.
  *Corrected by the audit below:* earlier blending at the same invalid share is safer blending at the same amount
  of blending. The numbers stand; "not safer" does not.
- **There is a useful window only for far-apart classes.** Trouser/Bag: weight $0.22$ to $0.26$ off the largest
  image with $0.003$ to $0.04$ invalid. Pullover/Coat: the same blending comes with $0.15$ to $0.39$ invalid.

Two things were wrong in the design, found after the results (`image_followup.py`, `out/image_followup.txt`;
neither was among the predictions, so treat both as post hoc):

- **The blend curves of 5a were measured on the wrong partners.** The nearest other-class image is a look-alike.
  For Trouser/Bag at 3000 per class, five images are the nearest other-class partner of $0.69$ of the starts, and
  the judge places only $0.23$ of these partners in their labelled class ($0.995$ over the whole list). With a
  random other-class image a half blend is invalid in $0.61$ to $0.66$ of cases in every class pair and list
  size, which would have met the other-class half of prediction 1. The same-class half still fails for
  Pullover/Coat ($0.129$ against $0.1$). The sampler's other-class weight goes to ordinary images, not to the
  look-alikes, so the 5a curve under-predicts it (0.085 predicted against 0.144 measured, for example).
  *Refined by the audit below:* "look-alike" is the extreme case. In all six pairs the nearest other-class image
  is one the judge is unsure of.
- **Prediction 2's test was badly chosen.** In more than half of the cells nothing is invalid, so every
  predictor has a median error near zero. On the 27 cells with an invalid share of at least 0.02 the median
  errors are: the report's predictor $0.063$, the onset alone $0.081$, the crossing share $0.050$, and the
  predicted other-class weight used as it is, with no fitted number, $0.033$. That last predictor was not
  specified in advance.

**What this means for the story.** Step 5 said blending whole examples is safe where examples have neighbours in
their own group. On images that holds only for classes that are far apart. More examples per class do not
change how far apart the classes are, though they make a given amount of blending safer (audit below). In pixel
distance the classes are about twice as far apart as neighbours within a class (15 to 17
against 7 to 8 for Trouser/Bag, 9 against 8 for Pullover/Coat), which is closer than the $A = 3$ test lists,
where full groups also lost validity. Step 3's mechanism is what carries over: an output is invalid to the
extent its weight sits on examples that differ at the level above, and that weight can be read off at the onset.

**Confirmation run: all five predictions hold as written; the audit below qualifies C3 and C4.**
`image_confirm.py`, report in `out/image2_report.txt`. It tests
the after-the-fact readings above on three class pairs the first run did not use (Sandal/Dress, T-shirt/Dress,
T-shirt/Shirt), with the predictor and the pass marks written to `out/image2_predictions.txt` before any result.
The pass marks were set from the first run (`out/image2_calibration.txt`).

| Prediction | Pass mark | Result |
|---|---|---|
| C1. A half blend with a random other-class image is invalid | At least 0.5 and at least twice the same-class share, in every pair | **Holds.** 0.64, 0.65, 0.58, against 0.003, 0.068, 0.131 for the same class |
| C2. The predicted other-class weight, used as it is, predicts the invalid share | Median error at most 0.05 on the active cells and below both baselines | **Holds.** 0.022 on 31 cells, against 0.045 (crossing share, fitted) and 0.051 (onset alone, fitted) |
| C3. The share of outputs that changed class equals the predicted weight | Within 0.03 in 0.9 of the cells, within 0.06 in all | **Holds as written, not where something happens.** 0.903 of 72 cells; largest 0.056. Of the 24 cells with class changes, 17 are within 0.03 (0.71); all 7 misses are T-shirt/Shirt |
| C4. More examples per class do not make blending safer | 3000 per class never more than 0.02 below 100 per class, last two onsets | **Holds as written.** 3000 per class is higher by 0.02 to 0.10 in all six cases. The reading does not follow: every list was run at the same onset in absolute units (audit) |
| C5. Closer pairs have more invalid outputs | Ordered by the measured distance ratio, last two onsets | **Holds.** Ratios 1.93, 1.37, 1.23; invalid 0.06, 0.23, 0.31 and 0.19, 0.40, 0.49 |

The three notes first written here (the predictor's error is the confidence part; the look-alike explanation is
only part of it; more examples make blending slightly less safe) are replaced by the audit that follows.

**Audit of the two image runs.** Added 2026-12-09, after both runs, so everything in it is post hoc. Scripts
`image_audit_cells.py`, `image_audit_lists.py`, `image_audit_margins.py`; output in `out/image_audit.txt`. They
read the saved samples, lists and judges and run no sampler.

*What stands.* Both reports reproduce from the saved per-sample files. The confirmation predictions were written
at 21:22:42, before its first judge was trained (21:22:50); `image_confirm.py` was last changed at 21:21 and
`image_run.py` at 20:45, before the first run's results. None of this is committed, so it rests on file times:
commit both files and the two predictions files before editing either script.

*How strong each confirmation prediction is.*

- **C1 and C5 could hardly fail.** C1 was already 0.61 to 0.64 in the first run. C5 orders three pairs whose
  similarity is common knowledge.
- **C2 is the real test, and the predictor is a lower bound.** It is below the invalid share in all 31 active
  cells (27 of 27 in the first run), by 0.022 at the median and up to 0.11. Against class changes alone its
  median error is 0.007. On mean absolute error it beats both baselines at every cut-off, all 72 cells included
  (0.019 against 0.050 and 0.034). On the median it wins only from the 0.02 cut-off up: with a cut-off of 0.01
  the onset alone has 0.007 against 0.014.
- **C3 passes because of cells where nothing happens.** 41 cells have almost no class changes and pass
  trivially. This is the flaw that made the first run's prediction 2 a bad test.
- **The evidence is three class pairs, not 72 cells.** The cells of a pair share 200 starts and their noise.
- **"Invalid" is mostly a switch of class.** 64 to 86% of the other-class weight comes from outputs that are at
  least 0.9 other-class images. Outputs with a mixed weight (0.1 to 0.9) carry the rest. So the image runs test
  "the sample leaves its class", and say less about blends that land in a gap.

*Why C3 nearly failed: the judge, not loss of confidence.* C3 compares class changes with the predicted weight;
confidence is not in it. For T-shirt/Shirt (judge accuracy 0.855):

- Outputs that are at least 0.9 other-class images are judged as changed 0.60 of the time (1.00 for
  Sandal/Dress, 0.91 for T-shirt/Dress). Class changes are 0.845 of the other-class weight.
- 27% of its class changes and 51% of its confidence drops come from outputs with no other-class weight. A blend
  of two same-class images at weights 0.3 to 0.5 is judged to have changed class 0.087 of the time.
- Pullover/Coat in the first run shows the same, less strongly: 0.80, 16% and 48%.

So for close classes "invalid to the extent the weight sits on other-class images" is incomplete, and this judge
cannot separate real ambiguity from its own errors. The predictor's largest error on the invalid share (0.11) is
the confidence part (0.13) less this shortfall.

*Why blends with the nearest other-class image stay valid: one cause in all six pairs.* The nearest other-class
image is the one the judge is least sure of. A wrongly classed look-alike is the extreme case; Sandal/Dress is
the mild one, classed correctly but only just. A rule with nothing fitted (average the judge's logits of the two
images; invalid if the start's class falls under 0.8) gives the size of the gap.

| Pair | Judge's median confidence in the partner's own class, nearest / random | Half blend invalid with nearest: measured / rule | With random: measured / rule |
|---|---|---|---|
| Trouser/Bag | 0.68 / 0.999 | 0.05 / 0.19 | 0.64 / 0.90 |
| Sandal/Dress | 0.89 / 0.999 | 0.14 / 0.23 | 0.63 / 0.94 |
| Sneaker/Ankle boot | 0.24 / 0.995 | 0.17 / 0.10 | 0.62 / 0.73 |
| T-shirt/Dress | 0.43 / 0.99 | 0.21 / 0.21 | 0.63 / 0.70 |
| T-shirt/Shirt | 0.27 / 0.88 | 0.24 / 0.17 | 0.58 / 0.51 |
| Pullover/Coat | 0.65 / 0.95 | 0.42 / 0.37 | 0.62 / 0.57 |

Among random partners the invalid share also rises with the judge's confidence in the partner, from 0.15–0.45 in
the lowest fifth to 0.73–0.93 in the highest. The amount of ink and the pixel overlap do not explain the gap:
random blends matched on either still predict 0.51 to 0.69. This depends on the judge and was not predicted.

*More examples: the result at a fixed onset comes from its units.* Every list of a pair was run at the same
onsets, set from the 1000-per-class list. The 3000 list's own spacing $h_n$ is 18 to 25% smaller than the 100
list's, so the same $r_0$ is a later onset for it. At that fixed $r_0$ the difference is real: 3000 per class is
higher by 0.017 to 0.101, and a bootstrap over starts excludes zero in all six cases. Measured two other ways it
goes:

| Pair | Other-class over same-class nearest distance, 100 / 1000 / 3000 | Other-class weight at $r_0 = h_n$ | Invalid share at blending 0.20 |
|---|---|---|---|
| Trouser/Bag | 2.03 / 2.18 / 2.16 | 0.046 / 0.027 / 0.026 | 0.019 / 0.002 / 0.001 |
| Sandal/Dress | 1.80 / 1.95 / 2.01 | 0.065 / 0.051 / 0.051 | 0.025 / 0.004 / 0.003 |
| Sneaker/Ankle boot | 1.45 / 1.40 / 1.42 | 0.122 / 0.120 / 0.121 | 0.078 / 0.040 / 0.043 |
| T-shirt/Dress | 1.40 / 1.38 / 1.43 | 0.167 / 0.172 / 0.163 | 0.106 / 0.051 / 0.053 |
| T-shirt/Shirt | 1.19 / 1.23 / 1.25 | 0.199 / 0.231 / 0.234 | 0.166 / 0.096 / 0.095 |
| Pullover/Coat | 1.11 / 1.16 / 1.19 | 0.275 / 0.286 / 0.290 | 0.191 / 0.124 / 0.117 |

"Blending 0.20" is the onset at which the mean weight off the largest image first reaches 0.20.

- **How far apart the classes are does not change with the list size** (first column). *Too strong: the third
  run below finds it rises by 15 to 20% for two far pairs.*
- **At an onset in each list's own spacing the other-class weight is about the same** for every list size. It
  falls with list size for the two far pairs and rises for T-shirt/Shirt.
- **At equal blending more examples are safer.** From 100 to 1000 per class the invalid share falls by a factor
  of 1.5 to 10 in all six pairs, then stays level to 3000. At blending 0.25, which the 100 list does not reach in
  three pairs, 3000 per class is below 1000 in five of six (for example 0.064 against 0.111 for T-shirt/Dress).
  This is the second half of the first run's prediction 4, which failed as written.

The last two columns are interpolated between 8 onsets a factor 1.9 apart, so they are approximate.

*For a further image run.* Set the onsets from each list's own spacing, with a finer grid. Use a stronger judge
for close classes, and report class changes and confidence drops apart. Test C3 on active cells only. Commit the
predictions before the launch.

**Third image run: the list-size readings hold on new pairs.** `image_sizes.py`, report in
`out/image3_report.txt`. It tests the audit's three list-size readings on four class pairs no run had used, with
11 onsets per list set from that list's own spacing. The four predictions (`out/image3_predictions.txt`) were
committed at 22:07:50, before the first result (22:09); the pass marks come from `out/image3_calibration.txt`.
The main measure is the weight on other-class images, which needs no judge.

| Prediction | Pass mark | Bag/Ankle boot | Trouser/Dress | Sandal/Sneaker | Coat/Shirt |
|---|---|---|---|---|---|
| E1. At blending 0.20, other-class weight at 1000 per class over that at 100 | At most 0.7 | 0.20 | 0.25 | 0.57 | 0.61 |
| E1b. Judged invalid share at blending 0.20, 100 to 1000 per class | Lower | 0.019 to 0.003 | 0.059 to 0.018 | 0.086 to 0.056 | 0.137 to 0.091 |
| E2. Other-class weight, 3000 minus 1000 per class, at blending 0.20 / 0.25 | At most +0.01; lower in most pairs at 0.25 | −0.001 / −0.004 | −0.004 / −0.016 | −0.007 / −0.014 | −0.006 / −0.011 |
| E3. Other-class weight at $r_0 = h_n$, 3000 minus 100 per class | Within 0.05 | −0.034 | −0.037 | +0.026 | +0.029 |
| Other-class over same-class nearest distance, 100 / 1000 / 3000 (not a prediction) | | 1.64 / 1.78 / 1.88 | 1.48 / 1.71 / 1.77 | 1.30 / 1.26 / 1.28 | 1.21 / 1.18 / 1.21 |

All four hold. What to carry into the write-up:

- **At equal blending a longer list is safer, in every pair.** The gain from 100 to 1000 per class is a factor
  of 4 to 5 for the two far pairs and about 1.7 for the two close ones. For the close pairs it is not far inside
  the mark: the intervals over starts reach 0.71 and 0.70.
- **It keeps improving to 3000 per class,** by a small amount: lower in all four pairs at both blending levels,
  and at 0.25 every interval excludes zero. The audit had read this as level.
- **E3 holds, but "about the same" hides a pattern.** At an onset in the list's own spacing, more examples lower
  the other-class weight for far pairs and raise it for close ones; all four intervals exclude zero. The two
  earlier runs point the same way.
- **One sentence of the audit is too strong.** It said the distance between the classes, relative to the spacing
  inside them, does not change with the list size. That holds for close pairs. For these two far pairs it rises
  by 15 to 20% from 100 to 3000 per class.
- **A small list cannot blend much.** The 100-per-class list never reaches blending 0.25 in three of the four
  pairs.

**Still to do:** item 9, the write-up; the figures are drawn, and step 5 can now cite this run. Items 6 to 8 stay
optional.
