> **Moved to `history/` on 2026-12-10. An older document.** The current account of Experiment A is [`REPORT_experiment_A.md`](../REPORT_experiment_A.md), and [`README.md`](../README.md) says what in this document still stands and what is out of date. It is kept as a record and has not been updated. File paths in it are written from `experiments/multifeature/`, one folder up.

# Experiment A, step 1: sparse data (S1, S1b) and nearest pair at full coverage (R2a)

Results of the first three runs in `PLAN.md`. Every number below is in `out/s1_r2a_report.txt` (the line is given
for the main ones) and was computed by `report_s1_r2a.py` from the saved final positions in `out/raw/`.

## What ran

| Run | Settings | Runs |
|---|---|---|
| S1, sparse data | $k \in \{6, 8, 16\}$, $N \in \{250, 1000, 4000\}$, $A \in \{3, 10\}$; $k = 8$, $N = 1000$ on three lists; $k = 64$, $N = 4000$; every setting also with all $4^k$ combinations. Five smoothers, $\kappa = 0.5$. | 1672 |
| S1b, ball over the list | $k = 8$, $N = 1000$, $A = 3$, S1's list and starting points, radius rule (ii), $M = 16$ antithetic pairs | 10 |
| R2a, nearest pair, full coverage | $k \in \{4, 16, 64\}$, $A \in \{3, 5, 10\}$, $\kappa \in \{0.5, 1.2\}$ | 198 |

Each run has $n = 4000$ samples and 100 steps per e-fold. The onset grid has 10 to 12 onsets per $A$ in steps of
about $\times 1.4$.

**Checks before the runs** (`out/check_report.txt`): the shared simulator reproduces three R1 grid points exactly
with R1's seed and within $|z| \le 2.3$ with its own; at $k = 6$ the explicit list of all 4096 combinations agrees
with the implicit version to $10^{-12}$; 50 and 100 steps per e-fold give the same nearest-pair metrics; the ball at
$k = 1$ agrees with R1's box to $10^{-14}$. Checks (v) and (xi) score hand-built samples, including the lookalikes named in `PLAN.md`,
"Rules for metrics and checks"; (vi)–(x) are for step 2 (`README.md`).

## How the samples are scored

The definitions are in `PLAN.md`, "Metrics". In short:

- **Source loss:** some feature ends inside the other group. **Validity loss:** some feature ends off the data. A
  feature that stops between the groups is a validity loss only. Budget $0.05$ each.
- **Interpolation** is counted on samples with neither loss: $E[f]$ is $E[f;\ \text{no loss}]$, and the window asks
  $P(f \ge c \text{ and neither loss}) \ge 1/2$ with $c = 0.1$.
- **Nearest pair:** a feature counts as in between only if it is on its source's side, within $0.5a$ of its group's
  centre, and the sample's final pair differs in that feature inside one group. A blend with a point in another
  group can stop inside a group and read as an in-between value; this rule leaves it out. The count without the last
  condition is kept as an "unrestricted" column. Every table counts the per-feature states of
  `simulator.feature_states` (`PLAN.md`, "Rules for metrics and checks").
- **Validity is relative to the level the onset targets.** The window is meant to keep each feature's group and
  free its fine value. So a blend between the two fine values of one group is a valid in-between value, and a blend
  between two groups is invalid, even though both are blends of two training points.
- **New combination** uses settled features only (within $0.05a$ of a training value), with no rounding. It splits
  into *coarse-level* (the pattern of groups is not in the list; caused by the onset, the same for every smoother)
  and *fine-level* (the pattern is listed, the settled fine values match no listed point). Smoothers are compared on
  the fine-level share.
- **Why rounding is not used.** Rounding every feature to its nearest training value calls a blend that stops
  between two groups a new combination. Over the 352 nearest-pair runs in S1 the rounding count reaches $0.83$; the
  settled count never exceeds $0.0035$ (line 145).
- **$E[f]$ leads comparisons across $k$.** $c = 0.1$ means at least 1 feature at $k = 6, 8$, 2 at $k = 16$ and 7 at
  $k = 64$, so windows at different $k$ ask different things.
- **Window edges are known to the onset grid.** They are interpolated between onsets about $\times 1.4$ apart, and
  upper edges come out about 10% low. R1 is resampled onto the same grid before any comparison (R1 `box`, $k = 64$,
  $A = 10$: $2.98$ on R1's own grid, $2.64$ on this one).

## Main results

1. **Per-feature smoothers do not see coverage.** `box` at $k = 64$, $A = 10$ has the window $[0.41, 2.64]$ with
   4000 training points out of $4^{64}$ and $[0.41, 2.66]$ with all of them (lines 340–341). Its largest $E[f]$
   within both budgets is $0.257$ in both cases (lines 374–375). The same holds at every $k$, $N$ and $A$ run.
2. **Nearest pair on sparse data stops interpolating validly once $k \ge 16$.** There, 94–100% of final pairs
   straddle groups. Inside the per-feature window it has validity loss $0.15$–$0.29$, $E[f] \le 0.002$, and copies
   $0.61$–$0.71$ of the time (lines 159–161, 163, 173–175, 177). Its window is empty on every sparse list at every
   $k$; it is open only at 98% coverage ($k = 6$, $N = 4000$) and at full coverage for $k = 6, 8$ (lines 314–341).
3. **Only the per-feature smoothers make new combinations.** Fine-level new combinations: exact over the list
   $0.0000$ in 264 runs (line 43); nearest pair $0.0000$ where the final pair does not straddle and at most $0.0035$
   otherwise, in 352 runs (line 145); ball $0.000$ at all 10 onsets (lines 265–274). Per-feature `box` at $k = 16$,
   $N = 4000$, $A = 10$, $r_0 = 2.44$: $0.867$, with $E[f] = 0.258$ and validity loss $0.000$ at the same onset
   (line 241).
4. **With every combination present, nearest pair moves one feature at a time.** $P(\text{two or more features in
   between}) = 0.0000$ in all 18 R2a settings, and the $c = 0.1$ window is empty in all 18 (lines 385–416).
5. **The ball copies.** At $k = 8$, $N = 1000$, $A = 3$ it returns a training point (every feature within $0.05a$)
   in $0.79$–$0.90$ of samples at every onset, with $E[f] \le 0.004$ and validity loss $\le 0.006$ (lines 265–274).

## What the samples are

Shares of samples at the largest grid onset where `box` passes both losses (report lines 217–244; the ball row is
line 270). "In between" means valid, not a copy, not new, and some feature in between as defined above (for
nearest pair, only where the final pair differs in that feature inside one group). "Remainder" is the other valid
samples: a feature displaced from a training value but not in between. Each row sums to 1; this is asserted on
every run when the report is made.

**$k = 8$, $N = 1000$, $A = 3$, $r_0 = 0.79$** (coverage 1.5%)

| Smoother | Invalid | Copy | New, coarse | New, fine | In between only | Remainder |
|---|---|---|---|---|---|---|
| Exact over the list | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Nearest pair | 0.110 | 0.514 | 0.000 | 0.000 | 0.164 | 0.212 |
| Ball (S1b) | 0.002 | 0.845 | 0.000 | 0.000 | 0.014 | 0.140 |
| Per-feature exact | 0.000 | 0.404 | 0.001 | 0.596 | 0.000 | 0.000 |
| Per-feature `box` | 0.023 | 0.002 | 0.000 | 0.044 | 0.829 | 0.103 |
| Per-feature `splw` | 0.000 | 0.056 | 0.001 | 0.180 | 0.589 | 0.175 |

**$k = 16$, $N = 4000$, $A = 10$, $r_0 = 2.44$** (coverage $9 \times 10^{-7}$)

| Smoother | Invalid | Copy | New, coarse | New, fine | In between only | Remainder |
|---|---|---|---|---|---|---|
| Exact over the list | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Nearest pair | 0.381 | 0.527 | 0.000 | 0.004 | 0.009 | 0.079 |
| Per-feature exact | 0.000 | 0.001 | 0.001 | 0.998 | 0.000 | 0.000 |
| Per-feature `box` | 0.000 | 0.000 | 0.001 | 0.867 | 0.132 | 0.000 |
| Per-feature `splw` | 0.000 | 0.001 | 0.001 | 0.998 | 0.000 | 0.000 |

At $r_0 = 2.44$ `splw` is past its own upper edge (about $1.1$) and behaves like per-feature exact. Inside its
window, at $r_0 = 0.74$, it has $E[f] = 0.140$ and fine-level new combinations $0.208$ (line 2547). The nearest
pair's $0.004$ of fine-level new combinations in the second table are all samples whose final pair straddles groups.

Under the earlier scoring the nearest pair's "In between only" was $0.045$ in the second table: it counted any
feature within $0.5a$ of a centre, and 80% of that came from blends across groups that stopped in a group's middle
band. Counting only features where the final pair differs inside a group gives $0.009$; the rest moves to
"Remainder". In the first table the change is $0.001$.

For `box` and `splw` the new-combination share is a lower bound: a feature left in between gives no evidence. At
$A = 3$ the window is narrow and most `box` samples have a feature in between, so the count is small ($0.044$ in the
first table) and moves with the tolerance ($0.098$ at $0.25a$). The rate itself is tested on samples whose features
are all settled (S1 table below).

## Across $k$

Largest $E[f]$ over the grid onsets within both loss budgets, and the $c = 0.1$ window, at $N = 4000$ (lines
348–375). "none" means no grid onset is within both budgets.

| $A$ | $k$ | Coverage | Nearest pair | `box` | `splw` |
|---|---|---|---|---|---|
| 3 | 6 | 0.98 | 0.097, $[0.53, 0.96]$ | 0.227, $[0.41, 0.95]$ | 0.140, $[0.53, 0.91]$ |
| 3 | 8 | 0.061 | 0.046, empty | 0.224, $[0.37, 0.89]$ | 0.136, $[0.45, 0.86]$ |
| 3 | 16 | $9 \times 10^{-7}$ | none, empty | 0.220, $[0.40, 0.82]$ | 0.136, $[0.51, 0.80]$ |
| 3 | 64 | $10^{-35}$ | 0.000, empty | 0.176, $[0.40, 0.61]$ | 0.120, $[0.51, 0.62]$ |
| 10 | 6 | 0.98 | 0.098, $[0.55, 1.01]$ | 0.258, $[0.42, 3.86]$ | 0.142, $[0.54, 1.03]$ |
| 10 | 8 | 0.061 | 0.123, empty | 0.258, $[0.38, 3.77]$ | 0.139, $[0.45, 1.23]$ |
| 10 | 16 | $9 \times 10^{-7}$ | none, empty | 0.258, $[0.41, 3.36]$ | 0.140, $[0.51, 1.13]$ |
| 10 | 64 | $10^{-35}$ | 0.000, empty | 0.257, $[0.41, 2.64]$ | 0.140, $[0.50, 1.15]$ |

Exact over the list and per-feature exact have $E[f] = 0.000$ and an empty window everywhere. The upper edge of
`box` follows the predicted source-loss edge $A/\sqrt{2\ln(2k/\varepsilon)}$ ($0.94, 0.90, 0.80, 0.68$ at $A = 3$;
$4.07, 3.89, 3.54, 3.03$ at $A = 10$) from 0 to 13% below it, which is the size of the grid effect. No window ends on the edge of the onset grid.

With every combination present, nearest pair's largest $E[f]$ is $0.096$, $0.086$, $0.054$, $0.016$ at
$k = 6, 8, 16, 64$ ($A = 3$): about one feature in $k$.

## Predictions against measurements

**S1**

| Prediction (`PLAN.md`) | Measured | Verdict |
|---|---|---|
| Exact over the list copies at every onset | 264 runs: copy within $0.05a$ $\ge 0.9998$; new combinations $0.0000$; validity loss $0.0000$ | Held |
| Per-feature exact has no in-between values | 352 runs: per-feature rate within $0.5a$ of a centre $0.00000$, more than $0.05a$ from a value $\le 0.00003$ | Held |
| It changes a fine value with probability about $\Phi(-a/r_0)$ | Ratio measured/predicted $0.99$–$1.02$ where the wrong-group rate is below 2% and the rate is above $10^{-4}$. It falls as the wrong-group rate grows, to $0.81$ at the largest onset; the count takes only features that stay on the source's side | Held up to the source-loss edge |
| A changed sample is a new combination at rate about $1 - N/4^k$ | $0.9400$ vs $0.9392$, $0.7556$ vs $0.7560$, $0.0237$ vs $0.0234$ ($k = 6$); $0.9851$ vs $0.9848$ ($k = 8$, $N = 1000$); $1.0000$ at $k \ge 16$. On samples whose features are all settled, $|z| \le 1.1$ (lines 84–96) | Held |
| `box`, `splw`: the R1 curve at every coverage | Per-feature interpolation rate, sparse against full coverage, 264 points each: rms $z$ $0.95$ and $0.98$. Against R1's stored curve: max difference $0.008$. Window edges across coverage agree to $0.03$ at $A = 3$ and to 5% at $A = 10$ | Held |
| `box`, `splw`: new combinations at the same rate | On changed samples whose features are all settled (lines 84–96): `splw` $|z| \le 1.9$ at every $k$ and $N$ ($n = 27{,}000$–$97{,}000$ samples per row); `box` $|z| \le 1.9$ at $k = 6, 8$ ($n = 102$–$422$), e.g. $0.9397$, $0.7440$, $0.0095$ against $0.9392$, $0.7560$, $0.0234$ at $k = 6$. At $k \ge 16$ `box` has at most one such sample | **Held** where testable; `box` at $k \ge 16$ not testable. (The earlier "Not held" compared the all-sample count, a lower bound, with the rate.) |
| Nearest pair: the scale where it starts to interpolate moves from $a$ up to the distance between neighbours | Onset where $E[f]$ reaches $0.02$, $A = 3$: $0.27$ at full coverage; $0.36$, $0.44$ at $k = 6$ ($N = 1000, 250$); $0.43$, $0.55$, $0.73$ at $k = 8$ (lines 113–138). Half the neighbour distance there is $1.0$ to $2.2$. $P(\text{at least one}) \ge 1/2$ is never reached on a list below 98% coverage (largest $0.392$, 14 SE below). At $k \ge 16$, $E[f]$ never reaches $0.02$ | **Partly.** It moves up, to about a third of half the neighbour distance, and at $k \ge 16$ valid interpolation does not start at any onset |
| Near full coverage it matches R2a | $k = 6$, $N = 4000$ against all 4096: largest difference in $E[f]$ $0.003$, in either loss $0.026$; largest $|z|$ over the onsets and rates $3.2$ (lines 147–148), against about $2.9$ expected from about 90 comparisons of equal rates | Held |
| At low coverage, inside R1's window it mostly copies | Copy share inside the `box` window (lines 151–177): $0.45$–$0.72$ ($k = 6, 8$), $0.61$–$0.71$ ($k = 16, 64$). The rest is validity loss (up to $0.29$) and displaced features, not valid in-between values | Above $1/2$ by more than 2 SE in 16 of the 18 lists below 98% coverage; $0.509$ ($k = 8$, $N = 4000$, $A = 3$; $+2.0$ SE on 12,000 samples) borderline; $0.448$ ($k = 6$, $N = 1000$, $A = 3$) below. Weaker than "mostly" |
| Where it interpolates, $f$ is all-or-nothing | On-ramp samples whose final pair differs in two or more fine features, tested on each fine feature's position $t = (x - y_2)/(y_1 - y_2)$ along the pair's line (lines 179–210). A sample violates if its fine features' $t$ spread by more than $0.05$: $0.0031$–$0.0154$ of them at $k \le 16$ and $0.023$–$0.025$ at $k = 64$. Every violation is a sample whose pair changed while it was on the ramp ($5$–$13\%$ of them); with no change on the ramp the rate is $0.0000$ in every setting | Held when the pair does not change on the ramp; at most $2.5\%$ of samples break it, all from a pair change |
| Features that straddle groups become validity loss | Validity loss $0.60$–$1.00$ when the final pair straddles, at most $0.014$ when it does not; $70$–$100\%$ of all validity loss comes from straddling pairs | Held |
| No new combinations at any coverage | Fine-level: $0.0000$ with a non-straddling final pair, at most $0.0035$ with straddling pairs, over 352 runs | Held |

**S1b** (open question: does the ball copy, blend or go off the data, and does it match nearest pair?)

| Question | Measured |
|---|---|
| What the ball does inside the window ($r_0 = 0.41$–$0.79$) | Copies: $0.85$–$0.89$ within $0.05a$. $E[f] \le 0.002$, validity loss $\le 0.002$. The other $10$–$14\%$ have a feature displaced by more than $0.05a$ and less than $0.5a$ |
| New combinations | $0.000$ at all 10 onsets, as known in advance |
| Does it match nearest pair? | No. Nearest pair at the same setting has validity loss $0.03$–$0.11$, $E[f]$ $0.007$–$0.059$ and copies $0.51$–$0.65$. Both windows are empty |

**R2a**

| Prediction | Measured | Verdict |
|---|---|---|
| The two points differ in one coordinate, so at most one feature interpolates at a time | Features differing $1.00$; $P(\text{two or more in between}) = 0.0000$ in all 18 settings; $k \cdot \max E[f]$ between $0.16$ and $1.00$ | Held |
| The window is empty at $c = 0.1$ for $k > 10$ | Empty at $k = 16$ and $64$ for both $\kappa$ and all $A$ | Held |
| ... while still passing "at least one" | $\kappa = 0.5$: open in all 6 settings, e.g. $[0.25, 1.96]$ at $k = 64$, $A = 10$. $\kappa = 1.2$: open in 5 of 6. At $k = 16$, $A = 5$ the largest share is $0.496$, $0.5$ SE below $1/2$ (line 408); at $k = 16$, $A = 10$ it is $0.538$, $4.8$ SE above, but only over a sliver $[0.47, 0.53]$ (lines 392, 414) | Held for $\kappa = 0.5$. For $\kappa = 1.2$ held in 5 of 6; $k = 16$, $A = 5$ is borderline, not failed |
| (not predicted) $k = 4$ | Both windows are empty at $k = 4$ for both $\kappa$: the share with a feature in between peaks at $0.44$–$0.46$ ($\kappa = 0.5$) and $0.16$–$0.18$ ($\kappa = 1.2$) | The plan said nothing about small $k$ |
| The pair can switch mid-flow and lose the blend | Of samples ever on a ramp, $1.3\%$ are not on one at the end, and all of those changed pair while on it. Per setting at most $0.12$ | Held; small |
| Straddling the coarse gap adds validity loss | Validity loss $1.000$ when the final pair straddles, $0.0000$ when not; $98.6\%$ of validity loss is from straddling pairs. Within the source-loss budget it stays $\le 0.06$ ($\kappa = 0.5$) | Held |

## What went against the plan

- **Nearest pair does not wait for the neighbour distance.** With $\kappa = 0.5$ a sample is on the ramp between its
  two nearest points whenever its noise along that line exceeds $\kappa r_0$, at any distance. So it is displaced
  toward the second point by an amount of order $r_0$ from the smallest onsets on. On sparse lists at $k = 16$,
  where every nearest pair straddles groups, validity loss is already $0.04$–$0.08$ at $r_0 = 0.15$ (the smallest
  onset run), and at four of the six $k = 16$ settings no grid onset is within the validity budget.
- **Two scoring faults in the first version of this report, now fixed** (`PLAN.md`, "Rules for metrics and
  checks"). Neither moved a window or an R2a number; the largest $E[f]$ at $k = 8$, $N = 4000$, $A = 10$
  moved from $0.124$ to $0.123$, and two cells at $N = 1000$ in the report by $0.001$.
  - *All-or-nothing was tested on labels.* The first version counted samples where some but not all features were
    within $0.5a$ of a centre, which made all-or-nothing look broken at $k \ge 16$ ($16$–$29\%$). Most of those were
    blends across groups stopping in a group's middle band, or fine features agreeing on the blend fraction and lying
    either side of the $0.5a$ line. Tested on $t$ itself, violations are $0.3$–$2.5\%$, all from pair changes on the
    ramp (S1 table above). `check_all_or_nothing.py` did this by hand; its test is now in the scorer and the report.
  - *A lower bound was compared with a rate.* The `box`/`splw` new-combination count over all changed samples was
    set against $1 - N/4^k$ and called "Not held". On samples whose features are all settled the rate holds where it
    can be tested.
  - *The nearest pair's in-between count used two definitions.* Some tables dropped samples whose final pair
    straddles, others counted any feature within $0.5a$. It is now one per-feature rule (see "How the samples are
    scored"). Against the earlier headline (every feature, non-straddling samples) $E[f]$ moves by at most $0.004$
    over all 550 nearest-pair runs (line 211), at $k = 16$, $A = 3$, $N = 4000$, $r_0 = 1.54$ ($0.0061$ against
    $0.0021$). These are blends across groups that land on a valid value; their fine features where the pair
    differs inside a group are genuinely in between, so the new rule counts them.
- **At $k = 4$ nearest pair has no window even with every combination present.**
- **The two "features together, with smoothing" smoothers fail differently.** The ball copies and stays valid;
  nearest pair blends with whatever is nearest and goes off the data. The plan's summary "copy the training set or
  blend whole training points" covers both, but they are not one behaviour.

## Limits and what was not verified

- The true data are every combination, so a new combination is valid by construction (`PLAN.md`, "new is not the
  same as right"). These runs do not test dependent features.
- Window edges are known to the grid: steps of about $\times 1.4$, upper edges about 10% low.
- The ball ran at one setting with rule (ii) and $M = 16$; rule (i) was not run. Its directions are random
  orthonormal frames redrawn at each score call. It keeps no pair record, so its in-between values cannot be split
  by straddling.
- $k = 64$ uses one list and $N = 4000$ only. List-to-list spread was measured at $k = 8$, $N = 1000$ only (SD at
  most $0.017$ in any metric, against a binomial SE of $0.008$).
- S1 uses $\kappa = 0.5$ only.
- R1's raw positions were not saved. Its windows here come from its stored per-feature rates and independence of
  the features; against the full-coverage `box` and `splw` runs here that formula is within $0.016$. R1 stored only
  the wrong-side rate, so a wrong-side feature that is also off the data counts as source loss for R1 (rate at
  most $0.005$ per feature).
- R2a's raw positions are float16, S1's and S1b's float32. This moves only the strict $3\rho$ copy count.
- Not run here: ball at full coverage (R2b), scales (R2c), tilt (R2d); see `RESULTS_R2c_R2d.md` for the last two.

## Files

- `simulator.py`: the shared simulator and metrics. `--stage check`, `s1`, `s1b`, `r2a`; `--resume` adds missing
  runs, `--fresh` starts over.
- `report_s1_r2a.py`: scores every run again from `out/raw/` and writes the report, summary and figures.
- `out/s1_runs.json`, `out/s1b_runs.json`, `out/r2a_runs.json`: per-run results. `out/raw/` (git-ignored): final
  positions of every run.
- `out/s1_r2a_report.txt`, `out/s1_r2a_summary.json`: all tables; the appendix lists every S1 run.
- `out/figA7_coverage_k{6,8,16,64}_A{3,10}.png`: copies, fine-level new combinations, $E[f]$ and validity loss
  against onset, one curve per coverage, one column per smoother. The ball is in the nearest-pair column at
  $k = 8$, $A = 3$.
- `out/figA4_window_vs_k.png`: window against $k$ for R1 and R2a.
- `out/check_report.txt`, `out/s1b_mtest.txt`: the checks and the choice of $M$.

Reproduce (10 cores: R2a about 10 minutes, S1 about 2 hours, S1b about 1 hour, report under a minute):

```bash
python3 experiments/multifeature/simulator.py --stage check
python3 experiments/multifeature/simulator.py --stage r2a --resume
python3 experiments/multifeature/simulator.py --stage s1 --resume
python3 experiments/multifeature/simulator.py --stage s1b --resume
cd experiments/multifeature && MPLCONFIGDIR=$TMPDIR/mpl uv run --no-project --with numpy --with scipy \
    --with matplotlib python report_s1_r2a.py
```
