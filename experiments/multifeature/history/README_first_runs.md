> **Moved to `history/` on 2026-12-10. An older document.** The current account of Experiment A is [`REPORT_experiment_A.md`](../REPORT_experiment_A.md), and [`README.md`](../README.md) says what in this document still stands and what is out of date. It is kept as a record and has not been updated. File paths in it are written from `experiments/multifeature/`, one folder up.

# Experiment A, regime R1: timed smoothing with k independent features

Question: does the onset window of timed score smoothing survive when a sample has $k$ independent features, each of
which must keep its coarse class? R1 is the baseline where the smoother is applied feature by feature, so it knows the
features. The next runs (feature-blind smoothers and sparse training data) are not here. Plan: `PLAN.md`.

**Result.** The R1 predictions hold. Per-feature coarse loss equals the exact-score onset error $e(r_0)$, losses
compound independently across features, and the number of interpolated features is binomial. The top of the window
falls slowly with $k$, as predicted, and the measured edges match the prediction to within 2% once hull exits are
accounted for. With interpolation scored as landing in the central half of the gap, the window has a real lower
edge near $r_0 \approx 0.2$–$0.5a$, the same at every separation $A$. Both edges fall with $k$, and the window stays
open for every $k$ from 4 to 64 with a smoother that only smooths inside each group. Chen's S-PL applied to every gap,
including the gap between the two groups, pushes 5–22% of each feature's mass out of its group's hull, so its window
is empty at every $k$.

This is the second R1 run. The first scored interpolation as $\lvert z \rvert \le 0.95a$ on a coarser onset grid.
Its lower edge was an artefact of that metric, and its edges sat up to 11% low from grid interpolation (see
[Changes from the first run](#changes-from-the-first-run)).

## Setup

| | |
|---|---|
| Data | $k$ features, one per coordinate; feature $j \in \{-A-a, -A+a, A-a, A+a\}$, $a = 1$, width $\rho = 0.01$; all $4^k$ combinations, equal weights |
| Sampler | noise-then-denoise from a training point: $x = CA + Ja + r_0 z$, then the smoothed PF-ODE from $\sigma = r_0$ to $\rho$ (Heun, log-$\sigma$ grid, 100 steps per e-fold) |
| Smoothers (per coordinate) | `box`: Kitty's box average, $h(v) = a - \sqrt v/24$. `spl_k`: Chen's S-PL on all three gaps. `splw_k`: S-PL on the two fine gaps only, exact score across the coarse gap (Davin's `spl_within`). $\kappa \in \{0.5, 1.2\}$ |
| Grid | $A \in \{3, 5, 10\}$; 22 onsets $r_0 \in [0.02, 12]$ (step ratio 1.31) plus 14–16 onsets per $A$ at step ratio 1.07 covering the predicted coarse-loss edges for $k = 1$ to $64$; $n = 4000$ samples × 64 features per run; $k \in \{1, 2, \dots, 64\}$ from the first $k$ columns. 555 runs |
| Scoring per feature, $z = x - CA$ | wrong sign; hull exit (right sign, more than $0.1a$ outside the source hull); **interpolated** $\lvert z \rvert \le 0.5a$ (central half of the gap, as in toy E2); also scored at $\lvert z \rvert \le 0.95a$ (at least $0.05a$ from both training values: the proposal theorem's definition, used by Davin's 1D checks and by the first run); memorised (within $3\rho$ of a training value) |
| Window at each $k$ | onsets with total coarse loss $\le 0.05$ and $P(f \ge 1/k) \ge 1/2$, computed at both thresholds; $0.5a$ is the headline |

The step count was checked against Davin's `check_proposal.json` (box flow, 200k samples, 4000 steps). Results are
the same at 100, 200 and 400 steps per e-fold and match his values within Monte Carlo error: for example at $A = 3$,
$r_0 = 2$, bridge 0.493 vs 0.494 and wrong group 0.0910 vs 0.0910. The 22 base onsets keep the first run's seeds,
and their wrong-group rates and coarse losses reproduce the first run exactly.

## Predictions vs measurements

| Prediction | Measured | Verdict |
|---|---|---|
| Wrong-group rate per feature $= e(r_0) = \tfrac12\Phi(-\tfrac{A-a}{r_0}) + \tfrac12\Phi(-\tfrac{A+a}{r_0})$ | Median relative deviation 0.7%, max 9.5% (where $e > 10^{-3}$; at $e = 10^{-3}$ the Monte Carlo error is about 6%), for all 5 smoothers, all $A$ and all onsets | Holds, for S-PL too |
| Total coarse loss $L_k = 1 - (1 - \ell_1)^k$ | Direct count vs independence formula: max difference 0.023 | Holds |
| $k f \sim \mathrm{Binomial}(k, p_1)$ | Variance ratio 0.93–1.09 (where $0.05 \le p_1 \le 0.95$, $k \ge 4$); total-variation distance $\le 0.037$ at $k = 64$, the Monte Carlo floor for $n = 4000$ | Holds |
| Coarse-loss edge $r_0^{\max}(k)$, solving $1 - (1 - e(r_0))^k = 0.05$ | `splw`: within $-1.5\%$ to $+1.7\%$ (mean $-0.2\%$). `box`: within $-7.9\%$ to $+1.7\%$; the low end is $A = 3$, $k = 64$, where box's hull exits add to the loss | Holds |

Coarse-loss edges ($r_0$ in units of $a$), measured with `splw_k0.5`, against the prediction:

| $k$ | $A = 3$ | $A = 5$ | $A = 10$ |
|---|---|---|---|
| 1 | 1.51 (1.53) | 2.89 (2.87) | 5.95 (6.00) |
| 4 | 1.03 (1.02) | 1.99 (2.02) | 4.37 (4.37) |
| 16 | 0.81 (0.80) | 1.63 (1.60) | 3.54 (3.54) |
| 64 | 0.68 (0.68) | 1.36 (1.36) | 2.98 (3.03) |

From $k = 1$ to $k = 64$ the edge drops by a factor of 2.0–2.2, consistent with $r_0^{\max} \sim A/\sqrt{2 \ln(2k/\varepsilon)}$.

For box at $A = 3$, $k = 64$ the measured edge is 0.625 against 0.679 predicted. The edge built from the wrong-group
rate alone is 0.677, so the gap is box's hull exits (0.03–0.09% per feature near the edge, about 3% of total loss at
$k = 64$), not the grid.

## What each smoother does

| Smoother | Per-feature interpolation $p_1$ ($\lvert z \rvert \le 0.5a$) | Bridge rate ($\le 0.95a$) | Hull exits per feature (max) | Window |
|---|---|---|---|---|
| `box` | rises from 0 at $r_0 \le 0.06$ to 0.13 at 0.45, then flat at 0.25–0.26 up to $r_0 \approx A$ | at most 0.52 | 0.4% at $A = 3$, about 0 at $A \ge 5$ | Open for $k \ge 4$; the top is the coarse-loss edge |
| `splw_k0.5` | at most 0.14; vanishes above $r_0 \approx h/\kappa = 2$ | at most 0.29 | 0 | Open for $k \ge 8$ |
| `splw_k1.2` | at most 0.05; vanishes above $r_0 \approx 0.8$ | at most 0.11 | 0 | Open for $k \ge 16$ |
| `spl_k0.5`, `spl_k1.2` | same as `splw` | same as `splw` | 13–22% (κ = 0.5), 5–7% (κ = 1.2) | Empty at every $k$ |

The smallest $k$ with a window follows from the interpolation condition alone: $1 - (1 - p_1)^k \ge 1/2$ needs
$k \ge \ln 2 / (-\ln(1 - p_1^{\max}))$, which is 2.3 for box, 4.6 for `splw_k0.5` and 14 for `splw_k1.2`.

Windows at $k = 64$, $r_0$ in units of $a$, with interpolation at $\lvert z \rvert \le 0.5a$, then at $0.95a$, and
what sets the top (at $0.5a$):

| | $A = 3$ | $A = 5$ | $A = 10$ |
|---|---|---|---|
| `box` | [0.22, 0.62] / [0.02, 0.62], coarse loss | [0.22, 1.36] / [0.02, 1.36], coarse loss | [0.22, 2.98] / [0.02, 2.98], coarse loss |
| `splw_k0.5` | [0.24, 0.68] / [0.02, 0.68], coarse loss | [0.24, 1.36] / [0.02, 1.36], coarse loss | [0.24, 1.96] / [0.02, 2.03], interpolation |
| `splw_k1.2` | [0.29, 0.68] / [0.03, 0.68], coarse loss | [0.29, 0.82] / [0.03, 0.89], interpolation | [0.29, 0.83] / [0.03, 0.89], interpolation |

The threshold moves only the bottom of the window (by about 10×) and, where interpolation sets the top, the top by a
few per cent. At $0.95a$, S-PL on every gap also gets slivers such as [0.02, 0.03] at $k \ge 16$: tiny onsets that
barely move samples past $0.05a$, before hull exits start.

Lower edge of the window for box against $k$ (the same at every $A$ to within 0.01): 0.53 ($k = 4$), 0.37 (8),
0.30 (16), 0.25 (32), 0.22 (64).

## What it means

1. **Per-feature smoothing scales.** With $k$ independent features the coarse-loss edge falls only like
   $1/\sqrt{\log k}$, while the chance that at least one feature interpolates grows with $k$. So both edges of the
   window fall with $k$, the bottom faster than the top, and the window does not close for $k \le 64$ at any
   separation tried. This is the baseline R2 has to be compared against.
2. **The lower edge is a fine-scale property.** It is the same at $A = 3$, 5 and 10, so it depends on the fine gap
   $a$ and on $k$, not on the coarse separation. A feature needs an onset of roughly $0.2$–$0.5a$ to have a fair
   chance of ending in the middle of its gap.
3. **Which constraint limits the top depends on separation.** With close groups ($A = 3$) the top of the window is
   set by coarse loss, which tightens with $k$. With well-separated groups ($A = 10$) S-PL's top is set by where it
   stops interpolating ($r_0 \approx h/\kappa$), which loosens with $k$.
4. **Knowing the features is not enough: the smoother must also respect the levels.** S-PL on every gap smooths the
   coarse gap too. Mass near the inner fine mode freezes in the coarse ramp and ends just outside its group's hull, at
   a per-feature rate of the order of $(1 - \Phi(\kappa))/2$ (0.15 for $\kappa = 0.5$, 0.06 for $\kappa = 1.2$). Even
   at $k = 1$ this exceeds the 5% budget for $\kappa = 0.5$, and at $k = 64$ total coarse loss is 0.8–1.0 at every
   onset. This is the same failure Davin found in 1D (`theory_multiscale`) and is fixed the same way (`splw`,
   smoothing only within groups).
5. **The wrong-sign rate is purely a property of the onset.** All five smoothers give the same wrong-group rate,
   $e(r_0)$: in 1D the flow preserves order and the symmetric mixture keeps 0 fixed, so a sample's group is decided by
   which side of 0 it starts on. Smoothers differ only in hull exits and interpolation.
6. **Box ends spread evenly across the gap.** Its central-half rate (0.25) is half its bridge rate (0.5), as it
   would be if samples that end in the gap were spread uniformly over it.

## Mixed feature scales (from these results, no new simulation)

R1 gives every feature the same scale. Real features differ in scale but share one noise level. A feature with fine
half-gap $a_j$ and coarse half-separation $A_j = R\,a_j$ behaves at onset $r_0$ exactly like R1's $(a = 1, A = R)$
feature at onset $r_0 / a_j$, since every length in the flow scales together. So a single feature depends only on
the ratio $R = A/a$, which R1 already varies. Features are independent, so the window for any mix of scales follows
from R1's per-feature curves (`r1_mixed_scale.py`, output in `out/r1_mixed_scale.txt`).

Test case: 32 fine features ($a = 1$) and 32 coarse features ($a = s$), all with the same $R$. Two criteria:
**any** is R1's (at least one of the 64 features interpolates with probability $\ge 1/2$), and **every** asks for
at least one interpolated feature at each scale. Windows for box, interpolation at $\lvert z \rvert \le 0.5a$, $r_0$
in units of the fine $a$:

| $s$ | $R = 3$: any / every | $R = 5$: any / every | $R = 10$: any / every |
|---|---|---|---|
| 1 | [0.21, 0.63] / [0.24, 0.63] | [0.21, 1.35] / [0.24, 1.35] | [0.21, 3.02] / [0.24, 3.02] |
| 2 | [0.24, 0.68] / [0.49, 0.68] | [0.24, 1.46] / [0.49, 1.46] | [0.24, 3.25] / [0.49, 3.25] |
| 3 | [0.24, 0.68] / empty | [0.24, 1.46] / [0.73, 1.46] | [0.24, 3.25] / [0.73, 3.25] |
| 5 | [0.24, 0.68] / empty | [0.24, 1.46] / [1.21, 1.46] | [0.24, 3.25] / [1.22, 3.25] |
| 10 | [0.24, 0.68] / empty | [0.24, 1.46] / empty | [0.24, 3.25] / [2.45, 3.25] |

($s = 1$ reproduces R1's $k = 64$ windows to within 0.02, which checks the method.)

1. **With R1's criterion, a spread of scales changes almost nothing.** The fine features interpolate and the coarse
   ones never do. The criterion "at least one feature" hides that only the finest scale is creative.
2. **Asking every scale to interpolate closes the window.** Its bottom rises in proportion to the coarse scale
   (about $0.24s$ for box), while its top stays at the fine features' coarse-loss edge, about $R / \sqrt{2 \ln(2k/\varepsilon)}$.
   So one shared onset makes all scales creative only when they span less than roughly that edge over $0.24$:
   about $3\times$ at $R = 3$, $6\times$ at $R = 5$ and $13\times$ at $R = 10$. `splw_k0.5` gives the same limits at $R = 3$
   and 5 but about $6\times$ at $R = 10$, and `splw_k1.2` closes by $s = 3$ at every $R$: S-PL stops interpolating
   the fine features above $r_0 \approx h/\kappa$, which caps the top below the coarse-loss edge.
   At $0.95a$ the limits are about $10\times$ larger, since its lower edge is about $10\times$ lower.
3. **A spread of ratios at one scale only moves the top.** With 32 features at $R = 3$ and 32 at $R = 10$, the window
   is the $R = 3$ one ([0.21, 0.68] for box): the closest groups set the coarse-loss edge.
4. **What follows.** Image features span far more than $10\times$ in scale (layout against texture), so a single
   onset can only make the finest features creative. Making coarse features creative too needs an onset per scale,
   $r_0^{(j)} = c\,a_j$ (the plan's per-feature onset, Davin's per-gap onset in `theory_classaware.py` applied across
   scales). By the same scale invariance each feature then sees R1 at onset $c$, so the window in $c$ is the $s = 1$
   window whatever the spread. The price is that the smoother must know each feature's scale, which is the kind of
   knowledge R2 takes away.

## Changes from the first run

The first run is kept in `out/v1_bridge095/`.

| | First run | This run |
|---|---|---|
| Interpolated | $\lvert z \rvert \le 0.95a$: anything more than $0.05a$ from a training value | $\lvert z \rvert \le 0.5a$: the central half of the gap |
| Onsets | 22, step ratio 1.31 | 22 plus 14–16 per $A$ at step ratio 1.07 near the coarse-loss edges |
| Edge vs prediction | 0–11% low; the edges were interpolated across coarse grid steps on a steep loss curve | `splw` within 2%; box low only where its hull exits add loss |
| Lower edge of window | 0.10 ($k = 2$) to 0.02 ($k = 64$), tracking how often noise of size $r_0$ crossed the $0.05a$ threshold | 0.53 ($k = 4$) to 0.22 ($k = 64$), independent of $A$ |
| Smallest $k$ with a window | box 1, `splw_k0.5` 4, `splw_k1.2` 8 | box 4, `splw_k0.5` 8, `splw_k1.2` 16 |
| `spl_k` windows | slivers such as [0.02, 0.05] at $k \ge 8$, from tiny onsets that barely move samples past $0.05a$ (the first README called these empty) | empty at every $k$ at $0.5a$; the slivers remain at $0.95a$ |

The tops of the windows and every coarse-loss number are unchanged, since they do not depend on the interpolation
metric.

## Mismatches and caveats

- **The plan's "window closes near $k = 47$ for $A = 3$" still does not apply.** That compared the top edge with
  $0.5$–$0.7a$, the best onset found in toy E2 (component width $\sigma = 0.1$). Here the lower edge at $k = 64$ is
  $0.22a$, below the top at every $A$, and it is still falling with $k$.
- **The thresholds are conventions.** $0.95a$ asks whether a sample is not a copy (what the theorem bounds); $0.5a$
  asks whether it is genuinely in between (toy E2). The script now also records $0.25a$ and $0.75a$, but these
  results predate that, so they hold only $0.5a$ and $0.95a$; the report uses whichever thresholds the run file has.
  A rerun with `--save_raw` also keeps the final positions, so any later cut is a report-stage change.
- **Independence and the binomial hold by construction.** The coordinates are independent in R1, so those checks
  validate the code and the sample size rather than any physics. The informative checks are the wrong-group rate,
  the hull exits and the edges.

## Files

- `r1_product.py`: simulation (`--stage sim`, numpy + scipy; saves every 25 runs, `--resume` runs only missing grid
  points), analysis and figures (`--stage report`, needs matplotlib), step-count check (`--stage check`). Options:
  `--backend torch` (all onsets of a smoother in one batch: CUDA in float64, MPS in float32; matches numpy to
  $10^{-14}$ in float64), `--save_raw` (per-feature final offsets in `out/raw/`, float16, git-ignored),
  `--runs_file` (another results file in `out/`).
- `out/r1_runs.json`: raw per-run results (pooled per-feature rates, per-$k$ histograms of interpolated-feature
  counts at $0.5a$, coarse loss, all-memorised share, per-threshold interpolation rates and shares with at least one
  interpolated feature).
- `out/r1_summary.json`, `out/r1_report.txt`: per-onset prediction checks and per-$k$ edges and windows.
- `out/fig1_survival.png`: $P(f \ge x)$ at $A = 5$ for $k \in \{4, 16, 64\}$, three onsets per smoother, with the
  binomial overlaid.
- `out/fig2_heatmap_k16.png`: share of samples by onset and $f$ at $k = 16$, with total coarse loss and the
  predicted edge.
- `out/fig3_window_vs_k.png`: window, coarse-loss edge (measured and predicted), interpolation band and the window's
  lower end at $0.95a$, against $k$, for `box` and `splw`.
- `r1_mixed_scale.py`, `out/r1_mixed_scale.txt`: windows for mixes of feature scales and ratios, computed from
  `out/r1_runs.json` (run after the report stage; a few seconds).
- `out/v1_bridge095/`: the first run's results and figures.

Reproduce (about 35 minutes on 10 cores; the torch backend on an Apple GPU is no faster):

```bash
python3 experiments/multifeature/r1_product.py --stage sim --steps_per_efold 100
MPLCONFIGDIR=$TMPDIR/mpl uv run --no-project --with numpy --with scipy --with matplotlib \
    python experiments/multifeature/r1_product.py --stage report
```

## Step 1 of the plan: sparse data and nearest pair

S1 (sparse training lists), S1b (ball over the list) and R2a (nearest pair with every combination present) are
written up in [`RESULTS_S1_R2a.md`](RESULTS_S1_R2a.md), with the code in `simulator.py` and `report_s1_r2a.py`.
The plan and the metric definitions are in [`PLAN.md`](PLAN.md).

## Step 2 of the plan: mixed scales and tilt

R2c (32 fine and 32 coarse features, $s \in \{1, 1.5, 2, 3, 5, 10\}$, $R \in \{3, 5, 10\}$; nearest pair and per-feature
`box`) and R2d (R1 data at $k = 64$ rotated by $\theta$ in coordinate pairs; per-coordinate `box` on the original
axes) are stages `r2c` and `r2d` of `simulator.py`. R2c asks how unequal feature sizes can be and still
behave as one level; its ball half is dropped. Results: [`RESULTS_R2c_R2d.md`](RESULTS_R2c_R2d.md).

- `simulator.py --stage check` now also runs checks (vi)–(xi): R2c at $s = 1$ against R2a and R1, R2c `box` against
  single-feature references, R2d at $\theta = 0$ against R1 bit for bit, the tilted marginal against a brute-force 2D
  block, the mixed-scale metric on hand-built samples, and the lookalikes for each smoother family. `--checks vi,ix` runs a subset (written to
  `out/check_report_partial.txt`).
- `out/r2c_runs.json`, `out/r2d_runs.json`; raw final positions in `out/raw/r2c/` (`g` = $\lvert x \rvert - A_j$ in
  absolute units, float32; the pair record for nearest pair) and `out/raw/r2d/` (scored in the data's own axes, plus
  `x_axes`, the positions on the original axes).
- `report_r2c_r2d.py`: rescores every run from raw, writes `out/r2c_r2d_report.txt`, `out/r2c_r2d_summary.json`,
  `out/figA5_scales.png` and `out/figA6_tilt.png`.

S1c (`--stage s1c`): a sparse list whose neighbours are siblings. $k = 16$, $N = 4000$, $A \in \{3, 10\}$; $G \in \{4, 64,
1000\}$ random group patterns with $N/G$ distinct fine patterns under each; nearest pair and per-feature `box` on S1's
onset grid. S1's random list at $k = 16$, $N = 4000$ is the $G = N$ comparison. Check (xii) tests the lists.
`report_s1c.py` rescores it from raw and writes `out/s1c_report.txt` and `out/s1c_summary.json`.

```bash
caffeinate -i python3 experiments/multifeature/simulator.py --stage r2c --resume
caffeinate -i python3 experiments/multifeature/simulator.py --stage r2d --resume
caffeinate -i python3 experiments/multifeature/simulator.py --stage s1c --resume
MPLCONFIGDIR=$TMPDIR/mpl uv run --no-project --with numpy --with scipy --with matplotlib \
    python experiments/multifeature/report_r2c_r2d.py
```

## Next (R2)

Replace the per-coordinate smoother with feature-blind ones in $\mathbb{R}^k$: nearest-pair S-PL (the two nearest
training points; the nearest is the per-coordinate nearest, the second flips the coordinate with the smallest
margin) and an isotropic ball average. Add the rotation knob. Compare their windows with Figure 3, using the same
central-half metric. Davin's `theory_findparts.py` and `theory_tilt.py` (on `origin/davin-rerun`) already run
block-local denoisers under a rotation in high dimension, and are the closest starting point.
