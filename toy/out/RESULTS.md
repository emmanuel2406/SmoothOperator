# Lemma 1 (Theorem 3.1 of the paper): numerical check

Script: `experiments/lemma1_four_mode.py` (numpy/scipy only, ~5 min on CPU). Raw numbers: `results.json`, log: `run.log`.

**Method.** Both flows are integrated with RK4 in `log σ` (σ = √v), from σ = r down to σ = ρ. The smoothed score uses the
exact identity `S_v(x) = (log p_v(x+h) − log p_v(x−h)) / 2h`. Each flow is a monotone 1D map, so every probability in the theorem
is computed by quadrature: tabulate the map on a 10k-point grid of starts and integrate the labelled onset density over the
preimage. The exact flow uses its closed form, the quantile map `F_{ρ²}⁻¹ ∘ F_{r²}`. A 40k-particle Monte Carlo run checks the
quadrature. The C = −1 numbers equal the C = +1 numbers by symmetry.

**Solver checks.** RK4 exact flow vs. the quantile map: median error 4e-14, 99.9th percentile 2e-11, same fine mode for 100% of
particles. Halving the smoothed-flow step changes the map by at most 6e-8.

## Every statement holds on all 12 admissible settings

A ∈ {30a, 60a}, ρ ∈ {a/100, a/500}, r ∈ {5a, 5.5a, 6a}. Worst case shown (A = 30a, ρ = a/100, r = 6a unless noted).

| # | statement | bound | measured | tight? |
|---|---|---|---|---|
| 1 | TV(P^{c,j}, Q^c) = Φ(a/r) − ½ | ≤ 0.079260 | 0.079260 (r = 5a); numerical integration agrees to 5e-11 | tight at r = 5a |
| 1 | Bayes error for J given C | ≥ 0.4207 | 0.42074 (r = 5a) | tight |
| 2 | TV(Q⁺, Q⁻) = 1 − 2e(r) | > 0.99999920 | 0.99999921 | tight at r = 6a |
| 2 | e(r) | < 4e-7 | 3.95e-7 | tight at r = 6a |
| 3 | Pr{X ∈ B_C}, smoothed | ≥ 0.089 | **0.520** (MC: 0.522) | loose by about 6× |
| 3 | Pr{X ∉ T_C}, smoothed | < 0.00271 | 0.00135 (MC: 0.0014) | loose by exactly 2×: only the outer 3σ tail escapes |
| 3 | Pr{C X < 0}, smoothed | = e(r) | equal; no path crosses 0 | exact |
| 4 | Pr{X ∈ B_C}, exact flow | < 2.87e-7 | 2.8665e-7 (ρ = a/100); about 1e-138 at ρ = a/500 | tight |
| proof | \|z_end\| ≤ (a − ρ/24)/(a − r/24) \|z_start\| | ratio ≤ 1.33 | max ratio 0.26 (the flow contracts) | loose |
| proof | \|z_start\| ≤ 0.711a ⇒ \|z_end\| ≤ 0.95a | 0.95a | 0.18a | loose |

## Things the theorem does not say

- **The onset barely affects how much the smoothed flow interpolates.** Pr{X ∈ B_C} stays at 0.51–0.52 for every onset from
  r = a to r = 20a. It drops only slightly, to 0.46, at r = a/2 (`onset_sweep.png`). The interpolation comes from the box width
  h(v) = a − √v/24 → a at the end of the flow, not from where the onset falls. The window [5a, 6a] decides two other things:
  whether fine identity is ambiguous at the onset (TV ≤ 0.08), and whether the coarse group is kept (e(r) < 4e-7). Above
  r ≈ 10a, Pr{X ∉ T_C} follows e(r) upward and coarse errors take over.
- **The endpoint of the smoothed flow is a plateau plus spikes.** About 0.52 of the mass is spread roughly evenly over the bridge,
  and the rest sits in two spikes at the fine modes (`endpoints.png`). The exact flow ends with all of its mass at ±a.

## Figures

- `particles_exact_vs_smoothed.gif`: the same 400 particles under both flows, from σ = 5a to σ = 0.01a. On the left, both coarse
  groups; on the right, a zoom on the right group with the bridge shaded. Live counters show the fraction in the bridge and in
  the wrong group.
- `particles_final_frame.png`: the last frame of the GIF.
- `trajectories.png`: x(σ) for 70 starting quantiles, coloured by the fine mode the exact flow picks.
- `endpoints.png`: endpoint histograms within the starting group.
- `onset_sweep.png`: fine and coarse quantities against the onset r. The grey band is the theorem's interval.

## 2D picture (`experiments/lemma1_2d.py`)

**Layout.** The four means sit at (cA, ja) in the plane, so distance between modes matches how close they are. The fine
pairs are 2a apart vertically, and the coarse groups are 2A apart horizontally. The noise is isotropic. The smoothed score
averages the 2D score over the square [x ± h] × [y ± h], with the lemma's h(v) = a − √v/24.

**Why this reduces to the 1D theorem.** For this layout, p_v(x, y) = p_coarse(x) · p_fine(y). The square average therefore
acts on each coordinate separately as a 1D box average, and the 2D flow splits into two independent 1D flows. The y-coordinate
follows exactly the within-group dynamics of the 1D theorem (its z = x − CA). The x-coordinate is a two-mode flow at ±A that
the smoothing (h ≤ a ≪ A) cannot move across groups.

**Numerical check** (8000 particles, A = 30a, ρ = a/100, r = 5a; `2d_results.json`):

| | 2D smoothed | 2D exact | 1D theorem, same starts |
|---|---|---|---|
| Pr{in bridge} | 0.525 | 0 | 0.525 (smoothed), 0 (exact) |
| Pr{wrong coarse group} | 0 | 0 | — (2D value Φ(−A/r) ≈ 1e-9) |
| max \|y_2D − z_1D\| | 1.6e-13 | 4e-14 (99.9th pct) | |

After the smoothed flow, the coarse coordinate has collapsed onto x = A with spread ρ. The fine coordinate is spread along
the segment joining the two fine modes.

- `2d_particles_exact_vs_smoothed.gif`: both flows in the plane. Each row has three panels: the full plane, a zoom on the
  right group, and the live histogram of the projection onto y, which is the 1D theorem's z.
- `2d_paths_and_projection.png`: 2D paths in the zoom for the exact and smoothed flows, plus the y-vs-z histogram overlay.

## Scale-ratio sweep (`experiments/lemma1_ratio_sweep.py`)

The theorem assumes A ≥ 30a. The sweep covers A/a ∈ {1.25, …, 30} (17 values) × onset r/a ∈ {0.5, …, 15} with ρ = a/100, in the 1D
model, computed by quadrature (156/156 cases monotone and sign-preserving). Each endpoint of a C-labelled sample counts as
exactly one of these:

- **I, interpolation:** |X − CA| ≤ 0.95a, inside its own group's bridge. This is the goal.
- **G, ghost:** |X| < (A − a)/2, closer to the midpoint between the groups than to either inner mode, i.e. a cross-group blend.
  Counted as the excess over the exact flow.
- **W, wrong group:** CX ≤ −(A − a)/2. This is at most e(r).
- **Q = I − G − W:** the summary score. For each ratio, r* = argmax over r of Q.

The forward window (ε = 0.08: fine ambiguous at r ≥ 4.95a, coarse decided at e(r) ≤ 0.04) exists only for **A/a > 8.85**.

| A/a | window | best onset r* | Q* | I | G | W | Q at the theorem's r = 5a |
|---|---|---|---|---|---|---|---|
| 1.5 | empty | 0.75a | −0.01 | 0.36 | 0.35 | 0.014 | −0.32 |
| 2 | empty | 0.5a | 0.38 | 0.46 | 0.076 | 7e-4 | −0.09 |
| 2.5 | empty | 0.75a | 0.48 | 0.49 | 6e-3 | 9e-3 | 0.03 |
| 3 | empty | 1a | 0.50 | 0.51 | 5e-4 | 0.011 | 0.09 |
| 4 | empty | 1a | 0.51 | 0.51 | 8e-6 | 7e-4 | 0.19 |
| 6 | empty | 1.5a | 0.52 | 0.52 | 6e-6 | 2e-4 | 0.36 |
| 8 | empty | 2a | 0.52 | 0.52 | 2e-6 | 1e-4 | 0.45 |
| 10 | [4.95a, 5.62a] | 2a | 0.52 | 0.52 | 3e-8 | 2e-6 | 0.49 |
| 15 | [4.95a, 8.51a] | 3a | 0.52 | 0.52 | 1e-8 | 8e-7 | 0.52 |
| 30 | [4.95a, 17.1a] | 3a | 0.52 | 0.52 | ~0 | ~0 | 0.52 |

Findings:

- **Interpolation does not need the fine level to be ambiguous at the onset.** I saturates at about 0.52 for any onset
  r ≳ 1.5a, well below the window's 4.95a. Only W rises with r. So the best onset is the *latest* one at which I has saturated,
  r* ≈ 1–3a, always below the theorem's window.
- **At the theorem's onset r = 5a,** the score falls apart below A/a ≈ 10. The coarse level is not yet decided at that noise
  level: W = e(5a) is 0.29 at A/a = 2 and 0.12 at A/a = 6.
- **Ghosts are a separate failure, and only a late onset cannot avoid them.** They appear at A/a ≲ 2.5, where the smoothing box
  (h → a) spans the gap between the groups (2(A − a) ≲ 2a). At A/a = 2, 8% of samples end up as cross-group blends even at the
  best onset. At r = 5a the endpoint law smears continuously across both groups (`ratio_endpoints.png`).
- **The hierarchy survives smoothing down to A/a ≈ 3** if the onset is tuned (Q* ≥ 0.5). The theorem's A ≥ 30a, and even the
  forward-window threshold of 8.85, are conservative for this question.

Figures: `ratio_blending.png` (cross-group blend fraction G vs A/a at r = 5a, r = a and r*), `ratio_heatmaps.png` (I, G, W, Q over (A/a, r/a), with the forward window dashed and r* starred),
`ratio_summary.png` (best onset vs r = 5a against A/a), `ratio_endpoints.png` (endpoint densities at A/a = 2, 3, 6, 30).
