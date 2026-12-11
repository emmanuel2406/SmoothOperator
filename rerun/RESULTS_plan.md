# Smooth Operator results on the team direction

Lab notes for the runs in PLAN.md. Each section names its script and output file.

## Headline table. The exact S-PL solution gives the measured best onset in 51 of 54 runs, and the fine window alone lands within one grid step in 48

Script `headline_table.py`. Output `out/headline_table.json`. Inputs `out/plan_toy.json` and `out/phase2_table.json`.

The window prediction uses the distances from each start image to every training image, with class and group labels, and no sampling. The best-onset prediction is the exact solution of the S-PL flow from the exact sampler's state at the onset. It needs the exact sampler and no smoother run, so its agreement with the measured onset checks T3 and is not a forecast from the data alone. The grid point nearest the measured fine window is the measured best onset in 23 of the 54 runs and within one grid step in 48. The exact solution from forward-noised training images, with no sampler, gives 35 and 52. In the toy it is the T1 closed form. The table is for κ = 0.5.

| Setting | Runs | Window measured | Window predicted | Best onset measured | Best onset predicted |
|---|---|---|---|---|---|
| Four-point toy, A/a 3 to 50 | 5 | 1.02a to 1.08a | 0.95a | 0.57a to 0.63a | 0.60a |
| Gaussian hierarchies | 16 | 0.30 to 0.32 | 0.28 to 0.30 | 0.33 to 0.43 | 0.33 to 0.41 |
| FashionMNIST | 11 | 1.89 to 3.18 | 1.84 to 3.14 | 1.30 to 2.71 | 1.10 to 2.71 |
| Stable Diffusion, commit levels | 4 pairs, 8 seeds each | 1.33 to 3.55 | | | |

| Setting | κ | Window ratio | Best onset ratio | Same grid onset | Best I error, mean | Best I error, max | Best onset over fine window |
|---|---|---|---|---|---|---|---|
| Four-point toy | 0.5 | 1.14 (1.07 to 1.14) | 0.98 (0.95 to 1.04) | | | | 0.54 (0.53 to 0.61) |
| Four-point toy | 1 | 1.14 (1.07 to 1.14) | 0.98 (0.94 to 1.09) | | | | 0.46 (0.44 to 0.54) |
| Gaussian hierarchies | 0.5 | 1.04 (1.02 to 1.07) | 1.00 (1.00 to 1.24) | 15 of 16 | 0.010 | 0.029 | 1.24 (1.03 to 1.36) |
| Gaussian hierarchies | 1 | 1.04 (1.02 to 1.07) | 1.00 (1.00 to 1.00) | 16 of 16 | 0.012 | 0.037 | 0.98 (0.89 to 1.12) |
| FashionMNIST | 0.5 | 1.03 (1.00 to 1.06) | 1.00 (1.00 to 1.18) | 10 of 11 | 0.008 | 0.023 | 0.89 (0.49 to 1.35) |
| FashionMNIST | 1 | 1.03 (1.00 to 1.06) | 1.00 (1.00 to 1.22) | 10 of 11 | 0.008 | 0.016 | 0.98 (0.64 to 1.35) |

Ratios are measured over predicted, as median and range. The three misses are one grid step each.

The windows follow from distances within 7% in the hierarchies and on FashionMNIST. In the toy the law is low by 1.14, the same offset it has at the class level of the larger sets.

The best onset over the fine window differs between settings for two reasons. The toy is one-dimensional, and B2 puts the peak at 0.53 fine windows in 2 dimensions. On FashionMNIST the damage limit comes before the peak in 8 of 11 sets at κ = 0.5. In the hierarchies it never does.

The Stable Diffusion row holds commit levels only. `run_sd_commit.sh` measures them on this Mac with 25 DDIM steps, where the team used 50. At 8 seeds helicopter × cat commits at 3.55 (90% interval 3.19 to 3.99), dragon × donkey at 1.88 (1.70 to 2.06), cat × dog at 1.82 (1.65 to 2.01) and labrador × poodle at 1.33 (1.27 to 1.40). That is the team's coarse-to-fine order. The team's levels are first crossings of one half. The same crossing on my seeds gives 3.45 for helicopter × cat, within 7% of the team's 3.7, and 1.99 for cat × dog, within 7% of 2.12. Labrador × poodle crosses at 1.31, 18% below the team's 1.59 and outside my interval. The Spearman–Kärber mean of cat × dog sits lower because that pair depends on the order: cat then dog commits at 2.73, dog then cat at 1.21. Dragon × donkey gives 2.10 and 1.69, labrador × poodle 1.53 and 1.17, helicopter × cat 3.41 and 3.69. Divided by its own commit level, three pairs fall on one retention curve within 0.12, under one binomial standard error of 0.125. Cat × dog sits 0.33 off that curve because its order effect doubles the width of its transition. Its best-onset cells stay empty, since the two-prompt gate makes the mix with no smoothing.

## C1. Real distances predict the three FashionMNIST windows within 11%

Script `fmnist_window_law.py`. Output `out/fmnist_window_law.json`.

I loaded the team's subset with their own loader. The classes are Sneaker and Sandal against Shirt and Coat, 6,000 images each. I re-measured their three windows with their definitions on 512 starts. Then I predicted each window from distances alone.

| Level | Team write-up | Re-measured | Team rule 0.75 L | My law, mean distances | My law, real distances |
|---|---|---|---|---|---|
| Fine | 2.10 | 2.07 | 5.30 | 3.09 | 1.99 |
| Class | 4.22 | 4.06 | 5.15 | 6.12 | 3.62 |
| Group | 9.19 | 9.00 | 13.90 | 9.84 | 8.22 |

The re-measured windows match the write-up within 4%. The law with real distances lands at 0.96, 0.89 and 0.91 of the measured windows. The team's toy rule lands at 2.56, 1.27 and 1.54. The law with mean distances lands at 1.49, 1.51 and 1.09.

The law with real distances weights each training image by exp(−d² / 4r²), where d is its distance to the starting image. The window is the noise level where the starting image, class or group holds its share at the team's crossing level. It needs one distance matrix and no sampling.

## C2. My local sweep reproduces the team's interpolation rates within 0.01

Script `fmnist_onset.py`. Outputs `out/fmnist_onset_s2c2.csv` and `.json`.

I re-ran the team's onset sweep on this Mac with their code and seeds. The exact score runs from noise 80 down to the onset. Per-gap S-PL runs below it. There are 512 trajectories, 16 onsets and 10 smoothing strengths. I retrained their classifier on 90% of the training images. It scores 92.4% on the held-out 10%.

The windows come out at 2.10, 4.22 and 9.19, the same as the write-up.

| κ | Best onset | I | L | Team I |
|---|---|---|---|---|
| 0.25 | 1.72 | 0.74 | 0.07 | 0.75 |
| 0.5 | 1.72 | 0.68 | 0.06 | 0.67 |
| 1 | 2.24 | 0.57 | 0.10 | 0.58 |
| 2 | 2.24 | 0.21 | 0.04 | 0.20 |

The best onset sits on 1.72 or 2.24 for every κ up to 2. Those are the two grid points around the fine window of 2.10.

## C10. Interpolation halves by κ = 1.5

Same run. The table gives the best cell with L at most 0.1 for each strength.

| κ | 0.25 | 0.5 | 0.75 | 1 | 1.25 | 1.5 | 1.75 | 2 | 2.5 | 3 |
|---|---|---|---|---|---|---|---|---|---|---|
| I | 0.74 | 0.68 | 0.61 | 0.57 | 0.46 | 0.37 | 0.28 | 0.21 | 0.11 | 0.05 |

My rule from T4 puts the ceiling at κ = h_fine / r_fine = 3.54 / 2.10 = 1.69. At that strength I is 0.30, which is 41% of its value at κ = 0.25. The fall is smooth because the half-gap varies from pair to pair. Its median grows from 3.5 at small onsets to 9.6 at large ones.

## C7. An onset between the class and group windows changes class and keeps group

Same run, κ = 0.5. I scored coarse damage against the class and against the group of the exact completion.

| Onset | 1.72 | 2.92 | 4.95 | 6.45 | 8.40 | 14.2 |
|---|---|---|---|---|---|---|
| Class changed | 0.06 | 0.17 | 0.29 | 0.34 | 0.42 | 0.50 |
| Group changed | 0.00 | 0.02 | 0.04 | 0.07 | 0.09 | 0.17 |

Class damage passes 0.1 at onset 2.08, which is 0.49 of the class window. Group damage passes 0.1 near onset 8.7, which is 0.95 of the group window. Between the two, a third of the outputs change class or lose classifier confidence, and nine in ten keep their group.

## C3. The onset state predicts coarse damage within 0.05 and the best onset within one grid step

Same run. The snapshot predictor takes each trajectory's state at the onset. It reads off the two nearest training images and the blend weight λ = ½(1 + u / (1 − κr₀/h)). It predicts the output λy₁ + (1 − λ)y₂ with no smoothed sampling step. I scored the predicted outputs with the same metrics as the real ones.

| Quantity over 170 cells | Mean error | Largest error |
|---|---|---|
| L | 0.014 | 0.049 |
| I | 0.112 | 0.201 |

The predicted I follows the measured curve with correlation 0.98 or more across onsets for κ up to 1.5. Its level is 0.11 too high. The predicted best onset is 1.72 for every κ up to 1.5. The measured one is 1.72 or 2.24. The predicted onset where L reaches 0.1 runs from 1.81 to 2.05 for κ up to 1.25. The measured one runs from 1.99 to 2.32.

Forward noising of training images gives the same prediction as the sampler's own state for onsets up to 2.24. At κ = 0.5 the two differ by at most 0.04 in I there.

Gate 1 asked for 0.05 on both curves. L passes. I does not.

## C4. The nearest image is fixed at onset in 100% of trajectories and the partner changes in 31 to 58%

Script `fmnist_fate.py`. Output `out/fmnist_fate_s2c2.json`. I re-ran the smoothed completions for five strengths with the whole path recorded. The table averages the nine onsets up to 2.92.

| κ | 0.25 | 0.5 | 1 | 1.5 | 2 |
|---|---|---|---|---|---|
| Nearest image kept | 1.000 | 1.000 | 1.000 | 0.999 | 0.997 |
| Pair kept | 0.69 | 0.65 | 0.57 | 0.48 | 0.42 |
| Partner changes per trajectory | 0.36 | 0.41 | 0.56 | 0.73 | 0.89 |
| Predicted interpolants that interpolate | 0.82 | 0.78 | 0.68 | 0.56 | 0.47 |

The output always stays with the image that was nearest at onset. The second image of the blend changes on the way down in a third to a half of trajectories. Those trajectories end closer to the nearest image than the snapshot predicts, and many fall under the copy tolerance. That is the 0.11 gap in I.

I tried one correction that needs no path. It projects the snapshot blend onto the segment between its own two nearest images until that pair stops changing. It finds the final pair in 95 to 97% of trajectories and cuts the mean error in L to 0.008. The mean error in I stays at 0.108.

## T3 and Gate 1. An exact solution from the onset state matches I within 0.03 and L within 0.012

Code `events()` in `onset_lib.py`. Output `out/fmnist_cond_gate1.json` (base class set, κ = 0.5 and 1, 12 onsets and smoothing throughout).

Below the onset the S-PL sampler is piecewise linear. While the two nearest images stay the same, the denoiser's target D = m + e·clip(u / (1 − κσ/h), −1, 1) does not move. Then x(σ) = D + (σ/σ₀)(x₀ − D), a straight line into D. Along that line every squared distance to a training image is a_j + s·b_j + s²·c with s = σ/σ₀. A third image overtakes one of the pair at s = (a_j − a_p)/(b_p − b_j). I jump to the largest such s, read off the new pair and repeat. The output is a closed-form function of the onset state, with one step per partner change.

| Predictor | Mean error in I | Largest error in I | Mean error in L | Largest error in L |
|---|---|---|---|---|
| Snapshot | 0.123 | 0.191 | 0.017 | 0.049 |
| Exact solution with partner changes | 0.010 | 0.027 | 0.003 | 0.012 |

The exact solution puts 97.3% of trajectories in the right category, against 83.2% for the snapshot. The median distance between its output and the real output is 0.000 of the pair distance. A trajectory changes partner 0.3 to 0.8 times for onsets up to 2.14.

The predicted best onsets are 1.49 at κ = 0.5 and 2.14 at κ = 1, the same grid points as measured. The predicted onsets where L reaches 0.1 are 2.01 and 2.21. The measured ones are 2.04 and 2.20.

Gate 1 passes with this predictor. On the first two Gaussian hierarchies the mean errors in I are 0.009 and 0.014. The largest are 0.063 and 0.045 over all cells, and 0.025 and 0.039 for onsets up to the class window.

The same solution started from plain forward noising of training images, with no sampler, stays within 0.051 of the measured I and 0.025 of the measured L for onsets up to 3.06. Above the class window it fails.

## T1. The four-point best onset is 2a / (κ + √(κ² + 2Λ)), which is 0.60a at κ = 0.5

Script `plan_toy.py`. Outputs `out/plan_toy.json` and `out/plan_toy.log`. Figure `out/plan_toy_phase_A10_I_pair_005.png` from `fig_toy_phase.py`.

The training set is −A−a, −A+a, A−a, A+a. The exact score runs down to the onset r₀. S-PL with core width κ runs below it. An output is an interpolant when it ends inside its pair, farther than τa from both points.

At the onset the state is a training point plus Gaussian noise of size r₀. Below the onset the pair around A sends z = x − A to a·clip(z / (a − κr₀), −1, 1) when κr₀ < a. Otherwise it sends z to the nearer point. So the interpolation rate is one Gaussian probability.

I(r₀, κ) = Φ(−κ − τ(a/r₀ − κ)) − Φ(−(2 − τ)a/r₀ + κ(1 − τ)) for κr₀ < a, and 0 above.

Setting its derivative to zero gives the best onset.

r₀* = 2a / (κ + √(κ² + 2Λ)), with Λ = ln((2 − τ)/τ) / (1 − τ).

I simulated the sampler for A/a = 3, 5, 10, 25 and 50 with 8,000 trajectories and 40 onsets each. The table uses τ = 0.05.

| κ | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|
| Best onset, formula (a) | 0.66 | 0.60 | 0.51 | 0.37 |
| Best onset, simulated (a) | 0.59 to 0.72 | 0.57 to 0.63 | 0.47 to 0.55 | 0.32 to 0.39 |
| I at the best onset, formula | 0.374 | 0.286 | 0.145 | 0.021 |
| I at the best onset, simulated | 0.370 to 0.381 | 0.279 to 0.292 | 0.142 to 0.151 | 0.018 to 0.023 |

The closed form matches the simulated I and L within 0.012 at every onset, separation and κ. The Monte Carlo noise is 0.02.

The best onset does not move with A/a. The fine window of the exact score is 1.08a. So the best onset sits at 0.61, 0.56, 0.47 and 0.34 of the fine window. Above r₀ = a/κ the gap is not resolved and I is zero.

## A3. S-PL from the start interpolates at most 0.5%, and from the best onset 28% at κ = 0.5

Same run, A/a = 50. The table gives the interpolation rate.

| κ | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|
| No smoothing | 0.000 | 0.000 | 0.000 | 0.000 |
| S-PL from the start | 0.002 | 0.005 | 0.005 | 0.001 |
| S-PL from the best onset | 0.371 | 0.279 | 0.146 | 0.023 |
| Box smoother from the start | 0.432 | 0.343 | 0.179 | 0.025 |
| Box smoother from its best onset | 0.442 | 0.349 | 0.196 | 0.030 |

S-PL from the start copies 99.5% of the time. The other 0.5% is a step-size effect, and in continuous time it is zero. Its core κσ covers the whole gap until σ falls to a/κ. By then every particle sits in a core. The onset is the only place S-PL gets its scale from.

The box smoother from the proposal has width a − κ√t. The gap size is built into it. It needs no onset and gains at most 0.02 from one.

## A5. At κ = 0.5 smoothing every gap damages 14% of samples at onset 0.5a, at any separation

Same run. Class-blind S-PL also smooths the central gap between the pairs. Each inner point sends the same ramp mass toward the other pair.

L(r₀, κ) = ½ Φ(−κ − τ(a/r₀ − κa/(A − a))).

| κ | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|
| L at onset 0.5a, formula | 0.182 | 0.137 | 0.068 | 0.009 |
| L at onset 0.5a, simulated | 0.181 | 0.139 | 0.067 | 0.008 |
| Largest onset with L ≤ 0.1, formula (a) | 0.085 | 0.146 | any | any |
| I there, simulated | 0.18 to 0.21 | 0.18 to 0.21 | 0.15 | 0.02 |

The leak does not shrink with A/a. For κ below 0.84 the limit L ≤ 0.1 caps the onset at τa / (0.84 − κ). That is 4 to 8 times below the best onset, and I falls from 0.37 to 0.19 at κ = 0.25.

Two rules remove the leak. Smoothing only inside pairs gives L = 0. The team's rule smooths between the two nearest points. In one dimension that touches only a central strip of half-width a(1 − κr₀/(A − a)). Its largest L over all onsets is 0.111 at A/a = 3, 0.070 at A/a = 5 and 0.008 at A/a = 50, for κ = 0.25.

## A2. Depth grows with the onset up to about 1a, and deep blends peak at 0.81a to 0.89a

Same run, A/a = 50, κ = 0.25, smoothing inside pairs. Depth is the distance to the nearer point over the pair distance. It runs from 0 to 0.5.

| Onset (a) | 0.125 | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|
| I | 0.263 | 0.331 | 0.367 | 0.343 | 0.166 |
| Median depth | 0.056 | 0.097 | 0.187 | 0.267 | 0.261 |
| Share with depth 0.25 or more | 0.000 | 0.016 | 0.128 | 0.183 | 0.087 |

A ramp particle at distance s inside the ramp edge ends at depth s / (2(a − κr₀)). The typical s is r₀. So depth scales as r₀ / (a − κr₀). The closed form reproduces every entry of the table within 0.003. The onset with the most deep blends is 0.81a to 0.89a across separations. It is a quarter higher than the onset with the most blends of any depth.

## T4 rule 3. Coarse damage has two parts, and the part from early commitment reaches 0.1 at 0.99 of the class window

Script `commit_check.py`. Outputs `out/commit_check_fmnist_n6000.json` and `out/commit_check_hier_ratio2_C2.json`.

S-PL keeps the image that is nearest at the onset. The exact score run on from the same state can still move to another class. So I split L at each onset by one question. Does the nearest image at the onset already have a different class than the exact completion?

- Early commitment. It does. S-PL locks in a class the exact sampler would have left.
- Blend. It does not. The output still fails because it blends two classes or loses confidence.

FashionMNIST base class set, κ = 0.5, 512 trajectories.

| Onset | 1.05 | 1.73 | 2.23 | 2.87 | 3.68 | 4.73 | 6.08 | 7.82 | 10.0 | 16.6 |
|---|---|---|---|---|---|---|---|---|---|---|
| L | 0.031 | 0.082 | 0.107 | 0.156 | 0.193 | 0.262 | 0.297 | 0.350 | 0.400 | 0.461 |
| Blend part | 0.031 | 0.074 | 0.092 | 0.119 | 0.129 | 0.125 | 0.111 | 0.098 | 0.080 | 0.059 |
| Early commitment part | 0.000 | 0.008 | 0.016 | 0.037 | 0.064 | 0.137 | 0.186 | 0.252 | 0.320 | 0.402 |
| Nearest image off-class at onset | 0.000 | 0.012 | 0.021 | 0.047 | 0.076 | 0.162 | 0.213 | 0.264 | 0.332 | 0.402 |
| Cross-class nearest pairs | 0.113 | 0.152 | 0.180 | 0.201 | 0.244 | 0.277 | 0.312 | 0.330 | 0.348 | 0.363 |

The fourth row uses no smoothing at all. It is a property of the exact sampler. It tracks the early commitment part within 0.03 at every onset. It crosses 0.1 at onset 3.95, which is 0.94 of the class window of 4.22. The measured early commitment part crosses 0.1 at 4.2, which is 0.99.

The early commitment part does not depend on κ while the gap is resolved. At onset 7.82 it is 0.244, 0.252 and 0.250 for κ = 0.1, 0.5 and 1. At κ = 2 it is 0.102, because the gap is not resolved there and S-PL follows the exact score longer.

The blend part rises through the fine window and levels off near 0.12. For onsets from 1.7 to 4.7 it is half the share of cross-class nearest pairs at the onset. That share starts from the data. In this class set 8.6% of training images have their nearest image in another class, and 13.7% of coats do.

So the limit L ≤ 0.1 binds at onset 2.1 on this class set because of blends between Shirt and Coat. The class window sets where the second part arrives.

The Gaussian hierarchy with ratio 2 has no blend part. Its L is 0.059 at onset 2.69, all of it early commitment, for κ = 0.1 and 0.5 alike. Lowering κ to 0.1 does not raise its L above 0.11 at any onset.

## T4 rule 2. At κ = 0.5 the ramp holds 46% of trajectories at onset 0.35 and 95% at the fine window

Run C2, output `out/fmnist_onset_s2c2.json`. A trajectory is in the ramp when its onset state sits between the cores of its two nearest images. With one fixed neighbour the ramp would hold Φ(−κ) of the mass, which is 0.31 at κ = 0.5.

| Onset | 0.35 | 0.78 | 1.32 | 1.72 | 2.24 | 2.92 |
|---|---|---|---|---|---|---|
| Ramp share, κ = 0.5 | 0.46 | 0.67 | 0.82 | 0.90 | 0.95 | 0.97 |
| Median blend depth, κ = 0.5 | 0.00 | 0.05 | 0.20 | 0.31 | 0.39 | 0.43 |
| Ramp share, κ = 1 | 0.32 | 0.51 | 0.69 | 0.78 | 0.85 | 0.87 |
| Gap not yet resolved, κ = 2 | 0.00 | 0.01 | 0.08 | 0.16 | 0.38 | 0.58 |

The ramp condition is g < −κ, where g is the noise along the gap in units of r₀. It does not depend on the gap size. At small onsets the neighbour is fixed and g is one Gaussian draw. Through the fine window the second image is picked from many neighbours by the noise itself, so g is the most negative of many draws and the ramp fills.

Depth grows as r₀ / (h − κr₀), as in the four-point case. The last row is rule 1 per trajectory. At κ = 2 the gap is unresolved for 38% of trajectories at the fine window, and smoothing starts late for them.

Theorem 8 of `THEORY_extension.md` gives the share with K equidistant neighbours as 1 − E[Φ(√2κ − G₀)^K]. One K per onset, read from the κ = 0.5 row, predicts the κ = 1 row within 0.08. That K grows from 2 at onset 0.35 to 191 at 2.92.

## T2. The output law is the noised training set pushed through one explicit map, and Li and Chen's theorem is its κ → ∞ case

This is the statement I can prove. The checks are T1 for four points and Gate 1 for images.

Setting. The training set is y₁ to y_N with the uniform law p̂. The exact score runs from a large noise level down to the onset r₀. S-PL with core width κ runs below it.

Statement 1. The output has the law F#(p̂ ∗ N(0, r₀²I)). F is the S-PL flow map from r₀ to 0. The probability-flow ODE of the exact score keeps the noised marginal, so the onset state is a training image plus Gaussian noise of size r₀. Below the onset the sampler is deterministic.

Statement 2. F is explicit. While the two nearest images stay the same, the path is a straight line into D = m + e·clip(u / (1 − κσ/h), −1, 1). A partner change happens at s = (a_j − a_p)/(b_p − b_j) along the line. The output follows after finitely many such steps. This is the T3 solution. On FashionMNIST it puts 97.3% of trajectories in the right category.

Statement 3, the window form. Take a group S of training images. Let Q_S be the output law of the same sampler run on S alone. Then for onset states that started in S, the distance in total variation between the output law and Q_S is at most the probability that the pair of nearest images ever includes an image outside S.

Q_S is the interpolated law on S. For one pair with half-gap a it has two parts.

- An atom at each point of mass ½Φ(κ) + ½Φ(κ − 2a/r₀).
- A density on the segment, (1 − κr₀/a) · ½[φ_r₀(v(1 − κr₀/a) − a) + φ_r₀(v(1 − κr₀/a) + a)] at position v.

For four points and the team's nearest-two rule the error term is the mass of the central strip. It is at most Φ(−(A − 2a)/r₀).

The two edges of the window appear as follows. Below the fine window the segment density sits within the copy tolerance of the atoms, so Q_S is the empirical law on S to that tolerance. Above the window of S the error term is no longer small. As κ → ∞ the segment part vanishes for every onset and Q_S is the empirical law on S, which is Li and Chen's statement for the exact score.

On images the error term is the early commitment part of L plus the cross-class blends. Both are measured in the section on T4 rule 3.

## B3. Across 16 hierarchies the interpolation peak stays at 1.03 to 1.36 fine windows at κ = 0.5 and 0.89 to 1.12 at κ = 1

Script `hier_cond.py` with `onset_lib.py`. Outputs `out/hier_G2C*_ratio*_d*.json`. Table from `phase2_table.py`.

Each training set has 2 groups, C classes per group and 128 points per class in 16 or 32 dimensions. Points sit at distance 1 from their class centre. Class centres sit at the ratio R from the group centre, and group centres at R². I ran C = 2, 4, 8 with R = 1.5, 2, 3, 5 in 32 dimensions, and C = 4 again in 16 dimensions. The sampler, the metrics and the window definitions are the team's.

| Quantity over the 16 conditions | κ = 0.5 | κ = 1 |
|---|---|---|
| Fine window | 0.30 to 0.32 | 0.30 to 0.32 |
| Class window | 0.75 to 6.33 | 0.75 to 6.33 |
| Onset of the I peak | 0.33 to 0.43 | 0.26 to 0.36 |
| Peak onset over fine window | 1.03 to 1.36 | 0.89 to 1.12 |
| I at the peak | 0.73 to 0.81 | 0.49 to 0.61 |
| L at the peak | at most 0.010 | at most 0.010 |

The class window moves by a factor of 8 across conditions. The best onset does not move with it. It stays one grid step around the fine window.

Level selection works at every ratio in this table. T5 takes the ratio down to 0.5 and finds where it fails. At R = 1.5 with 8 classes per group the class window is 0.75, only 2.3 fine windows up. The I peak is at 0.33 with L = 0.010. L reaches 0.1 at onset 0.73, which is 0.96 of the class window. In the 8 conditions where L reaches 0.1 at κ = 0.5, it does so between 0.96 and 2.6 class windows. In the other 8 it never does.

The exact solution from the onset state matches I within 0.02 on average over these conditions and L within 0.031 everywhere. It puts 90 to 97% of trajectories in the right category.

One caveat belongs in the methods. Above r₀ = h/κ the gap is unresolved and the 24-step sampler overstates interpolation. At R = 5 and κ = 0.5 it gives I = 0.06 to 0.11 for onsets from 1.65 up. With 96 steps the same cells give 0.01 to 0.03. Up to onset 0.92 the two step counts agree within 0.006, so the peak is not affected. FashionMNIST behaves the same way. With 1,000 images per class the two step counts agree within 0.01 at every onset up to 5. Smoothing from the start at κ = 1 gives I = 0.10 with 24 steps and 0.03 with 96.

## B4. With unequal gaps each class peaks at 1.1 to 1.6 of its own fine window, over a factor of 8

Outputs `out/hier_spread{1,2,4,8}.json`. Same construction with C = 2 and R = 10. The two classes of the second group have their within-class spread multiplied by 1, 2, 4 or 8.

| Spread of the second group | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| Fine window, first group | 0.32 | 0.32 | 0.32 | 0.32 |
| Fine window, second group | 0.31 | 0.61 | 1.22 | 2.45 |
| I peak onset, first group, κ = 0.5 | 0.41 | 0.36 | 0.36 | 0.36 |
| I peak onset, second group, κ = 0.5 | 0.41 | 0.70 to 0.99 | 1.38 to 1.94 | 2.73 to 3.84 |
| I at one shared onset | 0.86 | 0.80 | 0.64 | 0.56 |
| I with one onset per class | 0.86 | 0.84 | 0.82 | 0.82 |

The best onset of a class follows that class's own fine window. One shared onset cannot serve both groups. At spread 8 it loses a third of the interpolants. At the onset that suits the tight classes, the wide classes interpolate 0.17. At the onset that suits the wide classes, the tight ones are past their resolution limit and interpolate 0.33.

This is the per-gap onset of T5. The fine window can be computed per class from distances with the window law. Across these runs the law gives the per-class fine window within 5%.

## H4. With four levels the interpolation peak stays at 1.15 to 1.19 fine windows, and each coarser level changes less, at most 0.064, 0.020 and 0.005

Script `hier4_cond.py` with `onset_lib.py` (`sgid` adds the supergroup score). Queue `run_h4.sh`. Outputs `out/hier4_S2G2C2M128_ratio3_d32_s{0,1,2}.json`. Figure `fig_hier4_levels.py`.

Each training set has 2 supergroups, 2 groups per supergroup, 2 classes per group and 128 points per class in 32 dimensions. The gaps are 1, 3, 9 and 27. I ran 3 seeds at κ = 0.5 and κ = 1. Each run took 23 seconds and peaked at 0.15 GB.

| κ = 0.5 | Seed 0 | Seed 1 | Seed 2 |
|---|---|---|---|
| Class window (fine windows) | 14.3 | 12.8 | 12.3 |
| Group window (fine windows) | 32.8 | 29.9 | 27.4 |
| Supergroup window (fine windows) | 54.9 | 57.4 | 52.6 |
| Onset of the I peak (fine windows) | 1.19 | 1.18 | 1.15 |
| I at the peak | 0.859 | 0.846 | 0.811 |
| Class, group and supergroup changes at the peak | 0, 0, 0 | 0, 0, 0 | 0, 0, 0 |
| First onset with a class change (class windows) | 0.20 | 0.35 | 0.18 |
| First onset with a group change (group windows) | 0.27 | 0.30 | 0.20 |
| First onset with a supergroup change (supergroup windows) | 0.78 | 0.74 | 0.39 |
| Most class changes | 0.074 | 0.057 | 0.066 |
| Most group changes | 0.018 | 0.023 | 0.027 |
| Most supergroup changes | 0.006 | 0.006 | 0.004 |

The peak sits where the three-level run and Gate 2 put it. The three-level run peaks at 1.17 fine windows with I = 0.814. Gate 2 puts the peak at 1.22 over 202 classes. At κ = 1 the four-level peak is at 0.92 to 0.95 fine windows with I = 0.62 to 0.65, inside B3's range of 0.89 to 1.12.

The gaps grow by 3 per level, but the windows do not. Measured in fine windows they sit at 1, 13, 30 and 55. The ratio is 13 from fine to class, 2.3 from class to group and 1.8 from group to supergroup. Divided by each level's own gap the windows are 0.32, 1.3 to 1.5, 1.0 to 1.2 and 0.63 to 0.69. The window law predicts every window within 6% to 15%, always below the measured value.

Each coarser level changes less. Over the seed means the most class changes are 0.064, group 0.020 and supergroup 0.005. Changes stay small because past the class window 0.78 to 0.90 of samples are copies of a training image. A copy keeps every level of its source. The full-noise onset is left out of these maxima. There the seed means are I = 0.20, class changes 0.05 and copies 0.74.

The exact solution from the onset state matches I within 0.035 to 0.043 on average and L within 0.022 everywhere. It puts 92% of trajectories in the right category.

## T5. One onset picks one level once the class window sits 1.6 fine windows up, which needs a separation ratio of about 0.7 to 1.0

Scripts `t5_tree_law.py`, `t5_select.py` and `t5_unequal.py`. New runs from `run_b3_limit.sh` and `run_b3_limit2.sh`. Outputs `out/t5_tree_law.json`, `out/t5_select.json`, `out/t5_group_select.json`, `out/t5_unequal.json` and `out/hier_G2C{2,8}_ratio{0.5,0.7,0.85,1.0,1.1,1.2,1.3}_d32.json`.

### The window law on a tree

In the B3 tree, squared distances concentrate at 2 inside a class, 2 + 2R² across sibling classes and 2 + 2R² + 2R⁴ across groups. With M images per class, C classes per group and G groups, the law's share of the start's own image, class or group is a sum of four exponentials. Each window is where that share crosses the team's level. No sampling and no distance matrix are needed. When the levels are far apart the window has a closed form.

w_j = D_j / (2 √ln(θ_j (n_j − 1) / (1 − θ_j)))

Here D_j is the distance to a sibling block, n_j the number of siblings and θ_j the team's crossing level.

| Window | Measured / tree law, median | Max / min over 30 hierarchies |
|---|---|---|
| Fine | 0.96 | 1.10 |
| Class | 1.08 | 1.32 |
| Group | 1.27 | 1.66 |

The formula explains why B3 never failed. The fine level competes with M − 1 = 127 sibling images. The class level competes with C − 1 = 1 to 7 sibling classes. The measured class window sits 2.5 fine windows up at R = 1 with C = 2, where the class gap is only 1.4 times the fine gap. The tree law gives 2.2.

### Where selection fails

I added 14 conditions with R from 0.5 to 1.3, for C = 2 and 8 in 32 dimensions. A condition fails when L reaches 0.1 before the interpolation peak. The table is for κ = 0.5.

| C | R | Class window / fine window | Cross-class nearest pairs of the outputs at the peak | L at the peak | I at the peak | Best I with L ≤ 0.1 |
|---|---|---|---|---|---|---|
| 2 | 0.5 | 1.23 | 0.38 | 0.207 | 0.68 | 0.60 |
| 2 | 0.7 | 1.62 | 0.20 | 0.104 | 0.75 | 0.74 |
| 2 | 0.85 | 2.03 | 0.09 | 0.039 | 0.79 | 0.79 |
| 2 | 1.0 | 2.51 | 0.06 | 0.027 | 0.81 | 0.81 |
| 2 | 1.5 | 4.37 | 0.01 | 0.002 | 0.81 | 0.81 |
| 8 | 0.5 | 1.08 | 0.54 | 0.164 | 0.59 | 0.51 |
| 8 | 0.7 | 1.20 | 0.27 | 0.105 | 0.66 | 0.64 |
| 8 | 0.85 | 1.35 | 0.22 | 0.104 | 0.71 | 0.67 |
| 8 | 1.0 | 1.55 | 0.17 | 0.082 | 0.76 | 0.76 |
| 8 | 1.5 | 2.33 | 0.03 | 0.010 | 0.77 | 0.77 |

The limit binds before the peak at window ratios 1.08, 1.20, 1.23 and 1.35 at both κ. At 1.62 it binds for κ = 0.5 only, by 0.004. It never binds before the peak at 1.55 or at any ratio above 1.62. So the threshold sits near a window ratio of 1.6.

L at the peak is 0.44 times the share of outputs whose two nearest images are in different classes (correlation 0.975 over 44 cells, largest miss 0.074). That share is measured on the sampler's outputs. With the share at the onset state, saved for 28 of the cells, the factor is 0.37. The blend part of T4 rule 3 has the factor 0.52 on FashionMNIST. In these hierarchies selection holds while fewer than about 23% of nearest pairs cross a class boundary.

The 11 FashionMNIST sets follow the same rule with a factor of 0.64 (correlation 0.88). At κ = 0.5 selection fails in 8 of them, where 14% to 32% of nearest pairs at the peak cross a class. It holds in the other 3, at 8% to 18%. The loss there is 0.01 to 0.13. Images have more cross-class neighbours at a given window ratio, so they need a class window 2 to 3 fine windows up. Over all 66 cells of both families, every cell above 18% cross pairs fails and every cell below 12.8% holds.

Failure is mild. Where the limit binds first, the best I under it is at most 0.09 below the peak at κ = 0.5 and 0.10 at κ = 1.

The tree law turns the threshold into a separation ratio. The measured window ratio reaches 1.6 at R = 0.69 for C = 2 and at R = 1.03 for C = 8. The plan expected 5. The windows separate faster than the gaps because the fine level has far more competitors than the class level.

### The next level up

At the onset halfway between the class and group windows in log r, the group changes in at most 0.097 of samples at κ = 0.5 and 0.067 at κ = 1, over all 30 hierarchies. The class differs from the exact completion in 0.04 to 0.35. So one onset between two windows keeps every level above it, across three levels.

### Unequal gaps

The four-point rate I(r₀) depends on a / r₀ only. So with gaps a and ρa each gap has its own best onset, r₀* = 2a / (κ + √(κ² + 2Λ)) and ρ times that. The table gives the share of the per-gap optimum that the best single onset keeps.

| ρ | 2 | 4 | 8 | 16 |
|---|---|---|---|---|
| κ = 0.25 | 0.97 | 0.91 | 0.81 | 0.66 |
| κ = 0.5 | 0.96 | 0.89 | 0.76 | 0.60 |
| κ = 1 | 0.94 | 0.83 | 0.66 | 0.52 |
| B4 in 32 dimensions, κ = 0.5 | 0.95 | 0.78 | 0.68 | |

The best single onset stays near the tight gap's own onset, at 0.69a to 0.82a for κ = 0.5. Above a / κ the tight gap gives nothing. Below its peak the wide gap still gives something. The closed form matches B4 within 0.11. In high dimensions the rate rises only through the fine window, so the curve is narrower and the loss larger. The per-gap onset needs each class's own fine window, which the law gives within 5% (B4).

### Class-blind smoothing

In one dimension the leak of A5 is a count. Each point next to a level-j boundary sends Φ(−κ) of its mass across, whatever the separation. In a tree of 2^K points, 2^j of them border a level-j boundary, so the leak across that level is 2^(j−K) Φ(−κ). Over all coarse levels it is (1 − 2^(1−K)) Φ(−κ). Class-aware smoothing removes it. The team's rule of smoothing between the two nearest images leaks only through cross-class nearest pairs, which is the 0.44 law above.

## A4 and T8. With noise below the onset at κ = 0.5, interpolation rises from 0.28 to 0.42 and the upper edge of the onset range disappears up to 3a

Script `plan_toy_sde.py`. Outputs `out/plan_toy_sde.json` and `out/plan_toy_sde.log`. Four points, exact score above the onset, S-PL inside pairs below it. I ran the probability-flow ODE and the reverse SDE from the same onset states, with 4,000 trajectories, 1,000 steps and 24 onsets. A/a = 50, copy tolerance 0.05a.

| κ | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|
| Best I, ODE | 0.370 | 0.277 | 0.153 | 0.021 |
| Best I, SDE | 0.558 | 0.419 | 0.191 | 0.018 |
| I at onset 1.76a, ODE | 0.20 | 0.05 | 0.00 | 0.00 |
| I at onset 1.76a, SDE | 0.55 | 0.41 | 0.16 | 0.02 |
| Share with depth 0.25 or more, ODE | 0.165 | 0.100 | 0.076 | 0.009 |
| Share with depth 0.25 or more, SDE | 0.207 | 0.139 | 0.052 | 0.006 |

Under the ODE the fate of a particle is fixed at the onset. Under the SDE it is not. A particle in a core keeps receiving noise and can cross into the ramp at any later level. So the SDE needs no upper limit on the onset. Above r₀ = a/κ the ODE interpolates nothing and the SDE keeps its plateau. The lower edge stays. Coarse damage stays at zero for smoothing inside pairs and for the team's nearest-two rule.

The extra interpolants are shallow. The deep share moves by 0.04 at most.

The mechanism has a closed form near a training point. Write v = (x − y)/σ and τ = ln(1/σ). In the core v is an Ornstein-Uhlenbeck process, dv = −v dτ + √2 dB. In the ramp the drift is v + 2κ. So v = −2κ is an unstable point, and a particle that passes it stays in the ramp for good. The barrier height is κ². The escape rate for a high barrier is e^(−κ²)/2π per unit of τ. Past the barrier, q − 2κσ is a martingale, where q is the distance to the point. So a particle that escapes at level σ ends at a depth of order σ.

This predicts that the SDE interpolation rate falls by the escape rate for each factor e in the copy tolerance.

| κ | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|
| I at tolerance 0.05a, SDE | 0.558 | 0.419 | 0.191 | 0.018 |
| I at tolerance 0.2a, SDE | 0.372 | 0.272 | 0.116 | 0.011 |
| Measured fall per factor e | 0.134 | 0.106 | 0.054 | 0.005 |
| e^(−κ²)/2π | 0.150 | 0.124 | 0.059 | 0.003 |
| Predicted fall, Proposition 11 | 0.130 | 0.107 | 0.052 | 0.003 |

A simpler formula that keeps only the particles in the ramp at the onset gives 0.25 at κ = 0.25, less than half the measured rate. The return flow from the cores carries the result.

Proposition 11 of `THEORY_extension.md` computes the escape rate of this diffusion, the principal eigenvalue of its generator. With the core emptying at that rate it predicts the measured fall within 0.004 at all four κ. At κ ≤ 0.5 the escape rate is 1.3 to 1.6 times the Kramers formula, which only holds for a high barrier.

## D1. A trained network interpolates 34% with no onset to set, at coarse damage 0.18, and has left the exact score by 0.78a

Script `plan_d1.py`. Outputs `out/plan_d1.json` and `out/plan_d1.log`. Four points with A/a = 5 and 10. For each of 48 noise levels I trained a two-layer ReLU network of width 256 on the denoising loss, with 6 values of weight decay. I read the network's core width from its slope at the middle of a gap, κ_eff = |slope|·h / (1 + |slope|·σ). The exact score has κ_eff = h/σ − σ/h, which grows without limit as σ falls.

A/a = 5, the network used at every noise level.

| Weight decay | 0 | 1e-4 | 1e-3 | 1e-2 |
|---|---|---|---|---|
| Level where it leaves the exact score, fine gap (a) | 0.78 | 0.78 | 0.78 | 0.78 |
| Same for the central gap, as a share of its half-width | 0.27 | 0.31 | 0.92 | 0.92 |
| κ_eff at low noise, fine gap | 0.56 | 0.52 | 0.32 | 0.00 |
| I | 0.338 | 0.345 | 0.442 | 0.566 |
| Copies | 0.407 | 0.397 | 0.248 | 0.050 |
| L | 0.179 | 0.173 | 0.181 | 0.226 |

The network is the exact score above 0.78a and a smoother below it. That level is 0.72 of the fine window. It does not move with weight decay. Weight decay lowers the core width below that level and moves copies into interpolants. Values up to 1e-5 change nothing.

I then ran the switched sampler with the exact score above the onset and the network below.

| Onset (a) | 0.06 | 0.12 | 0.22 | 0.42 | 0.78 | 1.06 | 1.98 | 3.70 |
|---|---|---|---|---|---|---|---|---|
| I, no weight decay | 0.174 | 0.249 | 0.281 | 0.298 | 0.332 | 0.342 | 0.339 | 0.343 |
| I, weight decay 1e-2 | 0.220 | 0.344 | 0.429 | 0.496 | 0.559 | 0.584 | 0.597 | 0.581 |
| L, no weight decay | 0.102 | 0.155 | 0.175 | 0.181 | 0.180 | 0.177 | 0.179 | 0.181 |

I rises with the onset and is flat from the fine window up. An onset above the window changes nothing, because the network already equals the exact score there. An onset below it removes interpolation. The learned smoother has no upper edge. S-PL from the start copies 99.5%, and the network from the start interpolates 34 to 57%.

The network is class-blind. It smooths the central gap as well, and L sits near 0.18 at every onset above 0.2a. The four-point formula for class-blind S-PL gives 0.12 with the network's own two numbers for the central gap, an onset of 1.07a and κ = 0.68.

At A/a = 10 the same width gives κ_eff = 0.08 and I = 0.54 with no weight decay. A wider data range at fixed capacity smooths more.

## D2. A regularised U-Net below a memorising one ends near copies from 0.24 fine windows up, and damages at least 11% of samples at every onset

Script `fmnist_net.py` (train, switch). Table script `d2_table.py`, output `out/d2_table.json`. Runs `out/fmnist_net_switch_d2.json` and `out/fmnist_net_switch_d2x.json`, with per-sample outputs in `out/fmnist_net_switch_{d2,d2x}_outputs.npz`. Damage split from `d3_split.py d2 100` and `d3_split.py d2x 100`. Each net alone from `mem_check.py --n 512 --steps 24`, outputs `out/mem_check_mem_final.jsonl` and `out/mem_check_reg.jsonl`.

I trained two U-Nets on 100 images per class of the base class set. The memorising net has no dropout and trains 12,000 steps, to loss 0.041 (D5). The regularised net has dropout 0.2 and weight decay 0.05 and trains 1,500 steps, to loss 0.20. D2 runs the memorising net above the onset and the regularised net below. D2x runs the exact score above and the regularised net below. Starts, noise and metrics are those of D3, with 400 trajectories. The fine window of this set is 3.18.

| Onset / fine window | 0.15 | 0.24 | 0.39 | 0.62 | 1.00 | 2.60 | Regularised net throughout |
|---|---|---|---|---|---|---|---|
| L, memorising net above | 0.188 | 0.230 | 0.303 | 0.350 | 0.410 | 0.507 | 0.562 |
| L, exact score above | 0.115 | 0.165 | 0.235 | 0.335 | 0.435 | 0.525 | 0.562 |
| Near copies, memorising net above | 0.028 | 0 | 0 | 0 | 0 | 0 | 0 |
| Near copies, exact score above | 0.168 | 0.030 | 0.005 | 0 | 0 | 0 | 0 |
| Same nearest image as the exact completion, exact score above | 1.00 | 1.00 | 0.97 | 0.70 | 0.38 | 0.19 | 0.17 |

| Sampler alone | Copies, ratio < 0.025 | Near copies, ratio < 1/3 | Copy ratio, median |
|---|---|---|---|
| Exact score | 1.00 | 1.00 | < 0.025 |
| Memorising U-Net | 0 | 0.80 | 0.14 |
| Regularised U-Net | 0 | 0 | 0.99 |

No output of either switched run is a copy at ratio 0.025, so I = 1 − L.

No onset meets L ≤ 0.1, so D2 has no best onset. The damage comes from the regularised net. With the exact score above it, L is 0.115 at the lowest onset. The memorising net above adds 0.073 there. From 0.6 fine windows up the two runs agree within 0.025. At the lowest onset of D2x, 0.038 of outputs change class and 0.078 lose confidence. The general U-Net of D3 saw 6,000 images per class and has L = 0.059 at 0.17 fine windows.

The switch does end copying. The memorising net alone makes near copies in 80% of samples. With the regularised net below an onset of 0.24 fine windows or more, none of 400 outputs is a near copy. Their median copy ratio runs from 0.72 at that onset to 0.98 with the regularised net throughout.

The fine window still shows. In D2x the share that keeps the exact completion's nearest image falls through one half at 0.83 fine windows. In D3 it falls through one half at 0.78.

### Validity of the D2 outputs

Script `fmnist_validity.py --source fmnist_net_switch --tag {d2,d2x} --n_ref 100`, on the CPU. Outputs `out/fmnist_validity_d2.json` and `out/fmnist_validity_d2x.json`. Same detector as C9. Both nets saw only the 400 reference images, so the yardstick images are held out. Real held-out images pass 0.90.

| Onset / fine window | 0.15 | 0.24 | 0.39 | 0.62 | 1.00 | 2.60 | Regularised net throughout |
|---|---|---|---|---|---|---|---|
| Interpolants that pass, memorising net above | 0.39 | 0.40 | 0.47 | 0.56 | 0.56 | 0.57 | 0.59 |
| Interpolants that pass, exact score above | 0.69 | 0.67 | 0.66 | 0.62 | 0.56 | 0.56 | 0.59 |
| High-frequency energy, memorising net above | 0.87 | 0.89 | 0.94 | 0.96 | 0.96 | 0.97 | 1.01 |
| High-frequency energy, exact score above | 1.02 | 1.02 | 1.01 | 0.99 | 0.96 | 0.94 | 1.01 |
| Outputs that are interpolants and pass, memorising net above | 0.31 | 0.31 | 0.33 | 0.36 | 0.33 | 0.28 | 0.26 |
| Outputs that are interpolants and pass, exact score above | 0.61 | 0.56 | 0.50 | 0.41 | 0.32 | 0.27 | 0.26 |

With the exact score above, 0.61 of outputs are interpolants that pass, at the lowest onset. S-PL's best is 0.23 (C9). The D3 U-Net's is 0.77. With the memorising net above, the low-onset outputs keep 0.87 of the high-frequency energy and pass 0.39. Their best share is 0.36, at 0.62 fine windows. The exact score is the better upper half on fidelity and on realism.

## D3. A trained U-Net below the onset lifts the best I under the damage limit from 0.70 to 0.99, and from 0.41 to 0.91 without near copies

Script `fmnist_net.py` (train, switch). Outputs `out/fmnist_net_switch_d3.json` and `out/fmnist_net_switch_d3_outputs.npz`. Low-onset grid `fmnist_net.py switch --above exact --below gen --tag d3lo --r0_min 0.003 --r0_max 0.35 --n_r0 8`, output `out/fmnist_net_switch_d3lo.json`. Tables from `phase3_table.py`, `d3_split.py` and `d3_near.py`, outputs `out/phase3_table.json`, `out/d3_split_d3.json` and `out/d3_near.json`.

I trained the team's U-Net (4.45M parameters, their recipe) on all 24,000 images of the base class set for 6,000 steps, loss 0.18. The exact score runs above the onset and the U-Net below. The starts, noise, onsets and metrics are those of C2.

| Onset | 0.35 | 0.60 | 0.78 | 1.32 | 1.72 | 2.24 | 3.80 | 8.40 | U-Net throughout |
|---|---|---|---|---|---|---|---|---|---|
| Onset / fine window | 0.17 | 0.29 | 0.37 | 0.63 | 0.82 | 1.07 | 1.81 | 4.00 | |
| I | 0.941 | 0.916 | 0.895 | 0.838 | 0.809 | 0.770 | 0.688 | 0.617 | 0.572 |
| L | 0.059 | 0.084 | 0.105 | 0.162 | 0.191 | 0.230 | 0.312 | 0.383 | 0.428 |
| Copy ratio, median | 0.46 | 0.62 | 0.70 | 0.85 | 0.93 | 1.00 | 1.01 | 1.02 | 1.03 |
| Near copies, ratio < 1/3 | 0.094 | 0.008 | 0.002 | 0.002 | 0 | 0 | 0 | 0 | 0 |
| Same nearest image as the exact completion | 1.00 | 0.99 | 0.96 | 0.69 | 0.46 | 0.27 | 0.12 | 0.09 | 0.08 |

The low-onset grid runs the same starts and noise below 0.17 fine windows.

| Onset | 0.003 | 0.006 | 0.012 | 0.023 | 0.046 | 0.090 | 0.177 | 0.350 |
|---|---|---|---|---|---|---|---|---|
| Onset / fine window | 0.001 | 0.003 | 0.006 | 0.011 | 0.022 | 0.043 | 0.084 | 0.167 |
| I | 0.021 | 0.359 | 0.855 | 0.990 | 0.990 | 0.986 | 0.975 | 0.943 |
| L | 0.004 | 0.004 | 0.004 | 0.010 | 0.010 | 0.014 | 0.025 | 0.057 |
| Copies, ratio < 0.025 | 0.975 | 0.637 | 0.141 | 0 | 0 | 0 | 0 | 0 |
| Near copies, ratio < 1/3 | 1.000 | 0.998 | 0.998 | 0.998 | 0.996 | 0.984 | 0.678 | 0.102 |
| Copy ratio, median | 0.013 | 0.022 | 0.035 | 0.059 | 0.104 | 0.177 | 0.295 | 0.459 |

Copying starts below 0.011 fine windows. From there up the U-Net copies no training image. The exact score alone copies all of them.

I peaks at 0.990 between 0.011 and 0.022 fine windows, with L = 0.010. Nearly all of those outputs are near copies of the image the exact sampler picked. Near copies fall to 0.68 at 0.084 fine windows, 0.094 at 0.17 and 0.008 at 0.29.

| Smoother below the onset | I peak (fine windows) | L reaches 0.1 (fine windows) | Best I with L ≤ 0.1 | Best interpolants past near-copy distance with L ≤ 0.1 | Onset of that best (fine windows) |
|---|---|---|---|---|---|
| U-Net | 0.011 to 0.022 | 0.35 | 0.99 | 0.91 | 0.29 |
| S-PL, κ = 0.5 | 1.10 | 1.00 | 0.70 | 0.41 | 0.89 |
| S-PL, κ = 1 | 1.09 | 1.09 | 0.54 | 0.32 | 0.89 |

Without near copies the U-Net has a best onset inside the grid. Below it outputs stay near copies. Above it damage grows. It sits at 0.29 fine windows, a third of S-PL's. The held-out net of D3v puts it at 0.28, with 0.89.

Up to onset 1.0 the U-Net's nearest image is the exact completion in at least 89% of trajectories. There I split L against the classifier's view of that image. At onset 0.78 the output changes class in 0.049 and loses confidence in 0.062. The two parts add up to L within 0.006.

The fine window still shows. Below it the output stays near the image the exact sampler would copy, at 0.46 to 0.93 of a pair gap. The share that keeps that image falls through one half at 0.78 fine windows. From the fine window up the output sits a full pair gap from its nearest image and keeps it in at most 27%.

### Validity of the U-Net outputs

Script `fmnist_validity.py --source fmnist_net_switch --tag d3 --n_ref 3000`, on the CPU. Output `out/fmnist_validity_d3.json`. Same detector and yardstick as C9. This U-Net saw all 6,000 images per class, so the yardstick images were in its training set. D3v repeats the run with a net that never saw them.

| Onset / fine window | 0.17 | 0.37 | 0.63 | 1.07 | 1.81 | 4.00 | U-Net throughout |
|---|---|---|---|---|---|---|---|
| Interpolants that pass | 0.82 | 0.79 | 0.77 | 0.77 | 0.74 | 0.75 | 0.78 |
| AUC of interpolants | 0.61 | 0.62 | 0.63 | 0.64 | 0.66 | 0.65 | 0.62 |
| High-frequency energy | 1.00 | 0.98 | 0.98 | 0.98 | 0.97 | 0.97 | 1.01 |
| Outputs that are interpolants and pass | 0.77 | 0.70 | 0.64 | 0.59 | 0.51 | 0.46 | 0.45 |

Real images pass 0.90. S-PL interpolants pass 0.17 at their I peak, and the best share of outputs that are interpolants and pass is 0.23 (C9). The U-Net reaches 0.77. Its outputs are as sharp as real images, where deep S-PL blends keep 0.66 of the high-frequency energy. The detector was trained on pixel blends, and the U-Net does not make pixel blends.

### Held-out U-Net. With the yardstick unseen, 0.75 of outputs are interpolants that pass

Scripts `fmnist_net.py train --name gen3k --n_per_class 3000`, `fmnist_net.py switch --above exact --below gen3k --n_per_class 3000 --tag d3v` and `fmnist_validity.py --source fmnist_net_switch --tag d3v --n_ref 3000`. Outputs `out/fmnist_net_switch_d3v.json` and `out/fmnist_validity_d3v.json`.

For D3v I trained the same U-Net on the 3,000 reference images per class only. The detector and yardstick use the other 3,000. I stopped it at 6,000 steps, loss 0.181, where the general net had 0.182. The exact score above the onset uses the same 3,000 per class. The fine window of this set is 2.19.

| Onset / fine window | 0.17 | 0.36 | 0.60 | 0.99 | 1.64 | 3.50 | U-Net throughout |
|---|---|---|---|---|---|---|---|
| I | 0.928 | 0.887 | 0.855 | 0.785 | 0.732 | 0.654 | 0.609 |
| Same nearest image as the exact completion | 1.00 | 0.98 | 0.76 | 0.33 | 0.17 | 0.10 | 0.09 |
| Interpolants that pass | 0.80 | 0.79 | 0.78 | 0.76 | 0.75 | 0.75 | 0.80 |
| AUC of interpolants | 0.58 | 0.61 | 0.63 | 0.65 | 0.64 | 0.63 | 0.58 |
| High-frequency energy | 0.99 | 0.98 | 0.98 | 0.98 | 0.99 | 0.99 | 1.02 |
| Distance to the nearest yardstick image | 1.02 | 1.02 | 1.03 | 1.04 | 1.06 | 1.06 | 1.08 |
| Outputs that are interpolants and pass | 0.75 | 0.70 | 0.67 | 0.59 | 0.55 | 0.49 | 0.49 |

No output is a copy at any onset. L reaches 0.1 at 0.30 fine windows, and the best I with L ≤ 0.1 is 0.928. The share that keeps the exact completion's nearest image falls through one half at 0.79 fine windows. D3 gives 0.35, 0.941 and 0.78.

Realism holds with the yardstick unseen. At the lowest onset 0.75 of outputs are interpolants that pass, against 0.77 in D3. The general net's low-onset outputs sat at 0.85 to 0.89 of the real-to-real distance from the nearest yardstick image, since the exact score above the onset held those images. Here they sit at 1.02 to 1.08, where real held-out images sit at 1.00.

## T7 and D4. The U-Net follows the exact gain within a factor 2 down to 1.05 fine windows and contracts along 86% to 100% of gaps below it, where S-PL stretches

Script `fmnist_net.py gain`, run on the CPU. Output `out/fmnist_net_gain_full_cpu.json`. Figure `out/fig7_learned.png`, third panel.

The gain is g = ê·J·ê, the slope of the denoiser along the unit gap direction ê. I probe it at the midpoint of a nearest same-class pair plus noise σ orthogonal to the gap, as in B5. There are 256 pairs, 12 noise levels and central differences. With full noise instead, the U-Net's gain moves by at most 0.01. The exact score's collapses, because the noise along the gap already decides the pair.

Three reference forms.

- S-PL in its ramp has g = 1 / (1 − κσ/h), so κ_eff = (h/σ)(1 − 1/g). The probe reads back κ = 0.50, 1.00 and 2.00 exactly while the gap is resolved.
- The exact score has g = h²/σ² for an isolated pair. I measure 95 at σ = 0.1h, against 103 from h²/σ² and from the exact posterior variance. The probe's central difference with step 0.05σ reads 8% low.
- Γ = ∫ (g − 1) dt/t from the lowest probe level, 0.15 to 0.17 fine windows, up to the fine window, with t = σ², measures the stretch of a deviation along the gap. The probability-flow ODE stretches it by e^(Γ/2) and the mean of the reverse SDE by e^Γ. It is infinite for the exact score, which collapses onto one image. For S-PL it is 2 ln(h / (h − κσ₀)) > 0, a finite stretch that leaves a blend.

| Noise / fine window | 0.17 | 0.33 | 0.64 | 0.90 | 1.26 | 1.76 | 2.46 |
|---|---|---|---|---|---|---|---|
| Exact score | 95.4 | 26.4 | 4.66 | 0.64 | 0.20 | 0.10 | 0.06 |
| S-PL, κ = 0.5 | 1.05 | 1.11 | 1.21 | 1.12 | 0.02 | 0.01 | 0.01 |
| U-Net | 0.80 | 0.55 | 0.32 | 0.23 | 0.15 | 0.09 | 0.06 |

The exact gain falls through 1 at 0.87 fine windows, as in B5. The U-Net's gain stays within a factor 2 of it from 1.05 fine windows up. That is the U-Net's own onset. D1's two-layer network left the exact score at 0.72 fine windows.

Below its onset the U-Net's gain is under 1 for 86% to 100% of pairs. It falls from 0.80 at 0.17 fine windows to 0.23 at 0.90. S-PL's gain is above 1 there. So the S-PL form gives no κ_eff for this network. Its Γ from 0.17 fine windows up to the fine window is −1.9. A gain below 1 pulls the trajectory toward the network's own estimate and away from both images, so nothing is copied from 0.011 fine windows up (D3).

T7 holds in part. The effective onset is well defined and sits at 0.72 to 1.37 fine windows, for the two-layer network and for the U-Net. The core width κ_eff describes the two-layer network (0 to 0.56) but not the U-Net. For the U-Net, Γ < 0 is the strength below the onset.

### The 100-images-per-class nets

Output `out/fmnist_net_gain_n100.json`, on the GPU. The GPU run of the general U-Net, `out/fmnist_net_gain_full.json`, repeats the CPU gains within 0.03%. Fine window 3.18 for the 100-per-class set and 2.10 for all images.

| Net | Onset (fine windows) | Gain at 0.15 fine windows | Gain = 1 (fine windows) | Γ |
|---|---|---|---|---|
| General U-Net, all images | 1.05 | 0.80 | none | −1.86 |
| Regularised U-Net, 100 per class | 1.37 | 0.85 | none | −1.97 |
| Memorising U-Net, 100 per class | 1.24 | 2.93 | 0.52 | +2.14 |

The regularised net contracts along the gap below its onset for 77% to 100% of pairs, as the general U-Net does. It copies nothing (D2). The memorising net stretches below 0.52 fine windows and makes near copies in 80% of samples. Its GPU gains repeat the CPU ladder at 12,000 steps within 0.01%. All three onsets sit at 1.05 to 1.37 fine windows. The sign of Γ separates the net that copies from the two that do not.

## D5 on the Mac. Training longer leaves the U-Net's onset at 1.3 fine windows and turns Γ up to the fine window from −0.66 to +2.14

Script `d5_ladder.py`, with `ladder_watch.sh` and `ladder_gain.sh`. Output `out/d5_ladder.json`. Table script `d5_table.py`. Figure `out/fig_d5_ladder.png` from `fig_d5_ladder.py`. Gains from `fmnist_net.py gain` on the CPU, in `out/fmnist_net_gain_ladder{step}.json`. Copy checks from `mem_check.py`, 64 samples with 18 steps.

This is the training-length knob of D5. The D2 memorising U-Net trains on 100 images per class with no dropout. I keep its checkpoint every 1,000 steps. For each one I measure two copy shares and the gain along nearest same-class gaps, with the D4 probe. The fine window of this set is 3.18.

| Step | Training loss | Copies, ratio < 0.025 | Near copies, ratio < 1/3 | Copy ratio, median | Onset (fine windows) | Gain = 1 (fine windows) | Gain at 0.15 fine windows | Γ |
|---|---|---|---|---|---|---|---|---|
| 3,000 | 0.086 | 0 | 0.02 | 0.68 | 1.28 | 0.31 | 1.57 | −0.66 |
| 4,000 | 0.068 | 0 | 0.17 | 0.61 | 1.32 | 0.37 | 1.91 | −0.05 |
| 5,000 | 0.058 | 0 | 0.34 | 0.48 | 1.32 | 0.41 | 2.11 | +0.38 |
| 6,000 | 0.054 | 0 | 0.36 | 0.42 | 1.29 | 0.45 | 2.31 | +0.86 |
| 7,000 | 0.050 | 0 | 0.52 | 0.33 | 1.26 | 0.47 | 2.41 | +1.09 |
| 8,000 | 0.047 | 0 | 0.66 | 0.23 | 1.28 | 0.48 | 2.47 | +1.24 |
| 9,000 | 0.045 | 0 | 0.72 | 0.18 | 1.24 | 0.49 | 2.63 | +1.53 |
| 10,000 | 0.043 | 0 | 0.73 | 0.19 | 1.26 | 0.50 | 2.77 | +1.75 |
| 11,000 | 0.043 | 0 | 0.72 | 0.16 | 1.26 | 0.51 | 2.90 | +2.01 |
| 12,000 | 0.041 | 0 | 0.75 | 0.17 | 1.24 | 0.52 | 2.93 | +2.14 |

The onset is where the net's gain leaves the exact gain by a factor 2. The exact gain is 93 at 0.15 fine windows and falls through 1 at 0.96.

The onset does not move with training. Training moves the strength below it. Above the gain = 1 point the net contracts along the gap, as the general U-Net of D4 does everywhere. Below it the net stretches, as S-PL does. That point climbs from 0.31 to 0.52 fine windows, toward the exact score's 0.96. Γ changes sign between 4,000 and 5,000 steps, while near copies rise from 0.17 to 0.34. Near copies hold at 0.72 to 0.75 after 9,000 steps. Γ keeps rising, from +1.53 to +2.14.

So a trained U-Net sits on one axis with S-PL and the exact score. The general U-Net has Γ = −1.9 and copies nothing. This net has Γ from −0.66 to +2.14. Its near copies grow with Γ up to 0.75. No sample is a copy at ratio 0.025. The exact score has Γ = ∞ and copies everything.

Proposition 12 of `THEORY_extension.md` explains why the onset holds still. At 0.15 fine windows the exact gain is 93, so the net has left it by a factor 31 or more at every checkpoint. The two gains can only part where the exact gain falls through the fine window. There the net's gain at 1.12 fine windows stays at 0.16 to 0.18 over all 10 checkpoints.

## D5 data size. From 300 images per class up the U-Net's onset stays at 1.05 to 1.12 fine windows, and only 100 per class make it stretch and near-copy 20%

Script `run_d5size.sh`, then `d5_size.py`. Output `out/d5_size.json`. Gains from `fmnist_net.py gain` on the GPU, in `out/fmnist_net_gain_size{100,300,1000,3000}.json` and `out/fmnist_net_gain_full.json`. Copy checks from `mem_check.py`, 512 samples with 24 steps, in `out/mem_check_{gen100,gen300,gen1000,gen3k,gen}.jsonl`.

This is the data-size knob of D5. I train the general U-Net recipe on 100, 300, 1,000, 3,000 and 6,000 images per class of the base class set. The recipe is dropout 0.1, no weight decay and 6,000 steps, with 4.45M parameters. The 3,000 and 6,000 nets are those of D3 and D4. Each net is probed on its own training set with the D4 probe.

| Images per class | 100 | 300 | 1,000 | 3,000 | 6,000 |
|---|---|---|---|---|---|
| Training loss | 0.089 | 0.157 | 0.178 | 0.181 | 0.182 |
| Fine window | 3.18 | 2.88 | 2.44 | 2.19 | 2.10 |
| Onset | 4.22 | 3.12 | 2.74 | 2.33 | 2.21 |
| Onset (fine windows) | 1.33 | 1.08 | 1.12 | 1.06 | 1.05 |
| Exact gain = 1 (fine windows) | 0.96 | 0.86 | 0.87 | 0.88 | 0.87 |
| Gain at 0.15 to 0.17 fine windows | 2.20 | 1.00 | 0.83 | 0.80 | 0.80 |
| Gain = 1 (fine windows) | 0.40 | 0.15 | none | none | none |
| Γ | +0.45 | −1.67 | −1.85 | −1.82 | −1.86 |
| Copies, ratio < 0.025 | 0 | 0 | 0 | 0 | 0 |
| Near copies, ratio < 1/3 | 0.20 | 0 | 0 | 0 | 0 |
| Copy ratio, median | 0.55 | 0.90 | 1.01 | 1.04 | 1.03 |

The onset follows the fine window. Over the five sizes log onset against log fine window has slope 1.42 and correlation 0.974. From 300 up the onset sits at 1.05 to 1.12 fine windows, with slope 1.10. At 100 it sits at 1.33.

The exact gain falls through 1 at 0.86 to 0.96 fine windows at every size. That repeats B5's constant over a factor 60 in data.

The same recipe memorises only at 100 per class. There the loss falls to 0.089, the gain stays above 1 below 0.40 fine windows and Γ = +0.45. 20% of samples are near copies and none is a copy. From 300 up Γ = −1.67 to −1.86 and the median gain is at most 1.00 at every level below the onset. From 1,000 up 82% to 100% of pairs contract there, as in D4. At 300 half the pairs still stretch at 0.15 fine windows. No sample is a near copy, and the median copy ratio is 0.90 to 1.04. From 1,000 up the net's gain at each probe level is the same within 0.04.

At 100 per class three recipes now span Γ. The regularised net of D2 has −1.97, this net +0.45 and the memorising net at 12,000 steps +2.14. Their onsets are 1.37, 1.33 and 1.24. So at 100 per class the onset in fine windows is set by the data and not by the recipe.

Copying follows Γ across both D5 knobs. Over the 10 ladder checkpoints and the 5 data sizes, the median copy ratio falls with Γ with Spearman correlation −0.98, and the near-copy share rises with it at +0.98. Every net with Γ below −1.6 makes no near copy. Γ does not set the share alone. At Γ = +0.45 this net makes 0.20 near copies, where the ladder makes 0.34 and 0.36 at Γ = +0.38 and +0.86.

Proposition 12 of `THEORY_extension.md` explains the onset. At the probe the exact gain is at least (h/r)² times the pair's posterior mass. It falls from 93 to 1 between 0.15 and 0.9 fine windows, as competitors take the pair's mass. A net's gain stays between 0.01 and 3. At 0.8 to 0.9 fine windows every net here sits below the exact gain by a factor 2.8 or more, and above its onset the two agree within a factor 1.8. So the net leaves the exact score during the last part of that fall. With K read from each fine window, the model puts the five onsets at 0.90 to 1.07 fine windows. It matches from 300 up within 0.16 and sits 0.28 low at 100 per class. On the training sets themselves the model's shortfall is the spread along the gap of images off the pair's bisector, which the model lacks. At 100 per class the pair also keeps 0.14 of the posterior mass at 1.12 fine windows, against 0.02 to 0.06 on larger sets, and that sets the jump. Over the 10 ladder checkpoints it puts them at 0.98 to 1.08 while the gain at 0.15 fine windows rises from 1.57 to 2.93.

## F1 and F2. One Gaussian per class gives the regularised U-Net's gain within 12% up to 2.2 fine windows and the I and L of its tail within 0.06, and on the main grids trails the general U-Net's I by 0.03 to 0.19

Scripts `wiener_gain.py`, `fmnist_wiener.py`, `wiener_tail_table.py` and `f4_near.py`. Outputs `out/wiener_gain.json`, `out/fmnist_net_switch_w_{n100,n300,n1000,n3000,full,fulllo}.json`, `out/wiener_tail_table.json` and `out/f4_near.json`.

F1 fits one Gaussian to each class of the training set and probes it with the D4 probe. Its tables are in Proposition 13 of `THEORY_extension.md`. Its gain sits within 12% of the regularised U-Net's from 0.15 to 2.19 fine windows. Its Γ is −2.07 to −2.23 at the five data sizes. With the exact gain above it, it puts the onset within 0.08 fine windows of the general U-Net at every size.

F2 runs it as the tail below the onset, with the starts, noise and onsets of D2x, F4, D3v and D3. So each output pairs with a U-Net output.

| Images per class | 100 | 300 | 1,000 | 3,000 | 6,000 | 6,000, low grid |
|---|---|---|---|---|---|---|
| Paired U-Net | Regularised (D2x) | General (F4) | General (F4) | General (D3v) | General (D3) | General (D3 low grid) |
| Onsets | 16 | 16 | 16 | 16 | 16 | 8 |
| Largest gap in I | 0.06 | 0.19 | 0.13 | 0.15 | 0.15 | 0.12 |
| Smallest gap in I | 0.01 | 0.12 | 0.04 | 0.05 | 0.03 | 0.00 |
| Largest gap in median copy ratio | 0.12 | 0.25 | 0.20 | 0.21 | 0.24 | 0.19 |

At 100 per class the Gaussian tail gives the regularised U-Net's I and L within 0.06. Neither reaches L ≤ 0.1. Paired with the general nets on their main grids, from 300 per class up, the Gaussian tail interpolates less at all 16 onsets and never reaches L ≤ 0.1. The nets reach it at 0.19 to 0.29 fine windows and below. On the low grid it copies as the net does. Its I peaks at 0.988 at 0.011 fine windows with 0.998 near copies, against 0.990 and 0.998. Formula (iii) of Proposition 13 gives its median copy ratio within 5% from 0.001 to 0.17 fine windows.

## F3. At 100 and 300 images per class the mixture ladder turns from contracting to stretching between split shares 0.50 and 0.64, and 64 modes per class give the general U-Net's I within 0.03 up to 1.4 fine windows

Scripts `mixture_ladder.py`, `split_gain.py`, `mode_count.py` and `fmnist_wiener.py --components M`. Outputs `out/mixture_ladder.json`, `out/split_gain.json`, `out/mode_count.json` and `out/fmnist_net_switch_w_fullM{16,64}.json`.

F3 splits each class into M k-means components and fits a Gaussian to each. M = 1 is F1. M = images per class is the exact score. The probe is that of D4, on each net's own training set.

| Images per class | 100 | 300 | 1,000 | 3,000 | 6,000 |
|---|---|---|---|---|---|
| Γ, one Gaussian per class | −2.07 | −2.23 | −2.20 | −2.15 | −2.15 |
| Largest M with Γ < 0 | 50 | 96 | 256 | 256 | 1,024 |
| Split share there | 0.51 | 0.50 | 0.49 | 0.47 | 0.52 |
| Γ there | −0.42 | −0.69 | −0.79 | −1.22 | −0.92 |
| Smallest M with Γ > 0 | 60 | 150 | | | |
| Split share there | 0.58 | 0.64 | | | |
| Γ there | +0.65 | +1.45 | | | |
| M_eff of the general U-Net | 50.1 | 6.1 | 12.5 | 43.9 | 57.1 |
| Γ of the general U-Net | +0.45 | −1.67 | −1.85 | −1.82 | −1.86 |

The split share is the share of nearest same-class pairs whose two images fall in different components. Γ changes sign between a split share of 0.51 and 0.58 at 100 per class, and between 0.50 and 0.64 at 300. From 1,000 per class up no ladder M reaches a split share above 0.52, and Γ stays negative. Corollary 14.1 of `THEORY_extension.md` derives the threshold. Pairs inside one component stretch in at most 4% of cases, and p + u stays at most 0.99, so the median gain needs more than half of the pairs split.

M_eff is the M at which a net's gain matches the ladder's below 1.3 fine windows. The table for every net at 100 per class is in `THEORY_extension.md`. Every net with Γ > 0 matches the ladder between 50 and 60 components per class, the step in which the ladder's Γ changes sign. Every net with Γ < 0 matches it at a split share of 0.02 to 0.39. At 6,000 per class M = 64 matches the general U-Net's gain with ratio 0.99, Γ −1.88 against −1.86 and onset 1.05 against 1.05.

The tails on the full set pair with D3.

| Onset / fine window | 0.17 | 0.29 | 0.48 | 1.07 | 1.81 | 4.00 |
|---|---|---|---|---|---|---|
| I, one Gaussian per class | 0.826 | 0.779 | 0.713 | 0.617 | 0.580 | 0.557 |
| I, 16 per class | 0.891 | 0.834 | 0.779 | 0.682 | 0.654 | 0.652 |
| I, 64 per class | 0.924 | 0.887 | 0.852 | 0.764 | 0.723 | 0.701 |
| I, general U-Net | 0.941 | 0.916 | 0.865 | 0.770 | 0.688 | 0.617 |
| Near copies, one Gaussian per class | 0.004 | 0 | 0 | 0 | 0 | 0 |
| Near copies, 16 per class | 0.057 | 0.004 | 0 | 0 | 0 | 0 |
| Near copies, 64 per class | 0.295 | 0.064 | 0.004 | 0 | 0 | 0 |
| Near copies, general U-Net | 0.094 | 0.008 | 0.002 | 0 | 0 | 0 |
| Copy ratio, median, 64 per class | 0.41 | 0.57 | 0.74 | 0.95 | 1.00 | 1.01 |
| Copy ratio, median, general U-Net | 0.46 | 0.62 | 0.78 | 1.00 | 1.01 | 1.02 |

I rises with M at every onset. At 64 per class it sits within 0.03 of the U-Net's up to 1.39 fine windows, and the median copy ratio within 0.06 at all 16 onsets. Above 1.8 fine windows the mixture keeps I at 0.70 to 0.72 while the U-Net falls to 0.59. Near copies at the lowest onset rise from 0.004 to 0.295 with M, and the U-Net's 0.094 sits between 16 and 64. Proposition 15 of `THEORY_extension.md` gives these near copies from the rank of the modes within 0.02, at 256 components too, 0.76 against 0.74. With L ≤ 0.1 the 64-component tail gives 0.775 interpolants past near-copy distance at 0.22 fine windows, against the U-Net's 0.91 at 0.29.

F3b runs the same tails at 100 per class with 1 to 80 components per class, paired with D2x. Outputs `out/fmnist_net_switch_w_n100M{5,20,40,50,60,70,80}.json`.

| Components per class | 1 | 5 | 20 | 40 | 50 | 60 | 80 |
|---|---|---|---|---|---|---|---|
| Γ of the mixture | −2.07 | −1.53 | −0.91 | −0.55 | −0.42 | +0.65 | +44.65 |
| Copies at 0.15 fine windows | 0 | 0.003 | 0.06 | 0.29 | 0.41 | 0.52 | 0.76 |
| Near copies at 0.39 fine windows | 0.003 | 0.11 | 0.67 | 0.88 | 0.94 | 0.97 | 1.00 |
| Best I with L ≤ 0.1 | | 0.93 | 0.91 | 0.74 | 0.67 | 0.57 | 0.32 |

Copies at ratio 0.025 appear from 20 components per class and reach 0.41 at 50, where Γ is still negative. So in a mixture tail copying starts before stretching does. As copies replace interpolants the best I with L ≤ 0.1 falls from 0.93 to 0.32. Proposition 15 of `THEORY_extension.md` gives these near copies from the rank of the modes within 0.09. The U-Net on 100 per class matches the ladder at 50 components, and makes no copy at ratio 0.025.

## F4. With L ≤ 0.1 the U-Net tail trained on 100 images per class leaves 0.21 of samples as interpolants past near-copy distance, against 0.69 to 0.91 from 300 per class up

Script `fmnist_net.py switch` with each D5 net below the onset, then `f4_near.py`. Outputs `out/fmnist_net_switch_d3n{100,300,1000}.json` and `out/f4_near.json`. The starts, noise and onsets are those of D3 on each training set. The grid starts at 0.15 to 0.17 fine windows.

| Images per class | 100 | 300 | 1,000 | 6,000 |
|---|---|---|---|---|
| Γ of the U-Net | +0.45 | −1.67 | −1.85 | −1.86 |
| M_eff per class | 50.1 | 6.1 | 12.5 | 57.1 |
| Images per mode at M_eff | 2.0 | 49 | 80 | 105 |
| Near copies at the lowest onset | 1.00 | 0.39 | 0.14 | 0.09 |
| Median copy ratio there | 0.15 | 0.35 | 0.43 | 0.46 |
| First onset with L > 0.1 (fine windows) | 0.62 | 0.25 | 0.26 | 0.37 |
| Best interpolants past near-copy distance with L ≤ 0.1 | 0.21 | 0.69 | 0.84 | 0.91 |
| Its onset (fine windows) | 0.49 | 0.19 | 0.21 | 0.29 |

The stretching net keeps L ≤ 0.1 up to 0.49 fine windows. Its near copies stay above 0.90 up to 0.39 fine windows and are 0.765 at 0.49. At their lowest onsets the three contracting nets already make 0.56 to 0.85 interpolants past near-copy distance, against 0 for the stretching net.

Near copies at the lowest onset fall from 1.00 to 0.39, 0.14 and 0.09 as images per mode rise from 2 to 49, 80 and 105. Proposition 15 of `THEORY_extension.md` gives this order for the three contracting nets from the rank of their modes alone. With M_eff modes it puts their median copy ratio within 0.04 up to 0.31 to 0.37 fine windows.

## F5. Weight decay 3 lowers the 100-per-class U-Net's Γ up to the fine window from +0.45 to −1.00 and raises its best far interpolants with L ≤ 0.1 from 0.21 to 0.59

Scripts `run_d5wd.sh`, then `d5_wd.py`, `mode_count.py`, `f4_near.py`, `rank_copy.py` and `jac_tail.py`. Outputs `out/d5_wd.json`, `out/fmnist_net_gain_wd100.json`, `out/mem_check_gen100wd{03,1,3}.jsonl`, `out/mode_count.json`, `out/f4_near.json`, `out/rank_copy.json` and `out/jac_tail.json`. Switched runs from `run_ext.sh`, in `out/fmnist_net_switch_d3wd{03,1,3}.json`.

This is the weight-decay knob of D5. I train the general recipe on 100 images per class with AdamW weight decay 0.3, 1 and 3. The recipe is otherwise unchanged, with dropout 0.1 and 6,000 steps. The net with weight decay 0 is the one of D5 data size. Each net is probed on its own training set with the D4 probe, copy-checked on 512 samples and run below the onset on the D3 grid.

| Weight decay | 0 | 0.3 | 1 | 3 |
|---|---|---|---|---|
| Training loss | 0.089 | 0.091 | 0.104 | 0.158 |
| Onset (fine windows) | 1.33 | 1.27 | 1.25 | 1.22 |
| Proposition 12 model onset (fine windows) | 1.05 | 1.02 | 1.02 | 1.04 |
| Gain at 0.15 fine windows | 2.20 | 2.18 | 2.00 | 1.33 |
| Gain at 1.12 fine windows | 0.16 | 0.17 | 0.18 | 0.17 |
| Gain = 1 (fine windows) | 0.40 | 0.42 | 0.39 | 0.27 |
| Γ | +0.45 | +0.54 | +0.25 | −1.00 |
| M_eff per class | 50.1 | 50.9 | 44.6 | 7.0 |
| Near copies, whole samples | 0.20 | 0.21 | 0.13 | 0.004 |
| Median copy ratio, whole samples | 0.55 | 0.56 | 0.61 | 0.79 |
| tr J at 0.03 fine windows | 75 | 72 | 84 | 163 |
| Near copies at the lowest onset, switched run | 1.00 | 1.00 | 1.00 | 0.75 |
| Median copy ratio there | 0.15 | 0.15 | 0.18 | 0.28 |
| First onset with L > 0.1 (fine windows) | 0.62 | 0.62 | 0.62 | 0.39 |
| Best I with L ≤ 0.1 | 0.948 | 0.948 | 0.940 | 0.925 |
| Best far interpolants with L ≤ 0.1 | 0.21 | 0.20 | 0.30 | 0.59 |
| Its onset (fine windows) | 0.49 | 0.49 | 0.49 | 0.31 |

No sample is a copy at ratio 0.025 at any weight decay.

Weight decay does not move the onset. It stays at 1.22 to 1.33 fine windows, and the gain at 1.12 fine windows stays at 0.16 to 0.18, as over the 10 ladder checkpoints. Proposition 12 puts the four onsets at 1.02 to 1.05 fine windows. So weight decay, like training length, moves only the strength below the onset.

Γ changes sign between weight decay 1 and 3. Up to 1 the net still stretches, with Γ = +0.25 to +0.54 and a gain = 1 point at 0.39 to 0.42 fine windows. At 3 the gain at 0.15 fine windows falls from 2.20 to 1.33 and the gain = 1 point drops to 0.27. Γ turns to −1.00 and near copies of whole samples fall from 0.20 to 0.004. The training loss rises from 0.089 to 0.158, the loss of the 300-per-class net. M_eff falls from 50 modes per class to 7, with 14 images per mode. Over the 18 nets of the three D5 knobs the median copy ratio of whole samples falls with Γ at Spearman −0.98, and the near-copy share rises with it at +0.98.

Weight decay 0.3 changes nothing below the onset. Its switched run matches the net without weight decay within 0.02 in I and in median copy ratio at every onset. Weight decay 3 changes the switched run. Near copies at the lowest onset fall from 1.00 to 0.75 and the median copy ratio there rises from 0.15 to 0.28. L passes 0.1 at 0.39 fine windows instead of 0.62. The best I with L ≤ 0.1 drops from 0.948 to 0.925. The best far interpolants rise from 0.21 to 0.59, most of the way to the 300-per-class net's 0.69.

Corollary 15.1 of `THEORY_extension.md` gives this change from the Jacobian alone. At 0.03 fine windows tr J rises from 75 to 163. At 0.15 fine windows the corollary puts the median copy ratio at 0.30, against 0.28 in the switched run. Proposition 15 with M_eff = 7 modes per class, of median rank 15, gives the switched run's median copy ratio within 0.02 from 0.31 to 0.79 fine windows.

## F6. A Gaussian tail matches the regularised U-Net's I and L but not its realism, with 0.23 of outputs passing against 0.61

Script `fmnist_validity.py --source fmnist_net_switch` on each tail, then `f6_validity.py`. Outputs `out/fmnist_validity_{d3n100,d3n300,d3n1000,w_n100,w_n3000}.json` and `out/f6_validity.json`. Same detector and held-out yardstick as C9. Real held-out images pass 0.90. All values are at the lowest onset, 0.15 to 0.17 fine windows.

| Tail below the onset | Images per class | Interpolants that pass | Outputs that are interpolants and pass | High-frequency energy | Distance to the nearest yardstick image |
|---|---|---|---|---|---|
| Regularised U-Net (D2x) | 100 | 0.69 | 0.61 | 1.02 | 1.02 |
| One Gaussian per class | 100 | 0.26 | 0.23 | 1.05 | 1.06 |
| General U-Net | 100 | 0.86 | 0.81 | 1.10 | 1.04 |
| General U-Net | 300 | 0.79 | 0.73 | 1.01 | 1.04 |
| General U-Net | 1,000 | 0.76 | 0.69 | 0.99 | 1.00 |
| General U-Net (D3v) | 3,000 | 0.80 | 0.75 | 0.99 | 1.02 |
| One Gaussian per class | 3,000 | 0.16 | 0.13 | 1.05 | 1.05 |
| General U-Net (D3) | 6,000 | 0.82 | 0.77 | 1.00 | 0.85 |

The Gaussian tail gives the regularised U-Net's I and L within 0.06 (F2), but its interpolants pass 0.26 against 0.69. With the onset its pass share falls to 0.12 at 0.49 fine windows, and its outputs move out to 1.21 of the real-to-real distance. At 3,000 per class it passes 0.16 against the U-Net's 0.80. So the per-class Gaussian matches the U-Net along the gaps and not in the image. The U-Nets pass 0.76 to 0.86 at every data size. The full-set net saw the yardstick images, which puts its outputs at 0.85.

## F7. Narrowing the 100-per-class U-Net to 2,792 parameters per image lowers Γ up to the fine window from +0.45 to −1.48 and raises its best far interpolants with L ≤ 0.1 from 0.21 to 0.71

Scripts `run_f7.sh` and `run_f7sw.sh`, then `f7_width.py`, `mode_count.py`, `f4_near.py`, `rank_copy.py` and `jac_tail.py`. Outputs `out/f7_width.json`, `out/fmnist_net_gain_ch100.json`, `out/mem_check_gen100c{32,48}.jsonl`, `out/mode_count.json`, `out/f4_near.json`, `out/rank_copy.json` and `out/jac_tail.json`. Switched runs in `out/fmnist_net_switch_d3c{32,48}.json`.

This is the capacity knob of D5. I train the general recipe on 100 images per class at widths (32, 64, 64) and (48, 96, 96). The recipe is otherwise unchanged, with dropout 0.1, no weight decay and 6,000 steps. The full-width net is the one of D5 data size. Each net is probed, copy-checked and run below the onset as in F5.

| Width | (32, 64, 64) | (48, 96, 96) | (64, 128, 128) |
|---|---|---|---|
| Parameters (M) | 1.12 | 2.51 | 4.45 |
| Parameters per image | 2,792 | 6,270 | 11,132 |
| Training loss | 0.160 | 0.109 | 0.089 |
| Onset (fine windows) | 1.40 | 1.36 | 1.33 |
| Proposition 12 model onset (fine windows) | 1.13 | 1.09 | 1.05 |
| Gain at 0.15 fine windows | 1.13 | 1.75 | 2.20 |
| Gain at 1.12 fine windows | 0.14 | 0.16 | 0.16 |
| Gain = 1 (fine windows) | 0.20 | 0.34 | 0.40 |
| Γ | −1.48 | −0.39 | +0.45 |
| M_eff per class | 3.2 | 15.6 | 50.1 |
| Near copies, whole samples | 0 | 0.05 | 0.20 |
| Median copy ratio, whole samples | 0.82 | 0.65 | 0.55 |
| tr J at 0.03 fine windows | 160 | 105 | 75 |
| Near copies at the lowest onset, switched run | 0.52 | 0.98 | 1.00 |
| Median copy ratio there | 0.33 | 0.20 | 0.15 |
| First onset with L > 0.1 (fine windows) | 0.31 | 0.49 | 0.62 |
| Best I with L ≤ 0.1 | 0.913 | 0.933 | 0.948 |
| Best far interpolants with L ≤ 0.1 | 0.71 | 0.28 | 0.21 |
| Its onset (fine windows) | 0.24 | 0.39 | 0.49 |

No sample is a copy at ratio 0.025 at any width.

Width does not move the onset. It stays at 1.33 to 1.40 fine windows, and the gain at 1.12 fine windows stays at 0.14 to 0.16. Proposition 12 puts the three onsets at 1.05 to 1.13 fine windows. So width, like training length and weight decay, moves only the strength below the onset.

Γ changes sign between 6,270 and 11,132 parameters per image. The gain at 0.15 fine windows falls from 2.20 to 1.75 and 1.13, and the gain = 1 point from 0.40 to 0.34 and 0.20 fine windows. M_eff falls from 50.1 modes per class to 15.6 and 3.2. It scales as the square of the parameter count, with exponent 1.97 and 2.03 between neighbouring widths. Near copies of whole samples fall from 0.20 to 0.05 and 0. Over the 20 nets of the four D5 knobs the median copy ratio of whole samples falls with Γ at Spearman −0.98, and the near-copy share rises with it at +0.98.

The narrowest net goes further than weight decay 3 at the same training loss, 0.160 against 0.158. Its Γ is −1.48 against −1.00, and its M_eff 3.2 against 7.0. In its switched run near copies at the lowest onset fall from 1.00 to 0.52, and the median copy ratio there rises from 0.15 to 0.33. L passes 0.1 at 0.31 fine windows instead of 0.62. The best I with L ≤ 0.1 drops from 0.948 to 0.913. The best far interpolants rise from 0.21 to 0.71, past the 0.59 of weight decay 3 and the 0.69 of the 300-per-class net. The middle width moves the same way by less, to 0.98 near copies at the lowest onset and 0.28 far interpolants.

The theory follows the narrower nets. Corollary 14.1 puts both below the ladder's turn, at split shares of 0.12 and 0.32. Proposition 15 at their M_eff gives the median copy ratio of the switched runs within 0.07 from 0.15 to 0.49 fine windows for the narrowest net and from 0.15 to 0.79 for the middle one. Corollary 15.1 gives the narrowest net's tail at 0.15 fine windows at 0.338 of the gap against 0.336 measured.

## F8. At 0.15 and 0.39 fine windows a switched run ends where the net's own tail from a noisy training image ends, within 0.05 in copy ratio, and every net copies 48% to 96% of samples at 0.003 fine windows

Scripts `floor_check.py`, `jac_tail.py`, `jac_tail_table.py`, `copy_onset.py`, `copy_onset_table.py` and `copy_list.py`. Outputs `out/floor_check.json`, `out/jac_tail.json`, `out/jac_tail_table.json`, `out/jac_fine.json`, `out/copy_onset.json`, `out/copy_onset_table.json` and `out/copy_list.json`.

F8 starts each net's own 24-step tail at a training image plus noise, y + r₀z, for 200 training images per net. It records where the tail ends, the denoising error at the onset and the trace of the net's Jacobian there. The theory is Corollary 15.1 of `THEORY_extension.md`.

| Net | 100 per class | Memorising, 3,000 steps | Memorising, 12,000 steps | Weight decay 0.3 | Weight decay 1 | Weight decay 3 | Width (32, 64, 64) | Width (48, 96, 96) | Regularised | 300 per class | 1,000 per class | 3,000 per class | 6,000 per class |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Copies at 0.003 fine windows | 0.69 | 0.75 | 0.96 | 0.70 | 0.75 | 0.58 | 0.50 | 0.48 | 0.55 | 0.61 | 0.63 | 0.62 | 0.61 |
| Copies at 0.03 fine windows | 0 | 0 | 0.01 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Median copy ratio at 0.03 fine windows | 0.092 | 0.079 | 0.043 | 0.092 | 0.100 | 0.127 | 0.134 | 0.109 | 0.143 | 0.137 | 0.137 | 0.141 | 0.142 |
| Median copy ratio at 0.15 fine windows | 0.148 | 0.145 | 0.056 | 0.152 | 0.174 | 0.283 | 0.336 | 0.195 | 0.407 | 0.355 | 0.420 | 0.430 | 0.447 |
| Median copy ratio at 0.15 fine windows, switched run | 0.150 | | | 0.152 | 0.176 | 0.281 | 0.329 | 0.198 | 0.404 | 0.352 | 0.426 | 0.445 | 0.461 |
| Median copy ratio at 0.39 fine windows | 0.192 | 0.239 | 0.067 | 0.195 | 0.227 | 0.417 | 0.512 | 0.273 | 0.666 | 0.591 | 0.685 | 0.717 | 0.709 |

In the 22 cells with a switched run within 0.06 fine windows, from 0.15 fine windows up, the tail matches it within 0.05. So below the fine window the onset only hands the net a noisy copy of one training image, and the net's tail decides the rest. The net's error on one step at σ_min is 0.007 of the gap for the 100-per-class net and 0.009 for the full-set net.

At 0.003 fine windows the starting noise is about 0.03 of the gap, and every net copies most samples. From 0.03 fine windows up no net copies more than 1.5%. The eight nets on 100 per class other than the regularised one end closest. Six of them stay at 0.04 to 0.27 of the gap. The net with weight decay 3 reaches 0.42 at 0.39 fine windows, and the narrowest net 0.51. From 300 per class up and for the regularised net, the median copy ratio rises from 0.14 at 0.03 fine windows to 0.59 to 0.72 at 0.39.

A fine grid adds five onsets from 0.0015 to 0.012 fine windows for seven nets. Share of copies:

| Onset (fine windows) | 0.0015 | 0.002 | 0.003 | 0.0045 | 0.007 | 0.012 | 0.03 |
|---|---|---|---|---|---|---|---|
| 100 per class | 1.00 | 0.97 | 0.69 | 0.28 | 0.03 | 0 | 0 |
| Memorising, 12,000 steps | 1.00 | 1.00 | 0.96 | 0.74 | 0.40 | 0.14 | 0.01 |
| Regularised | 1.00 | 0.95 | 0.55 | 0.14 | 0 | 0 | 0 |
| 6,000 per class | 0.96 | 0.87 | 0.61 | 0.25 | 0.04 | 0 | 0 |
| Weight decay 3 | 1.00 | 0.96 | 0.58 | 0.15 | 0 | 0 | 0 |
| Width (32, 64, 64) | 0.99 | 0.91 | 0.50 | 0.15 | 0 | 0 | 0 |
| Width (48, 96, 96) | 0.96 | 0.80 | 0.48 | 0.14 | 0 | 0 | 0 |

The share never rises along the grid in any of the seven nets. Half the samples are copies at 0.0036, 0.0061, 0.0031, 0.0034, 0.0032, 0.0030 and 0.0029 fine windows, in the order of the rows. The memorising net copies to the highest onset. The three contracting 100-per-class nets stop below the full-width net's 0.0036. Corollary 15.2 of `THEORY_extension.md` gives all seven copy onsets within 4% from each net's Jacobian and the factor by which its tails overshoot the formula. At each net's copy onset, 89% to 94% of the images are copied in all of 4 noise draws or in none. The six nets on 100 per class copy the same images. Their copy calls at their own onsets agree on 92.5% to 99% of the 200 images, and the most isolated images copy first, at rank correlation 0.87 to 0.97 between the copy ratio and the inverse gap. Corollary 15.3 of `THEORY_extension.md` explains the agreement.

## F9. Over three initialisation seeds the 100-per-class U-Net's onset moves by 0.007 fine windows, 26 times less than weight decay and width move it

Scripts `f9_seed.py`, `mode_count.py`, `f4_near.py`, `copy_onset_table.py` and `jac_tail_table.py`. Output `out/f9_seed.json`. Queue `run_f9c.sh`, done on 11 December.

F9 retrains the 100-per-class U-Net at init seeds 1 and 2, on the same 400 images with the same recipe. It repeats the D5 gains, the F4 switched runs and the F8 tails on each. The last column is the range over weight decay 0.3 to 3 and widths (32, 64, 64) and (48, 96, 96), from F5 and F7.

| | Seed 0 | Seed 1 | Seed 2 | Seed spread | Weight decay and width |
|---|---|---|---|---|---|
| Training loss | 0.089 | 0.088 | 0.121 | 0.033 | 0.091 to 0.160 |
| Onset (fine windows) | 1.33 | 1.32 | 1.32 | 0.007 | 1.22 to 1.40 |
| Γ up to the fine window | +0.45 | +0.49 | +0.47 | 0.03 | −1.48 to +0.54 |
| M_eff per class | 50.1 | 50.7 | 50.2 | 0.5 | 3.2 to 50.9 |
| Near copies | 0.20 | 0.21 | 0.23 | 0.03 | 0 to 0.21 |
| Copies at 0.003 fine windows | 0.69 | 0.64 | 0.69 | 0.05 | 0.48 to 0.75 |
| Median copy ratio at 0.15 fine windows | 0.148 | 0.149 | 0.149 | 0.001 | 0.152 to 0.336 |
| Best far interpolants with L ≤ 0.1 | 0.205 | 0.208 | 0.195 | 0.012 | 0.20 to 0.71 |
| Half copies at (fine windows) | 0.0036 | 0.0035 | 0.0036 | 0.00014 | 0.0029 to 0.0032 |

Every quantity but one varies 6 to 150 times less across seeds than across weight decay and width. So the F5 and F7 effects are not seed noise. The closest calls are near copies and copies at 0.003 fine windows, where the seed spread is a sixth of the range.

The exception is the copy onset, measured on the fine grid for weight decay 3 and the two widths only. They move it from 0.0036 to 0.0029 to 0.0032 fine windows, 2 to 5 times its seed spread of 0.00014. All three seeds still copy later than all three of those nets, so the F8 ordering holds. The margin is 0.00024 fine windows, 1.7 seed spreads.

Seed 2 ends training at a higher loss, 0.121 against 0.088 and 0.089. It still matches the other two seeds on every other row.

The two new nets join the onset count: 22 nets now sit at 1.05 to 1.40 fine windows. At 0.8 fine windows both sit 5.6 to 5.7 times below the exact gain, past the factor 2.8 that Proposition 12 needs.

## C5. From 100 to 6,000 images per class the fine window falls from 3.18 to 2.10 and peak interpolation rises from 0.52 to 0.73

Outputs `out/fmnist_cond_s2c2_n{100,300,1000,3000}.json` and `out/fmnist_cond_s2c2_full.json`. Table script `phase2_fmnist.py`. Base class set, κ = 0.5, 512 trajectories per run and 400 at 100 per class.

| Images per class | 100 | 300 | 1,000 | 3,000 | 6,000 |
|---|---|---|---|---|---|
| Nearest-neighbour distance h | 4.76 | 4.38 | 3.93 | 3.69 | 3.54 |
| Fine window, measured | 3.18 | 2.88 | 2.44 | 2.19 | 2.10 |
| Fine window, from distances | 3.14 | 2.73 | 2.38 | 2.13 | 2.01 |
| Class window, measured | 5.15 | 4.63 | 4.33 | 4.14 | 4.22 |
| Group window, measured | 9.22 | 9.28 | 8.55 | 8.63 | 9.20 |
| I peak | 0.52 | 0.58 | 0.66 | 0.70 | 0.73 |
| I peak onset / fine window | 1.03 | 1.22 | 1.00 | 1.19 | 1.10 |
| L = 0.1 onset, measured | 2.06 | 1.71 | 2.15 | 2.15 | 2.10 |
| L = 0.1 onset, exact solution | 1.98 | 1.67 | 2.12 | 2.10 | 2.11 |
| Best I under L ≤ 0.1 | 0.45 | 0.45 | 0.64 | 0.67 | 0.70 |
| Cross-class nearest pairs | 0.20 | 0.14 | 0.11 | 0.11 | 0.09 |

More data moves the fine window and leaves the coarse windows alone. The fine window falls by a third. The class window falls by 18% and the group window does not move. So the range between the fine and class windows widens from a factor 1.6 to a factor 2.0.

The fine window follows the nearest-neighbour distance. Their ratio is 0.67 at 100 images and 0.59 at 6,000. The distance falls as N^(−0.073), which is the rate of a 14-dimensional set.

The interpolation peak stays at 1.0 to 1.2 fine windows at every size. So it moves down with the data.

Peak interpolation rises with data for one reason. With 100 images per class, 20% of nearest pairs cross classes. With 6,000 it is 9%. A blend across classes counts as damage and not as interpolation.

The damage limit does not move down with the data. It stays between onset 1.7 and 2.2. At 100 images that is 0.65 of the fine window, so the limit cuts the peak off and the best I is 0.45 against a peak of 0.52. At 6,000 images it is 1.00 of the fine window and the best I is 0.70 against 0.73.

## C6. Across 7 class sets the damage limit sits at 0.65 fine windows with 21% cross-class pairs and at 2.46 with 3%, and is not monotone in between

Outputs `out/fmnist_cond_{s2c2_full,knit_shoes,tops_legs,bag_dress,boots_tops,shoes3,tops3}.json`. 6,000 images per class, κ = 0.5.

| Class set | Fine window | Class window | Cross-class nearest pairs | I peak onset / fine window | I peak | L = 0.1 onset / fine window | Blend part at the fine window | Best I under L ≤ 0.1 |
|---|---|---|---|---|---|---|---|---|
| Shirt, Coat, Pullover | 2.02 | 2.58 | 0.21 | 1.10 | 0.59 | 0.65 | 0.17 | 0.52 |
| Pullover, Coat, Sneaker, Ankle boot | 2.01 | 5.63 | 0.10 | 1.52 | 0.76 | 1.27 | 0.07 | 0.75 |
| Sneaker, Sandal, Shirt, Coat | 2.10 | 4.22 | 0.09 | 1.10 | 0.73 | 1.00 | 0.09 | 0.70 |
| T-shirt, Shirt, Trouser, Dress | 1.89 | 3.80 | 0.09 | 1.19 | 0.75 | 1.26 | 0.06 | 0.75 |
| Sneaker, Sandal, Ankle boot | 2.10 | 4.35 | 0.08 | 1.20 | 0.73 | 1.01 | 0.08 | 0.70 |
| Sneaker, Ankle boot, T-shirt, Pullover | 1.99 | 6.66 | 0.03 | 1.37 | 0.83 | 2.46 | 0.02 | 0.83 |
| Sandal, Bag, Trouser, Dress | 2.13 | 6.09 | 0.01 | 1.27 | 0.75 | 1.51 | 0.03 | 0.75 |

The fine window is the same in every class set, 1.89 to 2.13. The class window ranges from 2.58 to 6.66.

The interpolation peak sits at 1.1 to 1.5 fine windows in all seven. It does not follow the class window.

The damage limit follows neither window alone. Against the class window it sits at 0.45 to 0.73. The two parts of T4 rule 3 explain it.

- The blend part at the fine window is 0.34 to 0.61 of the cross-class pair share at that onset, and 0.52 at the median. With 8% cross-class pairs or more it reaches 0.06 to 0.17, and the limit binds at or below 1.3 fine windows.
- With 3% or fewer the blend part stays under 0.05. The limit then waits for early commitment, which reaches 0.1 at 0.69 to 1.20 class windows across all 11 runs.

In the two class sets with few cross-class pairs the damage limit does not bind. The best onset is the interpolation peak itself, at 1.3 fine windows, and the damage there is 0.04 and 0.08.

The exact solution places the L = 0.1 onset within 4% in all 11 runs, from onset 1.26 to 4.88.

## C8. One onset per class adds nothing on FashionMNIST, except 0.03 to 0.05 where class fine windows differ by a factor 1.9

Script `per_class_onset.py`. Output `out/per_class_onset.json`.

I compare two rules that involve no search. The shared rule puts every class at c times the overall fine window. The per-class rule puts each class at c times its own fine window.

| | κ = 0.5 | κ = 1 |
|---|---|---|
| Gain in I from the per-class rule, c = 1, mean of 11 runs | +0.002 | +0.008 |
| Change in L, c = 1, mean of 11 runs | +0.001 | +0.001 |
| Gain in I, Sandal, Bag, Trouser, Dress | +0.033 | +0.053 |
| Change in L, Sandal, Bag, Trouser, Dress | −0.012 | −0.012 |

In ten of the eleven runs the class fine windows differ by a factor 1.1 to 1.4, and the two rules give the same I within 0.014. In the eleventh, Trouser has a fine window of 1.46 and Bag 2.78. There the per-class rule gains 0.03 to 0.05 and lowers damage.

A search over every combination of per-class onsets gains 0.037 on average at κ = 0.5. Most of that is the search fitting 128 trajectories per class.

The Gaussian hierarchy of B4 gains 0.26 when the gaps differ by a factor 8. So per-class onsets pay once class fine windows differ by a factor of about 2.

## Gate 2. The interpolation peak sits at 1.22 fine windows in both data families at κ = 0.5, and within FashionMNIST it follows the class's fine window with slope 0.86

Scripts `fig_gate2.py` and `phase2_table.py`. Figures `out/gate2_windows.png` and `out/gate2_best_onset.png`. Points `out/gate2_points.json`. The gate covers 11 FashionMNIST training sets and 20 Gaussian hierarchies.

| Claim | Data | Slope | Correlation | Ratio, median | Ratio, range |
|---|---|---|---|---|---|
| Windows follow from distances | 91 windows, 0.28 to 77 | 1.03 | 0.999 | 1.11 | 0.87 to 1.33 |
| Fine window of a class follows from distances | 202 classes | 0.99 | 0.999 | 1.04 | 0.97 to 1.15 |
| I peak onset of a class follows its fine window, κ = 0.5 | 202 classes, 0.28 to 3.60 | 1.01 | 0.988 | 1.22 | 0.64 to 1.70 |
| I peak onset of a class follows its fine window, κ = 1 | 202 classes | 1.04 | 0.993 | 1.02 | 0.78 to 1.38 |
| L = 0.1 onset equals the exact solution's, κ = 0.5 | 11 FashionMNIST runs, 1.26 to 4.88 | 0.97 | 0.999 | 1.01 | 1.00 to 1.04 |
| L = 0.1 onset equals the exact solution's, κ = 1 | 11 FashionMNIST runs | 0.99 | 1.000 | 1.01 | 1.00 to 1.02 |
| Best onset equals the exact solution's, κ = 0.5 | 11 FashionMNIST runs | 0.87 | 0.989 | 1.00 | 1.00 to 1.18 |

The best I under the limit differs from the exact solution's by 0.008 on average and 0.023 at most. Over all onsets the exact solution is within 0.014 of the measured I on average in every run, and it assigns 97% of trajectories to the right outcome.

The rule that comes out of Phase 2 has three parts.

1. The interpolation peak sits at 1.0 to 1.2 fine windows. The fine window comes from nearest-neighbour distances.
2. Coarse damage has a blend part and an early commitment part. At the fine window the blend part is about half the cross-class pair share. Early commitment reaches 0.1 at 0.7 to 1.2 class windows.
3. The best onset is the peak, or the damage limit if that comes first. The exact solution gives both from the onset state.

Within FashionMNIST alone the 42 points come from 10 distinct classes. Their fine windows span a factor 2.5, the slope is 0.86 at κ = 0.5 and 0.75 at κ = 1, and the correlations are 0.73 and 0.78. The 144 hierarchy classes outside the four spread sets span a factor 1.26 and show no slope at κ = 0.5 (0.06, correlation 0.03). The slope of 1.01 over all 202 classes comes from the difference in scale between the two families and from the four spread sets. Their classes are rescaled copies, so their slope of 1.01 follows from scaling. What does not follow from scaling is the constant. The median peak over the fine window is 1.23 on FashionMNIST and 1.22 in the hierarchies at κ = 0.5, and 1.11 and 1.01 at κ = 1.

The measured windows sit above the law by a constant factor. It is 1.03 for the fine window and 1.13 to 1.16 for the class and group windows, on both data families.

Figure `out/fig3_selectivity.png` from `fig_selectivity.py` puts the 27 training sets with one fine scale on one axis, the class window over the fine window. The interpolation peak stays at 1.00 to 1.52 fine windows at κ = 0.5 and 0.92 to 1.23 at κ = 1, while that axis runs from 1.3 to 20. In the hierarchies the damage limit sits at 0.96 to 2.6 class windows, or above the onset range. On FashionMNIST it sits at 0.37 to 0.73 class windows, because cross-class blends arrive first.

## T4 rule 3 from the onset state. The nearest image is outside the majority class in 13% of states at onset 3.5, and early commitment there is 7%

Script `posterior_check.py`. Output `out/posterior_check_s2c2_full.json`. Base class set, 512 trajectories.

Early commitment needs the exact sampler run to the end. I test two quantities that need only the onset state and the class weights of the exact score there.

- Outside the majority. The nearest image belongs to a class other than the one with the largest weight.
- Doubt. One minus the weight of the nearest image's class.

| Onset | 1.75 | 2.47 | 3.50 | 4.16 | 5.88 | 8.31 | 13.96 |
|---|---|---|---|---|---|---|---|
| Early commitment, measured | 0.012 | 0.029 | 0.068 | 0.127 | 0.205 | 0.279 | 0.393 |
| Outside the majority | 0.018 | 0.049 | 0.127 | 0.180 | 0.248 | 0.355 | 0.445 |
| Doubt | 0.038 | 0.122 | 0.237 | 0.304 | 0.416 | 0.514 | 0.618 |
| Exact completion lands in the majority class | 0.994 | 0.961 | 0.893 | 0.869 | 0.838 | 0.795 | 0.756 |
| Early commitment when the nearest image is in the majority | 0.000 | 0.010 | 0.027 | 0.045 | 0.070 | 0.088 | 0.130 |
| Early commitment when it is not | 0.667 | 0.400 | 0.354 | 0.500 | 0.614 | 0.626 | 0.719 |

Both quantities sit above the measured value at every onset. The first exceeds it by 0.01 to 0.08. It crosses 0.1 at onset 3.1, and the measured value crosses at 3.85. So it gives a safe limit with no sampling, at 0.73 of the class window.

The exact sampler mostly follows the majority class. When the nearest image is in the majority, early commitment is 0 to 14%. When it is not, it is 35 to 73%.

Proposition 10 of `THEORY_extension.md` shows that doubt is exactly the early commitment of an SDE completion. The reverse SDE ends at each training image with its posterior weight. The ODE completion commits less at every onset here.

## C9. At the interpolation peak 17% of interpolants pass a blend detector, against 90% of unseen real images

Scripts `fmnist_validity.py` and `blend_detector.py`. Outputs `out/fmnist_cond_s2c2_n3000v.json` and `out/fmnist_validity_s2c2_n3000v.json`. The reference set holds 3,000 images per class. The other 3,000 per class are never seen by the sampler. Half of them train the detector and half are the yardstick.

The detector is three small CNNs that separate real images from blends of nearest-neighbour pairs. Its threshold is set so that 90% of unseen real images pass. The AUC is the chance that an unseen real image scores above the output. It is 0.5 when the two cannot be told apart.

| Group | Classifier confidence | Passes | AUC | Distance to nearest unseen image | High-frequency energy |
|---|---|---|---|---|---|
| Unseen real images | 0.89 | 0.90 | 0.50 | 1.00 | 1.00 |
| Reference images | 0.89 | 0.89 | 0.51 | 1.00 | 0.98 |
| Reference blends, depth 0.1 | 0.89 | 0.68 | 0.74 | 0.96 | 0.89 |
| Reference blends, depth 0.2 | 0.89 | 0.39 | 0.87 | 0.93 | 0.80 |
| Reference blends, depth 0.5 | 0.89 | 0.10 | 0.96 | 0.85 | 0.66 |

Sampler outputs at κ = 0.5. The fine window of this reference set is 2.19.

| Onset / fine window | 0.17 | 0.31 | 0.47 | 0.71 | 1.07 | 1.62 | 3.00 |
|---|---|---|---|---|---|---|---|
| I | 0.21 | 0.35 | 0.46 | 0.60 | 0.70 | 0.64 | 0.38 |
| Share of interpolants with copy ratio above 0.25 | 0.00 | 0.04 | 0.27 | 0.59 | 0.79 | 0.83 | 0.75 |
| Interpolants that pass | 0.84 | 0.66 | 0.46 | 0.26 | 0.17 | 0.14 | 0.18 |
| AUC of interpolants | 0.62 | 0.72 | 0.80 | 0.89 | 0.93 | 0.94 | 0.92 |
| Outputs that are interpolants and pass | 0.18 | 0.23 | 0.21 | 0.15 | 0.12 | 0.09 | 0.07 |
| Classifier confidence of interpolants | 0.90 | 0.90 | 0.91 | 0.91 | 0.91 | 0.91 | 0.91 |

An S-PL output lies on the segment between two training images. So an interpolant is a pixel blend and the detector treats it as one. Shallow interpolants pass 70 to 93% of the time, middle ones 35 to 60% and deep ones 4 to 17%. Deep interpolants score like reference blends at depth 0.5.

Classifier confidence does not see this. Interpolants hold 0.90 to 0.91 at every onset, the level of real images. Up to the peak they also sit 5 to 11% closer to unseen images than real images do, because an average is closer to everything.

I and the detector pull in opposite directions. I peaks at 1.07 fine windows, where 79% of interpolants are deep. The share of outputs that are interpolants and pass peaks at 0.23, at 0.31 fine windows. At the I peak it is 0.12.

At κ = 1 the same share peaks at 0.15, at 0.38 fine windows, and is 0.09 at the I peak.

So the best onset depends on the target. For the most blends it is one fine window. For the most blends that pass as real images it is a third of that.

## B5. Each class's fine window sits a median 13% to 14% above the gain window of the exact denoiser, with no classifier

Script `b5_gain_windows.py`. Output `out/b5_gain_windows.json`.

The gain along a direction is the e-e entry of the Jacobian of the exact denoiser. It equals the posterior variance along that direction over r². For an isolated pair it falls through 1 at the half-gap. For each level I take 256 probe pairs of a training point and its nearest partner at that level. The state is the pair's midpoint plus noise orthogonal to the pair. The gain window is the largest r where the median gain is at least 1.

| Level | Data | Slope | Correlation | Measured / gain window, median | Range |
|---|---|---|---|---|---|
| Fine window of a class | 160 hierarchy classes | 0.95 | 0.967 | 1.13 | 0.96 to 1.42 |
| Fine window of a class | 42 FashionMNIST classes | 0.94 | 0.964 | 1.14 | 1.04 to 1.26 |
| Group window | 20 hierarchies | 0.94 | 0.999 | 1.17 | 1.10 to 1.75 |
| Class window | 20 hierarchies | 1.00 | 0.976 | 1.92 | 1.16 to 2.27 |
| Class window | 11 FashionMNIST sets | 0.12 | 0.086 | 2.40 | 1.55 to 4.37 |
| Group window | 9 FashionMNIST sets | −0.04 | −0.066 | 6.12 | 3.01 to 9.47 |

At the fine level the constant is the same in both families, 1.13 and 1.14. So the fine window of a model can be read from its Jacobian along nearest-neighbour gaps, with no classifier and no sampling. D4 applies this to the trained U-Net.

In the hierarchies the class constant falls with the number of classes per group. It is 1.99 to 2.27 with 2 classes, 1.35 to 2.22 with 4 and 1.16 to 1.84 with 8.

On FashionMNIST the gain of cross-class pairs falls through 1 at 0.9 to 2.8, close to the fine level. The nearest cross-class pair is two similar images, so its gain measures one more fine gap. The class split of real data is not one gap between two clusters, and a pair gain cannot see it.

## T9. Midpoint blends pass the detector 8 times as often with 3,000 images per class as with 30

Script `t9_blend_validity.py` with `blend_detector.py`. Output `out/t9_blend_validity.json`. Same detector and yardstick as C9. Each image is blended with its nearest same-class neighbour inside a reference set of the given size. Five draws per size below 3,000.

| Images per class | 30 | 100 | 300 | 1,000 | 3,000 |
|---|---|---|---|---|---|
| Nearest-neighbour distance, median | 10.47 | 9.50 | 8.70 | 7.98 | 7.42 |
| Blends passing, depth 0.1 | 0.52 | 0.57 | 0.60 | 0.63 | 0.67 |
| Blends passing, depth 0.25 | 0.09 | 0.13 | 0.18 | 0.22 | 0.28 |
| Blends passing, depth 0.5 | 0.01 | 0.03 | 0.04 | 0.07 | 0.10 |
| AUC against unseen real images, depth 0.5 | 0.991 | 0.988 | 0.982 | 0.975 | 0.963 |

Within the 3,000-per-class set I bin the pairs by distance.

| Pair distance, decile median | 4.53 | 6.13 | 7.17 | 8.34 | 10.16 | 12.32 |
|---|---|---|---|---|---|---|
| Blends passing, depth 0.25 | 0.36 | 0.28 | 0.27 | 0.28 | 0.26 | 0.25 |
| Blends passing, depth 0.5 | 0.24 | 0.12 | 0.08 | 0.07 | 0.06 | 0.06 |

The prediction holds in both directions. A blend of nearer neighbours passes more often, whether the neighbours are nearer because the set is larger or because the pair is closer. The effect is largest for deep blends. A midpoint blend passes 8 times as often at 3,000 images per class as at 30.

Real images still pass 90%. So at FashionMNIST sizes a deep blend remains easy to tell from a real image. This sets the trade-off of C9. More data does not move the interpolation peak in fine windows (C5), but it makes the blends made there more valid.

## T6. The distance law fits the class window to within a factor 1.2, where a constant times a gap misses by up to 7

Data from the 27 condition files with one fine scale (16 hierarchies, 11 FashionMNIST sets). The team's rule sets a window to a constant times a gap. The law weighs every training point by exp(−d² / 4r²) on real distances.

| Window | Predictor | Measured / predicted, median | Max / min over 27 sets | SD of log ratio |
|---|---|---|---|---|
| Fine | Nearest same-class half-gap | 0.62 | 1.21 | 0.058 |
| Fine | Distance law | 1.03 | 1.07 | 0.017 |
| Class | Nearest other-class half-gap | 1.08 | 3.01 | 0.240 |
| Class | Half-gap between class means | 0.54 | 7.28 | 0.466 |
| Class | Distance law | 1.13 | 1.20 | 0.041 |
| Group | Half-gap between group means | 1.07 | 1.23 | 0.058 |
| Group | Distance law | 1.14 | 1.11 | 0.027 |

At the fine and group levels one gap already does well. Points there have one dominant neighbour scale. At the class level no single gap works. The nearest other-class pair sees only the closest overlap, and the class means ignore the spread. The law sums over all of it.

The constant of the law is 1.03 at the fine level and 1.13 to 1.14 above it, in both families. So one calibration per level carries over from Gaussian hierarchies to images.

Theorem 7 of `THEORY_extension.md` derives the constant. The law is the annealed free energy of a random energy model, and the window sits at its freezing point. At finite K the law overcounts competitors, which puts it low by about 1 + 0.3/ln K. That is 1.03 to 1.06 for 99 to 5,999 images per class. The measured fine ratios are 1.00 to 1.06, which shows that level and not the fall with K. For the group level with one competitor the exact two-point value is 1.14.

## C11. Noise below the onset does not raise the best interpolation on images, and at κ = 1 it lowers I by 0.08 at equal onset

Script `c11_sde.py`. Output `out/c11_sde_s2c2_full.json`. Base class set with all 24,000 images, 256 trajectories. Exact score above the onset. Below it, S-PL integrated in 200 steps with noise re-injected at strength η. η = 0 is the deterministic sampler and η = 1 the reverse SDE. At η = 0 the 200-step integrator matches the team's 24-step Heun sampler within 0.02 in I and 0.01 in L at every onset up to 7.6.

κ = 0.5. Each cell gives I and L. The fine window is 2.10 and the class window 4.22.

| Onset | 0.50 | 1.24 | 1.95 | 3.07 | 4.84 | 7.62 | 12.0 |
|---|---|---|---|---|---|---|---|
| η = 0 | 0.33, 0.01 | 0.57, 0.04 | 0.66, 0.09 | 0.69, 0.16 | 0.54, 0.26 | 0.36, 0.32 | 0.13, 0.45 |
| η = 0.25 | 0.40, 0.01 | 0.57, 0.06 | 0.68, 0.09 | 0.65, 0.13 | 0.46, 0.28 | 0.37, 0.36 | 0.23, 0.46 |
| η = 1 | 0.42, 0.02 | 0.63, 0.05 | 0.65, 0.13 | 0.58, 0.23 | 0.50, 0.33 | 0.39, 0.48 | 0.29, 0.59 |
| Nearest image at the onset kept, η = 1 | 1.00 | 0.87 | 0.58 | 0.31 | 0.14 | 0.06 | 0.04 |

κ = 1.

| Onset | 0.50 | 1.24 | 1.95 | 3.07 | 4.84 | 7.62 | 12.0 |
|---|---|---|---|---|---|---|---|
| η = 0 | 0.20, 0.00 | 0.42, 0.03 | 0.54, 0.08 | 0.54, 0.12 | 0.27, 0.25 | 0.13, 0.27 | 0.04, 0.37 |
| η = 1 | 0.18, 0.01 | 0.37, 0.03 | 0.47, 0.10 | 0.41, 0.19 | 0.37, 0.34 | 0.26, 0.50 | 0.18, 0.60 |

Below the fine window the toy result carries over in part. At onset 0.5 and κ = 0.5 noise raises I from 0.33 to 0.42, as the toy's 0.28 to 0.42.

From the fine window up the picture reverses. With noise, trajectories stop keeping the image they were nearest to at the onset. At the class window only 14% keep it. They move to other images, often of another class, and L rises by 0.04 to 0.16 at every onset from 1.95. L is scored against the deterministic exact completion, and no exact-score run with noise was made, so class changes that the exact reverse SDE makes by itself count as damage here.

The toy's second result also carries over, the upper edge recedes. At onset 12, I is 0.29 with noise against 0.13 without. But L there is 0.59.

Under the limit L ≤ 0.1 the best onset is 1.95 for η = 0 and η = 0.25, with I 0.66 and 0.68. For η = 1 it drops to 1.24 with I 0.63. At κ = 1 the best I falls from 0.54 to 0.37. The deterministic sampler is the right one for this protocol, and a little noise leaves the best onset where it was.

## C12. In a class-supervised latent the class window sits 12 fine windows up and the damage limit 3.5, while the peak stays at 1.1 to 1.3 fine windows

Script `c12_latent.py`. Outputs `out/latent_fmnist_lam{0,1}_d16.json` and `out/c12_latent_fmnist_validity.json`. Reference set: the same 3,000 images per class as `fmnist_cond_s2c2_n3000`. The other 3,000 per class train two MLP autoencoders with a 16-d code. One is trained on reconstruction alone (plain). The other adds a linear class head on the code with weight 1 (supervised). The protocol runs on the standardised codes of the reference set, and the team classifier judges the decoded outputs.

| Quantity | Pixels | Plain latent | Supervised latent |
|---|---|---|---|
| Reconstruction error on images held out from the sampler (MSE) | 0 | 0.032 | 0.043 |
| Fine window | 2.19 | 0.38 | 0.17 |
| Class window / fine window | 1.89 | 3.19 | 12.4 |
| Window law constant, fine / class / group | 1.03 / 1.13 / 1.10 | 1.00 / 1.12 / 1.13 | 1.02 / 1.13 / 1.17 |
| I peak onset / fine window, κ = 0.5 | 1.07 | 1.13 | 1.27 |
| I peak, κ = 0.5 | 0.70 | 0.69 | 0.60 |
| L = 0.1 onset / fine window, κ = 0.5 | 0.98 | 1.97 | 3.50 |
| Best I under L ≤ 0.1, κ = 0.5 | 0.67 | 0.69 | 0.60 |
| Best I under L ≤ 0.1, κ = 1 | 0.56 | 0.45 | 0.36 |
| Exact solution, mean error in I | 0.010 | 0.007 | 0.020 |

The window law holds in both latents with the pixel constants. The interpolation peak stays at about one fine window. The exact solution from the onset state still predicts I.

What the latent changes is the room above the peak. In pixels the damage limit comes before the peak, at 0.98 fine windows, and caps I at 0.67. In the plain latent it comes at 1.97 and in the supervised latent at 3.50. In both latents the best onset is the peak itself.

The supervised latent does not raise the best I. Its peak is lower, 0.60 against 0.69. More outputs stay copies there, 36% at the peak against 27% in the plain latent.

Decoded latent blends also look more like real images. A detector trained in the decoded domain separates decoded unseen images from decoded blends of nearest same-class codes. With its threshold set so 90% of decoded unseen images pass, midpoint code blends pass 87% (AUC 0.55) in the plain latent and 86% (AUC 0.56) in the supervised one. Interpolants at the peak pass 86% in both. In pixels a midpoint blend passes 10% against real images (C9, T9). The yardstick here is the decoder's own output, which is blurrier than a real image.

## B1. Anisotropic and unequal classes keep each class's peak at 1.05 to 1.35 of its own fine window

Script `b1b2_hier.py`. Outputs `out/b1b2_{aniso_shared16,aniso_rot16,aniso_rot64,sizes}.json`. Two groups of two classes in 32 dimensions, separation ratio 3, the total within-class variance of the isotropic runs.

| Setting | Fine window (law) | Class window (law) | Peak / fine window, κ = 0.5 | Per class, κ = 0.5 | Peak / fine window, κ = 1 | I peak, κ = 0.5 |
|---|---|---|---|---|---|---|
| Isotropic | 0.31 (0.30) | 3.52 | 1.29 | 1.17 to 1.39 | 1.02 | 0.82 |
| Eigenvalues over a factor 16, shared axes | 0.31 (0.29) | 3.47 (3.17) | 1.10 | 1.05 to 1.13 | 0.96 | 0.82 |
| Factor 16, axes rotated per class | 0.30 (0.29) | 3.48 (3.17) | 1.19 | 1.06 to 1.27 | 1.00 | 0.76 |
| Factor 64, axes rotated per class | 0.29 (0.28) | 3.48 (3.18) | 1.24 | 1.19 to 1.28 | 0.97 | 0.74 |
| 32, 64, 128 and 256 points per class | 0.32 (0.30) | 3.63 (3.17) | 1.22 | 1.12 to 1.35 | 1.01 | 0.81 |

The window law and the onset rule do not depend on the shape of the classes. With unequal sizes the class fine windows run from 0.29 to 0.38 and each class peaks at its own. Damage stays below 0.1 at every onset in all five.

## B2 and dimension. The peak sits at 0.53 fine windows in 2 dimensions and 1.25 from 16 up, but at 0.72 to 0.91 half-gaps in every dimension

Outputs `out/b1b2_b2_R{3,5}.json` and `out/dim_hier_G2C2_ratio3_d{2,4,8,16,64}.json` with `out/hier_G2C2_ratio3_d32.json`. B2 puts 2 clusters of 3 modes in the plane. The sweep runs the same 2 × 2 hierarchy, ratio 3, in 2 to 64 dimensions.

| Dimension | 2 | 4 | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|---|
| Fine window / nearest-neighbour half-gap | 1.51 | 0.98 | 0.81 | 0.68 | 0.62 | 0.58 |
| Peak / fine window, κ = 0.5 | 0.53 | 0.92 | 1.10 | 1.25 | 1.29 | 1.25 |
| Peak / fine window, κ = 1 | 0.34 | 0.69 | 0.91 | 1.01 | 1.02 | 1.02 |
| Peak / half-gap, κ = 0.5 | 0.79 | 0.91 | 0.89 | 0.85 | 0.80 | 0.72 |
| Peak / half-gap, κ = 1 | 0.51 | 0.68 | 0.74 | 0.68 | 0.63 | 0.59 |
| I peak, κ = 0.5 | 0.35 | 0.49 | 0.60 | 0.77 | 0.82 | 0.83 |

B2 agrees with the 2-dimensional row. Its peaks sit at 0.53 and 0.55 fine windows for R = 3 and 5, with I near 0.37.

The fine window rule holds from 8 dimensions up and fails below. The half-gap rule holds across all six. The reason is the fine window itself. In few dimensions the nearest neighbour is much closer than the rest, so the starting image keeps its weight past the half-gap. In many dimensions distances concentrate, many neighbours compete, and the window falls to 0.6 half-gaps. The interpolation peak follows the pair, at 0.5 to 0.9 half-gaps. The four-point closed form of T1 gives 0.60 at κ = 0.5 and 0.51 at κ = 1 for an isolated pair.

FashionMNIST sits in the many-dimension regime. Its fine window is 0.59 to 0.67 half-gaps and its peak 0.62 to 0.80 half-gaps across the five data sizes. So both rules hold there. For low-dimensional data or latents the half-gap is the safer predictor.

Corollary 7.1 of `THEORY_extension.md` reproduces the first row. A structureless cloud of 128 Gaussian points gives 1.02, 0.81, 0.71, 0.63 and 0.59 half-gaps from 4 to 64 dimensions, and tends to 0.48. Theorem 9 gives the direction of the next rows. With more competitors the peak stays near 0.5 half-gaps while the fine window falls.

## Team theory report. No bound fails in 140 exact runs, and the multilevel result already holds at level ratio 10 where its certificate needs 94

Script `team_theory_check.py`. Tables from `team_theory_table.py`. Output `out/team_theory_check.json`. Logs `out/team_theory_part1.log` and `out/team_theory_part2.log`. The report is `theory/final_theory_report.pdf` on the team's main branch, dated 7 December.

The report proves sufficient conditions for the box smoother on 1D Gaussian mixtures. The smoother averages the score over [x − h, x + h]. Its one-level schedule h = H − λ√v is my toy's box smoother with κ = λ. Theorem 5.1 bounds the mass that stays between the two fine modes from below, uniformly over an onset band. Corollary 5.2 bounds coarse loss, the mass that ends more than δ outside its source class. Theorem 8.1 bounds the probability that one trajectory visits a gap at every finer level of a sign hierarchy. Its certificate is checked at level ratio m = 1000 and schedule ratio c = 100.

I tested each statement in its own setting. The flow is increasing in x, so every event is an interval of onset points. I find the interval's ends by bisection and integrate the onset Gaussian over it. There is no Monte Carlo noise. Halving the ODE step changes the probabilities by less than 1e−9. My code reproduces the report's constants p₀ = 0.0756 and Λ = 6.86.

No bound fails. The measured mass is above Theorem 5.1's bound in all 168 cells. Coarse loss is below Corollary 5.2's bound in all 84 rows. The path probability is above Theorem 8.1's bound in all 6 certified runs. A bound exists in part of the runs: Theorem 5.1's is positive in 147 of the 168 cells, Corollary 5.2's is below 1 in 60 of the 84 rows, and the certificate holds in 6 of the 56 multilevel runs.

### One level

The family is −A ± a and A ± a with a = 1 and terminal noise 0.001a. The bridge with β = 0.95 is the proposal's interpolant at tolerance 0.05a. The table is for A/a = 50.

| Onset (a) | 0.25 | 0.35 | 0.5 | 0.7 | 1.0 | 1.4 | 1.9 |
|---|---|---|---|---|---|---|---|
| Ends in the bridge, λ = 0 | 0.422 | 0.449 | 0.477 | 0.504 | 0.526 | 0.534 | 0.536 |
| Ends in the bridge, λ = 0.25 | 0.333 | 0.359 | 0.387 | 0.414 | 0.433 | 0.438 | 0.438 |
| Ends in the bridge, λ = 0.5 | 0.252 | 0.276 | 0.303 | 0.329 | 0.342 | 0.344 | 0.344 |
| Stays in the bridge, λ = 0.5 | 0.252 | 0.276 | 0.303 | 0.329 | 0.342 | 0.344 | 0.337 |
| Theorem 5.1 bound, λ = 0.5 | 2e−5 | 0.002 | 0.018 | 0.062 | 0.128 | 0.107 | 0.017 |

The box smoother has no interior best onset. Its bridge mass rises with the onset and levels off at the fine window, 1.08a. From onset 1.0a up it is within 0.01 of its maximum at every λ. My A3 run gave 0.343 at κ = 0.5 by Monte Carlo, against 0.344 here.

The bound is within a factor 1.2 to 20 of the measured mass from onset 0.7a up. At 0.5a it is 6 to 26 times too small, and at 0.25a 500 to 18,000 times. These use the report's constant (17) and the best θ. Its density lower bound uses the far side of the onset Gaussian, at distance (1 + s)a, where the mass that matters sits near distance (1 − s)a.

| A/a | Coarse loss, onset 1.0a | Corollary 5.2, onset 1.0a | Coarse loss, onset 1.9a | Corollary 5.2, onset 1.9a |
|---|---|---|---|---|
| 3 | 0.023 | none | 0.147 | none |
| 5 | 3e−5 | 0.095 | 0.018 | none |
| 10 | 0 | 6e−12 | 1e−6 | 0.0006 |
| 50 | 0 | 0 | 0 | 0 |

The table uses λ = 0.5 and δ = 0.05a. "None" means the corollary's conditions fail. At A/a = 3 the conditions fail at every onset and coarse loss reaches 0.147. The bridge mass does not depend on A/a from 5 up.

### Several levels

The hierarchy has depth K, level sizes 1, 1/m, 1/m² and so on, and source depth 1. The event is the report's: the same trajectory lands in the prescribed gap at every checkpoint and ends in the finest bridge. The table gives its probability for the worst source leaf at K = 3, which visits two levels. An asterisk marks a certified run.

| m | c = 1.5 | 2 | 3 | 5 | 10 | 30 | 100 |
|---|---|---|---|---|---|---|---|
| 3 | 0.048 | 0.052 | | | | | |
| 5 | 0.050 | 0.058 | 0.065 | | | | |
| 10 | 0.050 | 0.059 | 0.066 | 0.072 | | | |
| 30 | 0.050 | 0.059 | 0.066 | 0.072 | 0.076 | | |
| 100 | 0.050 | 0.059 | 0.066 | 0.072 | 0.076 | 0.078 | |
| 1000 | 0.050 | 0.059 | 0.066 | 0.072 | 0.076 | 0.078* | 0.079* |

The next table gives the coarse loss of the same runs, with δ = 0.05 of the source radius. At m = 1000 it is 0 everywhere.

| m | c = 1.5 | 2 | 3 | 5 | 10 | 30 |
|---|---|---|---|---|---|---|
| 3 | 0.20 | 0.27 | | | | |
| 5 | 0.017 | 0.057 | 0.15 | | | |
| 10 | 4e−8 | 3e−5 | 0.0035 | 0.053 | | |
| 30 | 0 | 0 | 0 | 1e−8 | 0.0025 | |
| 100 | 0 | 0 | 0 | 0 | 0 | 0.0005 |

With the report's anchors the certificate needs c ≥ 28 and m ≥ 94, which it reaches at c = 35.5. At the report's c = 100 it needs m ≥ 271. In the certified runs the path probability is 0.078 to 0.079 against bounds of 0.010 to 0.011 at K = 3. At K = 4 it is 0.040 against 0.0016. Each extra level costs a factor 2.0. The bound charges Λ = 6.86. The exact sampler ends in the finest bridges with probability at most 0.0027. The staged sampler beats it 15 to 29 times.

The path probability hardly depends on m. At c = 1.5 it is 0.048 at m = 3 and 0.050 at m = 1000. What m controls is coarse loss. It stays under 0.004 while c ≤ m/3, from m = 10 up. At m = 3 it is 0.20 to 0.27. So the report's conclusion holds at level ratio 10 with coarse loss under 0.004. That is nine times below the smallest certified ratio. K = 4 gives the same pattern, with path probabilities 0.023 to 0.040.

### How my theory items line up with the report

| My item | Report | Relation |
|---|---|---|
| T1. Four-point best onset | Theorem 5.1, Corollary 5.2 | Same question, different smoother. The report bounds the box smoother from below over an onset band. I solve S-PL exactly and find its best onset. |
| T2. Output law as a pushforward | Lemma 3.1, Theorem 3.2 | Same tool. The flow is increasing in 1D, so each event is an interval of onset points. |
| T3. Fate at onset | Theorem 11.1 | Same formula for a fixed pair, λ = ½(1 + u₀ / b(t₀)). |
| C4 and Gate 1. Partner changes | Proposition 11.2 | The report shows the pair can change and leaves it open. C4 measures partner changes in 31 to 58% of trajectories. Gate 1 handles them and matches I within 0.03. |
| T4. Admissible region and κ ceiling | none | |
| T5. One onset picks one level | Theorem 8.1, Corollary 10.1 | Same claim. The report proves one alternating path under a certificate. My B3 runs find selection from separation ratio 0.7 to 1.0 in 32 dimensions. |
| T6. Window law | Proposition 2.1, Theorem 7.3 | The report bounds reference windows. My law predicts them from distances. |
| T7, T8, T9 | none | Learned scores, the stochastic sampler and blend validity are outside the report. |

The report fixes two of my four open decisions. Its coarse loss counts outputs more than δ outside the source class's hull. In the four-point toy that is my L with δ = τa. Its theorems are stated for the box smoother. My S-PL results stay as the case with an exact best onset.

`THEORY_extension.md` proves four theorems and a proposition on top of the report, with checks from `theory_ext_check.py`. Terminal bridge mass of the box smoother is pathwise monotone in the onset. Staying in the bridge has best onset H√(β / artanh β). The multilevel path costs 1.979 per level in the limit m → ∞, reached by m = 10. It adds three theorems and three propositions for many competing images, with checks from `theory_ext2_check.py`. A random energy model gives the law constant 1.03, the fall of the fine window with dimension within 0.04, the ramp share, the S-PL plateau and the onset of a trained U-Net. The reverse SDE returns to y_j with probability w_j(x).

## Paper figures. All eight planned figures exist

| Figure | File | Script |
|---|---|---|
| 1. Switched sampler and windows | `out/fig1_schematic.png` | `fig1_schematic.py` |
| 2. Four-point phase diagram | `out/plan_toy_phase_A10_I_pair_005.png` | `fig_toy_phase.py` |
| 3. Level selectivity | `out/fig3_selectivity.png` | `fig_selectivity.py` |
| 4. Windows predicted against measured | `out/gate2_windows.png` | `fig_gate2.py` |
| 5. FashionMNIST I and L curves | `out/fmnist_cond_s2c2_full_curves_event.png` | `fig_fmnist_curves.py` |
| 6. Best onset against window | `out/gate2_best_onset.png` | `fig_gate2.py` |
| 7. Learned smoothers | `out/fig7_learned.png` | `fig7_learned.py` |
| 8. Stable Diffusion | `out/fig8_sd_commit.png` | `fig8_sd_commit.py` |
| Table 1. Headline table | `out/headline_table.json` | `headline_table.py` |
| D5. Training-length ladder | `out/fig_d5_ladder.png` | `fig_d5_ladder.py` |

## Audit, 10 December. Six independent checks reproduced every table and changed 3 theorem statements, 1 rate and 1 constant

Six checkers re-derived the proofs and recomputed the numbers from the code and the stored outputs. Three read `THEORY_extension.md` and three read this file. Their scripts are in `audit_1210/`, with mine in the same folder. I confirmed each finding below before editing. The audit changed 73 lines of this file and 90 of `THEORY_extension.md`.

### Proofs

- Lemmas 1 to 3, Theorems 1, 2, 3, 7, 8 and 9, Corollaries 1.1 and 7.1, and Propositions 10 and 12 to 15 hold as stated.
- Theorem 4 part 3 had its ratio inverted. It now reads P_n^∞ / P_{n+1}^∞ → Λ*. Every number was right.
- Proposition 5 part 1 failed when the field contracts. At onset H the old lower bound was 0.253 against a stay probability of 0.242. It now uses the largest partial integral of L, and at λ = 0 it equals the stay probability.
- Conjecture 6 fails at A = 1.5H, where coarse loss goes 0.50, 0.40, 0.50 as the onset grows. It now assumes A ≥ 2H. All 24 tested groups meet that.
- Proposition 11 used 1/(2T) as the escape rate, which holds only for a high barrier. With the principal eigenvalue the predicted SDE fall is within 0.004 of the measured one at all four κ. Before, it missed by 0.13 at κ = 0.25.
- Daniel's whole-example proof (`PROOF_whole_example.md` on the team's `main`) holds by hand and numerically (`audit_1210/daniel_proof_check.py`). Formula (F) matches the integrated flow to 3·10⁻¹⁵. Fixes for the team's own files are in `TEAM_DOC_FIXES.md`.
- Added hypotheses: a kernel with finite first moment, central symmetry in ℝ^D, the source-averaged limit and J ⊂ S(J) in Theorem 4, and the nearest-atom convention in Theorem 3.

### Code

- `team_theory_check.py` coded the constant C of the report's (17) wrongly. With the report's C the certificate needs m ≥ 94 at c = 35.5. No verdict changed. No bound fails in 140 exact runs, 147 of 168 cells have a Theorem 5.1 bound, and the same 6 runs are certified.
- The Theorem 5.1 bound now uses the best θ. At onset 0.25a it is 2·10⁻⁵, not 6·10⁻¹².
- `theory_ext2_check.py rem` used one seed for every cell, which raised E w₀ by about 0.005. The Theorem 7 tables now use independent draws. The law constant runs from 1.03 to 1.06.
- The Theorem 9 row labelled "source in the pair" measured the source as nearest. It is relabelled, with the in-pair row added.
- `sd_eval.py` failed on CLIP features under transformers 5. I fixed it before the queue scored anything. Its commit level is now a Spearman–Kärber mean. The first crossing put cat × dog at 2.65 on one seed, against 2.03.

### Experiments

- Every table reproduces from the stored outputs. Most edits were headings that claimed more than their tables and last-digit numbers.
- The 51 of 54 in the headline is a consistency check of the exact S-PL solution from the exact sampler's onset state. The fine window alone lands within one grid step in 48 of 54.
- Gate 2's slope over all classes mixes the scale of two data families. Within FashionMNIST the interpolation peak follows the class's fine window with slope 0.86.
- The four hierarchies with spread fine gaps sit outside the headline. Seven of their eight best onsets are within one grid step, and one misses by four.
- C11 has no exact-score SDE baseline. C12's autoencoder trained on the images the sampler held out. T5's cross-pair share is measured on sampler outputs.
- Each trained net has one seed. Onset grids step by a factor of 1.27 for the trained nets and 1.3 on FashionMNIST, so one grid step is 27% to 30%.
- The team's rule of 10 December allows only the trained denoiser at sampling time. Every headline I figure uses the training set at sampling time, so under that rule those figures are theory references. The trained-net sections D and F follow the rule.
