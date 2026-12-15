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

## H10. With 10 levels the peak stays at 1.18 to 1.23 fine windows, and the most changes fall from 0.052 at the class level to 0 at the top two levels

Script `hierL_cond.py`, which builds a hierarchy of any depth. It uses three new options of `onset_lib.py`: `levels`, `fp64` and `predictors`. Queue `run_hL.sh`. Outputs `out/hierL{6,10}_b2M128_ratio3_d32_s{0,1,2}.json`. Figure `fig_hierL_depth.py`.

Every level above the points splits in two. Each class has 128 points in 32 dimensions. The gaps grow by 3 per level, from 1 up to 3⁹ = 19,683. Ten levels give 512 classes and 65,536 points. I ran 3 seeds at κ = 0.5 and κ = 1. A 10-level run took 32 minutes to 3 hours and peaked at 2.3 GB. The six-level runs took a minute each.

Distances here are in float64. The team's code computes |x − y|² as |x|² − 2x·y + |y|² in float32. At 10 levels |y|² reaches about 4 × 10⁸, so float32 rounding is larger than the fine gaps. At 4 levels the two precisions give the same windows, peaks and damage, and I within 0.008. Without `--fp64`, `hierL_cond.py --levels 4` reproduces `hier4_cond.py` exactly.

| κ = 0.5 | 4 levels | 6 levels | 10 levels |
|---|---|---|---|
| Onset of the I peak (fine windows) | 1.15 to 1.19 | 1.14 to 1.23 | 1.18 to 1.23 |
| I at the peak | 0.81 to 0.86 | 0.80 to 0.86 | 0.79 to 0.82 |
| Changes at the peak, any level | 0 | 0 | 0 |
| Most class changes | 0.064 | 0.063 | 0.052 |
| Most level 2 changes | 0.020 | 0.025 | 0.020 |
| Most level 3 changes | 0.005 | 0.008 | 0.009 |
| Most level 4 changes | | 0.002 | 0.003 |
| Most level 5 changes | | 0 | 0.0013 |
| Most level 6 and 7 changes | | | 0.0007 |
| Most level 8 and 9 changes | | | 0 |

Ranges are over seeds. The most changes are the largest seed mean over onsets, with the full-noise onset left out. A level 6 or 7 value of 0.0007 is one sample out of 1,536.

Depth does not move the peak, but the onset grid limits how well I place it. The grid steps by a factor 1.25, and all 9 runs at 4, 6 and 10 levels peak on the same grid point, 0.75 fine half-gaps. So 1.14 to 1.23 is the seed spread of the fine window under that point. The neighbours sit near 0.95 and 1.5 fine windows, with I only 0.02 to 0.04 lower. The deeper runs now queued add 17 onsets from 0.6 to 2.0 fine windows to settle this. At κ = 1 the 10-level peak is at 0.94 to 0.98 fine windows with I = 0.58 to 0.62, as at 4 levels.

Each coarser level changes less, all the way up. Changes fall by about 2.5 per level from the class to level 4, then to one sample, then to none. Past the class window 0.58 to 0.91 of samples are copies, and a copy keeps every level. Of the class changes, 71% to 79% start from a nearest image at the onset that is already in another class. At 4 levels almost all of them do.

The windows keep the gap ratio through the middle levels. Seed means are 15, 46, 134, 413, 1,233, 3,539, 9,332, 21,701 and 40,080 fine windows from the class to level 9. Each is 2.9 to 3.1 times the one below up to level 6. The ratio then falls to 2.6, 2.3 and 1.8 at the top, where a level has only 2 to 8 members. The window law predicts every window within 1% to 16%, always below.

The exact S-PL solution `events()` stays accurate where the best onset lives. Up to the class window it matches I within 0.005 to 0.008 on average at κ = 0.5. It puts 98% of trajectories in the right category, and its peak is the sampler's peak in all 6 runs. Above the class window it misses I by up to 0.38 and gets 78% to 86% of categories right. Float64 also helps at 4 levels. On the same seed the mean I error up to the class window falls from 0.035 to 0.012 at κ = 0.5, and from 0.052 to 0.030 at κ = 1. The events() numbers in O1 come from float32 runs, so they understate this predictor.

## H14. At 12 and 14 levels the peak stays at 0.71 to 0.78 half-gaps, and no level above the seventh ever changes

I ran binary hierarchies with 65,536 points at 12 levels (2,048 classes, 32 points per class) and 14 levels (8,192 classes, 8 points per class). The 10-level controls use the same points per class. All use float64, κ = 0.5 and 1, 3 seeds, and 17 extra onsets from 0.6 to 2.0 fine windows. With more classes than samples, the 512 starts come from 512 random classes. Files: `out/hierL{10,12}_b2M32_*` and `out/hierL{10,14}_b2M8_*`. Peak memory was 2.3 to 2.7 GB; a 14-level seed took about an hour.

| κ = 0.5 | 10 levels, 32 per class | 12 levels, 32 per class | 10 levels, 8 per class | 14 levels, 8 per class |
|---|---|---|---|---|
| Peak (fine windows) | 1.00 to 1.05 | 1.03 to 1.06 | 0.76 to 0.87 | 0.73 to 0.79 |
| Peak (half-gaps) | 0.72 to 0.76 | 0.75 to 0.78 | 0.70 to 0.79 | 0.71 to 0.75 |
| I at the peak | 0.73 to 0.76 | 0.72 to 0.76 | 0.52 to 0.54 | 0.52 to 0.65 |
| Changes at the peak, any level | 0 | 0 | 0 | 0 |
| Most class changes | 6.6% | 6.1% | 6.5% | 6.5% |
| Level 2 | 2.7% | 2.7% | 3.1% | 2.9% |
| Level 3 | 1.0% | 1.0% | 1.4% | 1.6% |
| Level 4 | 0.3% | 0.3% | 0.5% | 0.4% |
| Levels 5 and 6 | 0.1% to 0.2% | 0.1% or less | 0.1% or less | 0.3% or less |
| Levels 7 and up | 1 sample or none | 1 sample or none | 0 | 0 |

Ranges are over seeds. The peak is the parabola fit of K1, searched below the class window. The most changes are the seed mean at each onset, maximised over onsets, full noise left out.

Depth still moves nothing. The peak at 12 levels matches 10 levels at the same points per class, and so does 14. At κ = 1 the peaks are 0.81 to 0.94 fine windows at 32 points per class and 0.62 to 0.67 at 8.

Changes fall about 2.5 times per level for the first three levels, then reach zero. At 14 levels, levels 7 to 13 never change in any seed. These maxima come from onsets far above the class window, where the 24-step solver is off but L is not (C24).

The windows keep the gap ratio of 3 almost to the top. At 14 levels the ratio between neighbouring windows is 2.9 to 3.1 up to level 11. It falls to 2.3 and 1.7 only at the top two levels, which have 4 and 2 branches. Ten and 12 levels show the same drop at their own top two. So the compression in H10 is a top-of-tree effect, not a depth effect.

## K1. The peak sits at 0.65 to 0.82 half-gaps from 8 to 512 points per class, so 1.2 fine windows holds only near 128

I ran four-level binary hierarchies (gap ratio 3, 32 dimensions, float64, 3 seeds) with 8, 32, 128 and 512 points per class. Each run adds 17 onsets from 0.6 to 2.0 fine windows, a step of 1.08. The peak is a parabola in log onset through the 5 points around the top, searched below the class window. The half-gap h is half the median distance from an image to its nearest image in the same class. Files: `out/hierL4_b2M{8,32,128,512}_ratio3_d32_s{0,1,2}.json`.

| Points per class | Peak, κ = 0.5 (fine windows) | Peak, κ = 0.5 (half-gaps) | Peak, κ = 1 (half-gaps) | Fine window / h | I at the κ = 0.5 peak |
|---|---|---|---|---|---|
| 8 | 0.70 to 0.82 | 0.65 to 0.80 | 0.54 to 0.76 | 0.94 to 1.00 | 0.53 to 0.56 |
| 32 | 0.97 to 1.14 | 0.69 to 0.82 | 0.59 to 0.65 | 0.68 to 0.72 | 0.73 to 0.74 |
| 128 | 1.21 to 1.30 | 0.77 to 0.82 | 0.62 to 0.64 | 0.63 to 0.64 | 0.82 to 0.86 |
| 512 | 1.30 to 1.33 | 0.75 to 0.77 | 0.64 to 0.66 | 0.57 to 0.58 | 0.86 to 0.91 |

Ranges are over seeds. No sample changes class at any peak.

The peak follows the half-gap, not the fine window (`out/fig_hierM_collapse.png`, made by `fig_hierM_collapse.py`). In half-gaps it stays at 0.65 to 0.82 while the number of points per class grows 64 times. In fine windows it climbs from 0.7 to 1.3. The reason is the window law: the fine window shrinks against h as the number of competitors K grows, by about 1/√(ln K). So "1.2 fine windows" is the 128-point case of a fixed onset near 0.77 half-gaps. This matches O1, where 0.77 times the nearest-neighbour half-gap was already the best single-number rule.

Depth does not change this. With the same dense band and 3 seeds, 10 and 14 levels with 8 points per class peak at 0.70 to 0.79 half-gaps, and 10 and 12 levels with 32 points per class at 0.72 to 0.78 (H14).

At κ = 1 the peak sits at 0.54 to 0.76 half-gaps, about 0.83 times the κ = 0.5 value. T1 predicts 0.84.

## C24. The 24-step solver inflates I above 3 fine windows by 3 to 5 times, and leaves the peak and damage alone

I reran one four-level hierarchy (seed 0, float64) with 96 sampler steps below the onset instead of 24. Files: `out/chk_steps24.json` and `out/chk_steps96.json`.

| Onset range | I, 24 vs 96 steps | L, 24 vs 96 steps |
|---|---|---|
| Up to 2.9 fine windows at κ = 0.5 | within 0.006 | equal |
| Up to 1.5 fine windows at κ = 1 | within 0.006 | equal |
| 4.5 to 105 fine windows, κ = 0.5 | 0.08 to 0.15 vs 0.014 to 0.037 | within 0.008 |
| 2.3 to 105 fine windows, κ = 1 | 0.12 to 0.19 vs 0.021 to 0.053 | within 0.006 |
| Full noise, κ = 0.5 and 1 | 0.21 and 0.36 vs 0.05 and 0.09 | within 0.02 |

The peak and the damage numbers hold. The I tail at large onsets does not. With 24 steps, the exact-score reference from a large onset already ends off the training images. So most "new images" there are solver error, and copies past the class window are near 0.9, not 0.58 to 0.91. In the deep hierarchies this tail swings with the gap ratio and can top the real peak: at 12 levels and κ = 1 it reaches I = 0.55 at 440,000 fine windows. From here on I search for the peak only below the class window.

## X2. Damage at the peak stays under 3% while the class window is above 1.2 half-gaps, at 4 to 8 levels and 8 to 512 points per class

I ran the hierarchies with crowded windows: gap ratios 2, 1.5, 1.25, 1, 0.75 and 0.5 at 4 levels, and 2 to 1 at 6 and 8 levels. Each has 128 points per class, 3 seeds, the dense onset band, κ = 0.5 and float64. At ratio 1 every level has the same gap. Below 1 the classes overlap. Files: `out/hierL{4,6,8}_b2M128_ratio*_d32_s*.json`. I search for the peak below 3 fine windows, under C24's bound.

| Ratio | Levels | Class window (fine windows) | Peak (half-gaps) | L at the peak | L reaches 0.1 at (fine windows) | Best onset (fine windows) |
|---|---|---|---|---|---|---|
| 3 | 4 | 12.3 to 14.3 | 0.77 to 0.82 | 0 | never | 1.18 |
| 2 | 4 | 6.7 to 7.6 | 0.69 to 0.80 | 0 | 12 to 21, or never | 1.02 to 1.17 |
| 2 | 6 | 8.0 to 8.1 | 0.73 to 0.76 | 0 to 0.002 | 15 to 47, or never | 1.10 to 1.27 |
| 1.5 | 4 | 4.2 to 4.6 | 0.78 to 0.80 | 0 to 0.004 | 5.2 to 7.2 | 1.18 to 1.23 |
| 1.5 | 6 | 4.9 to 5.1 | 0.72 to 0.76 | 0.002 to 0.004 | 5.8 to 10.5 | 1.15 to 1.18 |
| 1.5 | 8 | 4.6 to 5.1 | 0.65 to 0.73 | 0.002 to 0.004 | 5.8 to 7.4 | 1.02 to 1.18 |
| 1.25 | 4 | 3.2 to 3.4 | 0.74 to 0.79 | 0 to 0.012 | 4.1 to 5.2 | 1.18 to 1.27 |
| 1.25 | 6 | 3.4 to 3.7 | 0.71 to 0.75 | 0 to 0.012 | 3.8 to 5.0 | 1.10 to 1.18 |
| 1.25 | 8 | 3.3 to 3.6 | 0.70 to 0.73 | 0 to 0.010 | 3.2 to 4.1 | 1.10 to 1.18 |
| 1 | 4 | 2.2 to 2.4 | 0.72 to 0.75 | 0.014 to 0.035 | 2.2 to 2.9 | 1.15 to 1.23 |
| 1 | 6 | 2.2 to 2.3 | 0.72 to 0.73 | 0.008 to 0.025 | 2.2 to 2.3 | 1.10 to 1.20 |
| 1 | 8 | 2.0 to 2.2 | 0.67 to 0.72 | 0.014 to 0.037 | 1.8 to 2.1 | 1.08 to 1.25 |
| 0.75 | 4 | 1.5 to 1.6 | 0.65 to 0.77 | 0.061 to 0.111 | 1.0 to 1.9 | 1.10 to 1.20 |
| 0.5 | 4 | 1.1 to 1.2 | 0.57 to 0.74 | 0.23 to 0.31 | 0.52 to 0.65 | 0.51 to 0.65 |

The peak holds at 0.65 to 0.82 half-gaps from ratio 3 down to ratio 0.75. Damage at the peak tracks the class window and not the depth. At ratio 1 the seed-mean L at the peak is 0.022 at 4 levels, 0.020 at 6 and 0.024 at 8. The 10% limit comes before the peak in no run down to ratio 1, in 1 of 3 at ratio 0.75 and in all 3 at ratio 0.5. There the best onset drops to 0.5 to 0.65 fine windows and gives up 0.05 to 0.08 of I. T5 put the threshold at a class window of 1.6 fine windows with 3 levels. At 128 points per class it holds at 4, 6 and 8 levels.

Depth acts above the peak. At ratio 1 the onset where L reaches 0.1 falls from 2.2 to 2.9 fine windows at 4 levels to 1.8 to 2.1 at 8. The margin over the peak shrinks from a factor 2.2 to 1.7. Upper levels change more as well. At ratio 1 and 8 levels the largest change rates below 3 fine windows run 0.12, 0.10, 0.08, 0.06, 0.04 and 0.02 from level 2 up. At ratio 1.5 nothing above level 3 changes.

The threshold is a class window in half-gaps, not in fine windows. I added 8, 32 and 512 points per class at ratios 1 and 1.5, at 4 levels. At 8 points and ratio 1 the class window is 1.47 fine windows, below T5's 1.6, and L at the peak is 0.005. At 128 points and ratio 0.75 it is 1.58 fine windows and L is 0.085. In half-gaps the two sit at 1.24 and 0.96, and the order is right. Over all 27 dense-band hierarchies the rank correlation of L at the peak with the class window in half-gaps is −0.88.

| Class window (half-gaps) | Hierarchies | L at the peak, seed mean |
|---|---|---|
| 0.65 | 4 levels, ratio 0.5 | 0.255 |
| 0.96 | 4 levels, ratio 0.75 | 0.085 |
| 1.24 to 1.50 | ratio 1: 8 to 512 points per class, 4 to 8 levels | 0.005 to 0.025 |
| 2.1 to 3.1 | ratios 1.25 and 1.5 | 0 to 0.006 |
| 4.5 to 8.9 | ratios 2 and 3, 4 to 14 levels | 0 to 0.001 |

The peak sits at 0.63 to 0.79 half-gaps in all 27, on the grid. So the hierarchy rule reads: start smoothing at 0.75 half-gaps, and the 10% limit binds first only when the class window is below about 0.9 half-gaps.

The forward-noise model in `theory/ta_tb_hier.py` predicted this table before the runs. It noises training points to the onset and runs both finishes, with no sampler prefix. At 4 levels its seed-mean peak sits within 0.04 half-gaps of the measured one, and its L at the peak within 0.007, at every ratio from 0.75 to 3. At ratio 0.5 it puts the peak at 0.48 to 0.61 half-gaps, about 0.1 low. The hierarchy row's predicted cell now has a source that needs no sampler run.

## X2b. Damage at the peak is one curve of the class window in half-gaps, and class flips pass 10% only below about 0.8 half-gaps

I filled the gap between ratio 0.75 and 1 at 4 levels, with 8, 128 and 512 points per class (Q12 in `QUEUE_next.md`), and ran 10 levels at ratios 1 and 1.5 (Q9, Q10). These runs store both damage rules: the 0.8 rule and class flips alone. Peak on the grid, κ = 0.5, seed mean.

| Points per class | Ratio | Class window (half-gaps) | L at the peak, 0.8 rule | Flips at the peak |
|---|---|---|---|---|
| 512 | 0.6 | 0.73 | 0.107 | 0.090 |
| 128 | 0.6 | 0.75 | 0.148 | 0.115 |
| 8 | 0.6 | 0.78 | 0.141 | 0.089 |
| 8 | 0.7 | 0.86 | 0.073 | 0.068 |
| 128 | 0.7 | 0.88 | 0.079 | 0.065 |
| 512 | 0.7 | 0.88 | 0.067 | 0.053 |
| 8 | 0.8 | 0.97 | 0.057 | 0.042 |
| 128 | 0.8 | 1.05 | 0.076 | 0.058 |
| 512 | 0.8 | 1.06 | 0.051 | 0.039 |
| 8 | 0.9 | 1.10 | 0.026 | 0.021 |
| 128 | 0.9 | 1.24 | 0.036 | 0.027 |
| 512 | 0.9 | 1.27 | 0.036 | 0.029 |

At equal class window the three point counts agree within 0.045. Under the 0.8 rule L at the peak reaches 0.1 near 0.85 half-gaps. Counting flips alone it reaches 0.1 near 0.75. The confidence clause adds 7% to 58% to L in crowded hierarchies too, median 27%, though the classifier is the exact posterior.

Depth acts through the class window. At 10 levels and 32 points per class, ratio 1, the class window falls to 1.13 to 1.18 half-gaps. L at the peak rises to 0.041, and flips to 0.036, both on the curve above. The onset where L reaches 0.1 sits at 1.07 to 1.15 half-gaps, at the class window itself. At 10 levels and 128 points per class the class window is 1.23 half-gaps and L at the peak 0.020. At ratio 1.5 and 10 levels L at the peak stays at 0.005.

FashionMNIST follows the same rule (Q13). Five crowded class sets put the class window at 0.81 to 0.84 half-gaps. Flips at the peak run 0.143 for 4 tops classes, 0.131 for 5, and 0.072 to 0.113 for the three 2-class pairs. At equal class window the pairs flip less than the larger sets. One set of 5 falls under 0.08, so stop rule S3 does not fire. Two more pairs sit at 0.91 and 0.92 half-gaps: Shirt with T-shirt flips 0.053 and Sandal with Sneaker 0.076, both under the limit. All 10 classes put the class window at 1.12 half-gaps and flip 0.100 at the peak, more than any 2- to 4-class set near that window. The number of classes raises flips at equal class window.

All configurations now carry the flips-only rule. I reran the 33 crowded hierarchy runs made before it existed: same seeds, identical I and L, originals in `out/pre_flip/`. `out/fig_classwin.png` plots flips at the peak against the class window in half-gaps, as seed means. On 14 December at 12:45 it held 111 points: 57 hierarchies, 39 FashionMNIST sets and 15 MNIST sets. The rank correlation is −0.832. It was −0.915 over the first 72. The sets of 6 to 10 classes from Q18 to Q21 sit high at windows of 0.8 to 1.1. FashionMNIST sits about 0.04 above the hierarchies at equal class window. At 1.56 to 1.94 half-gaps it keeps 0.031 to 0.057 of flips. The hierarchies have 0.011 to 0.018 at 1.37 to 1.50 half-gaps and 0.005 or less from 2.08 up. The 4 MNIST sets sit on the hierarchy points (Q11).

## X1κ. The peak sits at 0.80, 0.80, 0.68 and 0.63 half-gaps for κ = 0.25, 0.5, 0.75 and 1, so the T1 factor holds only from 0.5 up

I ran the 4-level hierarchy (128 points per class, ratio 3, 3 seeds, dense band) at four κ values. Files: `out/hierL4_b2M128_ratio3_d32_s*_k4.json`.

| κ | Peak (half-gaps) | Peak (fine windows) | I at the peak | Over the κ = 0.5 peak | T1 factor | Forward-noise model (half-gaps) |
|---|---|---|---|---|---|---|
| 0.25 | 0.76 to 0.84 | 1.18 to 1.32 | 0.90 to 0.92 | 0.99 | 1.09 | 0.80 to 0.84 |
| 0.5 | 0.77 to 0.82 | 1.21 to 1.30 | 0.82 to 0.86 | 1 | 1 | 0.75 to 0.76 |
| 0.75 | 0.65 to 0.73 | 1.03 to 1.13 | 0.72 to 0.78 | 0.84 | 0.92 | 0.68 to 0.72 |
| 1 | 0.62 to 0.64 | 0.96 to 1.01 | 0.63 to 0.66 | 0.78 | 0.84 | 0.64 to 0.65 |

No sample changes class at any peak. The forward-noise model lands within 0.05 half-gaps at every κ. The ratio to κ = 0.5 does not follow T1 below 0.5: the peak stops rising, and only I does. From 0.5 to 1 the peak falls by a factor 0.78, against T1's 0.84.

## X1 on FashionMNIST. The dense band puts the peak at 0.64 to 0.88 half-gaps in 11 sets, and starting at 0.77 half-gaps loses at most 0.022 of I

I reran the 11 FashionMNIST sets with the dense onset band, all predictors and outputs saved (`run_condition` now also saves each output's class and the exact-finish reference). Files: `out/fmnist_cond_*_d17.json` and `_outputs.npz`. κ = 0.5, damage under the stored 0.8 rule, peak below 3 fine windows.

| Set | Class window (half-gaps) | Peak (half-gaps) | Peak (fine windows) | I at the peak | L at the peak | I lost at 0.77 half-gaps |
|---|---|---|---|---|---|---|
| Shirt, Coat, Pullover | 0.74 | 0.69 | 1.20 | 0.592 | 0.195 | 0.016 |
| Base set, 300 per class | 1.06 | 0.81 | 1.23 | 0.586 | 0.186 | 0.002 |
| Base set, 100 per class | 1.08 | 0.68 | 1.01 | 0.530 | 0.188 | 0.005 |
| Base set, 1,000 per class | 1.10 | 0.64 | 1.02 | 0.668 | 0.129 | 0.020 |
| Base set, 3,000 per class | 1.12 | 0.72 | 1.22 | 0.699 | 0.162 | 0.002 |
| Base set, 6,000 per class | 1.19 | 0.65 | 1.09 | 0.729 | 0.123 | 0.022 |
| Sneaker, Sandal, Ankle boot | 1.20 | 0.71 | 1.22 | 0.727 | 0.131 | 0.010 |
| T-shirt, Shirt, Trouser, Dress | 1.21 | 0.72 | 1.19 | 0.752 | 0.084 | 0.008 |
| Pullover, Coat, Sneaker, Ankle boot | 1.64 | 0.88 | 1.51 | 0.770 | 0.102 | 0.015 |
| Sandal, Bag, Trouser, Dress | 1.66 | 0.79 | 1.36 | 0.752 | 0.092 | 0.003 |
| Sneaker, Ankle boot, T-shirt, Pullover | 1.96 | 0.82 | 1.39 | 0.830 | 0.039 | 0.002 |

The peak sits at 0.64 to 0.88 half-gaps, with a median of 0.72. Ten of 11 sets fall in 0.55 to 0.85, against 9 predicted in `QUEUE_next.md`. A fixed onset of 0.77 half-gaps loses 0.002 to 0.022 of I. Damage at the peak tracks the class window in half-gaps, as in the hierarchies: the rank correlation is −0.92. At equal class window it runs higher than in the hierarchies: 0.08 to 0.13 at 1.2 half-gaps, against 0.005 to 0.025 at 1.24 to 1.50. R1 shows why.

The forward-noise model in `theory/ta_fmnist.py` sits low in all 11 sets and within 0.10 half-gaps in 3. It scores damage against the source image's class, which overstates L. The in-run forward-noise events predictor peaks at 0.59 to 0.87 half-gaps.

## R1. Counting class flips alone, the damage limit binds before the peak in 1 to 3 of 11 sets, not 8

I rescored the saved outputs of the 11 sets under 5 damage rules and 3 classifiers (`r1_conf.py`, `out/r1_conf.json`). The rule is a class change, or a confidence drop below c from a reference at or above c. The 2 new classifiers repeat the training loop under seeds 1 and 2, and their held-out accuracy is within 0.01 of the first. The rescoring reproduces the stored L exactly under the 0.8 rule.

| Set | Peak, flips alone (half-gaps) | L at the peak, flips alone | Limit first, flips alone | Peak, 0.8 rule | L at the peak, 0.8 rule | Limit first, 0.8 rule | Real test images below 0.8 |
|---|---|---|---|---|---|---|---|
| Sneaker, Ankle boot, T-shirt, Pullover | 0.81 to 0.82 | 0.025 to 0.041 | 0 of 3 | 0.79 to 0.82 | 0.039 to 0.049 | 0 of 3 | 0.07 |
| Sandal, Bag, Trouser, Dress | 0.78 to 0.83 | 0.049 to 0.070 | 0 of 3 | 0.78 to 0.82 | 0.070 to 0.096 | 0 of 3 | 0.04 |
| Pullover, Coat, Sneaker, Ankle boot | 0.88 to 0.89 | 0.049 to 0.057 | 0 of 3 | 0.88 to 0.90 | 0.096 to 0.102 | 3 of 3 | 0.16 |
| T-shirt, Shirt, Trouser, Dress | 0.73 to 0.79 | 0.049 to 0.062 | 0 of 3 | 0.72 to 0.78 | 0.082 to 0.094 | 0 of 3 | 0.24 |
| Base set, 3,000 per class | 0.76 to 0.77 | 0.072 to 0.084 | 0 of 3 | 0.58 to 0.72 | 0.104 to 0.162 | 3 of 3 | 0.22 |
| Base set, 6,000 per class | 0.68 to 0.69 | 0.064 to 0.072 | 0 of 3 | 0.64 to 0.66 | 0.109 to 0.123 | 3 of 3 | 0.22 |
| Sneaker, Sandal, Ankle boot | 0.72 to 0.74 | 0.070 to 0.086 | 0 of 3 | 0.71 | 0.125 to 0.131 | 3 of 3 | 0.09 |
| Base set, 1,000 per class | 0.66 to 0.69 | 0.061 to 0.066 | 0 of 3 | 0.60 to 0.66 | 0.107 to 0.129 | 3 of 3 | 0.22 |
| Base set, 300 per class | 0.79 to 0.80 | 0.090 to 0.102 | 2 of 3 | 0.80 to 0.82 | 0.162 to 0.186 | 3 of 3 | 0.22 |
| Base set, 100 per class | 0.67 to 0.68 | 0.097 to 0.117 | 1 of 3 | 0.66 to 0.74 | 0.160 to 0.207 | 3 of 3 | 0.22 |
| Shirt, Coat, Pullover | 0.72 to 0.76 | 0.143 to 0.146 | 3 of 3 | 0.64 to 0.69 | 0.178 to 0.195 | 3 of 3 | 0.43 |

Ranges and counts are over the 3 classifiers, at κ = 0.5. Under the 0.8 rule the limit binds first in 8 of 11 sets with every classifier. Under flips alone it binds first in 1 set with every classifier and in 3 with any. The other thresholds fall between: 2 to 3 sets at 0.5, 5 to 8 at 0.7, 8 to 10 at 0.9. At κ = 1 the counts are 0 to 2 under flips alone and 5 to 8 under the 0.8 rule.

The 0.8 rule also flags 4% to 43% of real test images. So "8 of 11" is a statement about the confidence clause. Counting class changes only, FashionMNIST behaves like the hierarchies. The best onset is the peak in 8 to 10 of 11 sets, at 0.66 to 0.89 half-gaps, median 0.76. The limit binds first only where the class window is at or below 1.1 half-gaps. This fires stop rule S2 in `QUEUE_next.md`, in the 3 sets `QUEUE_next.md` named.

## R2. With 24,576 trajectories the most changes per level fall by 2.5, 3.1, 3.5 and 4.1, so the decay steepens with height

I reran the 6-level hierarchy (128 points per class, ratio 3) with 4,096 trajectories per seed over 6 seeds, no predictors. Files: `out/hierL6_b2M128_ratio3_d32_s*_n4096.json`. The table gives the largest change rate over all onsets, κ = 0.5, seed mean.

| Level | Class | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Most changes, all onsets | 0.0535 | 0.0211 | 0.0069 | 0.0020 | 0.0005 |
| Factor to the next level up | 2.5 | 3.1 | 3.5 | 4.1 | |
| Most changes, onsets below the class window | 0.0373 | 0.0048 | 0 | 0 | 0 |

Per seed the class level runs 0.050 to 0.061 and level 5 runs 0.0002 to 0.0010. The decay is not geometric. The factor grows by about 0.5 per level. The top level does change, at a rate near 0.0005, or 2 trajectories in 4,096. So the zeros of H10 at the top levels were sample-size zeros. Below the class window only the class and the level above it ever change.

## Q7. With 4 seeds the flips-only peak averages 0.70 to 0.83 half-gaps per set, and starting at 0.77 half-gaps loses at most 0.016 of I

I reran the 7 full FashionMNIST sets under seeds 1 to 3, with no predictors. Each set now has 2,048 trajectories. Seed 0 comes from Q5 and R1, with the first classifier. Files: `out/fmnist_cond_*_d17_s{1,2,3}.json`. Everything is at κ = 0.5.

| Set | Peak, flips alone, seeds 0 to 3 (half-gaps) | Mean | Spread | L at the peak, flips alone, seed mean | Limit first, flips alone | Peak spread, 0.8 rule |
|---|---|---|---|---|---|---|
| Base set, 6,000 per class | 0.68, 0.74, 0.67, 0.73 | 0.71 | 0.08 | 0.075 | 0 of 4 | 0.12 |
| Shirt, Coat, Pullover | 0.74, 0.72, 0.76, 0.68 | 0.73 | 0.07 | 0.152 | 4 of 4 | 0.26 |
| Sneaker, Ankle boot, T-shirt, Pullover | 0.82, 0.83, 0.84, 0.84 | 0.83 | 0.02 | 0.031 | 0 of 4 | 0.17 |
| Pullover, Coat, Sneaker, Ankle boot | 0.88, 0.89, 0.66, 0.69 | 0.78 | 0.23 | 0.057 | 0 of 4 | 0.23 |
| T-shirt, Shirt, Trouser, Dress | 0.73, 0.74, 0.70, 0.85 | 0.76 | 0.15 | 0.059 | 0 of 4 | 0.04 |
| Sandal, Bag, Trouser, Dress | 0.83, 0.65, 0.78, 0.70 | 0.74 | 0.18 | 0.036 | 0 of 4 | 0.14 |
| Sneaker, Sandal, Ankle boot | 0.74, 0.78, 0.77, 0.83 | 0.78 | 0.08 | 0.081 | 0 of 4 | 0.08 |

The set means average 0.76 half-gaps. The standard error of a set mean is 0.005 to 0.062 half-gaps, and under 0.05 in 6 of 7 sets. `QUEUE_next.md` breaks Q7 when 4 seeds disagree by more than 0.15 half-gaps. That fires in 2 sets under flips alone and in 3 under the 0.8 rule.

The location moves and the value does not. Starting every seed at 0.77 half-gaps loses at most 0.016 of flips-only I, median 0.005, over 21 runs. Under the 0.8 rule it loses at most 0.042, median 0.010, over 28 runs. Both are measured against the noisy grid maximum, so they are upper bounds.

L at the peak under flips alone varies by 0.011 to 0.056 across seeds within a set. The limit binds first in Shirt, Coat, Pullover in all 4 seeds, and in no other set in any seed. That is R1's count of 1 with every classifier.

On the base set I also ran κ = 0.25 and 0.75 under seed 0.

| κ | 0.25 | 0.5 | 0.75 | 1 |
|---|---|---|---|---|
| Peak, 0.8 rule (half-gaps) | 0.60 | 0.65 | 0.60 | 0.65 |
| Peak, flips alone (half-gaps) | 0.88 | 0.68 | 0.74 | 0.72 |
| I at the peak, flips alone | 0.824 | 0.779 | 0.705 | 0.619 |

The hierarchy peak falls from 0.80 to 0.63 half-gaps between κ = 0.5 and 1 (X1κ). On this set it stays within 0.05 under the 0.8 rule. The flips-only peak at κ = 0.25 sits on a plateau: I is 0.811 to 0.824 from 0.60 to 0.88 half-gaps. Starting at 0.77 half-gaps loses 0.008 of flips-only I at κ = 0.25 and 0.001 at κ = 0.75. I at the peak falls by 0.045, 0.074 and 0.086 per step of 0.25 in κ.

## Q11. On 4 MNIST digit sets the flips-only peak sits at 0.61 to 0.72 half-gaps, and flips there follow the hierarchy curve

I ran 4 MNIST digit sets through `fmnist_cond.py` with the dense band, 512 trajectories and seed 0. The first 3 sets pair their digits in 2 groups. Digits 3, 5, 8 have no groups. The sets hold 17,403 to 24,848 training images. Each run took 6 to 14 minutes. Files: `out/fmnist_cond_mnist_*_d17.json`. Everything is at κ = 0.5.

| Digits | Classifier accuracy | Class window (half-gaps) | Peak, flips alone | L at the peak, flips alone | L = 0.1, flips alone | Peak, 0.8 rule | L at the peak, 0.8 rule | Limit first, 0.8 rule | I lost at 0.77 half-gaps, flips alone |
|---|---|---|---|---|---|---|---|---|---|
| 3, 5, 8 | 0.988 | 0.79 | 0.69 | 0.088 | 0.72 | 0.58 | 0.100 | yes | 0.018 |
| 4, 9, 3, 5 | 0.989 | 0.86 | 0.72 | 0.064 | 0.82 | 0.64 | 0.082 | no | 0.010 |
| 2, 7, 4, 9 | 0.985 | 0.92 | 0.72 | 0.070 | 0.79 | 0.64 | 0.109 | yes | 0.007 |
| 0, 6, 1, 7 | 0.992 | 1.46 | 0.61 | 0.016 | 1.10 | 0.67 | 0.029 | no | 0.007 |

Q11 predicted the peak at 0.55 to 0.85 half-gaps in 3 of 4 sets. It lands there in 4 of 4 under both rules. At κ = 1 the flips-only peak sits at 0.67 to 0.77 half-gaps.

Counting flips alone, the limit never binds first. Under the 0.8 rule it binds first in 2 of 4, both at class windows of 0.92 half-gaps or less. That repeats R1.

At 0.79 to 0.92 half-gaps MNIST has 0.064 to 0.088 of flips at the peak. The hierarchies have 0.042 to 0.089 at 0.78 to 0.97. FashionMNIST has 0.053 to 0.143 at 0.81 to 0.92. At 1.46 half-gaps MNIST has 0.016, and the 4-level hierarchy at ratio 1 has 0.018 at the same window. So MNIST matches the hierarchies, and FashionMNIST's extra 0.04 is a property of that dataset.

## Q14. At ratios 0.9 and 0.8 depth raises flips at the peak by 0.023 to 0.062, and only by shrinking the class window

I ran 6 and 8 levels at ratios 0.9 and 0.8 with 128 points per class, and 10 levels at ratio 0.9 with 32 per class. Three seeds each, dense band, κ = 0.5. A 10-level run took 3.6 minutes.

| Ratio | Points per class | Levels | Class window (half-gaps) | Peak, flips alone (half-gaps) | L at the peak, flips alone | L = 0.1, flips alone (half-gaps) | 4-level curve at that window |
|---|---|---|---|---|---|---|---|
| 0.9 | 128 | 4 | 1.24 | 0.72 | 0.027 | 1.37 | 0.027 |
| 0.9 | 128 | 6 | 1.10 | 0.70 | 0.038 | 1.13 | 0.049 |
| 0.9 | 128 | 8 | 0.98 | 0.66 | 0.052 | 0.80 | 0.063 |
| 0.9 | 32 | 10 | 0.85 | 0.74 | 0.089 | 0.78 | 0.076 |
| 0.8 | 128 | 4 | 1.05 | 0.72 | 0.058 | 1.28 | 0.058 |
| 0.8 | 128 | 6 | 0.88 | 0.70 | 0.088 | 0.76 | 0.065 |
| 0.8 | 128 | 8 | 0.75 | 0.58 | 0.081 | 0.61 | 0.115 |

`QUEUE_next.md` breaks Q14 if L at the peak at 8 levels is within 0.01 of 4 levels at both ratios. It rose by 0.025 at ratio 0.9 and 0.023 at ratio 0.8. The 10-level runs at ratio 0.9 reach 0.089, with seeds at 0.068, 0.094 and 0.105.

Depth shrinks the class window. From 4 to 8 levels it falls from 1.24 to 0.98 half-gaps at ratio 0.9 and from 1.05 to 0.75 at ratio 0.8. The last column reads the 4-level, 128-per-class curve at the same window. All 14 deeper configurations with the dense band, from Q2, Q4, Q9, Q10 and Q14, sit −0.034 to +0.023 off it. Changing the points per class from 8 to 512 at 4 levels moves points by −0.035 to +0.003. So depth adds no damage beyond what the class window predicts.

The 10% flips limit closes on the peak. The L = 0.1 onset is 1.05 times the peak at 8 levels and ratio 0.8, and at 10 levels and ratio 0.9. Under the 0.8 rule it binds first at 8 levels and ratio 0.8, at 0.55 half-gaps against a peak at 0.58. The peak itself stays at 0.58 to 0.74 half-gaps.

## Q15. With 4 seeds, flips pass 10% at the peak only in the 3, 4 and 5 class sets of tops, at 0.120 to 0.152

I reran the 8 crowded sets of Q13 and the base set at 100 and 300 per class under seeds 1 to 3, with no predictors. Shirt, Coat, Pullover comes from Q7. Seed 0 of the two small base sets comes from R1. Files: `out/fmnist_cond_*_d17_s{1,2,3}.json`. Everything is at κ = 0.5.

| Set | Classifier accuracy | Class window (half-gaps) | Flips at the peak, seeds 0 to 3 | Mean | Peak, flips alone (half-gaps) | L = 0.1, flips alone (half-gaps) | Limit first |
|---|---|---|---|---|---|---|---|
| Shirt, Coat, Pullover | 0.841 | 0.75 | 0.146, 0.158, 0.145, 0.158 | 0.152 | 0.73 | 0.52 | 4 of 4 |
| Shirt, Pullover | 0.900 | 0.78 | 0.113, 0.074, 0.076, 0.078 | 0.085 | 0.77 | 0.80 | 1 of 4 |
| 4 tops | 0.814 | 0.80 | 0.143, 0.133, 0.125, 0.123 | 0.131 | 0.66 | 0.53 | 4 of 4 |
| Pullover, Coat | 0.912 | 0.82 | 0.080, 0.078, 0.078, 0.064 | 0.075 | 0.74 | 0.91 | 0 of 4 |
| Shirt, Coat | 0.893 | 0.84 | 0.072, 0.104, 0.121, 0.059 | 0.089 | 0.77 | 0.76 | 2 of 4 |
| 5 tops | 0.827 | 0.85 | 0.131, 0.133, 0.102, 0.113 | 0.120 | 0.73 | 0.61 | 4 of 4 |
| Shirt, T-shirt | 0.842 | 0.93 | 0.053, 0.076, 0.074, 0.072 | 0.069 | 0.85 | 1.05 | 0 of 4 |
| Sandal, Sneaker | 0.981 | 1.01 | 0.076, 0.049, 0.057, 0.051 | 0.058 | 0.74 | 0.98 | 0 of 4 |
| Base set, 100 per class | 0.924 | 1.05 | 0.097, 0.102, 0.093, 0.087 | 0.095 | 0.76 | 0.83 | 0 of 4 |
| Base set, 300 per class | 0.924 | 1.07 | 0.102, 0.080, 0.084, 0.105 | 0.093 | 0.83 | 0.90 | 2 of 4 |
| All 10 classes | 0.884 | 1.09 | 0.100, 0.105, 0.068, 0.078 | 0.088 | 0.70 | 0.72 | 2 of 4 |

Class windows and peaks are seed means. The class window moves by up to 0.09 half-gaps between seeds, because the measured window uses the run's own trajectories.

`QUEUE_next.md` breaks Q15 if the seeds of a set straddle 0.1 by more than 0.04 on both sides. No set does. The widest is Shirt, Coat, at 0.059 to 0.121. The seed-mean standard error is 0.003 to 0.014.

The class window does not place the 10% crossing on its own. The 3 sets of 3 to 5 tops pass it, at windows of 0.75 to 0.85 half-gaps. The 4 pairs at 0.78 to 0.93 half-gaps stay at 0.069 to 0.089. The tops sets have classifier accuracy 0.81 to 0.84. Shirt, T-shirt has 0.84 too and stays at 0.069. So a weak classifier over 3 or more similar classes adds the excess, which fits the split in `QUEUE_next.md` part 3.

The limit binds first in all 4 seeds only in the 3 tops sets. It binds first in 2 of 4 at Shirt, Coat, at 300 per class and at all 10 classes. All 10 classes sit at 1.09 half-gaps, just under stop rule S6's 1.1. The peak stays at 0.66 to 0.85 half-gaps in all 11 sets.

## Q16 and Q17. At ratio 1 the 10% flips onset stops at 1.04 to 1.07 half-gaps from 12 to 14 levels, 1.3 times the peak

I ran ratio 1 at 6, 8, 10 and 12 levels with 8 points per class, at 6 and 8 levels with 32, and at 14 levels with 8 under seed 0. Three seeds otherwise, dense band, κ = 0.5. The 14-level run took 22 minutes and peaked at 2.18 GB.

| Points per class | Levels | Class window (half-gaps) | Peak, flips alone (half-gaps) | L at the peak, flips alone | L = 0.1, flips alone (half-gaps) | L = 0.1 over the peak |
|---|---|---|---|---|---|---|
| 8 | 4 | 1.24 | 0.72 | 0.005 | 6.11 | 8.5 |
| 8 | 6 | 1.21 | 0.75 | 0.016 | 1.54 | 2.05 |
| 8 | 8 | 1.16 | 0.79 | 0.027 | 1.30 | 1.65 |
| 8 | 10 | 1.08 | 0.79 | 0.036 | 1.13 | 1.43 |
| 8 | 12 | 1.05 | 0.82 | 0.050 | 1.07 | 1.30 |
| 8 | 14 | 1.05 | 0.78 | 0.037 | 1.04 | 1.33 |
| 32 | 4 | 1.38 | 0.72 | 0.018 | 1.84 | 2.56 |
| 32 | 6 | 1.30 | 0.72 | 0.020 | 1.40 | 1.94 |
| 32 | 8 | 1.20 | 0.77 | 0.030 | 1.15 | 1.49 |
| 32 | 10 | 1.16 | 0.75 | 0.036 | 1.21 | 1.61 |

Stop rule S4 does not fire. The seed-mean L at the peak stays at 0.050 or less, under 0.08. The L = 0.1 onset stays at 1.30 times the peak or more, above 1.1. `QUEUE_next.md` predicted the onset would stop falling at 1.0 to 1.2 half-gaps and 1.3 times the peak or more. It holds at the edge: 1.30 at 12 levels.

The onset falls by 0.17, 0.06 and 0.03 half-gaps per 2 levels from 8 to 14 levels with 8 points per class. With 32 it stops at 1.15 to 1.21. From 10 levels up it sits at 0.99 to 1.06 times the class window, with 8, 32 and 128 points per class. This is T4 rule 3: damage from early commitment reaches 0.1 at the class window. The class window itself shrinks from 1.24 to 1.05 half-gaps over 4 to 14 levels.

## Q18. With all 10 FashionMNIST classes the peak stays at 0.62 to 0.71 half-gaps from 100 to 6,000 per class, and flips sit at 0.078 to 0.105

I ran all 10 classes at 100, 300, 1,000 and 3,000 per class, seed 0, no predictors. The 6,000 row is Q13. The classifier is the same at every size, accuracy 0.884. The largest new run took 6 minutes and peaked at 0.47 GB.

| Per class | Class window (half-gaps) | Peak, flips alone (half-gaps) | L at the peak, flips alone | L = 0.1, flips alone (half-gaps) | I lost at 0.77 half-gaps, flips alone | Peak, 0.8 rule | L at the peak, 0.8 rule |
|---|---|---|---|---|---|---|---|
| 100 | 0.95 | 0.64 | 0.086 | 0.68 | 0.014 | 0.65 | 0.145 |
| 300 | 0.96 | 0.71 | 0.105 | 0.64 | 0.014 | 0.71 | 0.184 |
| 1,000 | 0.99 | 0.62 | 0.104 | 0.57 | 0.010 | 0.60 | 0.133 |
| 3,000 | 1.03 | 0.63 | 0.078 | 0.67 | 0.028 | 0.61 | 0.139 |
| 6,000 | 1.12 | 0.71 | 0.100 | 0.68 | 0.018 | 0.67 | 0.172 |

`QUEUE_next.md` predicted the peak at 0.64 to 0.88 half-gaps and breaks Q18 if it leaves 0.55 to 0.90 at 2 sizes. It sits at 0.62 to 0.71, so 2 sizes fall just below the predicted band and none leaves the wider one.

Counting flips alone, the limit binds first at 300, 1,000 and 6,000 per class, by 0.04 to 0.07 half-gaps. Under the 0.8 rule it binds first at every size. The class window grows from 0.95 to 1.12 half-gaps with the reference size, and flips at the peak do not fall with it. That fits Q15: with 10 classes and accuracy 0.88, the classifier sets the damage more than the class window does.

## Q19 and Q22. The hierarchy curve predicts MNIST flips within 0.03 in 10 of 11 new sets, and all 10 digits sit 0.042 above it

`QUEUE_next.md` part 3 fits flips at the peak on the hierarchies alone: exp(−1.00 − 1.98 c) − 0.003, with c the class window in half-gaps. Q19 tests it blind on 11 new MNIST digit sets, seed 0, no predictors. A 2-digit set took 3 minutes and all 10 digits 14 minutes, at 1.55 GB. Files: `out/fmnist_cond_mnist_*_d17.json`. Peak and limit-first use the grid rule of `p3_stop.py`, at κ = 0.5.

| Digits | Classifier accuracy | Class window (half-gaps) | Flips at the peak | Curve at that window | Excess | Peak, flips alone (half-gaps) | Limit first |
|---|---|---|---|---|---|---|---|
| 1, 7 | 0.994 | 2.16 | 0.006 | 0.002 | +0.004 | 0.93 | no |
| 1, 3, 5, 7, 9 | 0.985 | 1.02 | 0.061 | 0.046 | +0.015 | 0.65 | no |
| 7, 9 | 0.993 | 0.99 | 0.047 | 0.049 | −0.002 | 0.76 | no |
| 2, 3 | 0.994 | 0.93 | 0.055 | 0.055 | −0.001 | 0.76 | no |
| 4, 7, 9 | 0.991 | 0.89 | 0.068 | 0.060 | +0.009 | 0.69 | no |
| 3, 8 | 0.993 | 0.87 | 0.066 | 0.062 | +0.004 | 0.69 | no |
| 5, 8 | 0.988 | 0.86 | 0.055 | 0.064 | −0.010 | 0.71 | no |
| 4, 9 | 0.990 | 0.84 | 0.043 | 0.067 | −0.024 | 0.73 | no |
| 3, 5 | 0.997 | 0.84 | 0.041 | 0.067 | −0.026 | 0.71 | no |
| 3, 5, 8, 9 | 0.987 | 0.84 | 0.055 | 0.066 | −0.011 | 0.58 | no |
| All 10 | 0.982 | 0.82 | 0.111 | 0.069 | +0.042 | 0.60 | yes |

Stop rule S5 needs 4 misses over 0.03. There is 1, so it holds. Starting at 0.77 half-gaps loses at most 0.023 of flips-only I in the 11 sets.

Q22 reran the 4 sets of Q11 under seeds 1 to 3.

| Digits | Class window (half-gaps) | Flips at the peak, seeds 0 to 3 | Mean | Curve | Excess | Limit first |
|---|---|---|---|---|---|---|
| 3, 5, 8 | 0.79 | 0.088, 0.066, 0.121, 0.092 | 0.092 | 0.073 | +0.018 | 1 of 4 |
| 4, 9, 3, 5 | 0.86 | 0.064, 0.051, 0.059, 0.059 | 0.058 | 0.064 | −0.006 | 0 of 4 |
| 2, 7, 4, 9 | 0.90 | 0.070, 0.082, 0.070, 0.090 | 0.078 | 0.059 | +0.020 | 0 of 4 |
| 0, 6, 1, 7 | 1.48 | 0.016, 0.023, 0.020, 0.004 | 0.016 | 0.017 | −0.001 | 0 of 4 |

`QUEUE_next.md` wanted the seed means within 0.02 of the curve in 4 of 4 sets. They are, with 2, 7, 4, 9 at the edge. The seed-mean standard error is 0.003 to 0.011.

The miss is all 10 digits. The curve gives 0.069 and the run gives 0.111, so the limit binds before the peak. `QUEUE_next.md` predicted 0.061 and no MNIST set binding first. Both fail here. The classifier is 0.982 accurate, so misreads cannot carry 0.042. All 10 FashionMNIST classes sit 0.049 above the curve over 4 seeds. So the 10-class excess appears on both datasets at near the same size, whatever the classifier. On MNIST the sets of 2 to 5 digits sit at −0.026 to +0.015. `queue_partE.sh` reruns all 10 digits under seeds 1 and 2 with saved outputs, so `theory/p3_split.py` can split those flips by same-class and cross-class nearest pairs.

## Q20 and Q21. With 6 to 8 FashionMNIST classes flips reach 0.105 to 0.114 at the peak, 0.050 to 0.070 above the curve, and the limit binds first in 8 of 12 seeds

Q20 ran 7 new FashionMNIST sets under seed 0 with saved outputs. Q21 added seeds 1 and 2 on the 4 large sets. No predictors, κ = 0.5. A large set took 7 to 11 minutes, a pair 3. Peak and limit-first use the grid rule of `p3_stop.py`.

| Set | Classes | Classifier accuracy | Class window (half-gaps) | Flips at the peak, seeds 0 to 2 | Mean | Curve | Excess | Limit first |
|---|---|---|---|---|---|---|---|---|
| 5 tops, Bag | 6 | 0.846 | 0.91 | 0.090, 0.137, 0.094 | 0.107 | 0.057 | +0.050 | 1 of 3 |
| All but Trouser and Bag | 8 | 0.866 | 1.03 | 0.105, 0.117, 0.113 | 0.112 | 0.045 | +0.067 | 3 of 3 |
| 3 shoes, 3 tops | 6 | 0.892 | 1.04 | 0.145, 0.096, 0.102 | 0.114 | 0.044 | +0.070 | 2 of 3 |
| 5 tops, Sneaker, Ankle boot | 7 | 0.868 | 1.08 | 0.096, 0.104, 0.117 | 0.105 | 0.040 | +0.066 | 2 of 3 |
| T-shirt, Dress | 2 | 0.959 | 1.28 | 0.029 | | 0.026 | +0.003 | no |
| Trouser, Dress | 2 | 0.986 | 1.54 | 0.025 | | 0.014 | +0.011 | no |
| Dress, Coat | 2 | 0.957 | 1.84 | 0.025 | | 0.007 | +0.019 | no |

In the large sets the seed-mean peak sits at 0.67 to 0.75 half-gaps, and the L = 0.1 onset at 0.61 to 0.71. Starting at 0.77 half-gaps loses at most 0.018 of flips-only I.

`QUEUE_next.md` predicted Q20's flips within 0.03 of the curve plus a fitted offset in 6 of 7 sets. On seed 0 that holds, 6 of 7. The miss is 3 shoes and 3 tops at 0.145, against 0.095. It also predicted that no set above 1.0 half-gaps binds first, and named the 7- or 8-class set doing so as the break. The 8-class set binds first in all 3 seeds. So the break fires.

Stop rule S6 counts a set only if its seed-mean class window is 1.1 half-gaps or more. The 7-class set binds first in 2 of 3 seeds, but its window averages 1.08, so S6 held by its letter and the queue ran on. Its reword applies anyway. On FashionMNIST sets of 6 to 8 classes the limit binds first at class windows up to 1.08 half-gaps. Hierarchies at 1.05 to 1.08 half-gaps flip 0.036 to 0.058 at the peak, and their L = 0.1 onset sits 1.3 to 1.8 times the peak.

The excess grows with the number of classes. The 3 new pairs sit at +0.003 to +0.019. The 6- to 8-class sets sit at +0.050 to +0.070. All 10 classes sit at +0.049 on FashionMNIST and +0.042 on MNIST. Q23 splits the flips of the Q13 sets into same-class and cross-class nearest pairs, to test how much of this is the classifier.

## Q23. Classifier misreads add 0.025 to 0.031 of flips on FashionMNIST at every class count, and the class-count excess sits in cross-class pairs

Q23 reran the 8 sets of Q13 under seed 4 with saved outputs. `theory/p3_split.py` then split flips at the flips-only peak by the true labels of each output's two nearest training images. A flip inside a same-class pair is the classifier changing its answer between two images of one class. Log: `theory/p3_split_q23.log`. It covers 30 saved sets, one seed each: seed 0 for Q5, Q11 and Q20, seed 4 for Q23. "Excess, cross pairs only" is the flips inside cross-class pairs minus the hierarchy curve at the set's class window.

| Family | Sets | Classifier accuracy | Same-class flips | Outputs with a cross-class nearest pair | Excess over the curve | Excess, cross pairs only |
|---|---|---|---|---|---|---|
| MNIST, 3 or 4 digits | 4 | 0.985 to 0.992 | 0.004 to 0.010, mean 0.005 | 0.03 to 0.21 | +0.007 | +0.001 |
| FashionMNIST, 2 classes | 8 | 0.842 to 0.986 | 0.008 to 0.051, mean 0.025 | 0.04 to 0.27 | +0.018 | −0.006 |
| FashionMNIST, 3 classes | 2 | 0.841 to 0.961 | 0.027 to 0.029, mean 0.028 | 0.14 to 0.32 | +0.040 | +0.012 |
| FashionMNIST, 4 or 5 classes | 11 | 0.814 to 0.989 | 0.008 to 0.051, mean 0.027 | 0.09 to 0.37 | +0.047 | +0.020 |
| FashionMNIST, 6 to 10 classes | 5 | 0.846 to 0.892 | 0.027 to 0.045, mean 0.031 | 0.24 to 0.30 | +0.062 | +0.030 |

`QUEUE_next.md` predicted same-class flips under 0.015 in the pairs and 0.02 to 0.04 in the sets of 4, 5 and 10 classes. It named equal same-class flips in both as the break. The pairs average 0.025, against 0.027 to 0.031 in the larger sets. So the break fires: misreads do not explain why pairs sit low.

Two causes add. Misreads give FashionMNIST a near-flat 0.025 to 0.031 at every class count, against 0.005 on MNIST. The cross-class part carries the class count: −0.006 for pairs, +0.012 for 3 classes, +0.020 for 4 or 5, and +0.030 for 6 to 10. With more classes a larger share of outputs lands between two classes at the same class window. The class window, a halfway point of the source-class posterior, does not see that share. `queue_partE.sh` gives all 10 MNIST digits the same split. Its misreads should be near 0.005, so the +0.042 there would sit almost all in cross-class pairs.

## Q24. 21 more 4-level runs move the curve by at most 0.002, and its 10% crossing by 0.010 half-gaps

Q24 added seeds 3 to 5 at ratios 0.6 to 0.9 and 3 new ratios, 0.65, 0.85 and 0.95, at 4 levels and 128 points per class. The 21 runs took 7 minutes. I refit with `theory/p3_curve.py` on every dense hierarchy below 2.2 half-gaps, now 40 configurations (log `theory/p3_curve_q24.log`). The fit is ln(flips + 0.003) = −1.00 − 2.01 c, against −1.00 − 1.98 c before. The residual standard deviation is 0.016.

| Ratio | 0.5 | 0.6 | 0.65 | 0.7 | 0.75 | 0.8 | 0.85 | 0.9 | 0.95 | 1 |
|---|---|---|---|---|---|---|---|---|---|---|
| Seeds | 3 | 6 | 3 | 6 | 3 | 6 | 3 | 6 | 3 | 3 |
| Class window (half-gaps) | 0.65 | 0.72 | 0.81 | 0.85 | 0.96 | 1.01 | 1.14 | 1.20 | 1.35 | 1.46 |
| Flips at the peak | 0.170 | 0.113 | 0.085 | 0.081 | 0.065 | 0.053 | 0.031 | 0.033 | 0.018 | 0.018 |
| Peak, flips alone (half-gaps) | 0.63 | 0.64 | 0.65 | 0.67 | 0.71 | 0.70 | 0.68 | 0.72 | 0.72 | 0.77 |
| L = 0.1, flips alone (half-gaps) | 0.40 | 0.55 | 0.69 | 0.80 | 1.14 | 1.17 | 1.29 | 1.34 | 1.51 | 1.75 |

`QUEUE_next.md` wanted the refit to move by under 0.01 anywhere from 0.7 to 1.3 half-gaps. The largest move is 0.0019. The 10% crossing of the curve moves from 0.643 to 0.633 half-gaps. On the 4-level points flips at the peak pass 0.1 between class windows of 0.72 and 0.81 half-gaps. The limit binds first at ratios 0.5 and 0.6 and not from 0.65 up.

## Q25. From κ = 0.25 to 1 flips at the peak move by at most 0.018 in 3 of 4 crowded setups, and by 0.039 in Shirt, Coat, Pullover

Q25 ran κ = 0.25 and 0.75 on the 4-level hierarchies at ratios 0.8 and 0.7 (3 seeds), and on Shirt, Coat, Pullover and all 10 FashionMNIST classes (seed 0). κ = 0.5 and 1 come from the stored runs; for Shirt, Coat, Pullover they come from R1. Peaks are grid peaks of flips-only I.

| Setup | Class window (half-gaps) | Flips at the peak, κ = 0.25, 0.5, 0.75, 1 | Range | I at the peak, κ = 0.25 to 1 | Limit first |
|---|---|---|---|---|---|
| Hierarchy, ratio 0.8 | 1.05 | 0.055, 0.058, 0.049, 0.040 | 0.018 | 0.857 to 0.645 | at no κ |
| Hierarchy, ratio 0.7 | 0.88 | 0.059, 0.065, 0.064, 0.049 | 0.016 | 0.846 to 0.657 | at no κ |
| Shirt, Coat, Pullover | 0.74 | 0.160, 0.146, 0.127, 0.121 | 0.039 | 0.738 to 0.520 | at every κ |
| All 10 classes | 1.12 | 0.090, 0.100, 0.107, 0.102 | 0.017 | 0.764 to 0.541 | at κ = 0.75 and 1 |

`QUEUE_next.md` wanted flips to move by under 0.03 across κ at a fixed class window. That holds in 3 of 4 setups. It breaks Q25 if flips at κ = 0.25 exceed κ = 0.5 by over 0.04. The largest rise is 0.014, in Shirt, Coat, Pullover. So the damage curve is not a κ = 0.5 artefact. I at the peak falls by 0.20 to 0.22 from κ = 0.25 to 1 in every setup, while flips barely move. The peak stays at 0.59 to 0.74 half-gaps.

## Q19b. All 10 MNIST digits flip 0.111, 0.107 and 0.039 at the peak over 3 seeds, because the peak moves along a flat I curve

`queue_partE.sh` ran all 10 MNIST digits under seeds 1 and 2 with saved outputs. Each run took 12 minutes. The split of `theory/p3_split.py` (log `theory/p3_split_q19b.log`) gives same-class flips of 0.012 and 0.000. So misreads carry almost none of the 10-digit excess, as Q23 predicted.

| Seed | Class window (half-gaps) | Peak, flips alone (half-gaps) | Flips at the peak | Cross-class pairs | Flips at 0.65 half-gaps | Flips at 0.77 half-gaps |
|---|---|---|---|---|---|---|
| 0 | 0.82 | 0.62 | 0.111 | | 0.13 | 0.18 |
| 1 | 0.86 | 0.62 | 0.107 | 0.215 | 0.13 | 0.17 |
| 2 | 0.87 | 0.53 | 0.039 | 0.139 | 0.10 | 0.14 |

Flips-only I moves by at most 0.02 from 0.54 to 0.73 half-gaps in seeds 0 and 1, and by 0.04 in seed 2. Over the same span flips rise from 0.04 to 0.07 to 0.12 to 0.16. So "flips at the peak" is set by where the noise puts the argmax. Seed 2's peak landed at 0.53 half-gaps and its flips at 0.039. Flips at a fixed onset are steadier: 0.14 to 0.18 at 0.77 half-gaps. The next section uses that measure.

## F77. Starting at 0.77 half-gaps keeps class flips under 10% in 27 of 43 image sets, and stopping at the 10% onset costs at most 0.022 of I

I read flips at 0.77 half-gaps, interpolated in log onset, for all 43 image sets with the flips-only rule (seed means, κ = 0.5). In 16 sets they pass 0.1.

| Sets over 10% at 0.77 half-gaps | Flips at 0.77 half-gaps | L = 0.1 onset (half-gaps) |
|---|---|---|
| Shirt, Coat, Pullover; 4 tops | 0.165 to 0.168 | 0.52 to 0.53 |
| 5 tops; 5 tops and Bag; 6 and 8 FashionMNIST classes; all 10 MNIST digits; all 10 FashionMNIST classes at 1,000 per class | 0.130 to 0.161 | 0.57 to 0.63 |
| All 10 FashionMNIST classes at 100, 300, 3,000 and 6,000 per class; 7 classes; MNIST 3, 5, 8, 9 | 0.114 to 0.133 | 0.64 to 0.72 |
| MNIST 3, 5, 8 and 4, 9, 3, 5 | 0.101 to 0.109 | 0.72 to 0.76 |

The rule "start at 0.77 half-gaps, or at the onset where flips reach 10% if that comes first" starts at 0.52 to 0.75 half-gaps in those 16 sets. Over all 43 sets it loses at most 0.022 of flips-only I against the best onset that keeps flips at 10% or less, median 0.005. Against the unconstrained maximum it loses at most 0.032, median 0.008.

So the onset rule needs its limit clause on images. The 16 sets are the crowded ones: classes of tops, or 6 to 10 classes. Predicting the 10% onset from distances alone, before any sampling, is the open step.

## Q26 and Q27. Class doubt fits flips in 9 new FashionMNIST sets with rms 0.011, against 0.015 for the class window and 0.018 for class count

Q26 ran 9 new FashionMNIST sets at seed 0 with saved outputs. Q27 added seeds 1 and 2 on the 4 easy sets with many classes. I compare flips at the flips-only peak with three lines fixed before the runs:

- Class window: the Q24 curve plus 0.027 for misreads.
- Class count: the class window plus Q23's cross-pair excess, −0.006, +0.012, +0.020 or +0.030 for 2, 3, 4 to 5, or 6 or more classes.
- Class doubt: 0.244 q + 0.027, with q from `theory/p4_cand.jsonl`.

| Set | Classes | Seeds | Class window (half-gaps) | q | Flips at the peak | Class window line | Class count line | Class doubt line |
|---|---|---|---|---|---|---|---|---|
| All but Shirt | 9 | 3 | 1.26 | 0.207 | 0.081 | 0.054 | 0.084 | 0.077 |
| All but Shirt and Pullover | 8 | 3 | 1.37 | 0.154 | 0.066 | 0.048 | 0.078 | 0.064 |
| T-shirt, Trouser, Coat, Sandal, Bag, Ankle boot | 6 | 3 | 1.53 | 0.091 | 0.043 | 0.042 | 0.072 | 0.049 |
| Trouser, Pullover, Sandal, Bag, Ankle boot | 5 | 3 | 1.71 | 0.062 | 0.037 | 0.037 | 0.057 | 0.042 |
| Pullover, Coat, Shirt, Dress | 4 | 1 | 0.81 | 0.346 | 0.098 | 0.098 | 0.118 | 0.111 |
| T-shirt, Shirt, Dress | 3 | 1 | 0.98 | 0.219 | 0.070 | 0.077 | 0.089 | 0.080 |
| Sandal, Sneaker, Bag, Ankle boot | 4 | 1 | 1.27 | 0.174 | 0.076 | 0.054 | 0.074 | 0.070 |
| Dress, Coat, T-shirt, Trouser | 4 | 1 | 1.42 | 0.111 | 0.047 | 0.046 | 0.066 | 0.054 |
| Trouser, Bag | 2 | 1 | 2.82 | 0.005 | 0.002 | 0.025 | 0.019 | 0.028 |

Class doubt is within 0.03 of all 9 sets and within 0.02 of 8. `QUEUE_next.md` wanted 8 of 9 within 0.03. Over the 4 easy sets the rms is 0.005 for class doubt, 0.016 for the class window and 0.019 for class count. The seed sd of flips in those sets is 0.005 to 0.017.

Only class doubt fits all 4 easy sets. The class window misses the 9- and 8-class sets by 0.027 and 0.018. Class count misses the 6- and 5-class sets by 0.029 and 0.020. S7 held at seed 0. In Q27 the seed means sit +0.003, +0.002, −0.006 and −0.005 from the class-doubt line. None is nearer the class-count line, so the Q27 break did not fire.

Dropping classes moves flips as q does. All 10 classes flip 0.090 over 5 seeds. Without Shirt they flip 0.081, and without Shirt and Pullover 0.066. `QUEUE_next.md` predicted 0.090, 0.078 and 0.065.

Pullover, Coat, Shirt, Dress is the only new set where the limit binds first. Its q of 0.346 is the only one above 0.30. Its flips sit 0.014 under the class-doubt line.

Trouser, Bag is the one miss, at 0.002 against 0.028. Its split in `theory/p3_split_q26.log` shows no misreads at all. Across 35 FashionMNIST splits, same-class flips follow 0.016 + 0.110 × classifier error with rank correlation 0.51. Sandal, Sneaker misreads 0.051 at 98.1% accuracy. So classifier accuracy does not set the misread term per set.

With Q26 in, the refit of `theory/p4_fit.py` (log `theory/p4_fit_q26.log`) keeps the slope at 0.244. Class doubt puts 44 of 45 blind image sets within 0.03 and 36 within 0.02. The class window puts 36 and 26. On FashionMNIST sets of 6 to 10 classes the mean residual is +0.004 for class doubt and +0.026 for the class window.

## Q28 and Q29. On 10 new MNIST sets the class window fits flips at the peak with rms 0.012, class doubt with 0.018 and class count with 0.025

Q28 ran 10 new MNIST digit sets at seed 0 with saved outputs. Q29 added seeds 1 and 2 on the 6-, 7- and 8-digit sets and on digits 1, 3, 5, 7, 9. Classifier accuracy is 0.977 to 0.994. The three lines are those of Q26, with misreads of 0.005.

| Digits | Seeds | Class window (half-gaps) | q | Flips at the peak | Class window line | Class count line | Class doubt line |
|---|---|---|---|---|---|---|---|
| 3, 4, 5, 7, 8, 9 | 3 | 0.84 | 0.342 | 0.094 | 0.072 | 0.102 | 0.088 |
| 2, 3, 4, 5, 7, 8, 9 | 3 | 0.79 | 0.357 | 0.083 | 0.078 | 0.108 | 0.092 |
| 2 to 9 | 3 | 0.82 | 0.371 | 0.073 | 0.075 | 0.105 | 0.096 |
| 3, 5, 7, 8, 9 | 1 | 0.84 | 0.318 | 0.059 | 0.072 | 0.092 | 0.083 |
| 0, 2, 4, 6, 8 | 1 | 0.98 | 0.245 | 0.072 | 0.055 | 0.075 | 0.065 |
| 0 to 6 | 1 | 0.96 | 0.250 | 0.055 | 0.057 | 0.087 | 0.066 |
| 0, 1, 2, 3, 6, 7 | 1 | 1.10 | 0.174 | 0.055 | 0.044 | 0.074 | 0.047 |
| 0, 1, 2, 6, 7 | 1 | 1.21 | 0.109 | 0.047 | 0.035 | 0.055 | 0.032 |
| 0, 1, 6 | 1 | 1.54 | 0.029 | 0.027 | 0.020 | 0.032 | 0.012 |
| All 10, 1,000 per digit | 1 | 0.79 | 0.406 | 0.066 | 0.079 | 0.109 | 0.104 |
| 1, 3, 5, 7, 9 (Q19) | 3 | 1.03 | 0.195 | 0.046 | 0.050 | 0.070 | 0.053 |

Class doubt is within 0.03 of 9 of the 10 new sets. `QUEUE_next.md` wanted 9 of 10, so Q28 passes. The class window does better: within 0.03 of all 10 and within 0.02 of 9. Class doubt is within 0.02 of 7.

Class doubt overshoots above q = 0.3. In the 5 sets with q over 0.3 it sits 0.018 above flips on average. The class window sits 0.000 off there. Below q = 0.3 both lines sit 0.007 to 0.009 under flips. The worst miss is all 10 digits at 1,000 per digit, 0.038 under class doubt.

The limit binds first in none of the 10 sets. `QUEUE_next.md` predicted it for all 10 digits, with q = 0.406, and left it open at 7 and 8 digits.

In Q29 the 6-, 7- and 8-digit sets have seed means of 0.094, 0.083 and 0.073. `QUEUE_next.md` wanted 0.08 to 0.10, which holds in 2 of 3. Its break needed all 3 at 0.075 or less, and only the 8-digit set is. The 8-digit seeds run from 0.051 to 0.098. Across the 4 Q29 sets the seed sd of flips at the peak is 0.007 to 0.022.

Flips at a fixed onset of 0.77 half-gaps follow q more closely than flips at the peak. In 40 hierarchy configurations they are 0.319 q with residual sd 0.009. That slope plus 0.027 puts 36 of 37 FashionMNIST sets within 0.03, rms 0.014. Plus 0.005 it puts 18 of 25 MNIST sets within 0.03. MNIST sits 0.018 above it on average, with its own slope of 0.398. In the 4 Q29 sets the seed sd at 0.77 half-gaps is 0.006 to 0.019.

The refit after Q28 (`theory/p4_fit_q28.log`) puts 53 of 55 blind image sets within 0.03 of class doubt and 47 of the class window. On MNIST sets of 6 to 10 digits the mean residual is −0.012 for class doubt and +0.008 for the class window. Misreads in the 10 new sets are 0.000 to 0.014 (`theory/p3_split_q28.log`).

## Q30. At a fixed onset of 0.77 half-gaps, 0.319 q predicts flips in 9 new hierarchies within 0.010, up to q = 0.54

Q30 ran 9 new hierarchy configurations at 3 seeds. Five have 3 levels and 4 classes, at ratios 1 to 0.6. Four are deeper, with q up to 0.54. No classifier is involved, and none of the 9 was in the fit set. The 0.319 q line comes from the 40 earlier hierarchies (Q28 and Q29 section).

| Levels | Classes | Points per class | Ratio | Class window (half-gaps) | q | Flips at the peak | Class window line | Class doubt line | Flips at 0.77 half-gaps | 0.319 q |
|---|---|---|---|---|---|---|---|---|---|---|
| 3 | 4 | 128 | 1 | 1.43 | 0.087 | 0.017 | 0.019 | 0.021 | 0.023 | 0.028 |
| 3 | 4 | 128 | 0.9 | 1.26 | 0.129 | 0.026 | 0.027 | 0.031 | 0.033 | 0.041 |
| 3 | 4 | 128 | 0.8 | 1.09 | 0.186 | 0.051 | 0.040 | 0.045 | 0.061 | 0.059 |
| 3 | 4 | 128 | 0.7 | 0.94 | 0.254 | 0.070 | 0.054 | 0.062 | 0.082 | 0.081 |
| 3 | 4 | 128 | 0.6 | 0.81 | 0.332 | 0.100 | 0.071 | 0.081 | 0.106 | 0.106 |
| 6 | 32 | 512 | 0.9 | 1.16 | 0.147 | 0.025 | 0.034 | 0.036 | 0.050 | 0.047 |
| 8 | 128 | 8 | 0.9 | 0.91 | 0.294 | 0.081 | 0.058 | 0.072 | 0.084 | 0.094 |
| 8 | 128 | 32 | 0.8 | 0.73 | 0.512 | 0.101 | 0.084 | 0.125 | 0.163 | 0.163 |
| 6 | 32 | 32 | 0.7 | 0.71 | 0.536 | 0.116 | 0.087 | 0.131 | 0.164 | 0.171 |

At the peak class doubt fits with rms 0.013 and the class window with 0.018. `QUEUE_next.md` wanted the 4-class sets within 0.02 of the class-window curve. That holds at ratios 1 to 0.7 and fails at 0.6, where flips sit 0.029 above. Its break needed 4 classes to sit 0.03 below the curve. They sit above, so class count does not lower flips in hierarchies.

`QUEUE_next.md` predicted the class window would win the last two rows, at 0.08 to 0.10. Flips are 0.101 and 0.116. Class doubt is nearer in both, but its line overshoots by 0.024 and 0.015.

At 0.77 half-gaps there is no bend. The 0.319 q line meets all 9 configurations within 0.010, rms 0.005, up to q = 0.54. Both configurations with q above 0.5 peak at 0.62 half-gaps. So their flips at the peak are read below 0.77, and that is where the overshoot comes from.

## Q31. Classifiers trained 5 times longer leave flips at 0.77 half-gaps unchanged in 3 of 4 sets, and S8 fires

Q31 trained 4 FashionMNIST classifiers for 15 epochs instead of 3 (`theory/train_clf.py`, log `out/train_clfL.log`). It then rescored the seed-0 runs with them. The sampler does not see the classifier, so the samples are identical. I checked this on the 2 sets with saved outputs.

| Set | Training accuracy, 15 epochs | Held-out accuracy, 3 then 15 epochs | Flips at 0.77 half-gaps | Flips at 0.6 half-gaps | Peak (half-gaps) | Flips at the peak |
|---|---|---|---|---|---|---|
| Sneaker, Sandal, Shirt, Coat | 0.976 | 0.924, 0.963 | 0.092, 0.095 | 0.060, 0.062 | 0.65 | 0.072, 0.074 |
| Shirt, Coat, Pullover | 0.923 | 0.841, 0.882 | 0.152, 0.125 | 0.116, 0.110 | 0.72 | 0.146, 0.121 |
| T-shirt, Pullover, Coat, Shirt | 0.893 | 0.814, 0.848 | 0.172, 0.171 | 0.122, 0.092 | 0.69, 0.55 | 0.143, 0.074 |
| All 10 classes | 0.937 | 0.884, 0.915 | 0.146, 0.145 | 0.085, 0.093 | 0.67, 0.73 | 0.100, 0.121 |

Held-out accuracy rose by 0.031 to 0.041. `QUEUE_next.md` expected 0.01 to 0.02. Only Sneaker, Sandal, Shirt, Coat passed the 0.97 training accuracy that Q31 needs to test misreads.

In that set same-class flips go from 0.027 to 0.023 at the peak and from 0.040 to 0.031 at 0.77 half-gaps. Cross-pair flips rise from 0.045 to 0.051 at the peak. Total flips move by 0.002 to 0.003. `QUEUE_next.md` predicted same-class flips of 0.008 to 0.015. They stay above 0.02, so S8 fires. Those flips sit on a class boundary, and a better classifier does not remove them. The 0.027 stays in the damage count, and the FashionMNIST limit stays at q = 0.30.

Shirt, Coat, Pullover behaves differently. Its same-class flips fall from 0.043 to 0.021 at the peak, and flips at 0.77 half-gaps fall by 0.027. Its classifier fits only 0.923 of its training images, so some of those flips were misreads of training images.

Flips at the peak move by −0.069 to +0.021, because the peak moves in 2 of 4 sets. `QUEUE_next.md` predicted a fall of 0.012 to 0.02 in all 4. At 0.77 half-gaps 3 of 4 sets move by 0.003 or less.

## Q32. Line H fits 9 new FashionMNIST sets within 0.03 at 0.6 and 0.77 half-gaps, and calls the side of the 10% onset in 7 of 9

Q32 ran 9 new FashionMNIST sets at seed 0. Line H is the frozen hierarchy slope times q at the same onset, plus 0.027 (`theory/p5_frozen.json`). None of the 9 sets entered the fit. The check is section G of `theory/p5_fit.py`, log `theory/p5_fit_S9.log`.

| Set | Classes | Flips at 0.6 half-gaps (line H) | Flips at 0.77 half-gaps (line H) | 10% onset (half-gaps) | Line H onset | Line O onset |
|---|---|---|---|---|---|---|
| Shirt, Coat, Pullover, 1,000 per class | 3 | 0.109 (0.111) | 0.157 (0.130) | 0.57 | 0.54 | 0.59 |
| T-shirt, Pullover, Coat, Shirt, Bag, Ankle boot | 6 | 0.103 (0.098) | 0.124 (0.107) | 0.59 | 0.63 | 0.66 |
| Pullover, Shirt, T-shirt | 3 | 0.081 (0.093) | 0.125 (0.108) | 0.66 | 0.66 | 0.67 |
| All but Trouser and Sandal | 8 | 0.091 (0.082) | 0.113 (0.098) | 0.66 | 0.79 | 0.73 |
| All but T-shirt | 9 | 0.075 (0.078) | 0.114 (0.097) | 0.71 | 0.82 | 0.75 |
| Coat, Shirt, Dress | 3 | 0.056 (0.075) | 0.091 (0.091) | 0.83 | 0.93 | 0.78 |
| Sandal, Sneaker, Ankle boot, Pullover, Coat | 5 | 0.060 (0.076) | 0.089 (0.092) | 0.83 | 0.91 | 0.77 |
| T-shirt, Dress, Coat | 3 | 0.028 (0.051) | 0.048 (0.068) | 1.37 | 1.30 | 0.95 |
| Sneaker, Ankle boot | 2 | 0.027 (0.044) | 0.037 (0.049) | none | none | 1.51 |

Line H is within 0.03 of all 9 sets at both onsets. `QUEUE_next.md` wanted 8 of 9 at 0.6 and 7 of 9 at 0.77, so S9 held. The mean residual at 0.77 half-gaps is +0.006. At 0.6 half-gaps the residuals run from −0.023 to +0.009, and the 4 sets with the lowest q sit 0.016 to 0.023 under the line.

Five sets reach 10% before 0.77 half-gaps, not the 3 that `QUEUE_next.md` predicted. Line H puts two of them after 0.77: 8 classes at 0.79 against 0.66 measured, and 9 classes at 0.82 against 0.71. At 0.77 half-gaps those two flip 0.113 and 0.114, so rule H lets 11% flip there. Over the 7 sets that reach 10% by 0.9 half-gaps, line H runs 0.061 half-gaps late on average. On the stored sets it ran 0.064 late.

FashionMNIST's own slope, line O, calls the side right in 9 of 9 and the onset within 0.1 half-gaps in 9 of 9. That slope was fitted on the 37 stored FashionMNIST sets, so this is its first blind test.

## Q33. MNIST's own slope fits 8 of 9 new digit sets at 0.77 half-gaps and calls the side of the 10% onset in 9 of 9

Q33 ran 9 new MNIST digit sets at seed 0. Line H is the frozen hierarchy slope plus 0.005. Line O is MNIST's own frozen slope plus 0.005, fitted on the 25 stored MNIST sets. The check is in `theory/p5_fit_S10.log`.

| Digits | Flips at 0.6 half-gaps | Line H, line O | Flips at 0.77 half-gaps | Line H, line O | 10% onset (half-gaps) | Line H, line O |
|---|---|---|---|---|---|---|
| All 10, 300 per digit | 0.123 | 0.102, 0.118 | 0.194 | 0.141, 0.187 | 0.55 | 0.59, 0.56 |
| 3, 4, 5, 8, 9 | 0.092 | 0.071, 0.082 | 0.156 | 0.105, 0.139 | 0.61 | 0.74, 0.65 |
| 0 to 8 | 0.076 | 0.057, 0.066 | 0.151 | 0.094, 0.125 | 0.67 | 0.80, 0.70 |
| 2, 3, 8 | 0.072 | 0.059, 0.067 | 0.119 | 0.084, 0.112 | 0.69 | 0.95, 0.72 |
| 1 to 7 | 0.053 | 0.045, 0.052 | 0.108 | 0.082, 0.109 | 0.75 | 0.88, 0.75 |
| 2, 3, 5, 8 | 0.057 | 0.077, 0.088 | 0.103 | 0.104, 0.138 | 0.76 | 0.73, 0.64 |
| 4, 5, 6, 9 | 0.050 | 0.047, 0.054 | 0.094 | 0.075, 0.099 | 0.79 | 0.99, 0.77 |
| 1, 4, 7, 9 | 0.028 | 0.030, 0.034 | 0.064 | 0.052, 0.069 | 0.89 | 1.28, 0.91 |
| 4, 5 | 0.012 | 0.019, 0.022 | 0.039 | 0.035, 0.045 | 1.55 | none, 1.15 |

At 0.6 half-gaps line H is within 0.03 of all 9 sets, as on FashionMNIST. So one slope fits 18 of 18 new image sets there. At 0.77 half-gaps line H fits 5 of 9, and MNIST sits 0.028 above it on average. `QUEUE_next.md` predicted this split.

Line O is within 0.03 of 8 of 9 sets at both onsets, with a mean residual of +0.001 at 0.77. `QUEUE_next.md` wanted 7 of 9 and a mean inside ±0.015, so S10 held. The one miss is 2, 3, 5, 8, at 0.031 and 0.035 under the line.

Six sets reach 10% before 0.77 half-gaps. Line O predicted 6. It calls the side right in 9 of 9 and the onset within 0.1 half-gaps in 8 of 9. Line H calls the side in 6 of 9 and the onset within 0.1 half-gaps in 3. Its 3 misses are onsets it puts 0.13 to 0.26 half-gaps late. Rule H would start 0 to 8 at 0.77, where it flips 0.151.

## Q34. In 8 dimensions the hierarchy line holds at 0.77 half-gaps within 0.012, so low dimension does not explain MNIST's 0.028

Q34 ran 4-level hierarchies with 128 points per class in 8, 16 and 64 dimensions, at ratios 0.7, 0.8 and 1, with 2 seeds. Every earlier hierarchy had 32 dimensions. Line H is the frozen hierarchy slope times q at the same onset. The check is section G of `theory/p5_fit.py`, log `theory/p5_fit_q34.log`.

| Dimensions | Ratio | Flips at 0.6 half-gaps (line H) | Flips at 0.77 half-gaps (line H) | Flips at 0.77 by seed | 10% onset (half-gaps) | Line H onset |
|---|---|---|---|---|---|---|
| 8 | 0.7 | 0.098 (0.091) | 0.121 (0.109) | 0.108, 0.133 | 0.61 | 0.67 |
| 8 | 0.8 | 0.078 (0.065) | 0.095 (0.085) | 0.092, 0.099 | 0.83 | 0.98 |
| 8 | 1 | 0.031 (0.024) | 0.043 (0.038) | 0.047, 0.039 | 1.78 | 1.67 |
| 16 | 0.7 | 0.097 (0.067) | 0.129 (0.095) | 0.113, 0.140 | 0.62 | 0.81 |
| 16 | 0.8 | 0.059 (0.041) | 0.071 (0.068) | 0.053, 0.088 | 1.00 | 1.07 |
| 16 | 1 | 0.016 (0.012) | 0.029 (0.027) | 0.018, 0.039 | 1.75 | 1.54 |
| 64 | 0.7 | 0.062 (0.081) | 0.089 (0.111) | 0.089, 0.093 | 0.87 | 0.69 |
| 64 | 0.8 | 0.043 (0.048) | 0.073 (0.079) | 0.070, 0.078 | 1.18 | 0.93 |
| 64 | 1 | 0.012 (0.015) | 0.029 (0.034) | 0.033, 0.023 | none | 1.38 |

Line H is within 0.02 at 0.77 half-gaps in 7 of 9 configurations. `QUEUE_next.md` wanted 8 of 9. It is within 0.03 at 0.6 half-gaps in 9 of 9. The two misses are both at ratio 0.7, and they go opposite ways: 16 dimensions sit 0.034 above the line, 64 dimensions 0.022 below.

The break needed all 3 configurations in 8 dimensions 0.02 or more off on one side. They sit +0.005 to +0.012 above. So the slope barely moves with dimension, and MNIST's 0.028 excess at 0.77 half-gaps needs another reading. The side of the 10% onset is right in 7 of 9. The two misses are the ratio-0.7 rows again.

## Q35. With 3 seeds, each family's own slope fits all 18 new image sets within 0.03 at 0.77 half-gaps and places every 10% onset within 0.1 half-gaps

Q35 added seeds 1 and 2 on the 3 most crowded sets of Q32 and of Q33. The table gives 3-seed means. The check is in `theory/p5_fit_q35.log`.

| Set | Flips at 0.6 half-gaps (line H) | Flips at 0.77 half-gaps | Line H, line O | 10% onset (half-gaps) | Line H, line O |
|---|---|---|---|---|---|
| FashionMNIST, all but Trouser and Sandal | 0.089 (0.082) | 0.124 | 0.098, 0.106 | 0.65 | 0.79, 0.73 |
| FashionMNIST, Pullover, Shirt, T-shirt | 0.086 (0.093) | 0.119 | 0.107, 0.117 | 0.66 | 0.66, 0.67 |
| FashionMNIST, T-shirt, Pullover, Coat, Shirt, Bag, Ankle boot | 0.094 (0.098) | 0.127 | 0.106, 0.115 | 0.62 | 0.63, 0.66 |
| MNIST 2, 3, 5, 8 | 0.063 (0.076) | 0.116 | 0.105, 0.139 | 0.72 | 0.73, 0.64 |
| MNIST 2, 3, 8 | 0.063 (0.059) | 0.105 | 0.085, 0.112 | 0.74 | 0.95, 0.72 |
| MNIST 3, 4, 5, 8, 9 | 0.089 (0.072) | 0.150 | 0.104, 0.138 | 0.63 | 0.74, 0.65 |

At 0.6 half-gaps line H is within 0.02 of all 6 seed means. `QUEUE_next.md` wanted 5 of 6. The measured 10% onset is within 0.1 half-gaps of line H on FashionMNIST and of line O on MNIST in 5 of 6, as it wanted. The miss is 8 FashionMNIST classes, at 0.65 against 0.79 from line H. FashionMNIST's own slope puts it at 0.73. The extra seeds moved flips at 0.77 half-gaps by −0.014 to +0.013.

Over all 18 new image sets, line H is within 0.03 at 0.6 half-gaps in 18. At 0.77 half-gaps each family's own slope is within 0.03 in 18, with a mean residual of 0.000 in both families. It puts every 10% onset on the right side of 0.77 and within 0.1 half-gaps. Line H gets the side right in 13 of 18, and all 5 misses are late.

## Q36 predictions. Line H puts KMNIST flips at 0.037 to 0.169 at 0.6 half-gaps, and all 10 classes reach 10% at 0.44 half-gaps

I wrote this on 14 December before any KMNIST run. The 4 KMNIST files are in `data/kmnist`, with 6,000 training images per class. q comes from distances only (`theory/p5_cand_km.log`). The lines are the frozen slopes of `theory/p5_frozen.json` plus misreads of 0.01. H is the hierarchy slope and O is MNIST's own slope. Class j is KMNIST character j.

| Classes | q at 0.6 half-gaps | q at 0.77 half-gaps | Flips at 0.6: H, O | Flips at 0.77: H, O | 10% onset (half-gaps): H, O |
|---|---|---|---|---|---|
| 0, 1 | 0.068 | 0.158 | 0.037, 0.041 | 0.054, 0.069 | none, 0.98 |
| 2, 3, 4 | 0.147 | 0.304 | 0.067, 0.076 | 0.095, 0.124 | 0.83, 0.68 |
| 5 to 9 | 0.217 | 0.410 | 0.095, 0.108 | 0.124, 0.163 | 0.62, 0.58 |
| 0 to 5 | 0.246 | 0.453 | 0.106, 0.121 | 0.136, 0.179 | 0.58, 0.55 |
| All 10, 1,000 per class | 0.406 | 0.621 | 0.169, 0.194 | 0.183, 0.242 | 0.44, 0.46 |
| All 10 | 0.386 | 0.598 | 0.161, 0.185 | 0.177, 0.233 | 0.44, 0.46 |

`QUEUE_next.md` passes Q36 if line H is within 0.03 at 0.6 half-gaps in 5 of 6 sets and the side of the 10% onset is right in 5 of 6. It breaks if 3 or fewer are within 0.03. KMNIST is the most crowded family yet: q at 0.77 half-gaps reaches 0.60, above the largest hierarchy q of 0.54.

## Q36. KMNIST breaks the single slope: line H fits 2 of 6 sets at 0.6 half-gaps, and the 4 crowded sets flip 0.17 to 0.24 there

Q36 ran the 6 KMNIST sets of the predictions above at seed 0, with saved outputs. Each set trained its own classifier, at held-out accuracy 0.941 to 0.997. The check is section G of `theory/p5_fit.py`, log `theory/p5_fit_q36.log`. The lines below are as logged after the run, with q recomputed from each set's measured half-gap.

| Classes | Flips at 0.6 half-gaps | Line H, line O | Flips at 0.77 half-gaps | Line H, line O | 10% onset (half-gaps) | Line H, line O | Peak (half-gaps), flips there |
|---|---|---|---|---|---|---|---|
| 0, 1 | 0.026 | 0.037, 0.042 | 0.063 | 0.054, 0.070 | 1.07 | none, 0.97 | 0.61, 0.023 |
| 2, 3, 4 | 0.079 | 0.067, 0.076 | 0.119 | 0.095, 0.124 | 0.66 | 0.82, 0.68 | 0.58, 0.072 |
| 5 to 9 | 0.169 | 0.096, 0.110 | 0.245 | 0.126, 0.165 | 0.46 | 0.62, 0.57 | 0.57, 0.150 |
| 0 to 5 | 0.168 | 0.105, 0.121 | 0.239 | 0.135, 0.178 | 0.49 | 0.58, 0.55 | 0.67, 0.193 |
| All 10, 1,000 per class | 0.241 | 0.168, 0.193 | 0.336 | 0.183, 0.242 | 0.42 | 0.44, 0.46 | 0.43, 0.102 |
| All 10 | 0.208 | 0.161, 0.184 | 0.300 | 0.176, 0.233 | 0.45 | 0.44, 0.46 | 0.44, 0.092 |

Line H is within 0.03 of 2 of 6 sets at 0.6 half-gaps and 2 of 6 at 0.77. Its mean residual at 0.77 is +0.089. `QUEUE_next.md` set the break at 3 or fewer within 0.03 at 0.6 half-gaps, so it fired. One slope at 0.6 half-gaps holds in two image families, not three. MNIST's slope, line O, fits 3 of 6 at 0.6 and 2 at 0.77.

The misses are the 4 crowded sets, with q at 0.6 half-gaps of 0.22 to 0.41. They sit 0.047 to 0.073 above line H at 0.6 half-gaps and 0.10 to 0.15 above at 0.77. The 2 sets with q under 0.15 fit within 0.024.

Misreads do not close the gap. At the peak, same-class flips are 0.008 to 0.061 (`theory/p3_split_q36.log`), against the 0.01 in the lines. In 5 to 9 the same-class flips are 0.061, and 0.049 of that is the output misread.

The side of the 10% onset is still right: in 5 of 6 for line H and 6 of 6 for line O. The 4 crowded sets reach 10% at 0.42 to 0.49 half-gaps. At 0.77 half-gaps they flip 0.24 to 0.34. Rule H would start them at 0.44 to 0.62, after the measured onset in 3 of 4.

## Part 6 desk. Counted by nearest training image, flips are 0.24 q at 0.77 half-gaps in 72 of 73 image sets, KMNIST included

Fable 5.2 did this from the 116 saved output files on 15 December, before any Part 6 run. Log `theory/p6_fit.log`. I reran `theory/p6_fit.py` and got the same numbers.

The first count drops the classifier. Each output gets the label of its nearest training image (`theory/p6_decomp.py`).

| Onset (half-gaps) | Slope of q, 73 sets | Residual sd | Within 0.03 | FashionMNIST, MNIST, KMNIST slope | Classifier flips minus nearest-image flips |
|---|---|---|---|---|---|
| 0.6 | 0.162 | 0.008 | 73 of 73 | 0.166, 0.163, 0.154 | 0.043, 0.039, 0.110 |
| 0.77 | 0.238 | 0.015 | 72 of 73 | 0.236, 0.231, 0.253 | 0.037, 0.046, 0.109 |

So q fixes the geometry in all three families. KMNIST's excess is the classifier, not the distances.

B is the share of 40% cross-class blends that the set's classifier misreads, minus its training misreads (`theory/p6_blend.py`). It needs no sampler. B is 0.086 on FashionMNIST, 0.089 on MNIST and 0.164 on KMNIST. Line HB is flips = q × (hierarchy slope + B), with no misread term.

| Onset | Family | Line HB: mean, rms, within 0.03 | Line H: mean, rms, within 0.03 |
|---|---|---|---|
| 0.6 | FashionMNIST, 34 sets | +0.007, 0.013, 33 | −0.010, 0.016, 34 |
| 0.6 | MNIST, 23 sets | −0.001, 0.014, 21 | +0.006, 0.017, 22 |
| 0.6 | KMNIST, 6 sets | +0.004, 0.016, 5 | +0.042, 0.054, 2 |
| 0.77 | FashionMNIST | +0.008, 0.013, 33 | +0.001, 0.017, 32 |
| 0.77 | MNIST | +0.007, 0.018, 20 | +0.028, 0.035, 11 |
| 0.77 | KMNIST | +0.017, 0.020, 5 | +0.088, 0.103, 2 |

This fit is not blind. Fable chose the 40% share over 30% and 50% with the 6 KMNIST sets in view. Line HB puts the MNIST 10% onset within 0.1 half-gaps in 17 of 19 sets, against 7 for line H. On FashionMNIST it runs 0.05 half-gaps late, like line H.

Fable trained the 8 classifiers of the new KMNIST sets before the runs, at 3 epochs, with held-out accuracy 0.955 to 0.988 (`theory/p6_train_km.log`). The Q37 runs load them. Their initial weights differ from those `fmnist_cond.py` would draw.

## Q37 predictions. Line HB puts 1, 4, 5, 8 above 0, 2, 4, 6, 8 at 0.77 half-gaps, 0.218 against 0.196, though its q is lower

Written before Q37 returned a number. q and B come from distances and the cached classifiers (`theory/p6_cand.jsonl`, `theory/p6_blend_cand.jsonl`). Line K is KMNIST's own slope from the 6 Q36 sets: 0.613 at 0.6 half-gaps and 0.516 at 0.77.

| Characters | q at 0.6 | q at 0.77 | B | Flips at 0.6: HB, H, K | Flips at 0.77: HB, H, K | 10% onset: HB, H |
|---|---|---|---|---|---|---|
| 2, 3 | 0.053 | 0.136 | 0.039 | 0.023, 0.031, 0.032 | 0.043, 0.048, 0.070 | none, none |
| 6, 7 | 0.090 | 0.206 | 0.125 | 0.046, 0.045, 0.055 | 0.083, 0.067, 0.106 | 0.89, 1.52 |
| 7, 8, 9 | 0.141 | 0.295 | 0.084 | 0.067, 0.065, 0.086 | 0.107, 0.092, 0.152 | 0.73, 0.85 |
| 0, 3, 6, 9 | 0.141 | 0.315 | 0.166 | 0.078, 0.065, 0.086 | 0.140, 0.097, 0.163 | 0.65, 0.79 |
| 1, 4, 5, 8 | 0.208 | 0.396 | 0.273 | 0.138, 0.091, 0.128 | 0.218, 0.120, 0.204 | 0.54, 0.64 |
| 1, 3, 5, 7, 9 | 0.204 | 0.387 | 0.180 | 0.116, 0.090, 0.125 | 0.177, 0.118, 0.200 | 0.57, 0.65 |
| 0, 2, 4, 6, 8 | 0.265 | 0.471 | 0.137 | 0.139, 0.113, 0.162 | 0.196, 0.141, 0.243 | 0.53, 0.56 |
| 2 to 7 | 0.261 | 0.481 | 0.133 | 0.136, 0.112, 0.160 | 0.198, 0.144, 0.248 | 0.53, 0.56 |
| All 10, 300 per class | 0.386 | 0.627 | 0.182 | 0.221, 0.161, 0.237 | 0.288, 0.185, 0.324 | 0.42, 0.44 |

Q37 passes if line HB is within 0.03 in 7 of 9 at 0.6 half-gaps and 6 of 9 at 0.77. Stop rule S11 fires at 4 or fewer of 9 at 0.6. Then the 40% was fitted, line HB goes, and Q39 is skipped.

Two pairs separate the lines. 1, 4, 5, 8 against 0, 2, 4, 6, 8 separates B from any slope of q: only line HB puts the first higher. The even characters and 2 to 7 separate HB from K: HB says 0.196 and 0.198 at 0.77 half-gaps, K says 0.243 and 0.248.

Q38 retrains 5 KMNIST classifiers at 15 epochs and at 1 epoch, and 3 MNIST classifiers at 15 epochs, then rescores 16 saved sets with no sampler. S12 fires if line HB is within 0.03 at 0.77 half-gaps in 7 or fewer of 16. Then B is a correlate and not the mechanism. Q39 adds seeds 1 and 2 on 2 KMNIST sets. Q40 runs 4 new MNIST sets. The queue is `queue_partI.sh`, and its stop rules are in `p6_stop.py`.

## Q37. Line HB fits 7 of 9 new KMNIST sets at 0.6 half-gaps, and only it puts 1, 4, 5, 8 above 0, 2, 4, 6, 8

Q37 ran the 9 KMNIST sets of the predictions above at seed 0, with saved outputs. The runs loaded Fable's 3-epoch classifiers, at held-out accuracy 0.941 to 0.988. The check is section G of `theory/p6_fit.py`, log `theory/p6_fit_q37.log`. q is recomputed from each set's measured half-gap, so it differs a little from the predictions. K is KMNIST's own slope from the 6 Q36 sets.

| Characters | q at 0.6 | Flips at 0.6 | HB, H, K | q at 0.77 | Flips at 0.77 | HB, H, K |
|---|---|---|---|---|---|---|
| 2, 3 | 0.059 | 0.035 | 0.025, 0.033, 0.036 | 0.148 | 0.072 | 0.046, 0.050, 0.077 |
| 6, 7 | 0.085 | 0.041 | 0.045, 0.044, 0.052 | 0.215 | 0.082 | 0.086, 0.069, 0.111 |
| 7, 8, 9 | 0.133 | 0.074 | 0.065, 0.064, 0.081 | 0.317 | 0.146 | 0.112, 0.096, 0.164 |
| 0, 3, 6, 9 | 0.122 | 0.082 | 0.070, 0.060, 0.075 | 0.317 | 0.141 | 0.140, 0.098, 0.164 |
| 1, 4, 5, 8 | 0.242 | 0.203 | 0.155, 0.099, 0.148 | 0.408 | 0.273 | 0.224, 0.122, 0.211 |
| 1, 3, 5, 7, 9 | 0.188 | 0.141 | 0.110, 0.086, 0.115 | 0.407 | 0.232 | 0.183, 0.120, 0.210 |
| 0, 2, 4, 6, 8 | 0.300 | 0.150 | 0.152, 0.121, 0.184 | 0.480 | 0.205 | 0.198, 0.143, 0.248 |
| 2 to 7 | 0.275 | 0.158 | 0.142, 0.115, 0.169 | 0.475 | 0.230 | 0.196, 0.143, 0.245 |
| All 10, 300 per class | 0.401 | 0.211 | 0.227, 0.164, 0.246 | 0.619 | 0.264 | 0.287, 0.184, 0.320 |

| Onset | Line HB: mean, rms, within 0.03 | Line H | Line K |
|---|---|---|---|
| 0.6 | +0.012, 0.021, 7 of 9 | +0.034, 0.046, 5 of 9 | −0.001, 0.027, 6 of 9 |
| 0.77 | +0.019, 0.031, 5 of 9 | +0.069, 0.080, 2 of 9 | −0.011, 0.035, 6 of 9 |

Line HB is within 0.03 in 7 of 9 at 0.6 half-gaps, as predicted. S11 needed 4 or fewer to fire, so it holds. At 0.77 half-gaps line HB fits 5 of 9, one short of the predicted 6. All 4 misses there sit under the measured flips, by 0.034 to 0.049: 1, 4, 5, 8; 1, 3, 5, 7, 9; 2 to 7; and 7, 8, 9. Line H misses 7 of 9 at 0.77, more than the predicted 5 or 6.

Prediction 3 holds. 1, 4, 5, 8 flips 0.273 at 0.77 half-gaps and 0, 2, 4, 6, 8 flips 0.205, though its q is lower, 0.408 against 0.480. Line HB orders them right, at 0.224 and 0.198. Lines H and K both put them the wrong way round. So B carries what q misses.

Prediction 4 splits. On the even characters line HB is nearer, at +0.007 against −0.043 for K. On 2 to 7 line K is nearer, at −0.015 against +0.034. It does not settle whether B varies within a family.

Prediction 5 holds. Line HB puts all 9 sets on the right side of 0.77 half-gaps and the 10% onset within 0.1 half-gaps in 7 of 8, against a predicted 6. Line H gets the side in 7 of 9 and the onset in 3 of 8, a mean 0.19 half-gaps late.

The 40% blend share still fits best on the 9 new sets. Its rms is 0.021 and 0.031 at the two onsets, against 0.038 and 0.060 at 30% and 0.035 and 0.055 at 50%. The mean residual changes sign between 40% and 50% at both onsets. I did not refit.

The Mac slept with the lid closed from 03:46 to about 04:35, during 2 to 7. That run finished cleanly after waking.

## Q38. Retrained classifiers move flips with B: line HB fits 15 of 18 rescored pairs at 0.77 half-gaps, and the changes correlate at +0.83

Q38 trained 13 classifiers and ran no sampler. It trained the 5 KMNIST class sets at 15 epochs and at 1 epoch, and 3 MNIST class sets at 15 epochs. `theory/p6_decomp.py` then rescored the saved outputs of 7 KMNIST sets and 4 MNIST sets with each new classifier. That gives 18 set-and-classifier pairs, since all 10 characters at 300, 1,000 and 6,000 per class share one classifier. Log `theory/p6_fit_q38.log`, sections A and G.

| New classifier | Pairs | Held-out accuracy | Change in B: mean, range | Change in flips at 0.77: mean, range | Line HB within 0.03 at 0.77 |
|---|---|---|---|---|---|
| KMNIST, 15 epochs | 7 | 0.973 to 0.998 | −0.056, −0.146 to −0.010 | −0.020, −0.080 to +0.006 | 5 of 7 |
| KMNIST, 1 epoch | 7 | 0.888 to 0.976 | +0.079, −0.021 to +0.115 | +0.038, −0.002 to +0.084 | 6 of 7 |
| MNIST, 15 epochs | 4 | 0.989 to 0.994 | +0.006, −0.023 to +0.033 | +0.018, +0.008 to +0.037 | 4 of 4 |

S12 holds. Line HB is within 0.03 at 0.77 half-gaps in 15 of 18 pairs, and S12 needed 7 or fewer to fire. At 0.6 half-gaps it fits 14 of 18. The change in flips follows the change in line HB within 0.03 in 14 of 18 pairs at 0.77 and 16 of 18 at 0.6. The correlations are +0.83 and +0.93. `QUEUE_next.md` wanted 12 for each. So flips follow the classifier's B, not just the set.

The largest single move is 5 to 9 at 15 epochs. B falls by 0.146 and flips at 0.6 half-gaps fall by 0.100. Line HB falls by only 0.035 there, so it follows the direction but not the size.

The KMNIST excess is mostly damage and partly a weak classifier. Longer training lowers B in all 7 KMNIST sets, and flips at 0.77 half-gaps fall in 6 of 7. But in the 4 crowded Q36 sets, 15 epochs remove 0.002 to 0.080 of an excess over line H of 0.10 to 0.15 at 0.77 half-gaps. A straight line through each set's 3 classifiers gives B at accuracy 1.

| Characters | Accuracy at 1, 3, 15 epochs | B at 1, 3, 15 epochs | B at accuracy 1 |
|---|---|---|---|
| 0, 1 | 0.976, 0.997, 0.998 | 0.111, 0.018, 0.008 | 0.001 |
| 2, 3, 4 | 0.912, 0.971, 0.987 | 0.055, 0.076, 0.053 | 0.065 |
| 5 to 9 | 0.931, 0.964, 0.985 | 0.346, 0.238, 0.092 | 0.042 |
| 0 to 5 | 0.904, 0.956, 0.978 | 0.359, 0.244, 0.143 | 0.098 |
| All 10 | 0.888, 0.941, 0.973 | 0.299, 0.197, 0.162 | 0.111 |

For the crowded sets B at accuracy 1 stays at 0.10 to 0.11, above FashionMNIST's 3-epoch mean of 0.086. Fable estimated that 15 epochs would move flips at 0.77 half-gaps by under 0.03 in 4 of the 6 Q36 sets, and they did. It estimated accuracy gains of 0.02 to 0.04; they were 0.001 to 0.032.

Line HB still sits low on KMNIST at 0.77 half-gaps. The 7 pairs at 15 epochs average +0.017 above it, close to Q37's +0.019.

## Q39 and Q40. Three-seed KMNIST means sit within 0.014 of line HB at 0.6 half-gaps, and 4 new MNIST sets fit it within 0.03 but run 0.017 above it at 0.77

Q39 added seeds 1 and 2 to KMNIST 5 to 9 and 0 to 5, with saved outputs. Q40 ran 4 new MNIST digit sets at seed 0. The final check is `theory/p6_fit_q40.log`. Part 6 finished at 08:09 on 15 December.

| KMNIST set | Flips at 0.6, seeds 0, 1, 2 | Mean, line HB | Flips at 0.77, seeds 0, 1, 2 | Mean, line HB | 10% onset: measured, HB |
|---|---|---|---|---|---|
| 5 to 9 | 0.180, 0.158, 0.125 | 0.154, 0.140 | 0.248, 0.193, 0.229 | 0.223, 0.215 | 0.50, 0.52 |
| 0 to 5 | 0.174, 0.180, 0.170 | 0.174, 0.166 | 0.238, 0.268, 0.254 | 0.253, 0.237 | 0.50, 0.52 |

Q39 passes. The three-seed means sit +0.014 and +0.009 above line HB at 0.6 half-gaps, inside the 0.02 it wanted. At 0.77 they sit +0.008 and +0.016 above, short of the 0.03 break. Seed 0 of 5 to 9 was a 0.034 miss at 0.6. Its seeds spread over 0.055, so one run is not enough there. `theory/p7_rule.py` interpolates the seed-mean curve instead and gives +0.013 and +0.012 at 0.6 half-gaps, +0.007 and +0.015 at 0.77.

| MNIST digits | q at 0.77 | B | Flips at 0.6: measured, HB | Flips at 0.77: measured, HB, H | 10% onset: measured, HB, H |
|---|---|---|---|---|---|
| 0, 3, 5, 6, 8 | 0.278 | 0.061 | 0.064, 0.048 | 0.102, 0.093, 0.081 | 0.77, 0.82, 0.92 |
| 5 to 9 | 0.284 | 0.088 | 0.062, 0.050 | 0.111, 0.101, 0.081 | 0.76, 0.79, 0.95 |
| 5, 6, 8 | 0.223 | 0.115 | 0.066, 0.042 | 0.109, 0.087, 0.067 | 0.73, 0.84, 1.17 |
| 0 to 4 | 0.159 | 0.086 | 0.035, 0.027 | 0.088, 0.059, 0.051 | 0.78, 0.94, 1.16 |

Q40 half passes. Line HB is within 0.03 in 4 of 4 sets at both onsets. Its mean residual at 0.77 half-gaps is +0.017, just outside the ±0.015 it wanted and short of the +0.02 break. Line H fits 1 of 4 at 0.77, with mean +0.032.

The 10% onsets all sit at 0.73 to 0.78 half-gaps, so the side of 0.77 is a coin toss. Line HB gets it in 1 of 4 and is late by 0.03 to 0.16. Line H is late by 0.15 to 0.44.

Over the 13 new image sets of Q37 and Q40, line HB is within 0.03 in 11 at 0.6 half-gaps and 9 at 0.77. At 0.77 it sits under the measured flips in 11 of 13, by a mean of 0.018. The 15-epoch pairs of Q38 sit under it by 0.017. So line HB carries a bias of about +0.02 at 0.77 half-gaps on new sets, and that is why its 10% onsets run late.

## Part 7 desk. Starting where line HB reaches 8% leaves 2 of 76 image sets above 12% flips, where a fixed 0.77 half-gaps leaves 26

Fable 5.2 did this from stored outputs on 15 December and ran no sampler. Logs `theory/p7_rule.log`, `theory/p7_rule_q40.log` and `theory/p7_same.log`. I reran the rule after Q40.

The rule: start at 0.77 half-gaps, or where line HB reaches 8% if that comes first, with a floor of 0.40. The trigger sits under the 10% limit because line HB runs 0.01 to 0.02 low near it.

| Family | Sets | Fixed 0.77: over 12%, max | Rule: over 12%, max | Rule: loss of I, median and max | Rule starts below 0.77 |
|---|---|---|---|---|---|
| Hierarchies, B = 0 | 49 | 7, 0.192 | 0, 0.101 | 0.003, 0.051 | 16 |
| FashionMNIST | 34 | 8, 0.165 | 0, 0.106 | 0.006, 0.034 | 16 |
| MNIST | 27 | 7, 0.198 | 0, 0.112 | 0.004, 0.043 | 20 |
| KMNIST | 15 | 11, 0.336 | 2, 0.132 | 0.011, 0.033 | 13 |

Fable chose the 8% on 72 of these sets, so it is fitted. The 4 Q40 sets were blind to it, but too easy: a fixed 0.77 also leaves none of them above 12%, with a maximum of 0.106. Q41 carries the blind test.

At κ = 1 line HB holds with each set's B unchanged. Only the hierarchy slope is refitted, to 0.323 at 0.6 half-gaps and 0.225 at 0.77. Line HB is then within 0.03 in 74 of 76 image sets at 0.6 and 70 of 76 at 0.77.

A same-class blend term adds nothing. Its coefficient is 0.03 to 0.05, and no group gains more than 1 set within 0.03. So line HB follows the direction of a large classifier change and under-reads its size, as in 5 to 9 at 15 epochs.

The best blend share is 40% to 43%. At 42.5% the KMNIST residual at 0.77 half-gaps falls to 0.000 on the 6 old sets and +0.006 on the 9 new ones. But 40% stays best at 0.6, and at 45% MNIST drops to 18 of 23. Fable kept 40%.

Over sets with 3 seeds, line HB is within 0.03 of the seed means at 0.6 half-gaps in 20 of 20 FashionMNIST, 10 of 10 MNIST and 2 of 2 KMNIST sets. At 0.77 it is 19 of 20, 10 of 10 and 2 of 2.

Part 7 is `queue_partJ.sh`, with stop rules in `p7_stop.py`. Q42 adds seeds 1 and 2 to the 4 KMNIST sets line HB missed at 0.77. S14 fires if 4 or more of the 6 KMNIST seed means sit 0.03 or more above the line. Q41 runs 5 crowded FashionMNIST and 4 KMNIST sets. S13 fires if the rule leaves 4 or more of the 13 blind sets above 12% flips.

## Q41 predictions. The rule starts the 4 crowded sets at 0.51 to 0.55 half-gaps, where line HB says 8%, and line HB puts them at 0.116 to 0.212 at a fixed 0.77

Written at 08:50 on 15 December, before any Q41 sampler run. Stage A trained the 8 classifiers the runs will load, at 3 epochs. Held-out accuracy is 0.844 to 0.915 on the 4 FashionMNIST sets and 0.961 to 0.981 on the 4 KMNIST sets. All 10 FashionMNIST classes at 600 per class uses the stored 10-class classifier. q comes from distances and B from these classifiers. Log `theory/p7_pred_q41.log`.

| Set | Classes | q at 0.6 | q at 0.77 | B | Line HB at 0.6, at 0.77 | 10% onset, line HB | Rule starts at |
|---|---|---|---|---|---|---|---|
| FashionMNIST Coat, Dress, Pullover | 3 | 0.113 | 0.210 | 0.068 | 0.052, 0.073 | 1.15 | 0.77 |
| FashionMNIST Coat, Shirt, T-shirt | 3 | 0.149 | 0.271 | 0.074 | 0.069, 0.095 | 0.81 | 0.66 |
| FashionMNIST Pullover, Coat, Shirt, Dress, Bag | 5 | 0.195 | 0.312 | 0.096 | 0.095, 0.117 | 0.62 | 0.54 |
| FashionMNIST T-shirt, Pullover, Coat, Shirt, Sandal | 5 | 0.189 | 0.316 | 0.090 | 0.091, 0.116 | 0.64 | 0.55 |
| FashionMNIST all 10, 600 per class | 10 | 0.142 | 0.293 | 0.123 | 0.073, 0.117 | 0.70 | 0.63 |
| KMNIST 4, 8 | 2 | 0.109 | 0.215 | 0.064 | 0.049, 0.074 | 1.17 | 0.77 |
| KMNIST 1, 5, 9 | 3 | 0.113 | 0.241 | 0.174 | 0.064, 0.109 | 0.73 | 0.66 |
| KMNIST 0, 2, 5, 7 | 4 | 0.186 | 0.345 | 0.182 | 0.107, 0.158 | 0.58 | 0.54 |
| KMNIST 3 to 9 | 7 | 0.242 | 0.475 | 0.168 | 0.135, 0.212 | 0.54 | 0.51 |

The blind count of S13 covers these 9 sets and Q40's 4. Q41 passes if the rule leaves at most 2 of the 13 above 12% flips, with a loss of I of at most 0.05. S13 fires at 4 or more.

My own expectation adds Q40's bias of +0.017 to line HB. Then flips at the rule's start land at 0.08 to 0.11, and none of the 13 passes 12%. At a fixed 0.77 half-gaps the 5 sets with line HB at 0.109 or more would pass 12%: the 2 five-class FashionMNIST sets, all 10 at 600 per class, and KMNIST 0, 2, 5, 7 and 3 to 9. If fewer than 4 do, the batch was too easy to test the rule. Line HB should land within 0.03 at 0.6 half-gaps in 7 of the 9 sets.

## Q42. With 3 seeds, 2 of the 4 KMNIST misses stay: 1, 4, 5, 8 sits 0.068 above line HB at 0.77 half-gaps and 1, 3, 5, 7, 9 sits 0.052 above

Q42 added seeds 1 and 2 to the 4 KMNIST sets that line HB missed at 0.77 half-gaps in Q37. The check is `theory/p7_rule_q42.log`. Its residuals use each set's seed-mean curve, so they differ from a plain mean of the seed columns by up to 0.003.

| Characters | B | Flips at 0.6, seeds 0, 1, 2 | Seed mean minus line HB at 0.6 | Flips at 0.77, seeds 0, 1, 2 | Seed mean minus line HB at 0.77 |
|---|---|---|---|---|---|
| 1, 4, 5, 8 | 0.273 | 0.192, 0.219, 0.216 | +0.068 | 0.270, 0.305, 0.300 | +0.068 |
| 1, 3, 5, 7, 9 | 0.180 | 0.150, 0.138, 0.172 | +0.039 | 0.222, 0.220, 0.241 | +0.052 |
| 2 to 7 | 0.133 | 0.153, 0.154, 0.146 | +0.015 | 0.232, 0.215, 0.233 | +0.029 |
| 7, 8, 9 | 0.084 | 0.078, 0.078, 0.096 | +0.015 | 0.141, 0.130, 0.130 | +0.025 |

S14 holds. With Q39's 2 sets there are 6 KMNIST seed means, and 2 sit 0.03 or more above line HB at 0.77 half-gaps. S14 needed 4. Part 7 wanted 4 of 6 within 0.03 and a mean of +0.02. It got 4 of 6 and a mean of +0.033. At 0.6 half-gaps it is also 4 of 6, with a mean of +0.027.

Fable predicted all 4 sets within 0.03 at 0.6 half-gaps and 0.01 to 0.04 above the line at 0.77. 2 to 7 and 7, 8, 9 land there. 1, 4, 5, 8 and 1, 3, 5, 7, 9 do not. Their seed-0 misses were not noise. Seeds 1 and 2 of 1, 4, 5, 8 flip more than seed 0.

1, 4, 5, 8 has the largest B of any KMNIST set. In Q38 the largest drop in B, 5 to 9 at 15 epochs, moved flips at 0.6 half-gaps 3 times as far as line HB. Both point the same way: where B is large or moves far, flips move more than q × B.

FashionMNIST and MNIST seed means are unchanged. Line HB fits 20 of 20 and 10 of 10 at 0.6 half-gaps, and 19 of 20 and 10 of 10 at 0.77.

## Q41. Blind, the start rule leaves 0 of 13 image sets above 12% flips, where a fixed 0.77 half-gaps leaves 4, at a median cost of 0.010 of I

Q41 ran 5 crowded FashionMNIST and 4 KMNIST sets at seed 0, with saved outputs, after the predictions above. The runs loaded the classifiers of stage A, at held-out accuracy 0.844 to 0.915 on FashionMNIST and 0.961 to 0.981 on KMNIST. The blind count of S13 adds Q40's 4 MNIST sets. Logs `theory/p7_rule_q41.log` and `theory/p6_fit_q41.log`. Part 7 finished at 14:46 on 15 December.

| Set | Rule start (half-gaps) | Flips there | Loss of I | Flips at 0.77 | Measured 10% onset |
|---|---|---|---|---|---|
| KMNIST 3 to 9 | 0.50 | 0.092 | 0.001 | 0.211 | 0.52 |
| KMNIST 0, 2, 5, 7 | 0.55 | 0.087 | 0.007 | 0.161 | 0.59 |
| FashionMNIST T-shirt, Pullover, Coat, Shirt, Sandal | 0.56 | 0.070 | 0.010 | 0.135 | 0.66 |
| FashionMNIST Pullover, Coat, Shirt, Dress, Bag | 0.55 | 0.085 | 0.022 | 0.134 | 0.59 |
| FashionMNIST all 10, 600 per class | 0.62 | 0.097 | 0.028 | 0.117 | 0.64 |
| KMNIST 1, 5, 9 | 0.66 | 0.079 | 0.005 | 0.104 | 0.76 |
| FashionMNIST Coat, Shirt, T-shirt | 0.66 | 0.092 | 0.030 | 0.101 | 0.75 |
| FashionMNIST Coat, Dress, Pullover | 0.77 | 0.092 | 0.002 | 0.092 | 0.85 |
| KMNIST 4, 8 | 0.77 | 0.090 | 0.027 | 0.090 | 0.80 |

S13 holds. Over the 13 blind sets the rule leaves none above 12% flips, with a maximum of 0.103. A fixed 0.77 half-gaps leaves 4 above 12%, up to 0.211. The rule's loss of I has a median of 0.010 and a maximum of 0.030. Part 7 wanted at most 2 above 12% and a loss of at most 0.05.

The predictions hold. Over the 13 blind sets, flips at the rule's start land at 0.070 to 0.103, inside Fable's 0.06 to 0.12. I expected 0.08 to 0.11, and 2 sets land under that. I expected 5 sets above 12% at a fixed 0.77 half-gaps. 4 of my 5 are, and all 10 FashionMNIST classes at 600 per class stops at 0.117. Fable expected 6, and 4 or more makes the test a real one.

The rule starts before the measured 10% onset in all 9 sets, by 0.02 to 0.10 half-gaps.

| Onset | Line HB within 0.03 | Line HB mean residual | Line H within 0.03 |
|---|---|---|---|
| 0.6 half-gaps, 5 FashionMNIST sets | 5 of 5 | +0.007 | 5 of 5 |
| 0.6 half-gaps, 4 KMNIST sets | 4 of 4 | +0.005 | 3 of 4 |
| 0.77 half-gaps, 5 FashionMNIST sets | 5 of 5 | +0.009 | 5 of 5 |
| 0.77 half-gaps, 4 KMNIST sets | 4 of 4 | +0.008 | 1 of 4 |

Line HB fits all 9 Q41 sets at both onsets, against Part 7's 7 of 9 at 0.6. Over all 13 blind KMNIST sets of Q37 and Q41 it fits 11 at 0.6 half-gaps and 9 at 0.77. Line H fits 8 and 3. On FashionMNIST both lines fit, since B sits near the family mean there.

## O1. A forward-noise prediction plus 3 to 4 sampler runs finds the best onset within 0.007 of the full sweep

Scripts `onset_search.py`, `onset_search_bracket.py`, `onset_search_more.py` and `onset_per_traj.py`. They read stored curves in `out/` and run no sampler.

The test set is 62 gate curves and 50 extra curves. The gate curves are the 11 FashionMNIST and 20 hierarchy sets of Gate 2 at both κ. The extra curves are the dimension sweep, B1, B2 and T5. Regret is the share of new images lost against the best onset on the grid. An onset between grid points is read off by interpolating in log r0. Each curve averages 512 trajectories, so a regret under about 0.01 is noise.

| Method | Sampler runs | Gate median | Gate max | Extra max |
|---|---|---|---|---|
| 0.77 × nearest-neighbour half-gap | 0 | 0.004 | 0.021 | 0.062 |
| 1.27 × fine window from the window law | 0 | 0.004 | 0.114 | 0.094 |
| 1.22 × measured fine window | 0 | 0.004 | 0.146 | |
| Peak of the forward-noise events() curve | 0 | 0.005 | 0.029 | 0.057 |
| That peak, then runs at ×1/1.3, ×1 and ×1.3 and a parabola | 3 to 4 | 0.002 | 0.007 | 0.016 |
| Golden-section search on [r_min, h/κ] | 5 | 0.003 | 0.051 | 0.010 |
| Golden-section search on the whole grid | 5 | 0.003 | 0.272 | 0.032 |
| Whole grid with 64 trajectories per onset, FashionMNIST | 2.5 run-equivalents | 0.013 | 0.134 | |

Rows are κ = 0.5 except the events() peak and the two golden-section rows, which pool both κ. The constants of the first three rows are fitted with each set left out.

The best zero-run prior is the half-gap, not the fine window. Its worst case is 0.021 against 0.114. This matches B2. The fine window rule fails in few dimensions and the half-gap rule does not.

The forward-noise events() curve needs only distances. Its peak plus 3 to 4 sampler runs gives a median regret of 0.002 and a maximum of 0.007 at κ = 0.5. At κ = 1 the maximum is 0.027.

The I curve is not unimodal over the whole grid. In 37 of the 62 gate curves it rises again by more than 0.02 after falling. Those rises sit above h/κ, where the switch meets an unresolved gap. Inside [r_min, h/κ] none of the 112 curves breaks unimodality. So golden-section search works there and fails on the whole grid.

The damage limit is as cheap. L never falls by more than 0.02 between neighbouring onsets in any of the 62 gate curves, so bisection finds L = 0.1 in about 4 runs. The forward-noise events() peak and L crossing together give the constrained best within 0.014 at κ = 0.5 and 0.027 at κ = 1.

Fewer trajectories per onset do not help. A sweep with 64 trajectories costs 2.5 full runs and still misses by up to 0.134.

From κ = 0.5 to κ = 1 the T1 formula moves the peak by 0.841. The hierarchies follow it, with a median of 0.831 and a range of 0.75 to 0.95. FashionMNIST does not, with a median of 0.924 and a range of 0.76 to 1.12. Reusing the κ = 0.5 onset at κ = 1 costs 0.004 on FashionMNIST and 0.030 on the hierarchies.

One onset for every trajectory leaves room. On `fmnist_cond_s2c2_full` at κ = 0.5 the best single onset gives I = 0.727 at L = 0.125, and 0.699 under L ≤ 0.1. Choosing the best onset for each trajectory gives 0.938, and 0.764 when only onsets with L ≤ 0.1 are allowed. Two onsets give 0.830. One onset per class adds only 0.005. These choices use the exact finish's class, so they bound what a per-trajectory rule could gain. They are not a rule.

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
