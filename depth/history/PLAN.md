# Smooth Operator project plan

## One claim across 4 settings

The project claims that critical windows predict the right time to start smoothing. Smoothing should start after the coarse feature is decided and before the sample locks onto one training image. I want one table that tests this in four settings: the four-point toy, Gaussian hierarchies, FashionMNIST and Stable Diffusion.

| Setting | Window measured | Window predicted | Best onset measured | Best onset predicted |
|---|---|---|---|---|
| Four-point toy | | | | |
| Gaussian hierarchy | | | | |
| FashionMNIST | | | | |
| Stable Diffusion | 1.33 to 3.55 | | | |

The project is done when every cell is filled and the last two columns agree. Everything below serves that table.

## 6 results already in hand

1. The exact score only copies. The pilot ran 1.6 million trials and found zero new outputs.
2. The S-PL flow has a closed form. Mass leaving a mode is 1 − Φ(κ), which is 11.5% at κ = 1.2. Onset sets depth, not mass.
3. In the toy hierarchy the best onset is 0.5 to 0.7 times the fine half-gap. It gives 12 to 15% interpolants with at most 1% coarse blending.
4. Stable Diffusion commits coarse to fine. The team measured 3.7, 2.1 and 1.6. My 8-seed rerun gives 3.55, 1.82 and 1.33, with dragon × donkey at 1.88. Smoothing that starts after commitment changes nothing.
5. FashionMNIST windows are 2.10, 4.22 and 9.19 for image, class and group. The best onset is 1.72 to 2.24. The interpolation rate falls from 0.75 to 0.20 as κ rises from 0.25 to 2.
6. My rerun gives an exact interpolation rate of 0.52 where the bound guarantees 0.089. It gives a window rule r = D · c(N) with c(10) = 0.38 and c(50) = 0.27. It shows 14 to 34% leakage when one onset serves two gap sizes.

## 7 gaps between the proposal and the evidence, 6 of them closed

1. The four-point theorem has no final statement in the proposal's own setting, A = 50 and a = 1. Closed by T1: the best onset is 2a / (κ + √(κ² + 2Λ)), 0.60a at κ = 0.5.
2. The link to Li and Chen's windows is a picture. It is not yet a theorem. Closed by T2: the output law is the noised training set pushed through one map, and Li and Chen's theorem is its κ → ∞ case.
3. Nobody has predicted the interpolation curve I(t₀) or the damage curve L(t₀) on images. They have only been measured. Closed from the onset state by T3 and Gate 1, within 0.03 in I and 0.012 in L. From distances alone the fine window lands within one grid step of the best onset in 48 of 54 runs.
4. The best onset has been found on one class set. Nothing shows it moves when the window moves. Closed by C5, C6 and Gate 2: over 11 FashionMNIST sets the interpolation peak follows the class's fine window with slope 0.86.
5. Interpolants are counted but not checked for realism. Closed by C9, T9 and D3: 17% of S-PL interpolants pass a blend detector, against 90% of unseen real images and 0.75 to 0.77 of trained U-Net outputs.
6. The learned-score experiments in the proposal, sections 4.2 and 4.3, have no reported results. Closed by D1 to D5 and F1 to F9. F9 checks seeds on the 100-per-class net: over 3 seeds its onset moves by 0.007 fine windows, 26 times less than weight decay and width move it.
7. The Stable Diffusion metric misses partial hybrids, and one prompt pair borrows another pair's reference level. Half closed: dragon × donkey now has its own commit level from `run_sd_commit.sh`, 1.88 on 8 seeds. E3, the metric for partial hybrids, was not run.

## Theory in 11 items, 4 of them core

Core items are T1 to T4. The rest strengthen the paper.

### T1. Four-point theorem with exact constants

Statement. Take D = {−A−a, −A+a, A−a, A+a} with the switched sampler. For onsets with a ≲ r₀ ≪ A and κ in a stated range, the output stays in its starting pair with probability at least 1 − ε, and lands strictly between the pair's points with probability p(κ, r₀/a) > 0. Below the range the sampler copies. Above it the pairs mix.

Approach.
- Use the closed-form S-PL flow. Outer regions contract to a point. The middle region stretches by h/(h − κ√t₀).
- Write I(t₀) as the Gaussian mass that sits in the ramp at onset and ends farther than the tolerance from both points.
- Write L(t₀) as the mass that reaches the central gap past a stated depth.
- Replace the 0.089 bound with the exact map from my rerun. The flow on one pair is odd and order-preserving, so the rate is one Gaussian probability.
- Bound the error from the other pair by exp(−(A−a)²/2t₀).
- Solve for the best onset t₀*(κ, a, A, ε) and for the smallest A/a that leaves a non-empty range.

Two smoothers need separate statements. The box smoother with width a − κ√t has scale built in. Per-gap S-PL smooths every gap, including the central one, and sends 1 − Φ(κ) of the mass into each adjacent gap at any onset. Its selectivity comes from depth alone. The theorem must fix which definition of coarse damage it uses: any entry into the central gap, or entry past a depth.

Output. One theorem, one corollary per smoother, and a phase diagram in (r₀/a, κ, A/a).

### T2. A critical-window theorem for the smoothed sampler

Statement. Li and Chen show that noising to a time inside the window of a group and denoising with the exact score returns a sample from that group. I want the smoothed version. Noising into the window of a group and denoising with the smoothed score returns a sample from an interpolated law on that group, in total variation, up to the separation error and the within-group error.

Approach.
- Define the interpolated law explicitly. It has atoms at the members and a stretched Gaussian density on the segments between neighbours.
- Reuse Li and Chen's two error terms for the window edges.
- Show the admissible onset range equals the group's critical window up to constants that depend on κ and the tolerance.

Output. The formal version of the check-in claim that creativity has a critical window.

### T3. Fate at onset in high dimension

Statement. Under per-gap S-PL each trajectory is decided at onset. If the state sits in a core it returns to a training image. If it sits in a ramp it ends at a fixed blend λy₁ + (1−λ)y₂ of its two nearest images.

Approach.
- The ramp condition in distances is d₂² − d₁² < 4h(h − κr₀), where d₁ and d₂ are the distances to the two nearest images and 2h is the distance between them.
- In posterior terms the log-odds of the top two images must be below 2ρ(ρ − κ), with ρ = h/r₀.
- The blend weight is λ = ½(1 + u/(1 − κr₀/h)) with u = (d₂² − d₁²)/4h².
- State the condition under which the pair of nearest images does not change during the flow. Directions orthogonal to the gap contract, so a third image can only overtake when it is nearly as close at onset.

Consequences.
- I(t₀) = P(ramp at onset, 1 − λ above the copy tolerance, class kept).
- L(t₀) = P(ramp at onset, the two nearest images differ in class, blend deep enough to change the classifier).
- Both are functions of the onset state alone. Both can be computed from forward noising in seconds, with no sampling run.

Output. A predictor for the two curves the team measures with a full sweep.

### T4. The admissible region and 3 design rules

I derive the region of (r₀, κ) that works from T3 and the window rule.

1. Gap resolved. Smoothing acts on a gap only when κr₀ < h. For the fine level inside its window this needs κ < h_fine / r_fine. On FashionMNIST that is 3.54 / 2.10 = 1.69. The measured interpolation rate drops from 0.58 at κ = 1 to 0.20 at κ = 2, on either side of 1.69.
2. Ramp occupied. Below the fine window the nearest image dominates and the ramp holds only Φ(−κ) of the mass, at shallow depth. Through the window the second image is chosen among many, the margin shrinks and the ramp fills. So I(t₀) rises through the fine window.
3. Coarse kept. L(t₀) rises when the second-nearest image starts to come from another class. That happens through the class window.

With my window rule r_fine = 2h · c(N), rule 1 becomes κ < 1/(2c(N)). The window constant sets the largest useful smoothing strength. The region is non-empty when that bound holds and the class window sits far enough above the fine window.

Output. A formula for the best onset and the κ ceiling, stated in distances and counts, and checked on every dataset.

### T5. Hierarchies with K levels

- Extend T1 to a mixture tree with separations Δ₁ ≫ Δ₂ ≫ … ≫ Δ_K.
- Give level selectivity as a function of the separation ratio. The toy shows the coarse curve is the fine curve shifted by the squared ratio. The windows span a factor of 5 in r, so I expect a minimum ratio near 5 for clean selection.
- Treat unequal gaps. One onset cannot serve gaps of different size. Derive the per-gap onset and the leakage a single onset costs.
- Record the constant 1 − Φ(κ) leakage of class-blind S-PL and the class-aware fix.

### T6. The window rule, finished

- Report the rule on FashionMNIST next to the team's rule r ≈ c · L.
- Use actual neighbour distances at the image level, where average distances run 30% high.
- Explain why the deterministic sampler commits 8 to 17% later than the forward posterior.
- Position against Biroli et al. on speciation and collapse times. My version is finite-size and multi-level.

### T7. Learned scores as implicit smoothers

- Use the gain from the team's notes. g is the Jacobian of the denoiser along a gap. Γ is the integral of (g − 1)/t below onset.
- The exact score has g = h²/t and Γ = ∞. S-PL has g → 1 and Γ = 2 ln(h/(h − κ√t₀)).
- Define κ_eff and an effective onset for any trained network by matching its measured gain curve to the S-PL form.
- Use Chen's result for weight-decayed two-layer ReLU nets as the base case. Predict how κ_eff moves with weight decay and data size.

Output. A way to read a network's smoothing strength and onset from its Jacobian, without sampling.

### T8. Stochastic samplers

Under the SDE noise re-enters after onset, so fate is not frozen. Derive the exchange of mass between core and ramp for the four-point case and compare with my simulation.

### T9. When a blend is a valid image

A blend of two neighbours sits off the data manifold by about curvature times h². Neighbour gaps shrink as the training set grows. So blends should become more realistic with more data, and in representations where classes are better separated. This gives a testable prediction in C5 and C12.

### T10. A trained tail as a Gaussian mixture

- A denoiser of one Gaussian per class is a Wiener filter inside each class. Its gain along a unit direction e is Σ (e·v_i)² λ_i / (λ_i + r²), below 1 at every noise level. So Γ < 0 in every direction.
- Its ODE from the onset state x at r₀ ends at μ + Σ^(1/2) (Σ + r₀²)^(−1/2) (x − μ). This is a closed output law for the tail.
- The output sits √(Σ_i [λ_i (1 − b_i)² + r₀² b_i²]) from its source image, with b_i² = λ_i / (λ_i + r₀²). Dividing by the gap gives the copy ratio at every onset.
- The learned onset is where the exact gain leaves this gain by a factor 2. That predicts it from the training set alone.
- A mixture with M components per class runs from the Wiener filter at M = 1 to the exact score at M = N. Place each trained net on this ladder.

Output. Onset, Γ and copy ratio of a generalising U-Net from the data covariance, with no training.

### T11. The pair and spread terms of the exact gain

The exact gain at a gap's midpoint is the pair's posterior mass times (h/r)², plus the spread along the gap of the other images. The pair term rules below the fine window and the spread above it. Done as Proposition 12 of `THEORY_extension.md`.

### T12. Split pairs set the sign of Γ

A pair inside one mixture component contracts, and a split pair can stretch. The probe's median gain then passes 1 only when more than half of the nearest pairs are split. Done as Corollary 14.1 of `THEORY_extension.md`, checked on the F3 ladder with `split_gain.py`.

### T13. Copying inside one mode

A tail confined to a mode of rank q ends about r₀√q from its image. So narrow modes copy at low onsets with Γ < 0. Done as Proposition 15 of `THEORY_extension.md`. Tests: the F3 tails at every M, the F3b tails at 100 per class, and the F4, F5 and F7 nets at their M_eff.

### T14. A U-Net's copy distance is its posterior spread at the onset

Below the fine window the exact score has already picked one image y, so a switched run ends where the net's own tail from y + r₀z ends. For a Gaussian mode centred at y that end point lies r₀√(tr J(r₀)) from y on average, with J the denoiser's Jacobian at the onset. By Tweedie, r₀² tr J(r₀) is the posterior variance there. Per draw, it also lies at least as far out as the denoising error at the onset. Tests: `floor_check.py` and `jac_tail.py` on the F4 nets, the regularised net, the memorising ladder and, later, the F5 and F7 nets.

### T15. Each image has one copy onset

In the Gaussian tail of T14 the squared end distance r₀² Σ b_i² z_i² has relative spread at most √(2 / tr J). With tr J above 250 a draw lands within a few percent of r₀√(tr J). r₀² tr J(r₀) rises with r₀. So an image y is copied at ratio c below the onset where r₀√(tr J(r₀)) = c · gap(y), and not above it. The copy share falls with the onset as the share of images whose copy onset lies above it. At 0.003 fine windows every net's median copy ratio sits at 0.018 to 0.025, so the copy onsets lie near there. Test: `jac_tail.py` with `JAC_R0W` on a fine grid from 0.0015 to 0.012 fine windows, for the 100-per-class, memorising, regularised and full-set nets. Output `out/jac_fine.json`. Done as Corollary 15.2 of `THEORY_extension.md`: a tail overshoot κ moves the copy onset by κ^{1/α}, with α = d ln(r₀√(tr J)) / d ln r₀. That places the copy onsets of 7 nets within 4%, adding weight decay 3 and the two narrower widths. A second test, `copy_onset.py`, runs 4 draws per image at each net's copy onset. 89% to 94% of images are copied in all 4 draws or none, against 12% to 13% for draws independent of the image.

### T16. Nets on the same images copy the same images

The copy ratio is the tail distance over the gap, and the gap belongs to the data. Between two nets on the same images the gap cancels, so their per-image log copy ratios correlate at 1 − Var(ln D_a − ln D_b) / (2σ_aσ_b) or more. If each net copies the images below its median copy ratio, Sheppard's formula gives the share on which their lists differ, arccos(r)/π. Test: `copy_list.py` on the per-image tails of `copy_onset.py`. Done as Corollary 15.3 of `THEORY_extension.md`. The copy calls of the six 100-per-class nets agree on 92.5% to 99% of images, and the most isolated images copy first. The seeds of F9 run the same test through `run_f9b.sh`.

## Experiments in 43 runs across 5 settings

### A. Four-point toy

| ID | Run | Size | Machine |
|---|---|---|---|
| A1 | Phase diagram | 5 ratios × 4 κ × 40 onsets × 2 smoothers | Mac |
| A2 | Depth histogram | 4 κ × 5 onsets | Mac |
| A3 | Baselines | No smoothing, smoothing throughout | Mac |
| A4 | Stochastic sampler | Same grid as A1 at 2 ratios | Mac |
| A5 | Class-blind and class-aware S-PL | 4 κ × 40 onsets | Mac |

A1 uses A/a in {3, 5, 10, 25, 50} and the proposal's κ grid. It overlays the T1 formulas and repeats at three copy tolerances. A2 answers the proposal's worry that interpolants may only just clear the threshold. A5 checks the 1 − Φ(κ) leakage directly.

### B. Gaussian hierarchies

| ID | Run | Size | Machine |
|---|---|---|---|
| B1 | Unequal and anisotropic modes | 3 covariance settings | Mac |
| B2 | 2D hierarchy | 2 clusters of 3 modes | Mac |
| B3 | Level selectivity | 3 branching factors × 4 ratios, 16 to 32 dims | Mac |
| B4 | Per-gap onset | 4 gap ratios | Mac |
| B5 | Gain-based windows | 3 levels | Mac |

B1 and B2 are on the team's own to-do list. B3 finds the smallest separation ratio that lets one onset pick one level, and tests T5. B5 measures the noise level where the gain along a split crosses 1 and compares it with the retention window. That gives a window detector that needs no classifier.

### C. FashionMNIST

| ID | Run | Size | Machine |
|---|---|---|---|
| C1 | Windows and window rule | 512 starts × 48 noise levels | Mac |
| C2 | Onset sweep replication | 512 trajectories × 16 onsets × 4 κ | Mac |
| C3 | Onset-state predictor | Same cells as C2 | Mac |
| C4 | Fate-at-onset check | 512 trajectories × 16 onsets | Mac |
| C5 | Window moved by data size | 5 sizes from 100 to 6,000 per class | Mac |
| C6 | Window moved by class geometry | 6 class sets | Mac |
| C7 | Two-level test | Sneaker, Sandal and Shirt, Coat | Mac |
| C8 | Per-class onset | 4 classes | Mac |
| C9 | Validity of interpolants | 4 metrics on C2 outputs | Mac |
| C10 | κ ceiling | 10 κ values from 0.25 to 3 | Mac |
| C11 | Stochastic sampler below onset | 4 κ × 8 onsets | Mac |
| C12 | Smoothing in a learned latent | 2 latents | Mac |

C1 is already queued. C2 reruns the team's s2c2 sweep with the exact score, so later runs have a local baseline.

C3 is the central experiment. It computes I and L from the onset state with the T3 formulas, first from sampler snapshots and then from forward noising alone. It compares both with the measured sweep. Agreement within 0.05 means the best onset can be chosen without a sweep.

C4 tests T3 per trajectory. It records the predicted pair and blend weight at onset and the actual endpoint.

C5 and C6 are the causal tests of the project's claim. C5 shrinks the fine window by adding data. C6 moves the class window by choosing near pairs, such as Sneaker and Ankle boot, and far pairs, such as Trouser and Bag. The best onset should follow the window in both. I want at least 8 conditions on one scatter of best onset against window.

C7 starts smoothing between the class and group windows. It should mix sneakers with sandals and never shoes with tops. C8 measures a window per class and checks whether a per-class onset cuts leakage at a fixed interpolation rate.

C9 checks realism. C10 tests rule 1 of T4. The interpolation rate should collapse where κ crosses h/r₀. C12 applies my MNIST finding. A latent that separates classes widens the window and should give more valid blends.

### D. Learned scores

| ID | Run | Size | Machine |
|---|---|---|---|
| D1 | Shallow ReLU net on four points | 6 weight-decay values | Mac |
| D2 | Memorising net to regularised net | 16 onsets | GPU |
| D3 | Exact score to regularised net | 16 onsets | GPU |
| D4 | Gain spectroscopy | 2 nets × 12 noise levels | GPU |
| D5 | Regularisation ladder | 3 knobs × 4 values | GPU |

D1 is the proposal's section 4.2 follow-up. It measures where the learned score leaves the exact score in the fine gap and in the coarse gap, and fits κ_eff. D2 is the proposal's section 4.3. A U-Net trained on 100 images per class runs above the onset and a regularised U-Net runs below. D3 swaps the first net for the exact score. D4 measures the gain of each U-Net along nearest-neighbour gaps with Jacobian-vector products and fits κ_eff and the effective onset, as T7 defines them. D5 maps weight decay, data size and training length to κ_eff.

D2 to D4 answer whether the best onset stays in the window when the smoother is a real network. Their outputs are not two-image blends, so they also carry the realism result if S-PL blends fail C9.

### E. Stable Diffusion

| ID | Run | Size | Machine |
|---|---|---|---|
| E1 | Commit levels with intervals | 64 seeds, 5 levels | GPU |
| E2 | Deterministic and stochastic sampling | 16 seeds | GPU |
| E3 | Metric replacement | 100 hand-labelled images | GPU |
| E4 | Mixing against onset | 4 pairs × 7 onsets × 16 seeds | GPU |
| E5 | Reference-level ablation | 3 settings × 4 pairs | GPU |
| E6 | Gain-based windows | 2 pairs | GPU |
| E7 | Per-patch windows | 4 leaves | GPU |
| E8 | Memorised prompts | 20 prompts | GPU |

The Stable Diffusion row holds commit levels only. `run_sd_commit.sh` measures them for all four pairs on this Mac's GPU, alone and under a 10 GB memory limit (`sd_onset.py --mode switch`, `sd_eval.py commit`, `mem_watch.sh`), with 25 DDIM steps and 8 seeds. All four pairs finished on 11 December: helicopter × cat 3.55, dragon × donkey 1.88, cat × dog 1.82, labrador × poodle 1.33. The level is the Spearman–Kärber mean of the retention drop, with a bootstrap interval over seeds. fp16 on this GPU can give non-finite latents. On 10 December a process that had run three to seven seeds gave them on every later seed, and a fresh process ran the same seeds. So `sd_onset.py` exits with code 5 and the queue starts a fresh process, which resumes. A seed that fails in two processes is left out, so a pair can end with fewer than 8 seeds. `run_sd.sh` ran E4 at κ = 1 with the team's levels 1.59, 2.12 and 3.7 and stopped after 12 of its 24 runs. E1 adds coat and pose below breed, as the proposal planned, and puts intervals on 3.7, 2.1 and 1.6. E3 replaces CLIP labels with a distance to each prompt-alone image of the same seed, checked against hand labels. E4 is the Stable Diffusion row of the table. It plots mixing against onset divided by the pair's commit level. All four pairs should fall on one curve with a step at 1. Two facts limit what E4 can show. The mixed image comes from the two-prompt gate and needs no smoothing: at 4 seeds the minority share of CLIP tiles is 0.17, 0.11 and 0.25 for cat × dog, labrador × poodle and helicopter × cat with the exact gate alone, against 0.00 to 0.11 for one prompt, and smoothing from any onset leaves it at 0.11 to 0.28 (`out/sd/tile_mix_prelim.json`). The gate's reference level is set to the commit level, so the step at 1 follows from that setting. E5 moves the reference level and is the test that does not assume it. E5 sets the gate's reference level to 0.5, 1 and 2 times the measured value. Quality should peak at 1. E6 to E8 are stretch runs.

### F. Gaussian-mixture tails and the last D5 knob

| ID | Run | Size | Machine |
|---|---|---|---|
| F1 | Wiener gain along gaps | 5 data sizes × 12 noise levels | Mac CPU |
| F2 | Wiener tail in the switched sampler | 3 sets × 16 onsets, paired with D2x, D3 and D3v | Mac CPU |
| F3 | Component ladder | M components per class from 1 to N, gains and tails, 2 sets | Mac CPU |
| F3b | Mixture tails across the sign change | 100 per class, M = 5 to 80 × 16 onsets | Mac CPU |
| F4 | U-Net tails across data size | 300 and 1,000 per class × 16 onsets | Mac GPU |
| F5 | D5 weight decay | 3 nets at 0.3, 1 and 3, gains, copy checks and switched runs | Mac GPU |
| F6 | Validity of mixture tails | F2 and F4 outputs | Mac CPU |
| F7 | Capacity knob | 2 narrower widths on 100 per class, gains, copy checks and switched runs | Mac GPU |
| F8 | U-Net tails from a noisy training image | 13 nets × 4 onsets, with the Jacobian trace at the onset, and 4 nets × 7 onsets below 0.03 fine windows | Mac CPU |
| F9 | Seed control | The 100-per-class U-Net at init seeds 1 and 2 on the same images, gains, copy checks, switched runs and F8 tails | Mac GPU |

F1 compares the gain of a one-Gaussian-per-class denoiser with each trained U-Net and with the exact score. F2 swaps the U-Net below the onset for that denoiser, with the same starts and noise, so every output pairs with a U-Net output. If the U-Net tail is a Gaussian mixture, I and L match within 0.05 with no training. F3 splits each class into M k-means clusters. The gain along gaps should rise with M, Γ should change sign at some M, and near copies should start there. Each trained net gets the M that matches its gain. F4 runs the D3 switch with the 300 and 1,000 nets on their own sets. The best onset under the damage limit should follow the fine window. F5 is the third knob of D5. Proposition 12 predicts an onset of 1.24 to 1.37 fine windows at every weight decay, with Γ falling as weight decay grows. F6 runs the C9 detector and the held-out distance on the mixture outputs. F7 is a stretch run. It trains the U-Net at widths (32, 64, 64) and (48, 96, 96) on 100 images per class, 1.1M and 2.5M parameters against 4.5M, to place the sign change of Γ in parameters per image. Its gains put Γ at −1.48 and −0.39 against +0.45, and M_eff at 3.2 and 15.6 against 50.1, so the sign change lies between 6,270 and 11,132 parameters per image. Near copies of whole samples rise with Γ at Spearman 0.98 over the D5 and F5 nets, so both should stay below the 0.13 of weight decay 1. As for weight decay 3, tr J at 0.03 fine windows should exceed the 75 of the full-width net. Corollary 15.1 then gives switched runs with fewer near copies at the lowest onset and more far interpolants. All three held: near copies of whole samples 0 and 0.05, tr J 160 and 105, and best far interpolants 0.71 and 0.28 against 0.21. F8 starts each net's own tail at a training image plus noise and estimates the trace of its Jacobian there. It tests T14. F9 retrains the 100-per-class net at two more init seeds on the same 400 images. The spread of Γ, M_eff, near copies and best far interpolants over 3 seeds is the yardstick for the F5 and F7 changes.

## 6 metrics used everywhere

| Metric | Definition |
|---|---|
| Interpolation rate I | Class kept and copy ratio above 0.025 |
| Coarse damage L | Class changed against the exact-score completion of the same trajectory |
| Copy ratio | Distance to nearest training image over distance between the two nearest |
| Depth | 1 − λ |
| Validity | Classifier confidence and distance to nearest held-out image |
| Window | Noise level where retention falls halfway to chance |

The best onset is the largest I subject to L ≤ 0.1. Every run reports the sampler and the copy tolerance.

## Order of work in 5 phases with 3 gates

Phase 0. Finish C1. Stop the one queued run from the parked direction. Get the team's sweep files and checkpoints. Agree who owns each track.

Phase 1. T1, T3 and T4. A1, A2, A3 and A5. C2, C3, C4 and C10.

Gate 1. The onset-state predictor matches measured I and L within 0.05. If it fails, C4 shows whether the nearest pair changes during the flow, and T3 is restated with that correction.

Phase 2. C5 to C9. T2, T5 and T6. B3 and B4.

Gate 2. Best onset follows the window across at least 8 conditions. This is the headline result. If the onset does not move with the window, the paper reports that and leads with the predictor from Phase 1.

Phase 3. D1 to D5 and T7. E1, E3, E4 and E5.

Gate 3. The four Stable Diffusion pairs collapse onto one curve. If they do not, Stable Diffusion stays qualitative.

Gate 3 passes for three of four pairs. Retention against r divided by each pair's commit level puts dragon × donkey, helicopter × cat and labrador × poodle within 0.12 of each other from 0.55 to 1.82 times the level. One binomial standard error at 16 trials is 0.125. Before rescaling the four curves sit up to 0.87 apart. Cat × dog stays 0.33 away because its transition is twice as wide: 0.8 to 0.2 retention spans a factor of 3.3 in r against 1.6 to 1.9 for the others. That width comes from the order effect, with cat then dog committing at 2.73 and dog then cat at 1.21.

Phase 4. T8 and T9. B1, B2 and B5. C11 and C12. E2 and E6 to E8. Writing.

Phase 5. T10 to T16. F1 to F8 and F3b are done. T15 and its 4-draw test are done on 7 nets, and T16 on the six of them on 100 per class. F9 is done: `run_f9c.sh` finished on 11 December at 16:25, and its section is in `RESULTS_plan.md`. H4 is done: `run_h4.sh` ran four-level Gaussian hierarchies over 3 seeds on 11 December, and its section is in `RESULTS_plan.md`. The peak stays at 1.15 to 1.19 fine windows, and each coarser level changes less. H10 is done: `run_hL.sh` ran 6- and 10-level hierarchies over 3 seeds on 12 December with float64 distances. The peak stays at 1.14 to 1.23 fine windows, and changes fall level by level to none at the top. O1 is done: a forward-noise events() prediction plus 3 to 4 sampler runs finds the best onset within 0.007 of the full sweep. H14 and K1 are done: `queue_deep.sh` ran 12- and 14-level hierarchies and a 4-level sweep over 8 to 512 points per class on 13 December, with 17 extra onsets around the fine window. The peak sits at 0.65 to 0.82 half-gaps at every depth and every points-per-class count, so 1.2 fine windows is the 128-point case. C24 found that the 24-step solver inflates I above 3 fine windows. X2 is done: crowded gap ratios from 2 down to 0.5 at 4, 6 and 8 levels, 13 December. Damage at the peak stays under 3% while the class window is above 1.2 half-gaps, and depth does not change that. The κ sweep is done: the peak sits at 0.80, 0.80, 0.68 and 0.63 half-gaps for κ = 0.25 to 1. Next steps are ranked in `PLAN_next.md`, and the running queue is `QUEUE_next.md`.

## The paper in 8 figures and 1 table

1. Schematic of the switched sampler and the windows.
2. Four-point phase diagram with the T1 region.
3. Level selectivity against separation ratio.
4. Windows predicted against measured, all datasets.
5. FashionMNIST I and L curves, predicted and measured, with windows marked.
6. Best onset against window across the manipulated conditions.
7. Learned smoothers with their gain curves and fitted κ_eff.
8. Stable Diffusion retention against switch level, and the commit level of each pair against the team's (`fig8_sd_commit.py`).

The table is the one at the top of this plan.

## Work split across 2 machines

| Track | Items | Machine |
|---|---|---|
| Theory | T1 to T14 | None |
| Toys and hierarchies | A1 to A5, B1 to B5 | Mac |
| FashionMNIST exact score | C1 to C12 | Mac |
| Trained networks | D2 to D5 | Team GPU |
| Mixture tails | F1 to F7 | Mac |
| Stable Diffusion | E1 to E8 | Team GPU |

## 5 risks with fallbacks

1. The window rule misses the image level. Fallback: T3 and C3 use the measured onset state and do not need the rule.
2. The nearest pair changes during the flow. Fallback: restate T3 for the pair at the end of the flow and report the agreement rate from C4.
3. S-PL blends fail the realism check. Fallback: the learned smoother carries the realism result and S-PL remains the model that can be analysed.
4. Real class sets have overlapping windows. Fallback: report the selectivity that the measured separation ratio allows, using T5.
5. Stable Diffusion metrics stay noisy. Fallback: FashionMNIST carries the numbers.

## Parked work

The part-combination study stays in RESULTS_composition.md. The paper keeps one sentence from it: S-PL outputs are blends of two neighbouring training images.

## 4 open decisions, 2 of them settled

1. Deadline and format of the final deliverable.
2. Access to the team's sweep outputs and checkpoints. Settled: C1 re-measures their windows with their loader. Their exact-score sweeps left `main` on 10 December (commit 50780fb).
3. The definition of coarse damage in the theorem. Settled by the team's theory report: outputs more than δ outside the source class's hull. In the toy that is my L with δ = τa. On images it is the team's classifier label.
4. The smoother the theorem is stated for. The report's theorems cover the box smoother, mine cover S-PL, and the gain cap uses S-PL's gain. The team still has to pick one for the paper.
