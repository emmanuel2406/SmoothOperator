# Smooth Operator: experiment notes

How Chen's smoothed piecewise-linear empirical score function (S-PL ESF, arXiv:2502.19499, ICLR 2026) extends from N training points to k Gaussian modes, what particle-flow simulations say about *when* to smooth, and a protocol for per-patch two-class mixtures in Stable Diffusion.

Status (2026-11-15):

| Part | Status |
|---|---|
| 1. Theory: points → Gaussian modes | Derived; identity checked numerically |
| 2. Particle-flow experiments (1D, 1D hierarchy, 2D) | Run; results in `experiments/results*.json` |
| 3. Stable Diffusion per-patch mixtures | Script drafted (`archive/sd_patch_mixture/sd_patch_mixture.py`), **not run yet** (needs a GPU machine) |
| 4. Critical windows on a class tree (helicopter / cat / labrador / poodle) | Gaussian toy run (`archive/sd_patch_mixture/critical_windows_toy.py`); SD protocol drafted (`archive/sd_patch_mixture/sd_critical_windows.py`), **not run yet**; analysis script tested on synthetic data |

---

## 1. Theory

### 1.1 Setting (as in the paper)

VE forward process `x_t = x_0 + sqrt(t) z`, probability-flow ODE `dx/dt = -1/2 s_t(x)` run from `t_0` down to 0, with `s_t = ∇ log p_t`. For training points `{y_k}` the empirical score function (ESF) is

```
s_t(x) = (D_t(x) - x) / t,   D_t(x) = Σ_k w_k(x,t) y_k,   w_k ∝ exp(-|x - y_k|² / 2t)
```

For two points at ±1 the paper defines

- PL-ESF: `s̄_t(x) = (sgn(x) - x)/t` (the small-t limit; it memorizes),
- smoothed PL-ESF, with `δ ∈ (0,1]` and `δ_t = κ sqrt(t)`:
  - `-(x+1)/t` for `x ≤ δ-1`
  - `-(x-1)/t` for `x ≥ 1-δ`
  - `δ/(1-δ) · x/t` in the middle.

  This equals a box average of `s̄_t` with window `1-δ` (paper eq. 90).

### 1.2 Gaussian modes are points at a shifted time

Let `p_0 = Σ_k π_k N(μ_k, σ² I)`. Noise `t` added to variance `σ²` gives variance `σ² + t`, so

```
p_t^GMM = p^points_{τ}({μ_k}),     τ = t + σ²
s_t^GMM(x) = s^ESF_{τ}(x; {μ_k})
```

(checked numerically: max error 1.8e-14). Every result in the paper transfers with `t → τ`. The reverse flow just **stops at τ = σ²** instead of τ = 0: a Gaussian-mode dataset behaves like the point dataset with early stopping at `t_min = σ²`.

**S-PL score for Gaussian modes.** Use the paper's construction in τ, with `δ_τ = κ sqrt(t + σ²)`. Per gap between neighbouring modes `y_j < y_{j+1}` (midpoint `m`, half-width `h`):

- within `δ` of a mode: the exact single-Gaussian score `(μ_k - x)/τ`. Each mode therefore stays exactly `N(μ_k, σ²)` inside `κσ`.
- in the middle `|x - m| < h - δ`: a linear ramp. The denoiser is `D(x) = m + (x - m) · h/(h - δ)`, so the score is `(x - m) δ / ((h-δ) τ)`. For `h = 1` this is the paper's formula.
- if `δ ≥ h` (gap not yet resolvable at this noise level): use the exact score there.

**Any dimension, any k.** `s̃_τ = (uniform ball average, radius w) * s^hard_τ`, with `s^hard` the nearest-mode score and `w = h - κ sqrt(τ)`. Because `s^hard` is linear inside each Voronoi cell, the average only changes it near cell boundaries. Equivalently, `D̃(x) = Σ_k μ_k · |Ball(x,w) ∩ cell_k| / |Ball|`. In 1D this is exactly the paper's formula.

Consequences:

- **Overlapping modes need no smoothing.** If `κσ ≥ h`, the gap has no middle region at any time: the data distribution itself already interpolates.
- **Not covered by the exact reduction:** unequal or anisotropic covariances. The near-mode branch becomes `-(Σ_k + tI)^{-1}(x - μ_k)` and the region boundaries become quadratic. The ball-average definition still applies but is untested.

### 1.3 What the flow does (paper Prop. 3 with t → τ)

Regions do not exchange mass during the smoothed flow. For two modes, starting at `τ_0` and ending at `σ²`:

- outer regions: `x ↦ sqrt(σ²/τ_0) x ± (1 - sqrt(σ²/τ_0))`, so each mode is recovered as `N(±1, σ²)`;
- middle region: `x ↦ x (1 - κσ)/(1 - κ sqrt(τ_0))`, a linear stretch of whatever mass sat in the middle at onset.

Two quantities matter:

1. **Mass that leaves a mode** (into each adjacent gap): `Φ(2h/sqrt(τ_0) - κ) - Φ(κ)`, which tends to `1 - Φ(κ)` (≈ 11.5% at κ = 1.2) for small `τ_0`. It does **not** depend on gap width or onset time. Note that the exact flow puts the same mass beyond `κσ` as an ordinary Gaussian tail, so this number alone says nothing about interpolation.
2. **How deep that mass travels.** The escaping tail has width `sqrt(τ_0)` instead of `σ`. The fraction that reaches the central half of a gap is

   ```
   P(|x_0 - m| < h / (2c)),   c = (h - κσ)/(h - κ sqrt(τ_0)),   x_0 ~ N(y_start, τ_0)
   ```

   which depends on `sqrt(τ_0)/h`. **Timing controls depth relative to gap width**, and that is what separates within-class interpolation from cross-class blending.

### 1.4 Geometry of the bridge (cats vs dogs)

Bridge samples are `λ μ_a + (1-λ) μ_b + σ·noise`: straight lines between **neighbouring** means. In 2D they lie on the segments of the neighbour graph (the Delaunay edges), not in the convex hull.

- In pixel space a cat↔dog bridge is a ghosted overlay. It sits in a low-density region by construction, which is the "mode interpolation = hallucination" picture of Aithal et al. (NeurIPS 2024).
- Whether a bridge is *meaningful* depends on the representation the score is smoothed in, not on the smoothing rule.
- With onset after the coarse critical window, you get within-class interpolants and almost no cat–dog bridge (Section 2.3).
- To get deliberate chimeras, smooth **per patch**: each patch commits to cat, commits to dog, or sits on its own bridge. That is a spatial mixture rather than a global average (Section 3).

---

## 2. Particle-flow experiments

Code: `archive/sd_patch_mixture/pl_gmm_particles.py` (numpy only). Run it with:

```bash
python3 archive/sd_patch_mixture/pl_gmm_particles.py            # E0-E2, ~5 min on a laptop
RUN_E3=1 python3 archive/sd_patch_mixture/pl_gmm_particles.py   # adds the 2D run, ~15 min
```

Integrator: Heun on a uniform `sqrt(τ)` grid (1200–1500 steps). σ = 0.1 throughout. "Pred" means the closed form from Section 1.3.

### 2.1 E0 – identity

`max |s_t^GMM - s^ESF_{t+σ²}| = 1.8e-14` on a grid at t = 0.03.

### 2.2 E1 – two modes at ±1, κ = 1.2, 20k particles

| τ_0 − σ² | max \|sim − closed form\| | mass outside κσ core: sim / pred / exact flow | central half `|x| < 1/2`: sim / pred / exact |
|---|---|---|---|
| 0.02 | 1.8e-08 | 0.114 / 0.115 / 0.114 | 0.0009 / 0.0007 / 0 |
| 0.05 | 7.8e-08 | 0.115 / 0.115 / 0.115 | 0.0072 / 0.0072 / 0 |
| 0.10 | 2.2e-07 | 0.115 / 0.115 / 0.115 | 0.0242 / 0.0236 / 0 |
| 0.20 | 5.5e-07 | 0.113 / 0.114 / 0.114 | 0.0486 / 0.0491 / 0 |

The exact mixture flow returns `N(±1, σ²)` (per-mode std 0.100). The S-PL flow matches the closed-form map to integrator precision, and interpolation shows up only in the depth column.

### 2.3 E2 – hierarchy: modes at ±4 ± 1 (fine half-gap 1, coarse half-gap 3), start at the mode at −3, 20k particles

Fraction ending in the central half of the fine gap vs the coarse gap (sim; the closed form agrees to within ~0.005 on every row):

| τ_0 | κ = 0.5 fine | κ = 0.5 coarse | κ = 1.2 fine | κ = 1.2 coarse |
|---|---|---|---|---|
| 0.042 | 0.005 | 0.000 | 0.002 | 0.000 |
| 0.148 | 0.068 | 0.000 | 0.035 | 0.000 |
| 0.277 | **0.116** | **0.001** | 0.054 | 0.000 |
| 0.519 | **0.148** | **0.011** | 0.034 | 0.005 |
| 0.973 | 0.125 | 0.041 | 0.000 | 0.020 |
| 1.824 | 0.076 | 0.090 | 0.000 | 0.043 |
| 3.418 | 0.015 | 0.136 | 0.000 | 0.050 |
| 6.404 | 0.000 | 0.141 | 0.000 | 0.000 |

Takeaways:

- The best onset for within-class interpolation is `sqrt(τ_0) ≈ 0.5–0.7 ×` the fine half-gap: about 12–15% fine-gap interpolants with ≤ 1% coarse blending at κ = 0.5.
- The coarse curve is the fine curve shifted by `(h_c/h_f)² = 9` in τ_0. Depth is a function of `sqrt(τ_0)/h`.
- Smaller κ gives more interpolation, since the escaping mass is `1 - Φ(κ)`. Larger κ protects modes but interpolates less.
- Samples essentially never changed coarse group for `τ_0 ≲ 2` (the "other group" fraction was ≤ 0.001).

This refines the proposal's hypothesis. Smoothing onset does not control how much mass leaves a mode. It controls **how far it goes, relative to each gap's width**, and that is enough to separate scales.

### 2.4 E3 – 2D, three modes on an equilateral triangle (side 2), κ = 1.2, ball-average S-PL

| τ_0 | at a mode | on an edge (within 3σ of a segment) | interior |
|---|---|---|---|
| 0.05 | 0.992 | 0.007 | 0.000 |
| 0.20 | 0.943 | 0.055 | 0.002 |

The interpolants live on the 1-skeleton (segments between means), not in the triangle.

### 2.5 Next toy experiments

- [ ] Proposal setting `A = 50, a = 1` (point masses, σ → 0) with the same depth metric.
- [ ] Anisotropic / unequal-variance modes using the ball-average definition.
- [ ] Replace the analytic S-PL with a small ReLU MLP trained by score matching with weight decay, and check whether its effective κ and onset match the curves above.
- [ ] A 2D hierarchy (two clusters of three modes) to test whether the 1-skeleton picture plus the depth law predicts which edges get filled.

---

## 3. Stable Diffusion: per-patch two-class mixtures

Script: `archive/sd_patch_mixture/sd_patch_mixture.py` (untested draft; needs a CUDA GPU with ≥ 8 GB or a large-memory Apple Silicon machine).

### 3.1 Method

Treat the two class-conditional models as the two modes of `p = ½ p_cat + ½ p_dog`. The exact mixture score is

```
s = λ s_cat + (1 - λ) s_dog,   λ = p_t(cat | x_t)
```

Since `s = -ε / sqrt(1 - ᾱ)`, mixing scores is the same as mixing the (CFG-guided) ε-predictions.

**λ per latent patch.** Work in VE units: `x̃ = x/sqrt(ᾱ)`, `τ = (1-ᾱ)/ᾱ`, with `D_c` the x̂_0 prediction for class c. Let `m = (D_cat + D_dog)/2`, `e = (D_cat - D_dog)/2`, and `u = <x̃ - m, e>/||e||²` summed over each patch. Then `u = ±1` at the two denoised estimates.

| Gate | λ | Analogue |
|---|---|---|
| `soft` | `sigmoid(2u ||e||²/τ)` | exact two-Gaussian posterior |
| `hard` | `1[u > 0]` | PL-ESF (memorize one class per patch) |
| `spl` | `(1 + clip(u/(1-δ), -1, 1))/2`, `δ = κ sqrt(τ)/||e||` | smoothed PL-ESF ramp |
| `avg` | `1/2` | prompt averaging / fixed blend |

**Onset switch.** For the first `onset` fraction of steps the `soft` gate is used, then the chosen gate. This is the proposal's `t_0`.

**Caveat.** Using the denoised estimates `D_c(x_t)` as local mode means is a heuristic, and `||e|| → 0` at low noise (where patches have already committed). A more principled per-patch responsibility is to track the log-density ratio along the trajectory, as in SuperDiff (Skreta et al., ICLR 2025). Restricting their inner products to a patch's coordinates gives a local log-ratio.

### 3.2 Protocol

- **Model:** SD 1.5 (`stable-diffusion-v1-5/stable-diffusion-v1-5`, fp16 variant ≈ 2.5 GB), DDIM with η = 0 (deterministic PF-ODE), 30 steps, CFG 7.5, 512 px.
- **Prompts:** "a photo of a cat" / "a photo of a dog". Add a second, closer pair (e.g. two dog breeds) as the "fine" level.
- **Sweep:**

  | Knob | Values |
  |---|---|
  | gate | `soft`, `hard`, `spl`, `avg` |
  | patch (latent px) | 4, 8, 16, 64 (= whole image) |
  | κ | 0.5, 1.2, 2.0 |
  | onset | 0, 0.3, 0.5, 0.7 |
  | seeds | 8 per cell, shared across gates |

  Start with the 4 × 3 × 3 core (patch 8) ≈ 300 images.
- **Cost:** 3 UNet evaluations per step (uncond, cat, dog), batched. On an A100 that is roughly 2–3 s per image, so the core sweep takes ~15 min. On a T4 (Colab) it is roughly 10–15 s per image.

### 3.3 Metrics

1. **Patch class map:** CLIP ViT-B/32 zero-shot "cat" vs "dog" on 128 px tiles of the decoded image, giving the fractions of tiles that commit to cat, commit to dog, or are ambiguous (`0.3 < p < 0.7`). Compare with the script's final λ map.
2. **Global validity:** CLIP score against "a photo of an animal" and an aesthetic / FID proxy against plain SD samples (are bridge images off-manifold?).
3. **Diversity at a fixed seed:** LPIPS between gates. Does `spl` create new content or just blend?
4. **Prediction from Section 2:** as onset moves earlier past the cat/dog critical window, the ambiguous-patch fraction should rise sharply. The location of that rise is the image-level analogue of the `sqrt(τ_0)/h` law. Locate the cat/dog window first with the Li & Chen noise-then-denoise protocol.

### 3.4 Running it

```bash
pip install -r requirements.txt
python archive/sd_patch_mixture/sd_patch_mixture.py --gate spl --patch 8 --kappa 1.2 --onset 0.5 --seeds 0 1 2 3
```

Images and λ maps go to `sd_out/`. Candidate machines: FASRC (Cannon) GPU partition, Colab (T4/A100), or a lab GPU. The author's laptop does not have the disk/RAM for it.

---

## 4. Critical windows on a class tree

Goal: measure *when* Stable Diffusion commits to each level of a class hierarchy, as in the critical-window theory of Li & Chen and the mixture-tree figure (`misc/mixture_tree_cutoff.png`). Then place the smoothing onset of Section 3 relative to those windows.

```
root
├── helicopter                      L1: vehicle vs animal   (largest separation)
└── animal
    ├── cat                         L2: cat vs dog
    └── dog
        ├── labrador                L3: breed               (smallest separation)
        └── poodle
```

### 4.1 Predictions

1. **Ordering.** Reverse-time commitment happens coarse to fine: vehicle vs animal at the highest noise, then cat vs dog, then breed.
2. **Scale law.** A level's window sits at a noise scale proportional to its separation, `r_half ≈ c · L_ℓ`, with `r = σ_t/α_t` (= `sqrt(τ)` in VE units). For a clean binary split in the toy, `c ≈ 0.75–0.8` under posterior sampling (SDE) and `≈ 1.05–1.08` under the PF-ODE.
3. **ODE retains more than SDE.** At the same `r`, deterministic DDIM keeps more of the start's identity than DDPM-style sampling (halfway points ~1.35× larger in `r`). So the sampler (`eta`) must be reported with every window.
4. **Windows are wide.** In the toy, a level's retention goes from 20% to 80% of the way down to chance over roughly a factor of 5 in `r`, with a long slow tail after that. Two levels get separate windows only if their separations differ by more than that. With `L1/L2 ≈ 2.7` and `L2/L3 = 3`, neighbouring windows overlap in the toy.
5. **Where to smooth.** Section 2.3 put the best onset for within-class interpolation at `sqrt(τ_0) ≈ 0.5–0.7 ×` the fine half-gap, i.e. `r_0 ≈ 0.25–0.35 L3`. In terms of the breed window that is `r_0 ≈ 0.3–0.4 × r_half(breed)`. That is well below the cat/dog window, so labrador/poodle interpolation should not leak into cat/dog blends. Starting at `r_half(cat/dog)` should leak.

### 4.2 Gaussian toy (`archive/sd_patch_mixture/critical_windows_toy.py`, ~30 s)

**Setup:**

- Four isotropic Gaussian leaves in `R^16` with `σ = 0.2` and separations `L1 = 8, L2 = 3, L3 = 1`, equal weights.
- Start from labrador samples, noise to `r`, denoise with the exact mixture score.
- Report retention of the start's node at each level: PF-ODE simulated; SDE = `E[p(node | x_t)]` in closed form.
- Prior (chance) levels are 0.75 (animal), 0.5 (dog) and 0.25 (labrador).

| r | ODE animal | ODE dog | ODE labrador | SDE animal | SDE dog | SDE labrador |
|---|---|---|---|---|---|---|
| 0.31 | 1.000 | 1.000 | 0.947 | 1.000 | 1.000 | 0.920 |
| 0.70 | 1.000 | 0.989 | 0.759 | 1.000 | 0.984 | 0.669 |
| 1.29 | 1.000 | 0.911 | 0.582 | 0.999 | 0.874 | 0.494 |
| 2.37 | 0.975 | 0.811 | 0.471 | 0.965 | 0.739 | 0.384 |
| 4.35 | 0.910 | 0.685 | 0.366 | 0.867 | 0.608 | 0.307 |
| 8.00 | 0.845 | 0.606 | 0.321 | 0.796 | 0.541 | 0.271 |

Halfway points (between 1 and chance):

| Level | `r_half` ODE | `r_half` SDE | ODE / L | SDE / L |
|---|---|---|---|---|
| L1 vehicle vs animal | 5.31 | 4.13 | 0.66 | 0.52 |
| L2 cat vs dog | 3.14 | 2.25 | 1.05 | 0.75 |
| L3 breed | 1.08 | 0.79 | 1.08 | 0.79 |

Takeaways:

- The two clean binary splits (L2, L3) collapse onto `r_half ∝ L`.
- The helicopter split sits lower than `L1` predicts (0.52–0.66 L). Its other side is the whole animal cluster, which is itself spread out and carries 3/4 of the prior mass. "Separation" for an unbalanced, structured split is not just the distance between centroids.

### 4.3 Stable Diffusion protocol (`archive/sd_patch_mixture/sd_critical_windows.py`)

**Leaf prompts:**

- "a photo of a helicopter"
- "a photo of a cat"
- "a photo of a labrador retriever"
- "a photo of a poodle"

**Common settings:**

- SD 1.5, 50 DDIM steps, CFG 7.5.
- Every image is classified with CLIP ViT-B/32 zero-shot over the four leaves plus two distractors: "a dog of another breed" and "an object or a scene".

**Protocol A: forward-reverse (the figure's "forward–reverse agreement" panels).**

1. Generate 16 source images per leaf.
2. Noise each to 16 levels `r(t)`, with 2 fresh noise draws per level.
3. Denoise with each reverse prompt: unconditional `""`, "a photo of an animal", "a photo of a dog".
4. Each level's retention is measured under the coarsest reverse prompt that does not already fix it: vehicle vs animal under `""`, cat vs dog under `""` and "animal", breed under all three. Comparing reverse prompts at the same level shows how much the prompt prior moves the window.

**Protocol B: prompt switching.**

1. For every ordered leaf pair (A, B), denoise with A until step `k`, then with B (the shared prefix is computed once).
2. Find `r_commit(A, B)`, the switch noise at which P(result is classified A) = 1/2.
3. Symmetrise, then agglomerate leaves bottom-up (latest-committing pair first).

The prediction is that the merge order recovers the semantic tree, (labrador, poodle) → + cat → + helicopter, with merge heights ordered like the halfway points in Protocol A.

**Protocol C: smoothing at the right time.**

1. Take `r_half(breed)` and `r_half(cat/dog)` from Protocol A.
2. Run `sd_patch_mixture.py --onset_r ...` for the labrador/poodle pair and the cat/dog pair, at onsets
   - `r_0 ∈ {0.3, 0.6, 1.0, 2.0} × r_half(breed)`
   - `r_0 = r_half(cat/dog)`
3. Measure the ambiguous-patch fraction (CLIP tiles) and the fraction of whole images that turn into a cat or a non-dog.

The prediction from Sections 2.3 and 4.1: onsets ≈ 0.3–0.4 × `r_half(breed)` give breed mixtures with no cat leakage. Onsets near `r_half(cat/dog)` produce cat–dog chimeras.

**Commands:**

```bash
python archive/sd_patch_mixture/sd_critical_windows.py --protocol A --n_src 16 --reps 2            # DDIM (ODE)
python archive/sd_patch_mixture/sd_critical_windows.py --protocol A --n_src 16 --reps 2 --eta 1.0  # SDE comparison (prediction 3)
python archive/sd_patch_mixture/sd_critical_windows.py --protocol B --n_src 16
python archive/sd_patch_mixture/analyze_windows.py sd_out/windows_A.csv sd_out/windows_B.csv
```

Run the `--eta 1.0` pass with a different `--out` directory: rows record `eta`, but the analysis does not split by it yet.

`analyze_windows.py` prints, for each leaf, reverse prompt and level: the clean retention, the large-`r` plateau and `r_half`. For Protocol B it prints every `r_commit` and the merge tree. It was checked on synthetic CSVs generated from the toy, where it recovers the expected merge order.

**Cost estimate:**

- Protocol A: 4 leaves × 16 sources × (1 + 16 levels × 3 reverse prompts × 2 draws) ≈ 6.2k partial trajectories, about 25 steps on average.
- Protocol B: 12 ordered pairs × 16 seeds × 16 switch points ≈ 3.1k.
- Together roughly 1–2 h on one A100 at batch 8, or several hours on a Colab T4. Halve `--n_src` for a first pass.

**Things to check before trusting the curves:**

- **Breed labels.** Zero-shot CLIP on labrador vs poodle may be noisy. Check its accuracy on the clean source images. Cross-check with an ImageNet classifier, which has "Labrador retriever" (class 208) and standard/miniature/toy poodle (265–267).
- **Prompt priors.** The unconditional plateau for "labrador" will be near 0 (labradors are rare in LAION), not 1/4. That is why the analysis uses the observed plateau rather than a fixed chance level.
- **Patch vs global.** These windows are global (whole-image CLIP). The per-patch version of Protocol A would classify 128 px tiles, testing whether different regions commit at different times, as Kamb & Ganguli's locality would suggest.

---

## References

- Z. Chen. *On the Interpolation Effect of Score Smoothing in Diffusion Models.* ICLR 2026, arXiv:2502.19499. Code: `google-score-smoothing/` (submodule).
- M. Li, S. Chen. Critical windows: non-asymptotic theory for feature emergence in diffusion models (2024); follow-up (2025).
- M. Kamb, S. Ganguli. Locality and equivariance → patch mosaics (2024).
- S. K. Aithal, P. Maini, Z. Lipton, J. Z. Kolter. *Understanding Hallucinations in Diffusion Models through Mode Interpolation.* NeurIPS 2024.
- M. Skreta et al. *The Superposition of Diffusion Models Using the Itô Density Estimator.* ICLR 2025.
