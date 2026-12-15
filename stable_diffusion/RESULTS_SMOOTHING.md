# Score smoothing and creativity in a two-mode (cat/dog) Stable Diffusion model

**Question.** In the two-mode model, does smoothing the score make samples more creative? Creative here means in-distribution but not in the training data. Smoothing was switched on at a time t_on in the reverse process and kept on to t=0. We tested 10 switch-on times × 6 smoothing levels, with 256 paired samples per cell. Sampling was strictly unconditional:
- no extra prompt;
- no negative prompt;
- no guidance scale above 1;
- no reward or classifier steering.

## How the two modes were defined (caption fallback)

**The prompt-free route came first, as requested.** Each mode was to be unconditional SD restricted by a noisy cat/dog/other classifier. It failed its data gate:
- A 2,048-sample unconditional pilot contained only 3 cats and 13 dogs by CLIP labels (15 and 26 by argmax).
- The plan needed at least 800 of each, and reaching that would take about 530k unconditional samples (~$75).

Under the fallback rule we used captions instead. The construction was identical to R1–R6:

| | |
|---|---|
| Cat mode | ε_θ(z_t, t, "a photo of a cat") |
| Dog mode | ε_θ(z_t, t, "a photo of a dog") |
| Guidance | scale 1 (the plain conditional score), no negative prompt, no null branch |
| Mode weights | Bayes posterior from Prop. 3 tracking, starting at λ = ½/½ |

**How the captions shape the modes:**
- **Each mode is SD's caption-conditional distribution,** not "every cat SD can draw unconditionally". "A photo of" biases both modes toward photographic, centered pet portraits, so drawings, cartoons and animals in wide scenes are under-represented.
- **The captions are imperfect mode definitions (V6).** 4.3% of cat-caption and 9.4% of dog-caption samples are not cats or dogs. Measured by the CLIP labels used here, R1 itself has 20% "off-mode" samples. So part of every off-mode rate below comes from the captions, not from smoothing.
- **"Training data" means R1:** 2 × 2,048 samples drawn from each caption mode. Novelty is measured against this set.

## The smoothing operator

The mode-boundary smoothing, applied from t_on to 0, is:

w = softmax((log γ − log λ)/τ + log λ)

- **γ** is the two-mode model's own mode posterior.
- **The component scores are unchanged.** Only the sharp switching term Σ_j ε_j ∇γ_jᵀ in the score Jacobian is divided by τ.

| Level | Meaning |
|---|---|
| τ=1 | no smoothing (exact identity) |
| τ=2, 8, 32 | constant temperatures |
| τ=∞ | fixed ½/½ blend of the two mode scores |
| τ_t = 7·SNR_t, 14·SNR_t | noise-scaled, Chen-matched: the soft boundary keeps a fixed width in data space. 7 and 14 were calibrated from SD's measured mode log-odds of about 27·SNR_t. |

- **Paired design:** each smoothed sample shares its starting noise z_T, its path before t_on and its later noise with an unsmoothed "trunk" sample.
- **Sampler:** 250 DDPM steps.
- **Seeds:** 8 seeds × 32 samples.

## 1. Analytic anchor (local, exact scores): `results/smoothing/gmm/`

The anchor reproduces Chen's two-training-point setting: two near-point modes at ±1, plus a broad "other" class that is never sampled. It was run in 1, 2 and 16,384 dimensions; 16,384 is the size of an SD latent.

| (1-D, t_on irrelevant) | between modes | spread std | collapsed to midpoint | KL(uniform‖samples) |
|---|---|---|---|---|
| no smoothing | 0% | 1.00 (all at ±1) | 0% | 3.61 |
| constant τ = 2 / 8 / 32 | 0 / 0 / 7% | ≈ 0.97 | 0% | ≥ 2.2 |
| τ = ∞ | 100% | 0.00 | 100% | 4.24 |
| noise-scaled κ = 0.5 | 100% | 0.45 | 8% | **1.07** |
| noise-scaled κ = 1 | 100% | 0.08 | 79% | 3.29 |

- **Only noise-scaled smoothing of the right width interpolates.** κ=0.5 is the one setting that fills the segment between the modes.
- **Constant τ changes little.** It flips which mode a sample lands in, up to 38% at τ=32, but leaves the samples memorized at the modes.
- **τ=∞ and κ=1 collapse.** They pull samples onto the midpoint, the mixture mean.
- **In 16,384-D, the mode choice is made early and the landing spot is not.**
  - **Mode choice:** the median trajectory settles at t ≈ 900, and smoothing flips modes only when t_on ≥ 800.
  - **Landing spot:** κ=0.5 still pulls every sample between the modes even from t_on=100.
  - **Shape of the spread:** early switch-on spreads samples along the segment (60% of bins covered at t_on ≥ 700). Late switch-on leaves two interior clusters (20% coverage at t_on ≤ 200).

## 2. Stable Diffusion grid: `results/smoothing/`

### Timing dominates: smoothing only acts before the content is settled

We counted a sample as "changed" when its CLIP image cosine to its unsmoothed pair fell below 0.9.

| t_on | τ=2 | τ=8 | τ=32 | τ=∞ | 7·SNR | 14·SNR |
|---|---|---|---|---|---|---|
| 999 | 15% | 37% | 48% | 54% | 2% | 7% |
| 700 | 4% | 18% | 33% | 40% | 2% | 6% |
| 500 | 0% | 1% | 3% | 6% | 0% | 1% |
| ≤ 300 | 0% | 0% | 0% | 0% | 0% | 0% |

- **Content is fixed by mid-denoising.** The median trajectory's own mode posterior settles (> 0.99) at t = 643. Smoothing switched on at t ≤ 300 does nothing visible at any level: the 10th-percentile cosine to the pair is ≥ 0.98.
- **Mode flips follow the same pattern** (`metrics_vs_t_on.png`, bottom right): 38% at τ=∞ when t_on ≥ 900, 12% at t_on=500, 2% at t_on=300 and 0% at t_on ≤ 200.
- **Within the active window, the effect grows with τ.**
- **Unlike the analytic case, late smoothing does not pull samples between the modes.** The two caption-conditional scores nearly agree at low noise, so blending them then changes nothing.
- **The noise-scaled levels are nearly inert in SD.** At high noise SNR_t is tiny, so τ_t ≈ 1 exactly where smoothing could act. By the time τ_t is large, the content has already settled.

### Automatic metrics: between-mode rises, but so does off-mode

Each entry is a fraction of 256 samples with a 95% bootstrap CI.

| Cell (t_on, level) | between modes (CLIP axis) | "creative" (novel ∧ realistic ∧ cat/dog-like) | off-mode | mode flip | KID vs R1 (×10³) |
|---|---|---|---|---|---|
| no smoothing | 0.059 | 0.066 [0.039, 0.098] | 0.109 | – | 21 ± 9 |
| 999, τ=2 | 0.059 | 0.070 [0.039, 0.102] | 0.129 | 0.082 | 15 ± 7 |
| 999, τ=8 | 0.137 | 0.137 [0.094, 0.180] | 0.281 | 0.203 | 38 ± 10 |
| 999, τ=32 | 0.215 | 0.203 [0.152, 0.254] | 0.375 | 0.305 | 114 ± 17 |
| 999, τ=∞ | 0.223 | 0.223 [0.172, 0.277] | 0.395 | 0.379 | 137 ± 19 |
| 800, τ=∞ | 0.238 | 0.242 [0.191, 0.297] | 0.371 | 0.367 | 132 ± 18 |
| 700, τ=∞ | 0.207 | 0.191 [0.145, 0.242] | 0.371 | 0.320 | 122 ± 17 |
| 500, τ=∞ | 0.113 | 0.109 [0.070, 0.148] | 0.230 | 0.125 | 42 ± 10 |
| 300, τ=∞ | 0.078 | 0.090 [0.059, 0.125] | 0.168 | 0.023 | 17 ± 7 |
| 999, 14·SNR | 0.102 | 0.094 [0.059, 0.133] | 0.211 | 0.098 | 19 ± 7 |

**Scale for the KID column:** R1 split in half gives 1.5, and R1 cats vs R1 dogs gives 987.

- **The automatic "creative" rate triples**, from 6.6% to 20–24%, for τ ≥ 32 switched on at t_on ≥ 800. Nearly all of the increase comes from the between-mode criterion.
- **Distance to the nearest training sample does not rise.** Nearest-neighbour novelty stays at 0.4–3%.
- **The same cells raise off-mode from 11% to 37–40% and KID vs R1 sixfold.**
- **The denoising-loss realism score barely moves** (≥ 91% "realistic" in every cell), even though the paired increase in loss is significant. The audit below shows that this metric fails to flag degraded images.

### Blind visual audit: `results/smoothing/audit/`

**Why an audit was needed.** Decoding the samples (`eval/smoothing_inspect.py`, `results/smoothing/inspect/`) showed that the automatic labels mislead in both directions:
- **Real chimeras are counted off-mode.** For example, an orange cat whose face became a dog's snout and tongue gets p(cat) + p(dog) < 0.5 from CLIP.
- **"Newly creative" samples are often not new.** Many are almost identical to their unsmoothed pair and only crossed a CLIP threshold.

**Hybrid CLIP prompts were rejected as a fix.** We tried adding hybrid prompts such as "a photo of a cat-dog hybrid" (`eval/smoothing_hybrid.py`), but they failed validation: they label 35% of plain R1 cats and dogs as "hybrid".

**Audit protocol** (`eval/smoothing_audit.py`, fixed before rating):
- **Sample:** 20 random changed samples per cell, plus 20 random unsmoothed controls.
- **Blinding:** all shuffled and rated with the condition hidden; the key was opened only after `ratings.json` was written.
- **Rater:** one rater (Claude). The codes were clear cat, clear dog, cat–dog hybrid, other animal, other content (person or scene), or degraded (incoherent texture or melted subject).

| Cell | changed | rated | cat | dog | **hybrid** | other animal | other content | **degraded** |
|---|---|---|---|---|---|---|---|---|
| unsmoothed control | – | 20 | 9 | 10 | 0 | 0 | 1 | 0 |
| 999, τ=2 | 15% | 20 | 9 | 6 | 0 | 0 | 1 | 4 |
| 999, τ=8 | 37% | 20 | 6 | 4 | 1 | 2 | 1 | 6 |
| 999, τ=32 | 48% | 20 | 6 | 3 | 0 | 4 | 1 | 6 |
| 999, τ=∞ | 54% | 20 | 5 | 2 | 1 | 3 | 3 | 6 |
| 700, τ=∞ | 40% | 20 | 4 | 3 | 2 | 0 | 1 | 10 |
| 999, 14·SNR | 7% | 17 | 3 | 4 | 1 | 2 | 2 | 5 |

**What the audit shows:**
- **Hybrids are rare.** Genuine cat–dog hybrids are 5 of 117 changed samples (4%), which is at most about 2–4% of all samples in a cell. Two examples: a tabby-furred animal with a French-bulldog face, and a cat with a dog's nose.
- **Degradation dominates.** About 20–50% of changed samples (30% across all cells) are incoherent. Others are non-cat/dog animals or scenes, sometimes with a person appearing.
- **The remaining changed samples are ordinary cats and dogs,** often of the other mode (flips). They are different images, but no farther from R1 than the baseline.
- **Caveats:** 20 per cell gives wide intervals (± ~20 points), and there was a single rater. The control row (19/20 clear cats or dogs, none degraded) shows the rater was not simply calling everything degraded.

## Conclusions

1. **When matters more than how much.** Mode-boundary smoothing affects SD's output only if it is on before the content settles, here t ≳ 500 (median settle t = 643). From t_on ≤ 300 it has no visible effect at any strength. In the high-dimensional analytic model, mode choice is likewise fixed early (t ≈ 900).
2. **Within that window, stronger smoothing moves more samples off their trajectory.** The paired change rate rises monotonically from τ=2 to τ=∞. The Chen-matched noise-scaled levels are nearly inert in SD, because they are ≈ 1 exactly where smoothing could act.
3. **In this model, smoothing mostly yields leaving the distribution, not creativity.** CLIP's between-mode rate rises to about 22%, but the paired images show that most smoothed-away samples are degraded, off-mode, or ordinary samples of the other mode. Genuine in-distribution cat–dog hybrids occur at only a few percent.
4. **The analytic interpolation result does not transfer.** In the Gaussian anchor, κ=0.5 noise-scaled smoothing fills the segment between the training points, as Chen predicts, because a straight line between two point modes is a sensible place for samples. In SD's latent space, a blend of the two caption-conditional scores is not the score of anything on the image manifold. When the blend acts early it produces incoherent images, and when it acts late it does nothing.
5. **Measurement lessons.**
   - CLIP zero-shot labels misfile chimeras as "other".
   - Hybrid prompts over-fire.
   - A null-prompt denoising loss is too weak a realism test.
   - KID vs R1 and paired visual inspection were the informative measures.
   - A stronger study would need human ratings, or a better-validated hybrid and realism measure.

## Cost

| Item | Cost |
|---|---|
| Smoothing phase total (billed) | about $20 (environment total $42.51) |
| Of which: branch grid | about $16 (96 jobs × ~140 s on H100 at $4.29/h) |
| Of which: prompt-free pilot, smoke, reference scoring and trunks | the remaining ~$4 |
| Gaussian anchor, analysis and audit (local) | $0 |

## Reproduce

```bash
scripts/m run modal_app.py --run s_ref
scripts/m run modal_app.py --run s_trunk --mode caption
scripts/m run --detach modal_app.py --run s_branch --mode caption --spawn   # 96 jobs; resumes, skips finished files
scripts/m volume get kmode-outputs smooth_caption results/smoothing/sd/
scripts/m volume get kmode-outputs smooth_ref results/smoothing/sd/
scripts/m volume get kmode-outputs smooth_smoke_caption/smoke.pt results/smoothing/sd/smoke.pt
PYTHONPATH=. python experiments/smoothing_gmm.py          # analytic anchor (d16384 takes ~45 min)
PYTHONPATH=. python eval/smoothing_analyze.py             # summary.json, plots, image grids, per-sample flags
PYTHONPATH=. python eval/smoothing_inspect.py             # decoded flagged pairs (CPU VAE)
PYTHONPATH=. python eval/smoothing_hybrid.py              # hybrid-prompt check (rejected metric)
PYTHONPATH=. python eval/smoothing_audit.py make          # blind sheets; then write ratings.json
PYTHONPATH=. python eval/smoothing_audit.py score
```

The local decoding and analysis scripts also need `diffusers` and `transformers` in the venv.
