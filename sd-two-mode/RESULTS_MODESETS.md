# Score smoothing: levels and windows, mode distance, and k > 2

Three follow-ups to `RESULTS_SMOOTHING.md`, using the same model and the same rules. Each mode is SD v1.5 conditioned on "a photo of a X" at guidance scale 1. Mode weights are the model's own posterior, starting at 1/k. There is no negative prompt, reward or extra guidance.

## Main findings

1. **Switching smoothing off again is what keeps images realistic.** On cat/dog, full smoothing (τ=∞) kept on to the end lowers realistic images from 91% to 71%. Switched off at t=600, it keeps 89%, and 48% of images still become visibly different.
2. **Modes that are further apart are damaged far more by constant smoothing.** Realistic images fall by 20 points for cat/dog, 31 for cat/tiger, 52 for cat/car and 64 for cat/lamp. Switching off at t=600 recovers most of this.
3. **More modes also means more damage, and more switching.** At τ=∞ kept on, realistic images fall to 46–52% (k=3, 4, all animals) and 20–33% (with objects). Switched off at t=600, clean switches to another mode rise from 18% (k=2) to 33–39% (k=4).
4. **The new images are mostly alternative samples of the same modes, not new kinds of content.** True combinations, such as a cat–dog hybrid or a cat beside a lantern, are at most about 3% of samples in every condition audited.

## Setup

| | |
|---|---|
| Smoothing | w = softmax((log γ − log λ)/τ + log λ). τ=1 is none, τ=∞ is an equal blend of the modes. |
| Window | on from t=999, then back to the exact score at t_off ("never off" means t_off = 0) |
| Sampler | 250 DDPM steps. Unsmoothed and smoothed runs share starting noise, later noise and GPU process. |
| Samples | cat/dog: 8 seeds × 32 = 256 per condition. All other sets: 4 × 32 = 128. |
| Numerical control | τ=1 rerun for seed 0 of every set: identical to the unsmoothed run, so every difference comes from smoothing |
| "Training data" | 1,024 single-caption samples per mode |

The shared-process design fixes a problem in the first grid, where separate GPU containers could give slightly different results for the same seed.

### How images were scored

- **Realistic:** a vision-language model (Qwen3-VL-8B) answers five yes/no questions about whether the subject is well formed. The cutoff was set on the earlier blind ratings, before any new result was seen.
- **Visibly different (changed):** DINOv2 similarity to the paired unsmoothed image below 0.7.
- **New and realistic:** both of the above. "New" here means different from what the same noise gives without smoothing. It does not mean far from the training data.
- **Clean switch:** the model's own posterior ends in another mode, the image is realistic, and the judge sees the new concept.
- **Far from training:** distance to the nearest training image above the unsmoothed 95th percentile.

**A second blind audit (148 images, one rater: Claude) tested these scores:**

| Check | Result |
|---|---|
| Realistic score vs my ratings, 72 random images | AUC 0.89, 82% agreement |
| Realistic, no smoothing (me / judge) | 88% / 88% |
| Realistic, τ=∞ off at 600 (me / judge) | 63% / 71% |
| Realistic, τ=∞ never off (me / judge) | 33% / 29% |
| Judge's "combines two concepts" flag, smoothed images | only 9 of 48 correct |

The realistic score held up. The combination flag did not, so it is not used for any conclusion. It is in `summary.json` for the record, along with the "creative" rate built on it.

## Experiment 1: smoothing level and window (cat/dog)

`results/sets/exp1_levels_and_windows.png`, images in `exp1_images.jpg`

| Condition | realistic | visibly different | new and realistic | clean switch | far from training and realistic | KID |
|---|---|---|---|---|---|---|
| no smoothing | 91% | – | – | – | 3.5% | 11 |
| τ=4, never off | 86% | 37% | 29% | 13% | 7.4% | 12 |
| τ=8, never off | 81% | 55% | 43% | 16% | 5.9% | 28 |
| τ=16, never off | 75% | 65% | 45% | 16% | 6.6% | 68 |
| τ=32, never off | 71% | 72% | 49% | 16% | 6.6% | 89 |
| τ=∞, never off | 71% | 79% | 54% | 15% | 7.0% | 107 |
| τ=∞, off at 400 | 82% | 66% | 52% | **22%** | 4.7% | 49 |
| **τ=∞, off at 600** | **89%** | 48% | 41% | 18% | 5.5% | **16** |
| τ=∞, off at 800 | 89% | 20% | 16% | 6% | 2.7% | 14 |

- **The switch-off time matters more than the level.** With t_off=600, every level from τ=4 to ∞ gives 88–89% realistic images. Never switched off, the level decides how much breaks.
- **For the same amount of change, a window gives better images.** τ=∞ off at 400 changes as many images as τ=16 never off (66% vs 65%) with 82% realistic instead of 75%.
- **t ≈ 600 is where the trade-off turns, which matches when the mode settles.** An unsmoothed run settles on cat or dog at a median of t=619. Released before most runs settle, the model can still commit to one mode. Released later, it has to repair a blend.
- **Novelty relative to the training data barely moves.** Realistic images far from training go from 3.5% to at most 7%. The change is small, and significant only for some levels that are never switched off (τ=4, 32, ∞). Among the other sets, cat/car shows the clearest gain (1% → 9% off at 600).
- **With a window, the set of images stays close to the training distribution** (KID 16 vs 11 unsmoothed, against 107 when never off).

## Experiment 2: close vs far modes

`results/sets/exp2_distance.png`, images in `exp2_images.jpg`

Distance is measured by the model itself: the further apart two modes are, the earlier in denoising a run settles on one of them. Tiger was chosen as a close mode, but this puts it between dog and the objects.

| Pair | settles at t (median) | realistic: none | τ=8, never off | τ=∞, never off | τ=∞, off at 600 | new and realistic (off at 600 / never off) |
|---|---|---|---|---|---|---|
| cat / dog | 619 | 91% | 81% | 71% | 89% | 41% / 54% |
| cat / tiger | 691 | 95% | 74% | 63% | 81% | 32% / 47% |
| cat / lamp | 727 | 87% | 63% | 23% | 73% | 56% / 19% |
| cat / car | 759 | 80% | 66% | 27% | 73% | 58% / 26% |

- **Close modes tolerate blending and far modes do not.** Cat and dog share body plan, pose and background, so half of each is still roughly an animal. Half cat and half lamp is usually neither.
- **So the best strategy depends on distance.** For close pairs, constant smoothing still gives the most new realistic images. For far pairs, the window gives two to three times as many.
- **Far pairs may need an earlier switch-off.** They settle before t=600, and the window at 600 still costs 6 points (car, not significant) and 14 points (lamp). Switch-off at 700–800 was not tested.
- **Switches between far modes can be striking.** The same layout turns from a lamp on a brick wall into a cat in front of it.

## Experiment 3: k = 3 and k = 4

`results/sets/exp3_more_modes.png`, images in `exp3_images.jpg`

Two families separate the number of modes from how far apart they are.

| Modes | k | realistic: none | τ=∞, never off | τ=∞, off at 600 | clean switch, off at 600 |
|---|---|---|---|---|---|
| cat, dog | 2 | 91% | 71% | 89% | 18% |
| + tiger | 3 | 95% | 52% | 82% | 34% |
| + tiger, rabbit | 4 | 89% | 46% | 80% | 39% |
| + lamp | 3 | 87% | 33% | 75% | 31% |
| + lamp, car | 4 | 82% | 20% | 69% | 33% |

- **Damage grows with k and with distance,** and the two add up: four modes with objects keep only 20% realistic images under constant smoothing.
- **The window still works for every k,** at a cost of 9–13 points for k > 2 against 2 for cat/dog.
- **More modes give more clean switches,** as expected when there are more places to go. Never switching off removes this gain, because most images no longer commit to any mode.
- **Smoothing favors the dog mode.** In all five sets that contain dog, dogs gain share when smoothing is switched off at 600: by 7 points for cat/dog (47% → 54%, p=0.01) and by 10–12 points for k > 2 (p=0.02–0.07). With objects, the loss falls on lamp (29% → 17%, p=0.01) or car (30% → 16%, p=0.003). These p-values are not corrected for testing several sets. One plausible reason is that dog is the most central mode: in DINOv2 space it is closer to lamp, car, tiger and rabbit than cat is. This was not tested directly.

**This matters for the model:** smoothing does not preserve the mode proportions λ.

## True combinations

`results/sets/true_combinations.jpg` shows every combination the blind audit confirmed in smoothed images, above its unsmoothed pair.

- **They are rare.** Correcting the judge's flag rate by the audit gives about 2.6% for cat/dog (τ=∞, never off) and 1.6–1.8% for cat/lamp and the four-mode set (off at 600).
- **Smoothing did not create all of them.** Three of the four cat–dog hybrids (#85, #140, #148) already look hybrid in the unsmoothed image.
- **The clearest new ones are scenes, not chimeras:** a lantern appears beside a cat, or a dog stands under a chandelier.

## Limits

- **The realism judge is lenient.** Some images it accepts have odd faces. Its rates agree with mine on average, but the audit has only 24 random images per condition.
- **One rater, no human ratings.**
- **Far from training is measured against 1,024 SD samples per mode,** not SD's real training set. `RESULTS_MEMORIZATION.md` repeats the main conditions with a known training set.
- **128 samples per condition outside cat/dog** gives intervals of about ±8 points.
- **Four pairs** are enough to show a trend with distance, not to fit one.
- **Cat and tiger together cannot be counted,** because the judge also calls tigers cats.

## Cost

About $23.50 on Modal (project total $67.41): about $19 for sampling and references, and the rest for judging and setup. Compiling the UNet made sampling 1.4× faster.

## Reproduce

```bash
scripts/m run modal_sets.py --run smoke
scripts/m run modal_sets.py --run refs
scripts/m run modal_sets.py --run validate
scripts/m run --detach modal_sets.py --run all --spawn      # 36 jobs; resumes
scripts/m run --detach modal_sets.py --run judge --spawn
for s in cat-dog cat-tiger cat-car cat-lamp cat-dog-tiger cat-dog-lamp cat-dog-tiger-rabbit cat-dog-lamp-car; do
  scripts/m volume get kmode-outputs sets/$s results/sets/sets/; scripts/m volume get kmode-outputs judge/$s results/sets/judge/; done
for s in refs old audit.pt; do scripts/m volume get kmode-outputs judge/$s results/sets/judge/; done
PYTHONPATH=. python eval/sets_analyze.py > results/sets/tables.txt
PYTHONPATH=. python eval/sets_audit.py make                  # blind sheets; write ratings.json; then: score
PYTHONPATH=. python eval/sets_plots.py
```
