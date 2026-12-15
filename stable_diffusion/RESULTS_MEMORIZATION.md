# Do samples land on training points, with and without score smoothing?

## Answer

- **If the model has memorized its training set, sampling without smoothing lands on a training photo 95% of the time.** Changing the late noise (from t=600) does not change which photo: it is chosen before then.
- **Smoothing between cat and dog mostly changes which photo is copied, not whether one is copied.** τ=8 still lands 95% of the time. Full smoothing switched off at t=600 lands 83% of the time, but on a different photo in 52% of samples.
- **Landing stops only when smoothing is never switched off (3%), and then 96% of images are broken.**
- **If the model has not memorized, there is nothing to escape from.** It lands 0% of the time with or without smoothing.
- **No condition produced convincing new images from the memorizing model.** The few realistic-scoring images that are not copies look like faded mixes of training photos, and the unsmoothed model makes them too.

## Why a new experiment was needed

In the earlier experiments the "training data" were images sampled from Stable Diffusion (SD), which it was never trained on. As a check, those images were split into two random halves: unsmoothed outputs were nearest to the first half 48% of the time, a coin flip. They cannot show whether outputs return to training points. Here the training set is known.

## Design

| | |
|---|---|
| Photos | Oxford-IIIT Pet, 7,349 photos, 512 px center crops |
| Memorizing model | SD v1.5 UNet fine-tuned on 16 cats + 16 dogs, 2,000 steps, batch 16, learning rate 1e-5, no augmentation |
| Non-memorizing model | same, on 512 cats + 512 dogs, also 2,000 steps |
| Baseline | original SD: the cat/dog samples of `RESULTS_MODESETS.md` |
| Sampler | as before: "a photo of a cat" / "a photo of a dog", guidance scale 1, λ=½, 250 DDPM steps |
| Samples | 256 per condition, same starting and later noise across conditions, one GPU process per seed; the τ=1 control was identical to the unsmoothed run |
| Check before sampling | at least 50% of 64 plain samples had to land on a training photo. Result: 48% at 1,000 steps, 78% at 2,000. |

**Landed** means a similarity of at least 0.50 to the nearest training photo under SSCD, a copy-detection network.
- **False matches:** the cutoff at which 1% of unseen photos match is 0.29 for the small set and 0.50 for the large one. The plan was to use each set's own cutoff. I used 0.50 for both, before sampling, so the models are comparable.
- **The conclusions hold at 0.29 too:** 96% / 97% / 88% / 12% for no smoothing / τ=8 / off at 600 / never off.

**Realistic** is the judge score from `RESULTS_MODESETS.md`. It accepts 100% of the real training photos.

## Results: memorizing model (16 + 16 photos)

`results/memo/outcomes.png`, images in `images_n16.jpg` (samples fixed in advance)

| Condition | landed on a training photo | same photo as unsmoothed | another photo, same animal | another photo, other animal | not a copy, realistic | not a copy, broken |
|---|---|---|---|---|---|---|
| no smoothing | **95%** [93, 98] | 95% | – | – | 4% | 1% |
| no smoothing, fresh noise from 600 | 96% [93, 98] | 96% | 0% | 0% | 4% | 1% |
| τ=8, never off | 95% [91, 97] | 63% | 5% | 27% | 4% | 2% |
| τ=∞, off at 600 | **83%** [78, 88] | 32% | 11% | 41% | 7% | 9% |
| τ=∞, never off | **3%** [1, 5] | 2% | 0% | 1% | 1% | 96% |

Brackets are 95% intervals. Landing compared with no smoothing: τ=8 p=0.8, off at 600 p=2×10⁻⁶, never off p≈10⁻⁷¹ (paired tests).

- **Landings are near-exact copies.** The median similarity without smoothing is 0.94; a training photo passed through SD's autoencoder scores at least 0.96.
- **Photos are not hit equally.** Unsmoothed samples land on 15 of the 32 photos. Smoothing narrows this to 14 (τ=8) and 10 (off at 600), so it concentrates samples on fewer photos rather than spreading them out.
- **"Not a copy, realistic" is not evidence of creativity.** `not_copies_n16.jpg` shows every such image above its nearest training photo. They look like faded or mixed versions of training photos. The judge scores subject shape, not washed-out color.

## Results: non-memorizing models

| Model | Condition | landed | nearest photo is a training photo (50% = no pull) | realistic |
|---|---|---|---|---|
| 512 + 512 photos | no smoothing | 0% | 50% | 88% |
| | fresh noise from 600 | 0% | 49% | 91% |
| | τ=8, never off | 0% | 59% | 76% |
| | τ=∞, off at 600 | 0% | 57% | 80% |
| | τ=∞, never off | 0% | 59% | 66% |
| original SD, same photos | no smoothing | 0% | 55% | 91% |
| | τ=∞, off at 600 | 0% | 52% | 89% |

Zero of 256 means a true rate below about 1.5%. The second column compares the training photos with equally many unseen ones. Its values range over 48–59% even for original SD, which never trained on these photos as a set, so the 57–59% here is not evidence of a pull.

## Pilot with the exact score (local, $0)

1,024 known SD latents, each treated as its own mode, with the exact score instead of a network; 64 samples per condition.

| Smoothing between training points | lands on a training point | same point as unsmoothed | distinct points |
|---|---|---|---|
| none | 100% | – | 60 |
| τ=8 / 32 / 128, never off | 100% | 5% / 0% / 0% | 33 / 13 / 7 |
| τ=∞, off at 600 | 100% | 0% | 9 |
| τ=∞, never off | 0% (the average of all points) | 0% | – |
| τ = max(1, c·SNR), c = 100 / 300 | 100% | 100% / 73% | 60 / 60 |
| τ = max(1, c·SNR), c = 1000 / 3000 | 0% (near the average) | 0% | – |

The fine-tuned network behaves as this predicts: finite or temporary smoothing redirects samples to fewer training points, and only permanent smoothing stops them landing, on an average that is not a real image.

## What this means for the earlier results

In `RESULTS_MODESETS.md`, switching smoothing off at t=600 gave new, realistic images from original SD. This experiment shows where that novelty comes from: **the model's own ability to generalize, not the smoothing.** Smoothing sends a sample to a different destination. In a model that generalizes, that is another new image. In one that memorizes, it is another training photo.

## Limits

- **Smoothing acted between cat and dog, not between individual photos.** Each caption's own score, which holds the memorized photos, was left untouched. Smoothing between photos in a real network is untested.
- **Two training-set sizes and one fine-tuning run each.** Sizes between 16 and 512, where memorization sets in, were not tested.
- **SSCD detects copies of whole images.** It can miss copied parts.
- **Faded mixes were judged by eye,** by one rater (Claude).

## Cost

$6.00 on Modal (project total $73.41, cap $125).

## Reproduce

```bash
scripts/m run modal_memo.py::memo --run fetch
scripts/m run modal_memo.py::memo --run embed
scripts/m run modal_memo.py::memo --run train --n 16
scripts/m run modal_memo.py::memo --run train --n 512 --steps 2000
scripts/m run modal_memo.py::memo --run sample --n 16        # then --n 512
scripts/m run modal_memo.py::memo --run score
scripts/m run modal_sets.py::main --run judge-memo
for t in n16 n512; do scripts/m volume get kmode-outputs memo/$t results/memo/; scripts/m volume get kmode-outputs judge/memo/$t results/memo/judge/; done
for t in n0 n16 n512; do scripts/m volume get kmode-outputs memo/feat/$t results/memo/feat/; done
for f in train16_photos.pt train512_photos.pt; do scripts/m volume get kmode-outputs judge/memo/$f results/memo/judge/; done
scripts/m volume get kmode-outputs memo/emb.pt results/memo/
PYTHONPATH=. python experiments/memo_exact_score.py          # pilot
PYTHONPATH=. python eval/memo_analyze.py
PYTHONPATH=. python eval/memo_plots.py
```
