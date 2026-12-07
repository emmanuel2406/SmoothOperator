# FashionMNIST k-class diffusion and the smoothing onset t0

This is the middle ground between the Gaussian toys (`experiments/pl_gmm_particles.py`) and Stable Diffusion (`experiments/sd_patch_mixture.py`). The data are k ≥ 2 FashionMNIST classes chosen by name. The coarse groups are the classes, and the fine modes are the individual training images. There is no text prompt and no CLIP: either the model is unconditional over the union of the classes (the default), or it uses a learned class-index embedding (`--cond label`). Sampling is the deterministic probability-flow ODE.

Convention (same as `EXPERIMENTS.md` §1.1): `x_t = x_0 + sqrt(t) z`, `dx/dt = -1/2 s_t(x)`, `s_t = (D_t(x) - x)/t`, and `r(t) = sqrt(t) = σ`.

## What is here

| File | Role |
|---|---|
| `data.py` | Downloads the 4 raw `.gz` files with numpy (no torchvision) to `$_NS/.cache/datasets/fashion_mnist`. Parses `--classes` case-insensitively. Filters train and test, remaps labels to 0..k-1, scales to [-1, 1] and pads to 32×32. |
| `model.py` | UNet with EDM preconditioning (`ch=(64,128,128)`, 1 res block per level, attention at 8×8, **4.45M params**). Exposes `model.denoiser(x, t, label=None, cfg=1)`, `model.score(x, t, ...)` and `sample_ode(denoise_fn, n, steps, seed, sigmas=None, x_init=None)` (Heun/Euler, seeded, no noise injection). |
| `esf.py` | **Empirical score function** over the training images, **Chen's S-PL** smoothing per gap, the switched score `s^(t0)`, and the exact class posterior. |
| `onset.py` | **Onset sweep.** Finds `t0* = argmax I(t0)` subject to `L_coarse(t0) ≤ ε` (proposal §3, §4.1–4.2), and measures the exact-ESF critical windows. |
| `train.py` | Trains the UNet (EMA 0.999, AdamW, bf16 on GPU), saves grids during training, then trains the classifier and reports the mode histogram. |
| `sample.py` | Deterministic sampling from a run, plus the mode histogram vs. the training proportions. |
| `classifier.py` | A tiny k-way CNN (about 5 s on CPU per epoch, test accuracy 0.96–0.99 on the pairs tried). |
| `store.py` | Read/write layer for the **Modal Volume**: weights live there, not on the cluster. |

### The switched score (proposal §3)

```
s^(t0)_t = s^emp_t (exact ESF)      for t > t0
         = s~_t   (smoothed)        for t ≤ t0
```

- **Exact ESF**: `D_t(x) = Σ_n softmax(-|x - y_n|²/2t) y_n` over all training images of the subset (`--n_ref` subsamples them per class).
- **S-PL** (`--smooth spl`, one cell per κ): Chen's construction applied per gap, as in the proposal §4.2.
  1. Take the two nearest training images `y1, y2`. Set `e = (y1 - y2)/2`, `h = |e|`, `u = <x - m, e>/h²` and `δ = κ sqrt(t)/h`.
  2. Then `D~ = λ y1 + (1-λ) y2` with `λ = (1 + clip(u/(1-δ), -1, 1))/2`. This is the exact single-image score within `κ sqrt(t)` of an image and a linear ramp across the gap. Where `δ ≥ 1` (the gap is not resolvable yet), the exact ESF is used.
  3. In 1D this reduces to `pl_gmm_particles.py::spl`. The ball-average form in `EXPERIMENTS.md` §1.2 would smooth each gap direction only by about `w/sqrt(1024)`, so the per-gap form is used for images.
- **Learned smoothing** (`--smooth net` or `net:<run_dir>`): the trained UNet is a regularised score (proposal §4.3). Use `train.py --n_per_class 100` (memorises) vs. the full data or `--wd` to get a less and a more regularised pair.
- `esf` is always run as the no-smoothing reference. It should memorise about 100% of the time.

### Metrics (proposal §4.1, adapted to images)

For each output:

- **coarse-degraded**: the classifier's verdict changed compared with a paired reference: it predicts another class, or it became unsure (max probability below `--conf_tol` = 0.8 where the reference was confident). The reference is the start image (`nd`) or the exact-ESF completion of the same trajectory (`switch`), so the classifier's own errors cancel and the exact ESF scores 0. This plays the role of the 1D "central gap / other group". `--coarse_ref label` restores the absolute version (always reported as `L_coarse_abs`).
- **group-degraded** (only with `--groups`): the classifier's verdict moved to another superclass, e.g. a shoe became a top. It is reported as `L_group`.
- **memorised**: not degraded, and `d(x, NN1) / |NN1 − NN2| < mem_tol`. The default `0.025` is the proposal's 0.05 on a gap of 2. Values 0.05 and 0.1 are also reported.
- **interpolated**: neither of the above.

`I(t0)` is the interpolated fraction and `L_coarse(t0)` is the degraded fraction. The CSV also has `returned_to_start`, the median ρ among interpolants (so you can tell whether interpolants only just clear the threshold), and the class histogram.

### Protocols

- `nd` (noise-then-denoise, proposal §4.1): start at a training image, noise it to `r0`, then run the PF-ODE with the smoother. The coarse label is the start's class. The same starts and noise are used in every cell. Averaged over starts, this is the exact-ESF prefix's marginal at the switch.
- `switch`: one shared exact-ESF trajectory from σ = 80 down through all onsets, then the smoother. The coarse label is `argmax P_emp(class | x_r0)`. It also includes "smooth throughout" (`r0 = 80`).
- **Windows** (always computed): `P_emp(start class | y0 + r z)` and `w_start`, giving `r_half_coarse` and `r_half_fine`. The hypothesis to test is `r_half_fine ≲ r0* ≪ r_half_coarse`. These are reported in `summary.json` together with the geometric half-gaps `h_fine` and `h_coarse`.

### Two-level test (`--groups`)

`onset.py --groups "Sneaker,Sandal|Shirt,Coat"` declares superclasses, giving three levels: training image < class < group. It adds:

- the window `r_half_group`, where `P_emp(start group | x_r)` falls halfway to chance;
- the group-mean half-gap `h_group`;
- the `L_group` column;
- a third panel in `onset_*.png`.

The prediction is `r_half_fine < r_half_coarse < r_half_group`. Smoothing that starts between the class and group windows should mix classes within a group (sneaker ↔ sandal) without crossing groups (shoe ↔ top).

## Run names

The format is `s<number of shoe classes>c<number of clothing classes>`, plus `_lbl` for `--cond label` runs. For example:

| Run | Classes |
|---|---|
| `s3` | Sandal, Sneaker, Ankle boot (first run, originally `sandal-sneaker-ankle_boot_none`) |
| `s2c2` | Sneaker, Sandal \| Shirt, Coat (two-level) |

Set the name with `RUN=<name>` in `run_fmnist.sh` or `--run <name>` in `train.py`.

### Example figures

`kappa_onset_grid.py --onset_dir <run>/onset_paired` writes one κ × onset figure per class (`nd`, starting from a training image). With `--protocol switch` it writes one unconditional figure: the noise seed that ends up farthest from the training set, which the title states. `--all_seeds` writes all 8.

Each tile shows:
- a red % in the top-left: pixel match to the nearest training image (100% = a copy);
- a cyan tag: that nearest image's class.

### Random initialisations (`memo_switch.py`, `memo_analyze.py`)

Question: under a smoothing timeline (κ, t₀), does a noise seed still memorise, and if so, the *same* training image as the exact score from that seed?

Each shard runs a block of noise seeds through these steps:
1. Run the exact ESF down to each onset, plus "throughout" (r₀ = 80).
2. Switch to S-PL at each κ, or to the UNet.
3. Compare every endpoint's nearest training image with the exact endpoint of the same seed.

Seeds are drawn one generator per seed, so a seed gives the same start in any shard and on any device. Run the shards in parallel on Modal:

```bash
for i in 0 1 2 3 4 5 6 7; do echo "python experiments/fmnist/memo_switch.py --run experiments/sd_out/fmnist/s2c2 --seed0 $((i*1024)) --n 1024"; done > runs/modal/memo_s2c2.txt
MODAL_ENVIRONMENT=Diffusion-Creativity MODAL_TIMEOUT_MIN=30 modal run .claude/skills/modal-gpu/modal_run.py --cmds-file runs/modal/memo_s2c2.txt
python experiments/fmnist/memo_analyze.py --run experiments/sd_out/fmnist/s2c2 --groups "Sneaker,Sandal|Shirt,Coat"
```

Each shard takes about 2 min on an A100. `memo_analyze.py` streams the shards from the volume and writes these files to `<run>/memo/`:
- `memo_summary.csv` and `memo_summary.json`;
- `memo_breakdown.png`: outcome fractions vs onset for each smoother;
- `memo_timeline.png`: endpoints along the onset timeline for the seeds that switch most.

## Running

### On Modal (preferred: rented GPU, weights stay on the Volume)

`modal` is installed for the system `python3` (1.6.4) and logged in to workspace `sitan-chen-cs`. Your account has **no access to the workspace's `main` environment**, so always set `MODAL_ENVIRONMENT=Diffusion-Creativity`. The launcher creates the `smoothop-outputs` and `smoothop-cache` volumes there on the first run.

```bash
MODAL_ENVIRONMENT=Diffusion-Creativity MODAL_TIMEOUT_MIN=60 modal run .claude/skills/modal-gpu/modal_run.py --cmd "./scripts/run_fmnist.sh"
```

Knobs go **inside** `--cmd`:

```bash
MODAL_ENVIRONMENT=Diffusion-Creativity modal run .claude/skills/modal-gpu/modal_run.py --cmd "CLASSES='Trouser,Bag' COND=label STEPS=15000 ./scripts/run_fmnist.sh"
```

To run more onset sweeps on an existing run (no retraining), with a ckpt read from the Volume:

```bash
MODAL_ENVIRONMENT=Diffusion-Creativity modal run .claude/skills/modal-gpu/modal_run.py --cmd "SKIP_TRAIN=1 KAPPAS='0.1 0.25 0.5' ./scripts/run_fmnist.sh"
```

If a run hits the timeout, relaunch with `RESUME=1` inside `--cmd`. Checkpoints (`last.pt`, `ema.pt`) are committed to the Volume every `--ckpt_every` steps.

Don't use the launcher's `--pull sd_out/fmnist`: it copies the weights to the cluster. Pull only the light files (json/png/csv):

```bash
python3 experiments/fmnist/store.py ls
```

```bash
python3 experiments/fmnist/store.py pull sandal-sneaker-ankle_boot_none
```

Add `--weights` to that pull to fetch the `*.pt` files too. On the cluster, `sample.py`, `onset.py` and `esf.score_source('net')` read `config.json`, `ema.pt` and `classifier.pt` from the Volume into memory when they are not on local disk. Use `store.save_torch / save_json / load_torch / load_json` in new scripts to get the same behaviour.

### On SLURM

```bash
sbatch scripts/fmnist.sbatch
```

```bash
CLASSES="Trouser,Bag" COND=label sbatch scripts/fmnist.sbatch
```

### Pieces by hand

```bash
python experiments/fmnist/train.py --classes "Sandal,Sneaker,Ankle boot"
python experiments/fmnist/sample.py --run experiments/sd_out/fmnist/sandal-sneaker-ankle_boot_none --n 2000 --steps 18 --seed 0
python experiments/fmnist/onset.py --classes "Sandal,Sneaker" --protocol nd switch          # ESF + S-PL only, no training needed
python experiments/fmnist/onset.py --run experiments/sd_out/fmnist/<run> --smooth spl net --kappa 0.25 0.5 1 2
```

### CPU smoke test (about 6 min total)

```bash
source scripts/env.sh
CLASSES="T-shirt/top,trouser" STEPS=40 N=16 KAPPAS="0.5 1" \
  EXTRA="--batch 16 --device cpu --log_every 20 --grid_every 40 --sample_steps 4 --eval_n 40 --clf_epochs 1" \
  ONSET_EXTRA="--device cpu --n_ref 300 --n_r0 4 --ode_steps 6 --prefix_steps 8 --n_windows 8" ./scripts/run_fmnist.sh
```

## Defaults and cost

- Training: 20k steps, batch 128, lr 2e-4 (500 warmup steps), EMA 0.999, dropout 0.1, EDM loss with `ln σ ~ N(-1.2, 1.2²)`. The UNet has 4.45M parameters (4.45M + 1k with `--cond label`). Sampling uses 18 Heun steps (35 network calls), with σ from 80 to 0.002, ρ = 7.
- CPU: about 1.6 it/s at batch 32. On an A100/RTX at batch 128 with bf16, 20k steps should take roughly 10–20 min. **This is not measured yet**: the first GPU run prints it/s and an ETA every 200 steps, and `metrics.json` records `train_minutes`.
- Onset sweep (defaults: all training images, 256 trials, 12 onsets, κ ∈ {0.25, 0.5, 1, 2} + net + esf, both protocols): a few minutes on a GPU. On CPU, use `--n_ref` and a small `--n`.
- Modal: an A100-40GB at roughly $2–2.5/h (check https://modal.com/pricing) makes one train + sweep about $1.

## Outputs (`experiments/sd_out/fmnist/<run>/`, on the Volume when run on Modal)

- From training: `config.json` (classes, class indices, train proportions, params, convention), `ema.pt`, `model.pt`, `last.pt`, `grid_step*.png`, `grid_final.png`, `classifier.pt`, `samples_heun18_s0.{png,pt}`, and `metrics.json` (loss history and mode histograms).
- From the sweep, in `onset/`: `onset_{nd,switch}.csv`, `windows.csv`, `summary.json` (`best[protocol][smoother]` = t0*, the windows and scales), `onset_*.png`, `windows.png`, and `examples_<protocol>_<smoother>.png` (rows are onsets from small to large, with 8 fixed starts per row).

Template credit: the overall structure follows https://github.com/Xilillusion/Diffusion-Model_Fashion-MNIST (Yingwen Liu, 2025). That repository has no license file, so none of its code was copied.
