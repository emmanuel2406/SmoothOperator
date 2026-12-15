# FashionMNIST: a trained diffusion model with the data-free gain cap (paper §4.2, App. I, Figs. 6–9)

This folder holds the paper's trained-network experiment. An EDM U-Net is trained on four FashionMNIST classes in two
groups: shoes (Sneaker, Sandal) and tops (Shirt, Coat). This is the run `s2c2`. At sampling time, a Jacobian gain cap
loosens the shoes-vs-tops decision below the onset $r_0$ and leaves within-group detail alone. The paper's figures
come from `paper_figs.py`; the step-by-step commands are in [`../REPRODUCE.md`](../REPRODUCE.md#42-and-app-i-fashionmnist-with-the-data-free-gain-cap).

| Paper | Output of `paper_figs.py --run sd_out/fmnist/s2c2` |
|---|---|
| Fig. 6 (κ-ladder) | `fig_mixing_kappa_ladder.png` |
| Fig. 7 (seed 2056, κ × onset) | `fig_traj_grid_seed2056.png` |
| Fig. 8 (coarse vs fine mixing index) | `fig_mixing_coarse_fine.png` |
| Fig. 9 (commitment window, path outcomes) | `fig_traj_commitment.png` |

The data are k ≥ 2 FashionMNIST classes chosen by name. There is no text prompt and no CLIP: either the model is unconditional over the union of the classes (the default), or it uses a learned class-index embedding (`--cond label`). Sampling is the deterministic probability-flow ODE.

Convention (as in `archive/sd_patch_mixture/EXPERIMENTS.md` §1.1): `x_t = x_0 + sqrt(t) z`, `dx/dt = -1/2 s_t(x)`, `s_t = (D_t(x) - x)/t`, and `r(t) = sqrt(t) = σ`.

**Sampling rule** (`misc/exploratory_notes.md` §2): at sampling time only the trained denoiser `D_θ` may be called. Training images are used to fit θ and for offline evaluation of finished samples (classifier, nearest-neighbour memorisation metrics), never inside the sampler. The exact empirical score and S-PL read the training set at every step, so they are theory references only. The earlier onset / κ-grid / memorisation sweeps that sampled with them (`onset.py`, `memo_switch.py`, `kappa_onset_grid.py`, in git history at c9f1f0b) were removed together with their results.

## What is here

| File | Role |
|---|---|
| `data.py` | Downloads the 4 raw `.gz` files with numpy (no torchvision) to `$_NS/.cache/datasets/fashion_mnist`. Parses `--classes` case-insensitively. Filters train and test, remaps labels to 0..k-1, scales to [-1, 1] and pads to 32×32. |
| `model.py` | UNet with EDM preconditioning (`ch=(64,128,128)`, attention at 8×8, **4.45M params**). Exposes `model.denoiser(x, t, label=None, cfg=1)`, `model.score(x, t, ...)` and `sample_ode(denoise_fn, n, steps, seed, sigmas=None, x_init=None)` (Heun/Euler, seeded, no noise injection). |
| `gaincap.py` | **Gain-capped learned denoiser** `D~_θ` (notes §2). Data-free: only `D_θ`, its JVPs and VJPs. |
| `cap_sweep.py` | κ × onset sweep of `D~_θ` from pure noise, sharded over noise seeds (one process per shard). |
| `cap_analyze.py` | Aggregates shards: `cap_summary.csv`, `cap_gain.png`, κ × onset grids. |
| `train.py` | Trains the UNet (EMA 0.999, AdamW, bf16 on GPU), saves grids during training, then trains the classifier and reports the mode histogram. |
| `sample.py` | Deterministic sampling from a run with `D_θ`, plus the mode histogram vs. the training proportions. |
| `classifier.py` | A tiny k-way CNN used for evaluation (test accuracy 0.96–0.99 on the pairs tried). |
| `esf.py` | Training-set utilities: `load_reference` (training subset), `EmpiricalScore.nearest` / `sqdist` / `scales` for offline metrics. Its `denoise` / `spl_denoise` are theory references, never samplers. |
| `store.py` | Read/write layer for the **Modal Volume**: weights live there, not on the cluster. |

### The gain-capped sampler (`gaincap.py`)

Two regimes, switched at the onset `t0`:

```
σ > σ_t0 :  D_θ(x, σ)                          (unchanged)
σ ≤ σ_t0 :  D~_θ(x) = D_θ(x) − (1 − ρ_t) v̂ v̂ᵀ (D_θ(x) − x)
```

At every call below the onset:

1. **Direction and gain.** Power iteration on the symmetrised Jacobian `(J + Jᵀ)/2` of `D_θ` (JVP + VJP, `J` never formed, warm-started from the previous call) gives the direction `v̂` in which the denoiser pushes hardest and its gain `ĝ = v̂ᵀ J v̂`. Gain > 1 means `D_θ` pushes the particle away from the midpoint between two learned modes (commitment); gain ≤ 1 means there is nothing to tame.
2. **Learned half-gap.** `Δ̂ = σ sqrt(ĝ)` (exact at the midpoint of two equal modes), frozen per sample at the first call at or below `t0` where `ĝ > 1`.
3. **Target gain.** `w = Δ̂ − κσ`, `g~ = Δ̂ / w`. This is S-PL written as a gain: a larger κ gives a larger `g~`, so less smoothing. If `w ≤ 0` the cap is off.
4. **Cap.** If `ĝ > g~`, set `ρ = (g~ − 1)/(ĝ − 1)`, else `ρ = 1`. Only the `v̂` component of the update `D_θ − x` is scaled by ρ, so the gain along `v̂` becomes exactly `g~`, and all other directions (within-mode detail) are untouched.

Hyperparameters: **κ** and **t0** are the modelling knobs. `--n_power` (1, warm start) and `--n_power_init` (8, first call) only set eigen-solver accuracy. `--delta onset|running` chooses whether `Δ̂` is frozen (the default; the finite-retention result assumes it) or re-estimated at every call. Cost: about 4–5 network passes per capped call.

`--rank r` (in `cap_sweep.py` and `cap_record.py`; default 1) caps the top r eigen-directions of J_sym at once. Block power iteration with a Rayleigh–Ritz step gives r orthonormal directions with their own gains; each gets its own frozen half-gap, target and ρ, and `D~ = D − Σᵢ (1 − ρᵢ) uᵢuᵢᵀ(D − x)`. This is a modelling knob (the notes' K > 2 extension). The half-gaps are frozen per rank position, so if two directions later swap order, their gaps swap with them. Cost and memory scale about r×. On s2c2, gains of directions 2–4 exceed 1 only for σ ≲ 2, so rank 4 changes little: between-group endpoints stay at 1–5 of 128 seeds, the same as rank 1.

### Sweep and metrics (`cap_sweep.py`, `cap_analyze.py`)

For each noise seed: one shared `D_θ` trajectory from σ = 80 with a snapshot at each onset (12 log-spaced in [0.35, 18.5], plus 80 = "throughout"). From each snapshot, `D_θ` unchanged to t = 0 (the **reference** endpoint, same schedule) and `D~_θ` to t = 0 for each κ. A probe logs `ĝ(σ)` along unchanged trajectories of the first `--n_keep` seeds.

Offline (training set allowed, outside the sampler), per endpoint: classifier label, nearest training image and `ρ = d(x, NN1)/|NN1 − NN2|` (memorised if `ρ < 0.025`), and the distance to the reference endpoint. Per capped run: the fraction of calls where the cap was active, the mean shrink `1 − ρ_t`, `ĝ` at the onset and the frozen `Δ̂`.

`cap_analyze.py` writes to `<run>/gaincap/`:
- `cap_summary.csv`: one row per (cell, onset);
- `cap_gain.png`: (a) `ĝ(σ)` of `D_θ`, (b) cap activity, (c) distance to the reference endpoint, (d) class changes, vs onset per κ;
- `cap_grid_seed<j>.png`: rows = uncapped `D_θ` and each κ, columns = onsets, for the seeds the cap moves most. Red: pixel match % to the nearest training image, `100(1 − ρ)`. Cyan: classifier label. Yellow: cap strength, the mean `1 − ρ_t` over the capped steps (0 = the cap never acted);
- `cap_seeds_cap_k<κ>.png`: one per κ, rows = noise seeds, columns = the uncapped `D_θ` endpoint, then each onset.

Run the shards in parallel on Modal (see "On Modal" below for the profile):

```bash
for i in 0 1 2 3; do echo "python fmnist/cap_sweep.py --run sd_out/fmnist/s2c2 --seed0 $((i*2048)) --n 2048 --batch 512"; done > runs/modal/cap_s2c2.txt
echo "python fmnist/cap_record.py --run sd_out/fmnist/s2c2 --n 64" >> runs/modal/cap_s2c2.txt   # trajectories for the UMAP views
export MODAL_PROFILE=sitan-chen-cs MODAL_ENVIRONMENT=Diffusion-Creativity
modal deploy scripts/modal_detached.py                         # once, and after editing code (the image holds a copy)
python scripts/modal_detached.py spawn runs/modal/cap_s2c2.txt  # returns at once; status: ... status runs/modal/cap_s2c2.txt
RUN=s2c2 NSHARDS=4 ./scripts/collect_cap.sh     # later, from any machine: status, then cap_analyze.py + cap_umap.py once all shards exist
```

Spawned calls on the deployed app run to completion even if the launching machine disconnects (`modal run --detach` with `scripts/modal_run.py` does not guarantee this: its `run.map` inputs are cancelled when the client dies). Shards and trajectories are written straight to the `smoothop-outputs` Volume, so nothing is lost; `collect_cap.sh` reads them from there. The workspace runs about 4 GPU containers at once, so 4 large shards finish in one wave; a capped batch of 64 needs only ~1.4 GiB of GPU memory (weights frozen), so batch 512 fits easily on an A100-40GB. `cap_umap.py` (FuzeViz UMAP views of `cap_record.py` trajectories, written to `<run>/gaincap/umap/`) needs umap-learn, so run it with `.venv/bin/python`.

Two more views need umap-learn too:
- `cap_onset_gif.py` makes one GIF per κ, with one panel per onset. It also writes `between_groups.csv`, which counts endpoints between the coarse groups under two offline tests: (a) kNN, where fewer than 70% of the 10 nearest training images come from one group; (b) classifier, where the run's classifier puts less than 80% on any one group.
- `cap_seed_gif.py --seed S --kappa ... --r0_range lo hi` replays one seed of the `cap_grid_seed<S>.png` grid. It reuses the shared prefix, the schedule and the power-iteration start of `cap_sweep.py`, then checks the endpoints against the grid images. It animates every (κ, onset) path on the shared UMAP, next to the D(x_t) images, and writes to `<run>/gaincap/seed<S>/`.

### Between-group mixing index (`cap_mixing.py`)

This is an offline measure of how often a sampler setting ends between the two coarse groups (shoes vs tops) without copying a training image. Each endpoint x gets p = P(shoe | x) from the run's classifier, and a score c(x) = 4p(1−p) · 1[d(x, NN1)/d(x, NN2) ≥ 1/3]. The score is 0 for a clean shoe, a clean top, or a near-copy, and 1 for a new 50/50 blend. The index C of a (κ, onset) setting is the average of c over pure-noise seeds.

Every setting uses the same seeds, so each one is compared with uncapped D_θ on those seeds (paired bootstrap 95% intervals). The script uses every seed when the shards carry per-seed class probabilities (`prob`) and second-neighbour distances (`d2`); `cap_sweep.py` saves both from this version on. Older shards fall back to the 256 stored endpoint images.

```bash
.venv/bin/python fmnist/cap_mixing.py --run sd_out/fmnist/s2c2 --shards sd_out/fmnist/s2c2/gaincap_prob
```

It writes `<shards>/mixing/mixing_index.png`, `mixing_coarse_fine.png`, `mixing.csv`, `test_reference.json` and `per_sample.pt`. On s2c2 (8,192 seeds per cell), uncapped D_θ scores C ≈ 0.021. The cap raises C at every κ, and a smaller κ (stronger cap) raises it more: about +0.022 for κ = 0.25 and +0.003 for κ = 2. The gain grows with the onset between r₀ ≈ 1.5 and 6 and levels off above that. There is no memorisation in any cell. `mixing_coarse_fine.png` puts the same index for each within-group pair (Sneaker/Sandal, Shirt/Coat) on the same C axis as the between-group index; every index is a mean of 4q(1−q), so all lie in [0, 1]. The y-axis is logarithmic. Dotted lines give the within-group index on the 4,000 held-out test images (`test_reference.json` also has the between-group value, 0.021): C ≈ 0.054 for Sneaker/Sandal and 0.194 for Shirt/Coat, i.e. how mixed the classifier already calls real images. Fine-grained mixing is much higher in level (uncapped samples: 0.064 Sneaker/Sandal, 0.216 Shirt/Coat, both above the test images), but the cap barely changes it: at κ = 0.25, r₀ = 9, shoes vs tops goes 0.022 → 0.044, Sneaker/Sandal 0.064 → 0.069, Shirt/Coat 0.216 → 0.215.

## Path outcomes and paper figures

`cap_outcomes.py` re-runs the capped sampler (data-free, same starts as `cap_record.py`) and records the classifier's
P(shoe | D(x_t)) at every step, then classifies each path: did D(x_t) reach the other coarse group (at sigma <= min(r0, 3),
where the reading is reliable), and did the final sample keep that commit (cross), half-keep it (hybrid) or undo it?
On s2c2 with 512 seeds, uncapped D_theta reaches the other group on 12 paths and undoes all of them; kappa = 0.25 with
r0 >= 6.3 gives 33-35 such paths, of which 15-16 cross, 7-8 end as hybrids and 11 are undone. It also shows that uncapped
paths settle their coarse group between sigma ~ 16 (chance) and sigma ~ 3 (96%).

`paper_figs.py` writes the paper PNGs (no titles; captions live in LaTeX) to `<run>/paper_figs/`.

## Run names

The format is `s<number of shoe classes>c<number of clothing classes>`, plus `_lbl` for `--cond label` runs. For example:

| Run | Classes |
|---|---|
| `s3` | Sandal, Sneaker, Ankle boot (first run, originally `sandal-sneaker-ankle_boot_none`) |
| `s2c2` | Sneaker, Sandal \| Shirt, Coat (two-level) |

Set the name with `RUN=<name>` in `run_fmnist.sh` or `--run <name>` in `train.py`.

## Running

### On Modal (preferred: rented GPU, weights stay on the Volume)

Setup and launcher options (GPU type, timeout, parallel jobs): see **On Modal** in the top-level `README.md`. Always set `MODAL_ENVIRONMENT=Diffusion-Creativity`, and `MODAL_PROFILE=sitan-chen-cs` if your active Modal profile is a different workspace (`modal profile current`): the Volume lives in that workspace.

```bash
MODAL_ENVIRONMENT=Diffusion-Creativity MODAL_TIMEOUT_MIN=60 modal run scripts/modal_run.py --cmd "./scripts/run_fmnist.sh"
```

Knobs go **inside** `--cmd`:

```bash
MODAL_ENVIRONMENT=Diffusion-Creativity modal run scripts/modal_run.py --cmd "CLASSES='Trouser,Bag' COND=label STEPS=15000 ./scripts/run_fmnist.sh"
```

To run the gain-cap sweep on an existing run (no retraining), with a ckpt read from the Volume:

```bash
MODAL_ENVIRONMENT=Diffusion-Creativity modal run scripts/modal_run.py --cmd "SKIP_TRAIN=1 KAPPAS='0.1 0.25 0.5' ./scripts/run_fmnist.sh"
```

If a run hits the timeout, relaunch with `RESUME=1` inside `--cmd`. Checkpoints (`last.pt`, `ema.pt`) are committed to the Volume every `--ckpt_every` steps.

The launcher copies the light files (json/png/csv) back into your checkout. To fetch them for a run started by someone else:

```bash
python3 fmnist/store.py ls
```

```bash
python3 fmnist/store.py pull sandal-sneaker-ankle_boot_none
```

Add `--weights` to that pull to fetch the `*.pt` files too. On the cluster, `sample.py` and `cap_sweep.py` read `config.json`, `ema.pt` and `classifier.pt` from the Volume into memory when they are not on local disk. Use `store.save_torch / save_json / load_torch / load_json` in new scripts to get the same behaviour.

### On SLURM

```bash
sbatch scripts/fmnist.sbatch
```

```bash
CLASSES="Trouser,Bag" COND=label sbatch scripts/fmnist.sbatch
```

### Pieces by hand

```bash
python fmnist/train.py --classes "Sandal,Sneaker,Ankle boot"
python fmnist/sample.py --run sd_out/fmnist/sandal-sneaker-ankle_boot_none --n 2000 --steps 18 --seed 0
python fmnist/cap_sweep.py --run sd_out/fmnist/<run> --kappa 0.25 0.5 1 2 --n 256
python fmnist/cap_analyze.py --run sd_out/fmnist/<run>
```

### CPU smoke test

```bash
source scripts/env.sh
CLASSES="T-shirt/top,trouser" STEPS=40 N=16 KAPPAS="0.5 1" \
  EXTRA="--batch 16 --device cpu --log_every 20 --grid_every 40 --sample_steps 4 --eval_n 40 --clf_epochs 1" \
  CAP_EXTRA="--device cpu --n_keep 8 --r0 0.5 3 --ode_steps 6 --prefix_steps 6" ./scripts/run_fmnist.sh
```

## Defaults and cost

- Training: 20k steps, batch 128, lr 2e-4 (500 warmup steps), EMA 0.999, dropout 0.1, EDM loss with `ln σ ~ N(-1.2, 1.2²)`. The UNet has 4.45M parameters (4.45M + 1k with `--cond label`). Sampling uses 18 Heun steps (35 network calls), with σ from 80 to 0.002, ρ = 7.
- CPU: about 1.6 it/s at batch 32. On a Modal A100-40GB at batch 128 with bf16: about 25 it/s (measured on a 2-class run), so 20k steps take about 14 min. Each run prints it/s and an ETA every 200 steps, and `metrics.json` records `train_minutes`.
- Gain-cap sweep (defaults: 12 onsets + throughout, κ ∈ {0.25, 0.5, 1, 2}, 24 Heun steps per onset): each capped call costs about 4–5 network passes. On CPU, 8 seeds × 2 κ × 3 onsets × 6 steps take about 40 s.
- Modal (`scripts/modal_run.py`, setup in the top-level README): an A100-40GB at roughly $2–2.5/h (check https://modal.com/pricing) makes one train + sweep about $1.

## Outputs (`sd_out/fmnist/<run>/`, on the Volume when run on Modal)

- From training: `config.json` (classes, class indices, train proportions, params, convention), `ema.pt`, `model.pt`, `last.pt`, `grid_step*.png`, `grid_final.png`, `classifier.pt`, `samples_heun18_s0.{png,pt}`, and `metrics.json` (loss history and mode histograms).
- From the sweep, in `gaincap/`: `shard_<seed0>.pt`, `cap_summary.csv`, `cap_gain.png`, `cap_grid_seed<j>.png`, `cap_seeds_cap_k<κ>.png`.

Template credit: the overall structure follows https://github.com/Xilillusion/Diffusion-Model_Fashion-MNIST (Yingwen Liu, 2025). That repository has no license file, so none of its code was copied.
