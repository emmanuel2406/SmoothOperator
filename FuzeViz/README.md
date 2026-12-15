<p align="center">
  <img src="assets/logo.png" alt="FuzeViz" width="440">
</p>

<p align="center"><b>See where every diffusion sample comes from.</b></p>

FuzeViz records the sampling trajectories of a diffusion model and draws them in 2-D over the training set. Each particle starts as Gaussian noise. You can watch it fall onto a memorised training image, settle between two classes, or land somewhere new.

- **Works with any sampler.** The recorder is a diffusers `callback_on_step_end`, and FuzeViz also ships its own EDM / VE ODE sampler that calls it.
- **Anchored to the training data.** Projections are fitted on the reference images, and every endpoint is labelled *memorised*, *interpolated* or *novel*.
- **Light on local storage.** Trajectory files (often hundreds of MB) live on a Modal Volume. Only the plots (a few MB) come back to your machine.

## Get started

```bash
export MODAL_PROFILE=sitan-chen-cs MODAL_ENVIRONMENT=Diffusion-Creativity
```

```bash
modal run FuzeViz/modal_app.py --run experiments/sd_out/fmnist/s2c2 --record-args "--n 128" --pull
```

```bash
open experiments/sd_out/fmnist/s2c2/fuzeviz/heun18_s0_n128/paths_means.png
```

The second command records 128 trajectories on a Modal GPU (about 2 s of sampling) and saves them to the Volume. It then plots them on a Modal CPU container and pulls back only the plots.

## See it in action

![paths](assets/example_paths.png)

This is `s2c2`: FashionMNIST Sneaker / Sandal / Shirt / Coat, unconditional, 24k training images, plotted on the plane through the class means.

- **Colour** is the final class.
- **Marker shape** is the endpoint category: ★ memorised, ◆ interpolated, ● novel.
- Faint dots are training images and hollow circles are the starting noise.
- **Left panel:** the noisy state x_t, shrunk toward the data mean so the σ = 80 noise cloud stays on screen.
- **Right panel:** the model's x0-prediction D(x_t). It starts at the average image and slides toward the image the particle will become.

### Demo GIFs

All four come from the same 128 recorded `s2c2` trajectories; only the `viz` flags differ. The particles move step by step, and on the final frame each dot becomes its endpoint-category marker.

<p align="center"><img src="assets/demo_lowfi.gif" alt="low-fi demo" width="540"></p>

| Demo | Command | GIF |
|---|---|---|
| default | `python -m FuzeViz.viz --run experiments/sd_out/fmnist/s2c2 --tag heun18_s0_n128 --methods means` | 73 frames, 972×503, ~6 s, 1.8 MB |
| low-fi (above) | `... --methods pca --n_show 24 --interp 1 --fps 6 --gif_dpi 50` | 19 frames, 540×280, 3 s, 200 KB |
| UMAP, long tails | `... --methods umap --n_show 48 --interp 6 --tail 18 --fps 15` | 109 frames, ~6.5 s, 4.5 MB |
| few particles, slow | `... --methods means --n_show 8 --interp 8 --tail 2 --fps 10` | 145 frames, ~14.5 s, 1.2 MB |

The flags that matter for GIFs:

- `--interp`: in-between frames per recorded step (linear in the 2-D plane).
- `--fps`: playback speed.
- `--tail`: trail length, in recorded steps.
- `--n_show`: number of particles.
- `--gif_dpi`: resolution.

File size scales with frames × resolution, so `--interp 1 --gif_dpi 50` gives a ~200 KB GIF for slides or chat.

## What it does

1. **Record.** `TrajectoryRecorder` stores x_t, and optionally D(x_t), at every sampler step: on CPU, in fp16, for the particles you choose.
2. **Store.** `storage.save` puts the trajectory file on a Modal Volume. Outside Modal it goes through a temp dir that is deleted afterwards, so nothing accumulates locally.
3. **Project.** A 2-D map (PCA, class-mean plane, or UMAP) is fitted on a per-class subset of the reference images. Every frame is then projected with that same map.
4. **Analyse.** Each final sample is compared with the full reference set (nearest neighbours, memorisation ratio, class mix). Each particle's commit σ is recorded: the noise level after which its class no longer changes.
5. **Plot.** FuzeViz writes path plots, GIFs, an image filmstrip, a summary figure and a machine-readable `summary.json`.

## Install

Inside SmoothOperator nothing needs installing: run from the repo root with the repo `.venv` (torch, numpy, matplotlib, pillow, umap-learn) and the `modal` client on the system python.

From another repo:

```bash
pip install -e path/to/SmoothOperator/FuzeViz            # core: torch, numpy, matplotlib, pillow
```

```bash
pip install -e "path/to/SmoothOperator/FuzeViz[umap,modal]"   # + UMAP projection, + Modal Volume storage
```

The import name is `FuzeViz`.

## Using FuzeViz from another repo

The core API takes plain tensors and makes no assumptions about your codebase.

### 1. Record trajectories

From a VE / EDM denoiser `D(x, t)` with t = σ²:

```python
import FuzeViz as F

traj = F.record(denoise_fn, shape=(3, 64, 64), n=256, steps=18, seed=0, device="cuda")
# denoise_fn(x, t, label=None, cfg=1.0) -> x0-prediction; label / cfg only matter for class-conditional models
F.storage.save(traj, "experiments/sd_out/myrun/fuzeviz/traj_heun18_s0_n256.pt")   # -> Modal Volume
```

From a diffusers pipeline:

```python
rec = F.TrajectoryRecorder(keys=("latents",), keep=16)          # first 16 images of the batch
pipe(prompt, latents=x_T, callback_on_step_end=rec, callback_on_step_end_tensor_inputs=["latents"])
rec.record_initial(x_T, pipe.scheduler.timesteps[0])            # optional: diffusers never calls back before step 0
traj = rec.state()                                              # {"latents": [T, N, C, H, W], "steps": ..., "timesteps": ...}
```

From your own sampler: call `rec(None, step_index, t, {"latents": x, "denoised": x0_hat})` once per step.

### 2. Visualise

Pass a reference set in the same space as the trajectory (pixels, or latents for a latent model):

```python
summary = F.visualize(
    traj,                     # dict with "latents" [T, N, ...]; "denoised", "sigmas", "meta" optional
    ref_x, ref_y,             # [M, ...] reference images, [M] integer labels 0..k-1
    classes=["cat", "dog"],   # names, index = label
    out_dir="figs/myrun",
    methods=("pca", "means"), # any of "pca", "means", "umap"
)
summary["category_counts"]    # {"memorised": 12, "interpolated": 30, "novel": 214}
```

`visualize` accepts the same knobs as the CLI (`fit_per_class`, `memo_ratio`, `knn`, `mix_share`, `n_show`, `anim`, `interp`, `fps`, …). The lower-level `F.analyse`, `F.categorise` and `F.Projector` are exported if you want the numbers without the figures.

### Compare sampler configurations: `FuzeViz.compare`

Run several configurations (e.g. smoothing knobs) from the same seeds, put the knob values in each trajectory's `meta`, and draw them in one GIF: colour = one knob on a sequential heat scale, marker shape = another, grey = an unmodified baseline. 1-D frames get one lane per configuration (with an optional `--zoom lo,hi` panel); higher-dimensional frames are overlaid on a PCA / class-mean projection of `--ref`.

```python
F.compare(trajs, "figs/sweep", baseline=base, color_by="kappa", marker_by="onset", active_by="onset", ref_x=atoms)
```

```bash
python -m FuzeViz.compare --traj "out/traj_k*.pt" --baseline out/traj_base.pt --ref out/ref.pt \
    --color_by kappa --marker_by onset --active_by onset --marker_unit a --zoom 8.4,11.6 --out out
```

| Flag | Meaning |
|---|---|
| `--color_by`, `--cmap`, `--color_scale` | meta key on a heat scale (default `kappa`, `YlOrRd`; log scale when values span ≥ 10×) |
| `--marker_by`, `--marker_unit` | meta key shown as marker shape (default `onset`), legend suffix |
| `--active_by` | meta key with the σ at which a configuration switches on: hollow markers before, filled after |
| `--baseline` | unmodified sampler on the same seeds, drawn in grey |
| `--note_key` | per-configuration text shown at the end of its lane on the last frame (default `note`) |
| `--frames`, `--n_frames`, `--sigma_stop` | `log_sigma` (default) resamples evenly in log σ down to `--sigma_stop`, then shows the samples |

Example: `experiments/lemma1_twoscale_gif.py` (four points ±A ± a, box smoother, κ × onset lanes).

### 3. Optional: a run adapter for the CLI

`python -m FuzeViz.record` and `python -m FuzeViz.viz --run` load models and training sets through `FuzeViz/smoothop.py`. To point them at another codebase, copy that module and implement three functions:

| Function | Returns |
|---|---|
| `load_model(run_dir, device, ckpt)` | `(denoise_fn(x, t, label=None, cfg=1.0), cfg, image_shape)`, where `cfg` has `classes`, `k`, `cond` |
| `load_training_set(cfg)` | `(x [N, C, H, W], y [N])`: the exact images the model was trained on |
| `traj_path(run_dir, tag)` | where the trajectory file for `tag` lives |

Without an adapter, the generic CLI path `python -m FuzeViz.viz --traj traj.pt --ref ref.pt` always works. Here `ref.pt` is `{"x": [M, ...], "y": [M], "classes": [...]}`.

## Command reference

All commands run from the repo root.

### `python -m FuzeViz.record`: sample and save trajectories

```bash
python -m FuzeViz.record --run experiments/sd_out/imagenet/ej_imagenet --n 256
python -m FuzeViz.record --run experiments/sd_out/fmnist/s2c2 --n 512 --seed 1 --steps 18
python -m FuzeViz.record --run <cond=label run> --cfg 2.0 --conditional      # balanced labels + guidance
```

| Flag | Default | Meaning |
|---|---|---|
| `--run` | required | run dir `experiments/sd_out/<fmnist\|imagenet>/<run>` |
| `--n` | 256 | particles |
| `--steps`, `--solver` | 18, `heun` | ODE steps (Heun = 2·steps − 1 network calls) |
| `--seed`, `--batch` | 0, 256 | chunk *j* of `batch` particles uses seed + *j* (same samples as `sample.py`) |
| `--cfg`, `--conditional` | 1.0, off | class-conditional runs only |
| `--keys` | `latents,denoised` | store x_t and/or D(x_t) |
| `--tag` | `<solver><steps>_s<seed>_n<n>` | file name `traj_<tag>.pt` |
| `--local` | off | keep a plain local file instead of writing to the Volume |

### `python -m FuzeViz.viz`: plot a recorded trajectory

```bash
python -m FuzeViz.viz --run experiments/sd_out/fmnist/s2c2 --tag heun18_s0_n128
python -m FuzeViz.viz --run ... --tag ... --methods umap --n_show 32 --no_anim
python -m FuzeViz.viz --traj traj.pt --ref ref.pt --out figs/
```

| Flag | Default | Meaning |
|---|---|---|
| `--run` + `--tag` | | SmoothOperator run (trajectory from `<run>/fuzeviz/traj_<tag>.pt`, training set via the adapter) |
| `--traj`, `--ref` | | any trajectory file + reference set (`--ref` replaces the run's training set) |
| `--methods` | `pca,means` | projections, comma list of `pca`, `means`, `umap` |
| `--fit_per_class` | 500 | reference images per class used to fit the projection |
| `--nn_per_class` | all | cap the nearest-neighbour reference (memory / speed) |
| `--memo_ratio`, `--knn`, `--mix_share` | 1/3, 10, 0.7 | endpoint category thresholds (below) |
| `--n_show` | 64 | trajectories drawn (balanced over final classes) |
| `--n_strip`, `--strip_cols` | 8, 10 | filmstrip particles × noise levels |
| `--interp`, `--fps`, `--tail` | 4, 12, 3 | GIF sub-frames per recorded step, frames per second, tail length in steps |
| `--gif_dpi`, `--no_anim` | 90, off | GIF resolution (~50 for small low-fi GIFs), skip GIFs |
| `--out` | `<run>/fuzeviz/<tag>/` | output directory |

### `modal run FuzeViz/modal_app.py`: both steps on Modal

```bash
modal run FuzeViz/modal_app.py --run <run> --record-args "--n 256" --viz-args "--methods pca,umap" --pull
modal run FuzeViz/modal_app.py --run <run> --tag heun18_s0_n256 --viz-args "--n_show 32" --pull   # re-plot only
modal run FuzeViz/modal_app.py --run <run> --record-args "--n 512 --seed 1" --no-viz             # record only
```

The repo's shared launcher `scripts/modal_run.py` works too. It never copies `.pt` files back, so trajectories stay on the Volume while the plots come back to your checkout. Its image has no `umap-learn`, so use `pca` / `means` there:

```bash
MODAL_ENVIRONMENT=Diffusion-Creativity modal run scripts/modal_run.py --cmd "python -m FuzeViz.record --run experiments/sd_out/fmnist/s2c2 --n 128 && python -m FuzeViz.viz --run experiments/sd_out/fmnist/s2c2 --tag heun18_s0_n128"
```

`record` runs on `MODAL_GPU` (default `A100-40GB`) and `viz` on an 8-core CPU container, each with a `MODAL_TIMEOUT_MIN` limit (default 30). `--pull` copies only the plot directory, never the trajectory file. The app refuses to start unless `MODAL_PROFILE=sitan-chen-cs`.

## What's in the output

```
<out>/
├── paths_<method>.png    trajectories over the reference set; left x_t, right D(x_t)
├── anim_<method>.gif     particles moving step by step; category markers appear when they land
├── strip.png             a few particles (most memorised → most novel): x_t and D(x_t) per σ, plus nearest training image
├── summary.png           vs σ: fraction already in their final class; distance of D(x_t) to the final nearest image
├── summary.json          counts, thresholds, and one record per particle (below)
└── coords_<method>.npz   all projected coordinates, labels and categories, for re-plotting without the trajectory
```

Each particle record in `summary.json` has `final_class`, `category`, `nn_train_index`, `d1_rms` / `d2_rms` (RMS distance to the nearest and second-nearest reference image), `ratio` (= d1/d2), `top_class_share` (among the `knn` nearest), `commit_step` and `commit_sigma`.

## Endpoint categories

Every final sample gets exactly one category, tested in this order. Defaults live in `FuzeViz/defaults.py`. Override them per call (`visualize(memo_ratio=…)`) or per CLI run (`--memo_ratio …`).

| Category | Marker | Rule | Default |
|---|---|---|---|
| memorised | ★ | d(nearest) / d(2nd nearest) < `MEMO_RATIO` | 1/3 |
| interpolated | ◆ | otherwise, if the top class makes up less than `MIX_SHARE` of the `KNN` nearest reference images | 0.7 of 10 (≥ 4 of 10 from other classes) |
| novel | ● | otherwise: a new sample inside one class's region | |

Distances are L2 in the trajectory's space, against the full reference set (or `--nn_per_class` of it).

## Projections and spaces

| `--methods` | What it is | Use it for |
|---|---|---|
| `pca` | top-2 principal components of the reference subset | the dominant variation in the data |
| `means` | plane through the class means (k = 2: mean-difference axis + top orthogonal PC; k = 3: exact 3-mean plane; k > 3: top-2 PCs of the means) | reading class choice and interpolation |
| `umap` | UMAP on a 50-PC reduction | cluster structure; trust its D(x_t) panel more than its x_t panel, because out-of-sample noisy points snap to training neighbours |

PCA and `means` are linear, so a drawn path is the true path seen along two fixed directions. In the x_t panel, the state is drawn as μ + (x_t − μ) / √(1 + σ²/σ_data²), with σ_data = 0.5. That keeps the noise cloud at a readable radius and is exactly x_t at σ = 0.

## Storage and Modal

A trajectory file at `<LOCAL_ROOT>/<path>` lives on the Volume at `<VOLUME>:<path>`. For SmoothOperator, `experiments/sd_out/fmnist/s2c2/fuzeviz/traj_x.pt` maps to `smoothop-outputs:sd_out/fmnist/s2c2/fuzeviz/traj_x.pt`.

| Setting (`defaults.py`) | Env override | Default |
|---|---|---|
| `VOLUME` | `FUZEVIZ_VOLUME` | `smoothop-outputs` |
| `MODAL_PROFILE` | `MODAL_PROFILE`, `FUZEVIZ_MODAL_PROFILE` | `sitan-chen-cs` |
| `MODAL_ENVIRONMENT` | `MODAL_ENVIRONMENT`, `FUZEVIZ_MODAL_ENVIRONMENT` | `Diffusion-Creativity` |
| `LOCAL_ROOT` | `FUZEVIZ_LOCAL_ROOT` | `<parent of FuzeViz>/experiments` |
| `MOUNT` | `FUZEVIZ_MOUNT` | `/outputs` (Volume mount point inside a container) |
| SmoothOperator root (adapter) | `FUZEVIZ_SMOOTHOP_ROOT` | parent of `FuzeViz/` |

The profile and environment are passed to each `modal` subprocess, so your globally active Modal profile is never changed. Reads from the cluster download into a temp dir, load into memory, and delete the copy.

## Trajectory file format

`torch.save` of a dict:

| Key | Shape / type | Content |
|---|---|---|
| `latents` | `[S+1, N, *shape]` fp16 | x_t at `sigmas[0..S]`; the last frame is the sample |
| `denoised` | `[S, N, *shape]` fp16 | D(x_t) at `sigmas[0..S-1]` (at σ = 0, D is the sample itself) |
| `sigmas` | `[S+1]` float64 | the noise levels (EDM schedule, last = 0) |
| `labels` | `[N]` or `None` | class labels for conditional sampling |
| `meta` | dict | run, classes, n, steps, solver, seed, batch, cfg, tag, … |

Size is N × (2S + 1) × prod(shape) × 2 bytes. That is 9 MB for 128 FashionMNIST particles and 230 MB for 256 ImageNet 64 px particles, both at 18 steps.

## Performance

| Step | Cost |
|---|---|
| record | 2S − 1 network calls per particle; seconds on a GPU for a few hundred particles (container start dominates) |
| viz, nearest neighbours | full reference set: ~10¹² flop for 13k ImageNet 64 px images × 256 particles × 19 frames, tens of seconds on CPU |
| viz, projection fit | `--fit_per_class` subset; well under a second for PCA / means, ~20 s for UMAP |
| viz, GIFs | ~10 s per method; `--no_anim` skips them |

A full FashionMNIST viz with three methods takes about 1.5 min on 8 CPU cores. Run it on a compute node or on Modal, not on a login node.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Environment 'Diffusion-Creativity' not found` or `volume_get access` errors | the wrong workspace is active: `export MODAL_PROFILE=sitan-chen-cs` |
| `[fuzeviz] run with MODAL_PROFILE=sitan-chen-cs` | `modal_app.py` resolves the workspace before it loads, so export the profile in the shell |
| `... is not under FUZEVIZ_LOCAL_ROOT` | trajectory paths must sit under `LOCAL_ROOT` to map onto the Volume; set `FUZEVIZ_LOCAL_ROOT` or pass `--local` |
| `experiments/imagenet is not in this checkout` | ImageNet runs need `experiments/imagenet/` next to `experiments/fmnist/` |
| `umap-learn not installed; skipping` | `pip install umap-learn` (or the `[umap]` extra) |
| reference / trajectory shape mismatch | the reference set must be in the trajectory's space (e.g. 32×32 padded FashionMNIST, or VAE latents for a latent model) |

## Limits

- The x_t panel shrink and `sample_ode_cb` assume the VE / EDM convention (x_t = x_0 + σ z). For other parameterisations, record with your own sampler and read the `denoised` panel, or omit `sigmas`.
- Nearest-neighbour labels are L2 in the trajectory's space. In pixel space that is a proxy for perceptual similarity, which is good enough for the 1/3-ratio memorisation test but not for subtle near-duplicates.
- UMAP is not an exact map, so use the linear projections for "how did it get there" questions.

## Package layout

| File | Role |
|---|---|
| `__init__.py` | public API |
| `recorder.py` | `TrajectoryRecorder`, `sample_ode_cb`, `edm_sigmas` |
| `record.py` | `record()` + `python -m FuzeViz.record` |
| `viz.py` | `visualize()`, `analyse()`, `categorise()`, plots + `python -m FuzeViz.viz` |
| `compare.py` | `compare()`: several configurations on the same seeds in one GIF + `python -m FuzeViz.compare` |
| `project.py` | `Projector` (pca / means / umap) |
| `storage.py` | Modal Volume save / load |
| `defaults.py` | category thresholds, markers, sampler and storage defaults |
| `smoothop.py` | SmoothOperator run adapter (the only module that imports `experiments/`) |
| `modal_app.py` | Modal entry point (GPU record, CPU viz, pull plots) |
| `pyproject.toml` | `pip install -e FuzeViz` |
| `assets/` | logo and README figure |

## Verified

Checked on 2026-12-09:

- `sample_ode_cb` and `edm_sigmas` match SmoothOperator's `model.sample_ode` / `sigma_schedule` bit for bit, and `record.py` reproduces `sample.py::generate`.
- Exact empirical-score denoiser (FashionMNIST subsets): every particle is categorised *memorised*, with d1/d2 = 0.
- `s2c2` (trained, 24k images): 0 memorised, 11 interpolated, 117 novel. Recorded on a Modal A100 and plotted on Modal CPU and on the cluster from the Volume.
- The ImageNet adapter was run on the real Cat/Dog cache (13k images) with untrained weights, which checks the plumbing only.
- The wheel builds and imports outside the repo.
