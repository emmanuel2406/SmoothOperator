# Smooth Operator: Creativity from Interpolating at the Right Time

Code and results for the CS 2243 (Fall 2026) project by Kitty Wang, Emmanuel Rassou, Ketan Raghu, Daniel Wang and Davin Yin.

A diffusion sampler driven by the exact score of a finite training set only copies its training points. Smoothing the
score makes it interpolate between them. This project asks **when** to switch smoothing on. In a hierarchical
mixture, where fine sub-modes sit inside coarse classes, we want samples that fall between fine modes while keeping
their coarse class. We prove that onsets inside a noise window do this (theory). We then test it on synthetic
hierarchies, which also exposes a $2^k$ limit for same-scale features. Finally we carry it over to a trained
FashionMNIST network with a data-free Jacobian gain cap, and to pre-trained Stable Diffusion.

**To regenerate a figure or table from the paper, start at [`REPRODUCE.md`](REPRODUCE.md).**

## Layout

The folders follow the paper's sections.

| Folder | Paper | What it holds |
|---|---|---|
| [`toy/`](toy/) | §4.1.1–4.1.2, Fig. 1 | Four-point two-scale toy: box smoother vs S-PL, the boomerang effect |
| [`depth/`](depth/) | §4.1.3, Figs. 10–13 | Gaussian hierarchies (3 to 14 levels), FashionMNIST class subsets under the exact score, numerical checks of the theory |
| [`breadth/`](breadth/) | §4.1.4, App. G–H, Figs. 2–5, Tables 1–9 | Feature toy: clusters, the $2^k$ bottleneck, per-feature smoothing |
| [`fmnist/`](fmnist/) | §4.2.1–4.2.3, App. I, Figs. 6–9 | EDM U-Net on four FashionMNIST classes, data-free Jacobian gain cap |
| [`stable_diffusion/`](stable_diffusion/) | §4.2 (Stable Diffusion) | Two-mode (cat/dog) Stable Diffusion: smoothing levels and windows, mode distance, k = 3 and 4, memorization |
| [`FuzeViz/`](FuzeViz/) | — | Library: record sampling trajectories and animate where particles land |
| [`scripts/`](scripts/) | — | Launchers: Modal (`modal_run.py`, `modal_detached.py`), FASRC (`env.sh`, `fmnist.sbatch`), FashionMNIST pipeline |
| [`slides/`](slides/) | — | Final team deck and the scripts that build it |
| [`misc/`](misc/) | §3, App. A–E | Theory report and Lemma 1 note (`misc/theory/`), exploratory notes, the mixture-tree figure |
| [`archive/`](archive/) | — | Earlier work that is not in the paper: SD per-patch mixtures and critical windows, early notes |
| `google-score-smoothing/` | — | Submodule: Chen's score-smoothing code (ICLR 2026) |

Each section folder has its own README with its files, commands and costs.

## Figures and tables at a glance

| Paper item | Script | Committed output |
|---|---|---|
| Fig. 1 (box smoother vs S-PL, κ × onset) | `toy/twoscale_gif.py`, then `toy/box_vs_spl_final.py` | `toy/out/box_vs_spl_final.png` |
| Fig. 2 (onset window vs cluster size) | `breadth/figures_onset_window.py` | `breadth/out/slides/H10_onset_window.png` |
| Fig. 3 (each cluster member blended, graded sizes) | `breadth/figures_graded_bars.py` | `breadth/out/slides/H12_graded_bars.png` |
| Fig. 4 (keeping a cluster, blending below) | `breadth/figures_reframe.py` | `breadth/out/figR3_partners.png` |
| Fig. 5 (two-feature toy) | `breadth/figures_slides.py F3` | `breadth/out/slides/F3_rectangle_toy.png` |
| Fig. 6 (κ-ladder, FashionMNIST) | `fmnist/paper_figs.py` | `sd_out/fmnist/s2c2/paper_figs/fig_mixing_kappa_ladder.png` |
| Fig. 7 (single-seed phase grid) | `fmnist/paper_figs.py` | `…/paper_figs/fig_traj_grid_seed2056.png` |
| Fig. 8 (coarse vs fine mixing index) | `fmnist/paper_figs.py` | `…/paper_figs/fig_mixing_coarse_fine.png` |
| Fig. 9 (commitment window, boomerang inhibition) | `fmnist/paper_figs.py` | `…/paper_figs/fig_traj_commitment.png` |
| Fig. 10 (switched sampler trajectories, A = 5a) | `depth/fig1_schematic.py` | `depth/out/fig1_schematic.png` |
| Fig. 11a / 11b (3- and 4-level hierarchies) | `depth/fig_hier_levels.py`, `depth/fig_hier4_levels.py` | `depth/out/fig_hier_levels.png`, `fig_hier4_levels.png` |
| Fig. 12 (4, 6, 10 levels) | `depth/fig_hierL_depth.py` | `depth/out/fig_hierL_depth.png` |
| Fig. 13 (peak onset vs fine window, 202 classes) | `depth/fig_gate2.py` | `depth/out/gate2_best_onset.png` |
| Tables 1–9 | `breadth/` report scripts | `breadth/out/*.txt` (see `REPRODUCE.md`) |

The `fmnist/` figures are written under `sd_out/`, which git does not track. The trained weights and sweep shards are
on the team's Modal volume.

## Setup

```bash
git clone --recurse-submodules https://github.com/emmanuel2406/SmoothOperator.git
cd SmoothOperator
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

- **CPU only:** `toy/`, `depth/` and `breadth/`, the theory checks, and every figure redrawn from committed data.
- **GPU (or Modal):** training and sweeping in `fmnist/`, and everything in `stable_diffusion/`.
- `stable_diffusion/` has its own environment and Modal workflow (see its README).

Run scripts from the repository root unless a README says otherwise. Large outputs go to `sd_out/` (git-ignored).

### On Modal

1. Install and log in: `uv tool install modal` (or `pip install modal`), then `modal setup`.
2. Pick workspace `sitan-chen-cs`, and set `MODAL_ENVIRONMENT=Diffusion-Creativity` (the team has no access to `main`).

`scripts/modal_run.py` runs any repo command on a rented GPU. It copies small result files (json, png, csv, logs) back
to the same paths in your checkout. Weights, arrays and files over 10 MB stay on the `smoothop-outputs` volume.

```bash
MODAL_ENVIRONMENT=Diffusion-Creativity modal run scripts/modal_run.py --cmd "python fmnist/cap_sweep.py --run sd_out/fmnist/s2c2 --n 256"
```

- `MODAL_GPU` sets the GPU: `A100-40GB` by default; `L4` or `T4` for small jobs; `cpu` for numpy-only scripts.
- `MODAL_TIMEOUT_MIN` sets the time limit (default 60).
- `--cmds-file jobs.txt` runs one command per line, each in its own container, all in parallel.
- The volume is shared, so give every run its own name: two runs with the same name overwrite each other.

### On FASRC

Run `source scripts/env.sh` first; it keeps model caches off the home quota. Then submit `sbatch scripts/fmnist.sbatch`.
Never run training or sweeps on a login node.

## Conventions

- Noise: the variance-exploding convention $x_t = x_0 + \sigma z$. Onsets are written $r_0 = \sigma$ at switch-on.
  Toy onsets are in units of the fine half-gap $a$; hierarchy onsets are in units of the fine window.
- κ is the smoothing strength. For Chen's S-PL it is the core width per unit noise; for the gain cap it sets the target
  gain. Smaller κ means more smoothing.
- **Data-free sampling:** in `fmnist/` and `stable_diffusion/`, only the trained network is called inside the sampler.
  Training images are used only to fit the model and for offline evaluation.
