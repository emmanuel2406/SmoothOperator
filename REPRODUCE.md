# Reproducing the paper

This guide goes through the paper's figures and tables in order. Each item gives the script, the command, the output
and the cost. Two levels are listed for each:

- **Redraw:** remake the figure from data already committed to this repository. Seconds to minutes on a CPU.
- **Regenerate:** re-run the experiment that produced that data.

Run every command from the repository root with the project venv (`.venv/bin/python`, see the README's Setup), unless
noted. Plotting on a headless machine needs `MPLBACKEND=Agg`. Never run the multi-minute jobs on a cluster login node.

| Paper item | Section | Redraw | Regenerate |
|---|---|---|---|
| Fig. 1 | §4.1.2 | seconds | ~minutes, CPU |
| Fig. 10 | §4.1.2 | seconds (simulates inline) | same |
| Figs. 11, 12 | §4.1.3 | seconds | minutes to hours, CPU |
| Fig. 13 | §4.1.3 | seconds | ~3–4 h, CPU or MPS |
| Figs. 2, 3, 4 | §4.1.4, App. H | seconds | minutes (Fig. 2) to ~20 CPU-h (Fig. 4) |
| Fig. 5, Table 9 | App. H.8 | ~1–3 min, CPU | same |
| Tables 2, 3, 4, 7 | App. H | read committed text | ~12 CPU-h (Tables 3, 4, 7) |
| Tables 1, 5, 6, 8 | §4.1.4, App. H | read committed text | ~25 CPU-h (raw samples are not committed) |
| Figs. 6–9 | §4.2, App. I | minutes, needs the `s2c2` run from Modal | ~1 A100-hour |
| Stable Diffusion | §4.2 | committed PNGs in `stable_diffusion/results/` | ~$45 of Modal H100 time |

---

## §3 and App. A–E: theory

The proofs are in the paper. The team's longer theory write-up is `misc/theory/final_theory_report.pdf`. The numerical
checks of the theorems are in `depth/audit_1210/verify_theory_{a,b,c}/` and `depth/theory/`; see
[`misc/theory/README.md`](misc/theory/README.md). App. C's numerical witness ($p_0 \approx 0.0756$, $\Lambda \approx 6.86$) is
checked by `depth/audit_1210/verify_theory_a/cert.py`.

## §4.1.1–4.1.2: the four-point toy

### Fig. 1: box smoother vs S-PL across κ and onset

Data: the four points $\{\pm A \pm a\}$, with $A = 10$ and $a = 1$. There are 40 drawn particles per lane, and the
bridge percentages come from 4,000 particles.

```bash
.venv/bin/python toy/twoscale_gif.py --smoother box --no_anim   # -> toy/out/twoscale_box_A10/ (trajectories + stats.json)
.venv/bin/python toy/twoscale_gif.py --smoother spl --no_anim   # -> toy/out/twoscale_spl_A10/
.venv/bin/python toy/box_vs_spl_final.py                        # -> toy/out/box_vs_spl_final.png
```

- **Redraw:** the trajectories are committed, so only the last command is needed.
- **Grid:** κ ∈ {1/24, 1/4, 1/2, 1} and onsets {0.25a, 0.5a, 5a}, set by `--kappas` and `--onsets`.
- **Optional:** drop `--no_anim` to also write the GIF. `toy/boomerang_fig.py` draws the boomerang in the
  denoiser's prediction.

### Fig. 10: the switched sampler on the toy with A = 5a

```bash
.venv/bin/python depth/fig1_schematic.py                        # -> depth/out/fig1_schematic.png
```

The script simulates inline: 70 trajectories, κ = 0.5, $r_0 = 0.6a$, 800 Heun steps, `rng(3)`. It prints the "27%"
on the figure. It needs `depth/plan_toy.py` and takes seconds.

## §4.1.3: depth, Gaussian hierarchies

All scripts are in `depth/`. They need numpy, scipy and torch (CPU is fine). `onset_lib.py` imports the empirical
score and the ODE sampler from `fmnist/`. Set `ONSET_DEVICE=cpu` on a machine without Apple MPS.

### Fig. 11a: three levels, κ = 0.5

```bash
.venv/bin/python depth/fig_hier_levels.py        # redraw -> depth/out/fig_hier_levels.png; prints "peak I 0.814 at 1.17"
cd depth && ONSET_DEVICE=cpu ../.venv/bin/python hier_cond.py --C 2 --ratio 3 --d 32 --tag hier_G2C2_ratio3_d32   # regenerate
```

- **Input:** `depth/out/hier_G2C2_ratio3_d32.json`.
- **Regenerate:** about 8 min.

### Fig. 11b: four levels, three seeds

```bash
.venv/bin/python depth/fig_hier4_levels.py       # redraw -> depth/out/fig_hier4_levels.png; prints peak I 0.839, seeds 0.859/0.846/0.811
cd depth && for s in 0 1 2; do OMP_NUM_THREADS=2 ONSET_DEVICE=cpu ../.venv/bin/python hier4_cond.py --ratio 3 --d 32 --seed $s --tag hier4_S2G2C2M128_ratio3_d32_s$s; done
```

- **Input:** `depth/out/hier4_S2G2C2M128_ratio3_d32_s{0,1,2}.json`.
- **Regenerate:** about 25 s per seed.
- **Printed numbers:** the peak positions 1.19, 1.18 and 1.15 are the paper's "1.15 to 1.19 fine windows".

### Fig. 12: 4, 6 and 10 levels

```bash
.venv/bin/python depth/fig_hierL_depth.py        # redraw -> depth/out/fig_hierL_depth.png
cd depth && for L in 6 10; do for s in 0 1 2; do OMP_NUM_THREADS=2 ONSET_DEVICE=cpu ../.venv/bin/python hierL_cond.py \
    --levels $L --M 128 --ratio 3 --seed $s --fp64 --predictors events --dense 0 --n 512 --kappa 0.5 1 \
    --tag hierL${L}_b2M128_ratio3_d32_s$s; done; done
```

- **Inputs:** the four-level files above, plus `hierL{6,10}_b2M128_ratio3_d32_s{0,1,2}.json`.
- **Regenerate:** 6 levels take about 1 min per seed; 10 levels take 0.5–3 h per seed (peak memory 2.3 GB).
- **Pinned inputs:** the script reads only the paper's three base seeds (`_s[0-9].json`). Later runs in `depth/out/`,
  such as `*_n4096.json`, are left out.
- **Original launcher:** `depth/runs/run_hL.sh`.

### Fig. 13: interpolation peak against each class's fine window

```bash
.venv/bin/python depth/fig_gate2.py              # redraw -> depth/out/gate2_best_onset.png (+ gate2_windows.png, gate2_points.json)
```

- **Inputs:** 11 FashionMNIST class subsets (42 classes, `depth/out/fmnist_cond_*.json`) and 20 Gaussian hierarchies
  (160 classes, `depth/out/hier_*.json`). They are listed by name at the top of the script.
- **Printed numbers:** the slope 1.01 and median ratio 1.22 at κ = 0.5, and the FashionMNIST slope 0.86. The output
  matches the committed `depth/out/fig_gate2_rerun_t5.txt`.
- **Regenerate:** run `depth/runs/run_phase2.sh`. It loops `hier_cond.py` over
  `--C {2,4,8} --ratio {1.5,2,3,5}` (d = 32, and d = 16 for C = 4) and `--spread {1,2,4,8}`. It loops `fmnist_cond.py`
  over the class subsets; their names and class lists are in that script.
- **Data:** `fmnist_cond.py` downloads FashionMNIST and trains a small classifier the first time.
- **Cost:** about 3–4 h in total.

**Other numbers in §4.1.3.**
- The 6- and 10-level peak ranges (1.14–1.23 and 1.18–1.23) are printed by `fig_hierL_depth.py`.
- The headline table behind "48 of 54 runs" is `depth/headline_table.py` and `depth/phase2_table.py`.
- Every run is logged in [`depth/RESULTS_plan.md`](depth/RESULTS_plan.md).

## §4.1.4 and App. G–H: breadth, the feature toy

All scripts are in `breadth/` and need numpy and scipy only. Every item below can be read or redrawn from committed
files in `breadth/out/`. The scripts check the numbers they redraw against the paper and stop if they differ.

| Item | Redraw (seconds unless noted) | Output | Regenerate |
|---|---|---|---|
| **Fig. 2** onset window vs cluster size | `breadth/figures_onset_window.py` | `out/slides/H10_onset_window.png` | `breadth/width_analysis.py` (seconds; reads `out/s1_runs.json`) |
| **Table 2** largest safe onset | read `out/width_analysis.txt`, section 2 | — | `breadth/width_analysis.py` |
| **Fig. 3** each member blended, graded sizes | `breadth/figures_graded_bars.py` | `out/slides/H12_graded_bars.png` | `breadth/purity_fullness_chart.py --smoothers exact,pair_k0.5,pair_k0.25,pair_k0.5_cut12` (~12 CPU-h; `--smoke` for minutes) |
| **Tables 3, 4, 7** | read `out/purity_fullness_chart.txt`: Table 3 is the `pair_k0.5` block at q = 1; Table 4 is `pair_k0.5` at f = 1/64; Table 7 is the `pair_k0.5_cut12` block | — | same as Fig. 3 |
| **Fig. 4** keeping a cluster | `breadth/figures_reframe.py` (redraws figR1–R7) | `out/figR3_partners.png` | needs raw samples, see below |
| **Fig. 5** two-feature toy | `breadth/figures_slides.py F3` (~1 min) | `out/slides/F3_rectangle_toy.png` | same command |
| **Table 9**, H.8 tilt 0.003 rad, H.9 eigenvector 0.99 / 0.17 | read `out/rectangle_toy.txt` | — | `breadth/rectangle_toy.py` (~2–3 min) |
| H.2: nearest neighbour agrees on 10 of 24 features | read `out/ladder_count.txt` | — | `breadth/ladder_count.py` (seconds) |
| **Tables 1, 5, 6** | read `out/reframe_report.txt` and `out/s1c_report.txt` | — | needs raw samples, see below |
| **Table 8** | read `out/s1_r2a_report.txt` | — | needs raw samples, see below |

**Notes**

- **Raw samples.** Tables 1, 5, 6 and 8 and Fig. 4 re-score per-sample files in `breadth/out/raw/`, which are
  git-ignored. To rebuild them:

  ```bash
  .venv/bin/python breadth/simulator.py --stage s1 --resume    # 1,672 runs, ~20 CPU-h
  .venv/bin/python breadth/simulator.py --stage s1c --resume   # 132 runs, ~3.7 CPU-h
  .venv/bin/python breadth/simulator.py --stage r2a --resume   # 198 runs, ~0.85 CPU-h (Table 8 only)
  .venv/bin/python breadth/report_reframe.py --jobs 4          # Tables 1 and 6, Fig. 4's data
  .venv/bin/python breadth/report_s1c.py                       # Table 5
  cd breadth && ../.venv/bin/python report_s1_r2a.py           # Table 8 (needs Python >= 3.12)
  ```

- **`figures_slides.py`:** pass `F3`. With no argument it also tries panel F4, which needs files not in the
  repository.
- **`purity_fullness_chart.py`:** exits with code 1 after writing its outputs. Two exact-score checks are known to
  fail (lowest share 0.999); this is expected.
- **More detail:** [`breadth/README.md`](breadth/README.md) and [`breadth/REPORT_experiment_A.md`](breadth/REPORT_experiment_A.md)
  explain every measurement.

## §4.2 and App. I: FashionMNIST with the data-free gain cap

This part needs a GPU, or Modal. All results live in the run `s2c2`: Sneaker, Sandal | Shirt, Coat, a 4.45M-parameter
EDM U-Net.

The trained weights and sweep shards are on the Modal volume `smoothop-outputs`, under `sd_out/fmnist/s2c2/`. Fetch
the light files with:

```bash
python3 fmnist/store.py pull s2c2             # add --weights for the .pt files
```

### Regenerate (about 1 A100-hour on Modal)

```bash
# 1. train the U-Net (20k steps, ~14 min on an A100) and the offline classifier
python fmnist/train.py --classes "Sneaker,Sandal,Shirt,Coat" --run s2c2

# 2. κ x onset sweep over 8,192 noise seeds in 4 shards (run them in parallel on Modal: see fmnist/README.md)
for i in 0 1 2 3; do python fmnist/cap_sweep.py --run sd_out/fmnist/s2c2 --seed0 $((i*2048)) --n 2048 --batch 512 \
    --out sd_out/fmnist/s2c2/gaincap_prob; done

# 3. offline evaluation
python fmnist/cap_mixing.py --run sd_out/fmnist/s2c2 --shards sd_out/fmnist/s2c2/gaincap_prob   # mixing index (Figs. 6, 8)
for k in 0.25 2; do python fmnist/cap_outcomes.py --run sd_out/fmnist/s2c2 --n 512 --kappa $k \
    --out sd_out/fmnist/s2c2/gaincap/outcomes_k$k; done                                         # path outcomes (Fig. 9)
```

`paper_figs.py` reads the following inputs. The docstring at the top of each script gives its exact flags.

| Input | Made by | Used for |
|---|---|---|
| `gaincap_prob/shard_*.pt` | `cap_sweep.py` | Figs. 6, 7 |
| `gaincap_prob/mixing/` | `cap_mixing.py` | Figs. 6, 8 |
| `gaincap/outcomes_k0.25/`, `gaincap/outcomes_k2/` | `cap_outcomes.py` | Fig. 9 |
| `gaincap/umap_onset/projector.pkl` | `cap_record.py --out …/gaincap/traj_onset`, then `cap_onset_gif.py` | the UMAP path figure (not in the paper) |
| `gaincap/seed2056{,_late}/` | `cap_seed_gif.py --seed 2056` | the UMAP path figure (not in the paper) |

The single command `./scripts/run_fmnist.sh` trains and sweeps with the default settings. Its knobs are listed in the
script's header.

### Redraw

```bash
PYTHONPATH=. .venv/bin/python fmnist/paper_figs.py --run sd_out/fmnist/s2c2
```

It writes the paper's PNGs to `sd_out/fmnist/s2c2/paper_figs/`:

| Paper | File |
|---|---|
| Fig. 6 (κ-ladder, six seeds, onset 9) | `fig_mixing_kappa_ladder.png` |
| Fig. 7 (seed 2056, κ × onset) | `fig_traj_grid_seed2056.png` |
| Fig. 8 (coarse vs fine mixing index) | `fig_mixing_coarse_fine.png` |
| Fig. 9 (commitment window and path outcomes) | `fig_traj_commitment.png` |

Pass `--only <name>` to make one figure. [`fmnist/README.md`](fmnist/README.md) documents the gain cap, every
knob, and the Modal and SLURM launchers.

## §4.2: Stable Diffusion with two modes

The paper's Stable Diffusion paragraphs still point to slides 28–32 of the team deck (`slides/`). The experiments
behind them are self-contained in [`stable_diffusion/`](stable_diffusion/), which has its own environment and
Modal entry points. Each results document ends with a "Reproduce" section that lists every command and its Modal cost.

| Topic | Document | Committed figures |
|---|---|---|
| Smoothing level and timing on cat/dog, blind audit | `stable_diffusion/RESULTS_SMOOTHING.md` | `stable_diffusion/results/smoothing/` |
| Windows, close vs far modes, k = 3 and 4 | `stable_diffusion/RESULTS_MODESETS.md` | `stable_diffusion/results/sets/` |
| Do samples land on training points? | `stable_diffusion/RESULTS_MEMORIZATION.md` | `stable_diffusion/results/memo/` |
| Two-mode theory and its empirical test | `stable_diffusion/Paper/Two-Mode Theory.pdf`, `stable_diffusion/RESULTS.md` | `stable_diffusion/results/{gmm,toy,sd}/` |

The local parts (unit tests and the analytic Gaussian mixtures) cost nothing:
`cd stable_diffusion && pytest && PYTHONPATH=. python experiments/smoothing_gmm.py`.
