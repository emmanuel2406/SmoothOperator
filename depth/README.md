# Depth: when to switch smoothing on in a hierarchy (paper §4.1.3, Figs. 10–13)

This folder was Davin's `rerun/`. The question: on a hierarchical training set, which onset makes the most new samples
without changing class or group? Each level of the hierarchy has its own critical window, where the exact sampler
commits to that level. The answer is that the interpolation peak follows the **fine window**: about 1.15–1.23 fine
windows on Gaussian hierarchies of 3 to 14 levels, and on FashionMNIST class subsets.

Commands for each figure are in [`../REPRODUCE.md`](../REPRODUCE.md#413-depth-gaussian-hierarchies).

## Paper figures

| Paper | Plot script | Data in `out/` | Generator |
|---|---|---|---|
| Fig. 10 (switched sampler, A = 5a) | `fig1_schematic.py` | none: simulates inline | — |
| Fig. 11a (3 levels) | `fig_hier_levels.py` | `hier_G2C2_ratio3_d32.json` | `hier_cond.py` |
| Fig. 11b (4 levels, 3 seeds) | `fig_hier4_levels.py` | `hier4_S2G2C2M128_ratio3_d32_s{0,1,2}.json` | `hier4_cond.py` |
| Fig. 12 (4, 6, 10 levels) | `fig_hierL_depth.py` | the above, plus `hierL{6,10}_b2M128_ratio3_d32_s{0,1,2}.json` | `hierL_cond.py` |
| Fig. 13 (peak vs fine window, 202 classes) | `fig_gate2.py` | 11 `fmnist_cond_*.json`, 20 `hier_*.json` (listed in the script) | `fmnist_cond.py`, `hier_cond.py` |

Every plot script redraws in seconds from committed data.

## Code

| File | Role |
|---|---|
| `plan_toy.py` | The four-point toy with the switched sampler, and the closed forms for S-PL on it |
| `onset_lib.py` | Shared protocol for one condition: windows, onset sweep, metrics. Imports `EmpiricalScore` and `sample_ode` from `../fmnist/` |
| `hier_cond.py`, `hier4_cond.py`, `hierL_cond.py` | Gaussian hierarchies with 3, 4 and L levels |
| `fmnist_cond.py` | One FashionMNIST class subset (also MNIST and KMNIST) under the exact empirical score |
| `headline_table.py`, `phase2_table.py` | The headline table: best onset against the fine window and the exact S-PL solution |
| `compose_*.py`, `theory_*.py` | Composition experiments (new combinations of parts) and small theory experiments; see `RESULTS_composition.md` |
| `audit_1210/` | Referee checks of the theory and of each experiment's numbers |
| `theory/` | Critical-window and onset-rule checks across datasets, with their logs |
| `runs/` | The shell queues that launched every run, kept as the record of exact flags. They are zsh scripts; `mem_watch.sh` works only on macOS |
| `history/` | Plans, the talk's story, the literature notes and the theory extension. Partly out of date |

## Results

- [`RESULTS_plan.md`](RESULTS_plan.md): lab notes for every run, by plan item, each naming its script and output file.
  The paper's numbers trace back to it.
- [`RESULTS_composition.md`](RESULTS_composition.md): when the sampler makes new combinations of parts it has seen.

## Running

- **Working directory:** the scripts locate `out/` from their own path, so they run from any directory. The generators
  write to `out/`.
- **Device:** the generators use torch. Set `ONSET_DEVICE=cpu` (default order: MPS, then CPU) and
  `OMP_NUM_THREADS=2`. Costs range from seconds (4 levels) to hours (10 levels, all of Fig. 13's inputs); they are
  given in `REPRODUCE.md`.
- **Data:** `fmnist_cond.py` downloads FashionMNIST into `depth/data/` and trains a small classifier on first use.
- **`runs/` scripts:** they `cd` into `depth/` and run `.venv/bin/python` relative to it, so point that at your
  environment (e.g. `ln -s ../.venv depth/.venv`). Read one before reusing it; the commands in `REPRODUCE.md` are the
  plain equivalents.
