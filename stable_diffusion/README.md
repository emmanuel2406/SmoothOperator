# Stable Diffusion with two modes (paper §4.2)

This folder was `sd-two-mode/`. It is self-contained, with its own environment, tests and Modal entry points. Run its
commands from inside this folder. The paper's Stable Diffusion paragraphs still point to slides 28–32 of the team
deck (`../slides/`). The results behind them:

| Topic | Document | Figures |
|---|---|---|
| Smoothing level and timing on cat/dog, blind audit | [`RESULTS_SMOOTHING.md`](RESULTS_SMOOTHING.md) | `results/smoothing/` |
| Windows, close vs far modes, k = 3 and 4 | [`RESULTS_MODESETS.md`](RESULTS_MODESETS.md) | `results/sets/` |
| Do samples land on training points? | [`RESULTS_MEMORIZATION.md`](RESULTS_MEMORIZATION.md) | `results/memo/` |
| Two-mode theory and its test | `Paper/Two-Mode Theory.pdf`, [`RESULTS.md`](RESULTS.md) | `results/{gmm,toy,sd}/` |

---

## Two-mode Stable Diffusion: empirical test

An empirical test of `Paper/Two-Mode Theory.tex`. The design keeps cost low: the math is tested locally on analytic Gaussian mixtures, and only the runs that need Stable Diffusion go to Modal H100s.

## Environment

The virtualenv lives on the Linux filesystem, because `/mnt/c` is very slow under WSL:

```bash
python3 -m venv ~/.venvs/sd-two-mode
~/.venvs/stable_diffusion/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
~/.venvs/stable_diffusion/bin/pip install numpy scipy matplotlib pytest "modal<1.7"
source ~/.venvs/stable_diffusion/bin/activate
```

The `modal<1.7` pin is there because Modal 1.7 drops local Python 3.10.

## Run order

All Modal commands go through `scripts/m`, which pins `MODAL_ENVIRONMENT=Diffusion-Creativity`; the entrypoints refuse to run without it. Run `python scripts/spend.py` before and after launches to see this environment's billed spend, current partial hour included.

| Step | Where | Command | Actual cost |
|---|---|---|---|
| Unit tests | local | `pytest` | $0 |
| Phase 0a: Gaussian mixtures | local CPU, ~1.5 h | `PYTHONPATH=. python experiments/gmm.py` | $0 |
| Phase 0b: MNIST | Modal | `scripts/m run experiments/toy_ddpm.py` | $1.78 |
| Phase 0b evaluation | local | `scripts/m volume get kmode-toy samples.pt results/toy/` then `python eval/toy_eval.py` | $0 |
| Startup check, then R0 smoke | Modal | `scripts/m run modal_app.py --run check`, then `--run smoke` | <$0.50 |
| R1–R5 | Modal | `scripts/m run modal_app.py --run r1` (then r2, r3, r4, r5) | ~$15 |
| Classifier (SD-feature head) | Modal | `scripts/m run modal_app.py --run clf2` | ~$1 |
| V5 and R6 | Modal | `--run v5` and `--run r6` | ~$4 |
| Download | local | `scripts/m volume get kmode-outputs <run> results/sd/` (for each run, plus `v5` and `clf`) | $0 |
| Analysis (V1–V6) | local | `PYTHONPATH=. python eval/analyze.py` | $0 |

**Score-smoothing experiment** (details and findings in `RESULTS_SMOOTHING.md`, which has the full command list):

| Step | Where | Command | Actual cost |
|---|---|---|---|
| Analytic anchor | local CPU | `PYTHONPATH=. python experiments/smoothing_gmm.py` | $0 |
| Reference scores, trunks | Modal | `scripts/m run modal_app.py --run s_ref`, then `--run s_trunk --mode caption` | ~$4 with the pilot |
| Branch grid (96 jobs) | Modal | `scripts/m run --detach modal_app.py --run s_branch --mode caption --spawn` | ~$16 |
| Analysis, inspection, blind audit | local | `eval/smoothing_analyze.py`, `smoothing_inspect.py`, `smoothing_audit.py` | $0 |

**Mode-set experiments: windows, distance, k = 3 and 4** (findings and full command list in `RESULTS_MODESETS.md`):

| Step | Where | Command | Actual cost |
|---|---|---|---|
| Smoke test, references, judge validation | Modal | `scripts/m run modal_sets.py --run smoke`, then `refs`, then `validate` | ~$1 |
| All sampling (36 jobs) | Modal | `scripts/m run --detach modal_sets.py --run all --spawn` | ~$19 |
| Judge | Modal | `scripts/m run --detach modal_sets.py --run judge --spawn` | ~$4 |
| Analysis, blind audit, figures | local | `eval/sets_analyze.py`, `eval/sets_audit.py`, `eval/sets_plots.py` | $0 |

**Memorization experiment:** do samples land on training points? (`RESULTS_MEMORIZATION.md`; ~$6): `modal_memo.py`, `eval/memo_analyze.py`, `eval/memo_plots.py`, and the local exact-score pilot `experiments/memo_exact_score.py`.

For long grids, use `--detach --spawn`. A detached run driven by the local client's `map` stops after the first wave if the local client dies.

The workspace allowed 4 H100s at once, so expect R2 and R3 to take about 40–50 min of wall time each.
See `RESULTS.md` for the findings.

## Files

- `kmode/sampler.py`: Algorithm 1 (mixture plus Bayes tracking), plus label-first, fixed-weight and DDIM samplers. These are model-agnostic.
- `kmode/gmm.py`: an analytic diagonal Gaussian mixture under the forward process.
- `kmode/sd_eps.py`: the UNet adapter (batching and caption pairing).
- `kmode/classifier.py`: noisy-latent classifiers q_φ(j | z_t, t). The CNN trained from scratch overfit; the one used is the `FeatureHead` on frozen SD UNet mid-block features, with per-time-bin temperature calibration.
- `modal_app.py`: the SD runs. Each job decodes its latents and computes CLIP features on the GPU, so only small tensors are downloaded.
- `eval/`: KID, the MNIST evaluation and the SD analysis.
- Smoothing code:
  - `kmode/smoothing.py`: the trunk/branch runner, `tempered` levels and lazy noise.
  - `kmode/content_modes.py`: the prompt-free (classifier) mode construction.
  - `kmode/labels.py`: the CLIP label prompts.
  - `experiments/smoothing_gmm.py`: the analytic anchor.
  - `eval/smoothing_*.py`: analysis, decoded inspection, the hybrid-prompt check and the blind audit.
- Mode-set code:
  - `modal_sets.py`: sampling for any list of captions, plus the DINOv2 / CLIP / vision-language judge.
  - `kmode/smoothing.py` (`run_cells`): smoothing windows, with the trunk and all its branches in one process.
  - `eval/sets_*.py`: per-sample measures, summaries, blind audit, figures and image sheets.
