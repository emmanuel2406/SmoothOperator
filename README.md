# SmoothOperator

CS 2243 (Fall 2026) project: *Smooth Operator: Creativity from Interpolating at the Right Time*.

When should a diffusion sampler switch from the exact score to a smoothed score, so that samples
interpolate within a class (new poses, new dogs) without blending across classes (cat-dog ghosts)?

- `EXPERIMENTS.md`: theory (Chen's smoothed PL-ESF extended from points to Gaussian modes),
  particle-flow results, and the Stable Diffusion per-patch mixture protocol
- `experiments/pl_gmm_particles.py`: numpy particle-flow experiments (results in `experiments/results*.json`)
- `experiments/sd_patch_mixture.py`: per-patch gated score mixing in SD 1.5 (draft, needs a GPU)
- `experiments/critical_windows_toy.py`: critical windows on a helicopter / cat / labrador / poodle Gaussian tree
- `experiments/sd_critical_windows.py` + `analyze_windows.py`: the same windows measured in SD 1.5 (draft, needs a GPU)
- `CS_2243_Project_Proposal.pdf`, `exploratory_notes.tm`: proposal and notes
- `google-score-smoothing/`: submodule, code for Chen (ICLR 2026)

```bash
git clone --recurse-submodules https://github.com/emmanuel2406/SmoothOperator.git
python3 experiments/pl_gmm_particles.py
```
