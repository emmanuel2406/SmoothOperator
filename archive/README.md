# Archive: earlier work that is not in the paper

Kept for the record. Nothing in the paper depends on these files.

| Path | What it is |
|---|---|
| `CS_2243_Project_Proposal.pdf` | The project proposal |
| `exploratory_notes.tm` | Early notes (TeXmacs) |
| `sd_patch_mixture/` | The first Stable Diffusion approach: per-patch gated mixing of two prompts' scores in SD 1.5, with a time-scaled S-PL gate |
| `sd_patch_mixture/EXPERIMENTS.md` | That approach's theory and results, including the class-tree critical windows measured by prompt switching |
| `sd_patch_mixture/scripts/` | Its SLURM and run scripts |

The two-mode Stable Diffusion experiments in the paper are in `stable_diffusion/`.

To run the old pipeline: `python archive/sd_patch_mixture/sd_patch_mixture.py --gate splt …` (CUDA GPU). The
scripts' docstrings give the flags. Outputs go to `sd_out/`.
