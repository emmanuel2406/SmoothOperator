# Fixes for the team's documents, 10 December

These are edits to files my teammates own on `main`. I did not edit them. Each item gives the place, the text there now, and a replacement to paste.

## EXPERIMENTS.md: 2 status rows and 4 unticked toys are out of date

**Status table, row 3.** Now: "Script drafted (`archive/sd_patch_mixture/sd_patch_mixture.py`), **not run yet** (needs a GPU machine)". Replacement:

> Run on GPU. Findings in `README.md`: κ from 0.5 to 4 gives hybrids with at most 17% of patches undecided, and timing matters more than the gate.

**Status table, row 4.** Now: "SD protocol drafted (`archive/sd_patch_mixture/sd_critical_windows.py`), **not run yet**". Replacement:

> Gaussian toy run. Protocol B run: commit levels 3.7, 2.1 and 1.6 (50 DDIM steps, 16 seeds). Davin's rerun measures them with intervals at 25 steps and 8 seeds (`depth/out/sd/commit.json` on `davin-rerun`).

**Section 2.5, next toy experiments.** All four were run in `depth/` on `davin-rerun`. Tick them and add the pointer:

| Item | Where | Result |
|---|---|---|
| A = 50, a = 1 point masses | T1 and A3 in `depth/RESULTS_plan.md` | Best onset 2a / (κ + √(κ² + 2Λ)), 0.60a at κ = 0.5. 28% interpolants from it, against at most 0.5% from the start |
| Anisotropic and unequal modes | B1 | Each class peaks at 1.05 to 1.35 of its own fine window |
| Small ReLU network trained by score matching | D1 | Two-layer ReLU nets interpolate 34% with no onset to set, at coarse damage 0.18 |
| 2D hierarchy, two clusters of three modes | B2 | The peak sits at 0.53 fine windows in 2 dimensions and 1.25 from 16 up. In half-gaps it sits at 0.72 to 0.91 in every dimension |

## Section 4.1, prediction 5, needs one sentence on units

Now: "r₀ ≈ 0.3–0.4 × r_half(breed)". The toy result behind it holds in half-gaps. B2 puts the peak at 0.72 to 0.91 half-gaps in 2 to 64 dimensions. In window units it moves from 0.53 fine windows in 2 dimensions to 1.25 from 16 up, because the fine window falls as dimension grows (Theorem 7 of `depth/history/THEORY_extension.md`). Both data families put it at 1.22 fine windows at κ = 0.5. Suggested sentence:

> In half-gaps the best onset is 0.5 to 0.9 in every dimension. In window units it is 0.3 to 0.6 in one or two dimensions and about 1.2 in image dimensions.

## breadth/README.md: the tilt result is on `davin-rerun`

Now: "This is Davin's separate result. `history/PLAN.md` cites it; his script is not in this checkout." Replacement:

> This is Davin's separate result, on branch `davin-rerun`: `depth/theory_tilt.py`, `depth/theory_tilt_law.py` and `depth/theory_tilt_cutoff.py`, with outputs in `depth/out/theory_tilt*.json` and the write-up in `depth/RESULTS_composition.md`.

## PROOF_whole_example.md holds, and its first open question is answered

I rechecked every step by hand and numerically (`depth/audit_1210/daniel_proof_check.py`).

- Lemma 1 holds. Its Heun weights match one Heun step to 2·10⁻¹⁵ and sum to 1.
- Lemma 2, both parts of the theorem, and Corollaries 1 and 2 with the tolerance version hold.
- Every number in Section 4 reproduces: 0.11 and 0.37; [0.025, 0.075] and [0.01, 0.09]; 0.21a and 0.70a; 0.22a and 0.73a.
- The appendix holds. The blend stays constant along a fixed-pair flow to 6·10⁻¹⁵ in 8 dimensions. Formula (F) matches the integrated flow to 3·10⁻¹⁵ and its tail formula matches 400,000 draws to 0.0008.
- Check item 1: dx/dt = (x − D)/(2t) is the report's equation (2), since the score there is (D − x)/v.
- Check item 2: the appendix is the report's Theorem 11.1 in r instead of t, with λ = (1 + u₀/b(t₀))/2 in both.
- Check item 3, weight spread thinly over many non-siblings, stays open.

Suggested header line, replacing "**Not yet checked by the theory report's author**":

> Checked by hand and numerically on 10 December (`depth/audit_1210/daniel_proof_check.py` on `davin-rerun`). Section 6, item 3 stays open.
