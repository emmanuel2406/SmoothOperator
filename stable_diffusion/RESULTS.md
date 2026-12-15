# Empirical test of the two-mode theory: results

This is an empirical test of `Paper/Two-Mode Theory.tex`, using Stable Diffusion 1.5 with two modes, "a photo of a cat" and "a photo of a dog", weighted π = (0.5, 0.5).
- The SD runs ran on Modal H100s in the `Diffusion-Creativity` environment. Total billed: **$22.28**. That breaks down as $20.49 for the SD app, including about $0.30 lost to one crash loop at startup, and $1.78 for the MNIST runs.
- The Gaussian-mixture experiments ran locally on CPU.
- Raw numbers are in `results/gmm/summary.json`, `results/toy/summary.json` and `results/sd/summary.json`.

## Verdict by claim

| Claim | Test | Result | Verdict |
|---|---|---|---|
| **Theorem 1**: mixture score = Σγ_j × component score | Analytic mixture, autograd score versus the posterior-weighted form | Agree to 1e-10 at every t | **Holds (exact)** |
| **Prop 3**: Bayes recursion tracks γ(z_t,t) | Analytic mixture, starting from the exact posterior | Mean \|γ̂−γ\| is 4e-4 (N=50), 1e-4 (N=250) and 2e-5 (N=1000) in 2-D; 4.5e-4 → 1.0e-4 at 16,384-D with a covariance gap | **Holds.** The residual from the Gaussian-kernel approximation is real but small, and it shrinks with N as claim 6 predicts |
| **Corollary / E4** with exact ingredients | Exact-posterior sampler against the autograd mixture-score sampler, shared noise | Identical trajectories, gap under 1e-9 (unit test) | **Holds** |
| **Start error** (approximation ii, starting at λ) | Analytic mixture at 16,384-D, ‖Δm‖ = 25 | Starting log-odds std 1.85. Path KL is about 0.22 at every N, so more steps don't remove it. **23–31% of trajectories end in a different mode** than the exact sampler under shared noise. The output distribution (E1) is still preserved. | **Significant in the toy case**; the paper's "close to λ" was too optimistic |
| | SD (V1): calibrated classifier at z_T | Classifier log-odds std 0.14, mean \|γ−λ\| = 0.026 | **Small for SD.** This is a lower bound, since the classifier is only ~55% accurate at t > 950 |
| | SD: classifier start (R6) vs λ start (R2), same z_T and noise | 4.3% (CI 2.5–6.1%) of trajectories end in a different mode; the output distributions are indistinguishable (KID −0.4 ± 0.5) | Start error changes individual trajectories (E3/E4), not the output distribution (E1) |
| **Lemma 1** (finite capacity) | MNIST digits 4 vs 9: mixture sampler on a 10-class conditional DDPM vs two-class unconditional DDPMs trained on 4s and 9s only | KID (×10³) is 2.2 and 3.0 against the two-class models, below their own seed-to-seed gap of 4.7. Fraction of 4s: 0.491 vs 0.495 and 0.478 (real data 0.494) | **Passes** the paper's acceptance criterion |
| **Remark 4(a)**: fixed-weight averaging gives hybrids | Analytic mixture | 44% of 2-D samples land between the modes; per-mode variance ratio 5.8 (data gives 1.0); mode fraction skewed to 0.99 at 16,384-D | **Confirmed** |
| **Remark 4(b)**: label-first matches outputs (E1) but not mechanism (E4) | Analytic mixture, shared noise | Same output distribution; ~50% of trajectories end in a different mode than the exact sampler | **Confirmed** |
| | SD (V3): mixture R2 vs label-first R3, both N=1000 | KID −2.1 ± 1.8 ×10³ (split-half baseline −0.2 ± 0.4; cat vs dog 987). Cat fraction 0.500 vs 0.499; off-mode 4.9% vs 5.5% | **Same output distribution (E1)** |
| **E3**: uncertainty over the mode is resolved during denoising | SD (V2): R2 posterior traces, n = 1,024 | Starts at 0.5 and settles (max w > 0.99) at median t = 654 (10–90%: 466–787). Only 0.3% settle before t = 900; 1.4% switch sides after reaching 0.99 | **Behaves as the theory describes**: no label is committed up front, and uncertainty resolves as coarse structure forms |
| | SD (V2b): is w_t a calibrated predictor of the final mode (martingale check)? | Calibration error ≤ 0.04 at every t. At t = 849, w ≈ 0.25 / 0.45 / 0.85 end as cats 29% / 44% / 83% of the time | **Self-consistent.** This is necessary for w_t = γ(z_t,t), though not sufficient |
| | SD (V5): Bayes-tracked vs SD-feature classifier on shared trajectories | Argmax agreement rises from chance (t ≥ 850) to 0.94 (t ≤ 100), which is the classifier's own accuracy ceiling. Bayes becomes confident earlier (at t = 599: 73% vs 36% with w > 0.9) | Consistent, but the classifier is too weak to tell whether Bayes is overconfident mid-trajectory |
| **A1** in practice (V6) | SD alone at guidance 1 (R1) | Cat caption: 92.5% cats, 4.3% off-mode. Dog caption: 95.1% dogs, 9.4% off-mode | **Measurably violated.** This is the "conditional error" term in Prop 5, set by SD itself |
| **Step count** (V4) | R4 (N=250) vs R2 (N=1000), disjoint seeds | KID 2.3 ± 0.6 ×10³; posterior settles at median t = 635 vs 654 | Small but detectable step-count effect |
| **Numerics** | R5: fp16 vs fp32 UNet, same seeds | Mean max \|Δw\| = 0.034 along trajectories; 0 final-mode flips; z₀ RMS gap 0.008 | **fp16 is fine** |

## Caveats

- **There is no ground-truth M_A for SD.** E1 is tested against label-first sampling, which is exact only under A1 in the small-step limit. E3 is tested only through necessary conditions (V2b martingale calibration, V5 agreement), not directly.
- **The classifier is limited by data.** The CNN trained from scratch overfit, and the head on frozen SD features reaches 91% at t < 50, about the ceiling set by caption-label noise. Its high-t accuracy is weak, so V1's 0.14 log-odds std is likely an underestimate.
- **KID uses features chosen for this project.** SD runs use CLIP ViT-B/32 features standardized on R1, and MNIST runs use features from a small MNIST CNN. The sample sizes are 512–1,024. Comparisons are relative (split-half and cat-vs-dog give the scale), not standard FID/KID values.
- **SD's terminal SNR is nonzero.** Starting from N(0,I) instead of p_{A,T} biases mode proportions under deterministic sampling (this showed up in the 2-D DDIM test: a mean error of 0.22 dropped to 0.03 when starting from p_{A,T}). M_A "as sampled" shares this bias, as the paper assumes.

## Reproduce

See `README.md`. Every Modal command goes through `scripts/m`, which pins `MODAL_ENVIRONMENT=Diffusion-Creativity`. `python scripts/spend.py` reports billed spend for this environment, current partial hour included.
