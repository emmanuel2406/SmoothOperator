# Novelty check (Dec 2026, done by a search agent; citations not yet spot-checked by hand)

| # | Claim | Verdict | Closest work |
|---|---|---|---|
| 1 | Smooth only between speciation and collapse -> novel in-class samples | Partial | Zhou, Zhang & Wright arXiv:2601.19285 (temperature smoothing switched on below sigma_collapse; no upper/speciation cutoff, no window analysis). Chen arXiv:2502.19499 (switch at t0 in (0, 1/kappa^2), unanalysed). Speciation timing used for guidance: Handke et al. arXiv:2602.09651, Ventura et al. arXiv:2602.00716 |
| 2 | Finite-N window law (simplex, one correlated-REM law for both levels) | Partial | Biroli et al. arXiv:2402.18491 (t_S, t_C at large d, n = e^{alpha d}); Achilli et al. arXiv:2502.09578, arXiv:2602.04404; Li & Chen arXiv:2403.01633 (bounds, K only in ln ln); Iguchi & Fearnhead arXiv:2608.19067 |
| 3 | Db/Dw of a representation predicts whether a creativity window exists (pixel vs latent) | Partial (concept in Li & Chen), application new | Li & Chen arXiv:2403.01633 |
| 4 | S-PL onset timing law (depth ~ r0, optimal onset, which level is blended) | Apparently new | Chen arXiv:2502.19499 lists this as future work |
| 5 | Temperature floor = mean shift to KDE modes, no interpolation; spatial smoothing interpolates | Partial | "From Modes to Memories" arXiv:2609.39648; arXiv:2506.10177. Tension: Zhou et al. report interpolation from kNN temperature smoothing |
| 6 | Weight decay ~ S-PL with earlier onset, smaller kappa; extrapolation outside hull | Partial | Chen arXiv:2502.19499 Fig. 2 (weight decay -> near-PL score); extrapolation not discussed |
| 7 | SDE vs ODE with smoothed score | Largely open | Baptista et al. arXiv:2501.15785; Gabriel et al. arXiv:2505.22841 |
| 8 | Four-component mixture theorem (smoothing in window -> within-group interpolation, coarse kept) | Apparently new | Chen (equally spaced points only); Li & Chen Thm 12 (exact score) |

Distinguish from training-time windows: Bonnaire et al. arXiv:2505.17638; Wang, Finn & Liu arXiv:2605.10019.

Must cite: Chen 2502.19499; Biroli et al. 2402.18491; Li & Chen 2403.01633; Zhou et al. 2601.19285; Achilli et al. 2502.09578, 2602.04404;
Sclocchi, Favero & Wyart 2402.16991; Kamb & Ganguli 2412.20292; Niedoba et al. 2411.19339; Lukoianov et al. 2509.09672;
Scarvelis, Borde & Solomon 2310.12395; Bonnaire et al. 2505.17638; 2609.39648.

## Composition results (check of Dec 5, from abstracts and some full texts; citations not yet spot-checked by hand)

| Our claim | Verdict | Closest prior work |
|---|---|---|
| Exact, temperature-smoothed and early-stopped denoisers make 0 unseen part combinations; block-local denoiser makes them at the independence rate (~45-50%) | Partial overlap: the mechanism is known; the explicit zeros and the calibration look new | Kamb & Ganguli 2024 (2412.20292); Niedoba et al. 2024 (2411.19339); Bradley et al. 2025 (2502.04549) |
| Trained: global MLP never composes; per-part MLPs and per-half U-Net do; misaligned blocks don't | Partial overlap (additive architectures) | Wiedemer et al. 2023 (2307.05596); Lachapelle et al. 2023 (2307.02598); Bradley 2025 (2509.16447) |
| Tilt tolerance theta* ~ 0.1 x (small/large part scale); smaller part breaks first | Apparently new | Nearest: Bradley et al. Lemma 5.7 (KL bound, not an angle law) |
| Granularity rule: merge -> no composing, cut a part -> chimeras, cut below finest level -> new detail | Systematic form apparently new; idea implicit | Bradley et al. (Factorized Conditionals); Kamb & Ganguli patch mosaics; Favero et al. 2025 (2502.12089) |
| Hybrid sampler (global above w, part-local below): novelty rate = style posterior mass on unseen styles at w | Apparently new; probably the strongest contribution | Nearby: time-dependent locality (Kamb & Ganguli; Niedoba; Bradley's remark) |
| Finding parts: PCA/k-means/dependence-ICA fail because parts are correlated; ICA + exclusivity grouping works at equal scales | Failure known; heuristic new but modest | Träuble et al. 2020 (2006.07886); Locatello et al. 2019; Leemann et al. 2023 (2206.13872) |

Also cite: Okawa et al. 2023 (2310.09336); Liang et al. 2024 (2408.13256); Scarvelis et al. 2023 (2310.12395); Lukoianov et al. 2025 (2509.09672); Lippl & Stachenfeld 2024 (2405.16391); Levine & Weiss 2026 (2605.16415); Jeong et al. 2026 (2605.00273); arXiv:2605.07078.
Main risk: Bradley et al. already give the theory that block-factorized scores compose, even in an unknown feature space. Present the composition results as quantitative tests of that framework; the tilt law and the hybrid window prediction are the new pieces.
