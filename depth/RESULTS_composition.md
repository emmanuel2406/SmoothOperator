# Composition results (lab notes)

Question: when does a diffusion sampler make *new combinations* of parts it has seen, rather than copies or averages?
Data: parts with only half of the part-pairs ever seen in training.

## 1. Tree vs shared parts (synthetic)

| Test | Result | Files |
|---|---|---|
| Smoothing at one level of a 10-child tree | Floor width inside a window keeps all coarser levels and averages the finer ones into the node centre (switch at 0.8-0.9 x predicted commit level). Early stop gives blurry mixes. No new leaf-like samples | theory_tree_smooth |
| Shared parts: class x style, 50 of 100 pairs seen | Exact, floor, early stop: 0 new pairs. Part-by-part denoiser: 45-46% (all 50 unseen pairs). Random blocks: 0 | theory_compose |
| Switch from exact to part-by-part at noise w | New-pair rate rises smoothly with w (M3: 99% class kept with 32% new pairs at w = 2.7) | theory_compose |

## 2. Predicting the switch (window theory meets composition)

New-pair rate = mass the style posterior still puts on styles unseen with the committed class, at the switch.

| Data | Agreement |
|---|---|
| Synthetic (M2, M3) | within 0.06 everywhere, within 0.02 at large w |
| Two-digit MNIST (exact -> half-by-half) | within 0.076 raw; within 0.033 (mean 0.017) with the posterior read at 0.9 w |
| Two-digit MNIST, **trained** nets (memorising dense U-Net -> composing plain U-Net), prediction unchanged (exact half posteriors at 0.9 w) | within 0.079 (mean 0.036); exact at both ends (0.456 vs 0.432 at w = 80, 0.015 vs 0.017 at w = 0.03); over-predicts by 0.07-0.08 at w = 1.3-2.2. Switching late (w = 0.4) leaves 54% copies, early (w >= 3.8) none: the switch point sets copies vs new pairs |
| Same dense-model states, **exact** half-by-half below w | within **0.018** at every w (8 switch points). So the prediction is exact for a trained memoriser above w; the 0.07 mid-range gap is the trained U-Net below w, which still couples the halves at w = 1.3-2.2 and partly keeps the seen pair. Changing the read width (0.5-1.0 w) does not remove it (max error 0.075-0.085) |
| Causal check: same dense states, **trained per-half U-Net** below w (cannot couple the halves) | within **0.022** (mean 0.011) at all 11 switch points; the 0.07 gap closes. Removing cross-half coupling from the trained net restores the prediction: the gap was coupling, not training error |

The prediction is slightly high because the deterministic ODE settles on the leading option more often than the posterior suggests. Files: theory_hybrid_pred, compose_hybrid_images(_fine), compose_hybrid_trained(_refit, _half), compose_hybrid_halves.

## 3. How precisely the parts must be found

| Test | Result | Files |
|---|---|---|
| Find parts from rotated data | PCA, k-means, dependence-ICA: 0 new pairs (parts are correlated in training). ICA grouped by "never active together": 19% at equal scales (98% recovery), 4% at unequal | theory_findparts |
| Tilt the true blocks by theta | Composition collapses in one step | theory_tilt |
| Tolerance law | theta at half-collapse = (0.93-1.05) x q x (small scale / large scale), q = cleanliness cut-off; 6 scale ratios x 3 cut-offs. Equivalent: tilt theta contaminates the smaller part by theta x (large/small) of its size | theory_tilt_law, theory_tilt_cutoff |
| Granularity | Merge parts: 0 new pairs. Cut a part in two: broken parts (50% clean). Cut below the finest level: harmless, makes new detail | theory_granularity |

## 4. Trained denoisers

| Model | New pairs (share of confident samples) | Files |
|---|---|---|
| Synthetic: one MLP (axis or rotated), 30k steps | 0 (no copies; new samples within seen pairs) | theory_learned |
| Synthetic: per-part MLPs | 46% (both scale settings) | theory_learned |
| Synthetic: per-block MLPs on random blocks | 0 | theory_learned |
| Two-digit MNIST: exact | copies (1.3-1.7% judge misreads) | compose_images |
| Two-digit MNIST: half-by-half exact | 45% | compose_images |
| Two-digit MNIST: U-Net per half, 12k | 46% (79% confident) | compose_unet |
| Two-digit MNIST: U-Net whole image, 12k | 43% (78% confident) | compose_unet |
| Two-digit MNIST: U-Net top/bottom halves, 12k | 34% (44% confident): digits stitched from unrelated tops and bottoms, i.e. the "cut through a part" failure of section 3 on real images | compose_unet |
| Two-digit MNIST: U-Net + fully connected bottleneck, 4k | **8%** (82% confident), 21% copies: a global pathway learns the seen pairs and starts memorising | compose_global |
| Two-digit MNIST: MLP (width 1024), 12k | **9%** (48% confident), 0 copies, 44% new within seen pairs: same as the synthetic MLP, learns the pairs without memorising | compose_global2 |
| Two-digit MNIST: plain U-Net whole image, 24k | **42%** (80% confident, 49/50 pairs), 0.2% copies: twice the training changes nothing; locality, not training length, keeps it composing | compose_global2 |
| Two-digit MNIST: U-Net + fully connected bottleneck, 12k | **1%** (judge floor), **91% copies**: one global layer turns a composing U-Net into a memoriser (plain U-Net at 12k: 0 copies, 43%) | compose_global |

Cross-half coupling (how much one half's denoised output depends on the other half's input; JVP probes, ratio to self-dependence; compose_coupling):

| noise s | 20 | 5.7 | 2.9 | 2.2 | 1.7 | 1.3 | 1.0 | 0.6 | 0.1 |
|---|---|---|---|---|---|---|---|---|---|
| plain U-Net (composes) | 0.13 | 0.11 | 0.13 | 0.14 | 0.17 | 0.20 | 0.23 | 0.24 | 0.13 |
| dense U-Net (memorises) | 0.29 | 0.44 | 0.59 | 0.64 | 0.66 | 0.72 | 0.70 | 0.63 | 0.20 |
| exact whole-image | 0.30 | 0.66 | 0.90 | 0.9 | 1.1 | 1.1 | 1.1 | 0 (committed) | 0 |

The plain U-Net is never fully local: coupling about 0.12, rising to 0.2-0.24 at s = 0.6-1.3. That is the range where the trained switch falls 0.07 below the prediction. The dense layer raises coupling 3-5x, to near the exact (memorising) level.

Dose-response (compose_coupling_dose): whole-path sampling with (1 - lam) x per-half U-Net + lam x other net.

| mix | coupling s=1.3 / 3.8 | unseen share | distinct new pairs | copies | new within seen pairs |
|---|---|---|---|---|---|
| per-half only | 0 / 0 | 0.47 | 50/50 | 0 | 0.41 |
| + dense 0.1 | 0.05 / 0.05 | 0.43 | 49 | 0 | 0.45 |
| + dense 0.2 | 0.11 / 0.12 | 0.36 | 48 | 0 | 0.51 |
| + dense 0.3 | 0.18 / 0.18 | 0.33 | 43 | 0.01 | 0.53 |
| + dense 0.5 | 0.37 / 0.29 | 0.13 | 33 | 0.24 | 0.52 |
| + dense 0.7 | 0.52 / 0.41 | 0.05 | 18 | 0.64 | 0.26 |
| dense only | 0.70 / 0.53 | 0.02 | 8 | 0.89 | 0.08 |
| + plain 0.5 | 0.10 / 0.06 | 0.45 | 48 | 0 | 0.44 |
| plain only | 0.19 / 0.12 | 0.43 | 49 | 0 | 0.45 |

Two stages as coupling grows: first new pairs turn into new images of seen pairs (copies stay 0 up to lam 0.3), then those turn into copies (lam >= 0.5). Coupling size is not the whole story: plain U-Net and dense 0.3 have similar coupling at s = 1.3 (0.19 vs 0.18) but 0.43 vs 0.33 unseen. The plain net's coupling is weaker at high noise (0.12 vs 0.18 at s = 3.8), where the pair is decided, and need not carry pair identity.

Reverse switch (compose_reverse_switch): per-half U-Net ABOVE w, dense memoriser BELOW w (same start noise).

| w | 9.6 | 3.8 | 2.2 | 1.3 | 1.0 | 0.4 | 0.03 |
|---|---|---|---|---|---|---|---|
| unseen share, reverse (local -> memoriser) | 0.02 | 0.02 | 0.02 | 0.04 | 0.04 | 0.11 | 0.46 |
| copies, reverse | 0.89 | 0.86 | 0.84 | 0.79 | 0.74 | 0.35 | 0 |
| unseen share, forward (memoriser -> local) | 0.46 | 0.44 | 0.41 | 0.31 | 0.25 | 0.07 | 0.02 |

Not symmetric. Unseen pairs made by the local net are wiped out by a memoriser running only below w = 1 (4% left, 74% copies): the memoriser rewrites one half to reach the nearest training image. So an unseen pair is not a resting point of a memorising denoiser even at low noise; the coupling must be absent all the way down, not only while the pair is decided. Only below w ~ 0.4 is the image too settled to be rewritten. Correction to the dose-response reading: weaker coupling at high noise is not enough by itself.

Why late memorisation wins (compose_reverse_exact). Exact whole-image denoiser below w: if D(x) = nearest training image y, the ODE gives x(s) = y + (x - y) s / w, so it lands exactly on y from any w > 0. Measured: 100% copies for every w from 2.9 down to 0.008 (unseen 0.2-1.9%); composition survives only when the last 1-2 sampler steps are left (w <= 0.004). The trained dense net is a leaky version: it moves a fraction f(s) of the exact pull toward y, f = 0.99, 0.96, 0.82, 0.56, 0.32, 0.09 at s = 2, 1, 0.4, 0.2, 0.1, 0.03. Then the gap left is exp(-integral_0^w f(s) ds/s): 0.88, 0.69, 0.32, 0.14, 0.07 at w = 0.03, 0.1, 0.4, 1, 2, which tracks copies in the reverse switch (0, -, 35%, 74%, ~85%). So the trained copier lets late unseen pairs survive only because it under-fits the very-low-noise pull, not because the pair is 'decided'.

More data (compose_datasize, 40 images per seen pair = 2000 images, 12k steps; earlier rows used 10 per pair):

| model | images/pair | unseen share | distinct new pairs | copies | new within seen pairs |
|---|---|---|---|---|---|
| U-Net + dense layer | 10 | 0.01 | 8 | 0.91 | 0.08 |
| U-Net + dense layer | 40 | **0.17** | 45 | **0.001** | **0.64** |
| plain U-Net | 10 | 0.43 | 48 | 0 | 0.44 |
| plain U-Net | 40 | 0.42 | 49 | 0 | 0.40 |

4x the data stops the dense net memorising (copies 91% -> 0.1%), but it does not make it compose like the plain net: it now generalises mainly within the seen pairs (64%), i.e. it learns the pair distribution, the first stage of the dose-response. The plain net is unaffected by data size. Composition comes from the architecture's locality, not from escaping memorisation. Caveat checked (compose_datasize_long): trained on, the dense net on 40/pair memorises after all.

| dense net, 40/pair | 12k | 24k | 48k (same passes per image as 10/pair at 12k) |
|---|---|---|---|
| unseen share | 0.17 | 0.085 | 0.058 |
| copies | 0.001 | 0.12 | 0.45 |
| new within seen pairs | 0.64 | 0.67 | 0.41 |

So more data only delays memorisation (copies 91% at 10/pair vs 45% at 40/pair after the same number of passes), and the unseen share falls throughout. Along the way the net passes through the 'learns the pair distribution' stage (12k-24k) before copying: generalisation within seen pairs and composition are different things, and the dense net only ever gets the first. The plain U-Net composes at 42-43% regardless.

Overlapping parts (compose_overlap): the right digit slid K px over the left (pixelwise max, canvas 28 x (56-K)); plain whole-image U-Net, 12k steps. Judged by two MLP judges (left / right digit) trained on overlapped composites of all 100 pairs (held-out accuracy 0.95-0.98; misread-as-unseen rate on training images 0.018-0.036).

| overlap K (px) | 0 | 8 | 14 | 20 |
|---|---|---|---|---|
| unseen share | 0.43 / 0.44 (2 seeds) | 0.36 | 0.26 / 0.29 (2 seeds) | 0.18 |
| distinct new pairs | 48 | 49 | 47 | 43 |
| copies | 0 | 0 | 0.014 | 0.024 |
| new within seen pairs | 0.45 | 0.54 | 0.58 | 0.57 |

Composition falls roughly linearly with overlap (about 1.3 points per pixel), and the lost share moves to new images of seen pairs, not copies. Locality composes only as far as the parts are spatially separate: the image version of the tilt / granularity results. K = 28 (full overlap) is not measurable this way: with a pixelwise max, nothing marks which digit is 'left', so the judges are at chance (0.50 held-out, 27% misreads on training images). A fair version needs the digits distinguishable (e.g. different intensity). Seed repeats (new init and sampling noise): K = 0 gives 0.427 / 0.444, K = 14 gives 0.261 / 0.286, so the seed spread (about 0.02) is far below the 0.16 drop.

Small conv nets (11-px field) and an under-trained MLP made strokes or noise, so their numbers were discarded (out/compose_images_smallnets.*).

## Literature position (see LITERATURE.md)
Block-factorized scores composing is known (Bradley et al. 2025; Kamb & Ganguli 2024; additive decoders). Apparently new: the tilt tolerance law and the switch prediction linking critical windows to the new-combination rate.
