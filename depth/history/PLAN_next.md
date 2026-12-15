# Smooth Operator next steps

This plan follows `PLAN.md` and `RESULTS_plan.md`. It proposes 14 items. Each one names the headline cell or gap it moves. I ran no experiment for it. I only read stored curves in `out/`.

## The claim holds as a plateau from 0.95 to 1.5 fine windows, and 3 gaps limit it

The claim now reads as follows. Under S-PL at κ = 0.5, new images peak when smoothing starts near 1.2 fine windows. In Gaussian hierarchies no sample changes class there, at 4, 6 and 10 levels. On FashionMNIST the 10% damage limit comes first in 8 of 11 sets, so the best onset is lower.

Three gaps limit it most.

1. **The peak is resolved to one grid step.** The onset grid steps by a factor 1.25. All 9 runs at 4, 6 and 10 levels peak on the same grid index, near 0.75 half-gaps. The quoted 1.14 to 1.23 is the seed spread of the fine window under one fixed grid point. Its neighbours sit near 0.95 and 1.5 fine windows. I at those neighbours is 0.02 to 0.05 below the peak, and one binomial standard error at 512 trajectories is 0.02.
2. **The FashionMNIST damage limit rests on the 0.8 confidence rule.** On the base set L is 0.125 at the peak. Of that, 0.111 is samples with confidence below 0.8. Confident class flips are 0.014. Real unseen images average 0.89 confidence, so the rule sits close to real images.
3. **The constant 1.2 has no derivation.** Theorem 9 puts the peak at 0.85 to 0.97 fine windows for the effective K of these sets. It misses by 0.3 to 0.4. The same theorem says the peak moves with the number of competitors, so 1.2 may belong to 128 points per class in 32 dimensions.

Two further limits are known and stay open. S-PL interpolants are pixel blends, and interpolants that pass the detector peak at 0.31 fine windows. The Stable Diffusion row has no best-onset cell.

## 5 facts from stored curves that change how I read the results

I computed these from `out/*.json` and the two saved `_outputs.npz` files.

| Fact | Value | Source |
|---|---|---|
| Onsets with I within 0.03 of the peak, hierarchies | 0.95 to 1.49 fine windows, median over the 6 runs at 6 and 10 levels | `hierL6_*`, `hierL10_*` |
| Same, FashionMNIST | 0.85 to 1.49 fine windows, median over 11 sets | `fmnist_cond_*` |
| Parabola through the 3 points at the peak, 24 three-level hierarchies on other grids | 1.09 to 1.29 fine windows | `hier_G2C*` |
| Onset where confident flips alone reach 0.1, base set | about 2.3 fine windows, against 1.0 with the confidence rule | `fmnist_cond_s2c2_full_outputs.npz` |
| Peak under copy tolerances 0.025 to 0.4, base set | 1.10 to 1.35 fine windows, one grid step | same file |

The three-level grids differ from the deep ones, and the fitted peak still lands near 1.2. So the centre is sound to about 0.1. The claim I can defend today is a plateau a factor 1.6 wide, centred at 1.2.

## 14 proposals, 5 of them to do next

| Rank | ID | Proposal | Group | Moves | CPU hours | Peak RAM | Priority |
|---|---|---|---|---|---|---|---|
| 1 | R1 | Damage under 5 confidence thresholds and 3 classifiers | Test | FashionMNIST best onset, gap 3, open decision 3 | 2 to 3 | under 3 GB | Do next |
| 2 | X1 | Dense onset band with 2,048 trajectories | Experiment | Hierarchy and FashionMNIST best onset measured, gap 4 | 4 to 7 | 2.3 GB | Do next |
| 3 | T-A | Peak location with unequal neighbour distances | Theory | Best onset predicted, both rows | 0.2 | under 1 GB | Do next |
| 4 | X2 | Deep hierarchies with crowded windows | Experiment | Hierarchy row, risk 4 | 3 to 6 | 2.3 GB | Do next |
| 5 | T-B | Damage at the peak from distances alone | Theory | FashionMNIST best onset predicted, gap 3 | 0.2 | under 1 GB | Do next |
| 6 | R2 | Per-level decay with 16 times the trajectories | Test | Hierarchy row | 3 | 1 GB | Worth doing |
| 7 | R3 | Copy tolerance and depth cap on stored outputs | Test | Gap 5 | 0.1 | under 1 GB | Worth doing |
| 8 | T-C | Best onset for depth-capped interpolants | Theory | Gap 5, toy and FashionMNIST predicted | 0 | none | Worth doing |
| 9 | T-D | A certificate for pair changes | Theory | Risk 2, gap 3 | 0.2 | under 2 GB | Worth doing |
| 10 | X3 | A second real dataset | Experiment | FashionMNIST row, gap 4 | 1 to 4 | under 3 GB | Worth doing |
| 11 | X4 | A learned-score row from stored outputs | Experiment | Gap 6, a fifth row | 0.5 | under 2 GB | Worth doing |
| 12 | T-E | The per-level factor in closed form | Theory | Hierarchy row | 0.2 | under 1 GB | Worth doing |
| 13 | X5 | Hierarchies past 14 levels | Experiment | Hierarchy row | 2 to 48 | 9 GB without chunking | Parked |
| 14 | X6 | Stable Diffusion metric on stored images | Experiment | Gap 7 | 0.5 | under 4 GB | Parked |

The two known follow-ups are not in this count. They are the float64 rerun of the forward predictor on FashionMNIST and the per-trajectory onset rule. Both stay in the order of work below.

## Experiments

### X1. A dense band resolves the peak to 5% instead of 25%

**Question.** Is the peak at 1.2 fine windows, or anywhere from 0.95 to 1.5?

**Setup.** I add two options to `run_condition`: an onset range, and a start seed separate from the data seed. I run 16 onsets from 0.7 to 1.9 fine windows, a step of 1.07. I run 4 start batches of 512 on each training set. I do this at 4, 6 and 10 levels, on the queued controls at 32 and 8 points per class, and on the 11 FashionMNIST sets with outputs saved. I include κ = 0.25, 0.5, 0.75 and 1 to test the T1 factor between κ values, which FashionMNIST missed in O1.

**Strengthens.** The fitted peak stays within 0.1 of 1.2 across depth, and the 90% bootstrap interval is narrower than 0.15.

**Breaks.** The peak drifts with depth inside the old grid step. Or the curve is flat within noise from 0.95 to 1.5, in which case I report a plateau and drop the constant.

**Artifact it catches.** Grid snapping. The grid starts at 0.1 half-gaps in every run, so every run tests the same multiples of the half-gap. The queued controls share this. A change from 128 to 8 points per class should move the peak by about one grid step, so the default grid cannot show it cleanly.

**Cost.** A 6-level run takes 1 minute. A 10-level seed took 32 minutes to 3 hours for 59 onsets, so 16 onsets in 4 batches cost 1 to 3 hours at 2.3 GB. A FashionMNIST set took 2 to 3.5 minutes in the logs. I budget 4 times that for CPU and 4 batches, 2 to 4 hours in all.

**Priority.** Do next.

### X2. Ratio 3 never stresses selection, so I test ratios 1 to 2 at 8 levels

**Question.** Does depth add damage once the windows crowd?

**Setup.** At ratio 3 the class window sits 13 to 15 fine windows up. Zero changes at the peak follow from that separation. T5 found the failure threshold at a window ratio of 1.6, with 3 levels only. I run `hierL_cond.py` at 4, 6 and 8 levels with ratios 1, 1.25, 1.5 and 2, 3 seeds each, then one 10-level seed at ratio 1.5. These ratios need no extra precision. At ratio 1.5 the top gap is 38 at 10 levels.

**Strengthens.** L at the peak depends on the class window over the fine window and not on depth. The 1.6 threshold holds at 8 levels.

**Breaks.** L at the peak grows with depth at a fixed ratio. With gaps this close, every extra level adds near classes, so the cross-class pair share may rise with depth. Then one onset cannot pick one level in a deep, crowded tree.

**Cost.** 36 runs. The 4- and 6-level runs take under a minute each. An 8-level run has 16,384 points and should take 5 to 10 minutes. The 10-level seed takes 0.5 to 3 hours. Total 3 to 6 hours at 2.3 GB.

**Priority.** Do next. T-B gives its prediction before it runs.

### X3. One more real dataset tests whether 8 of 11 is a FashionMNIST fact

**Question.** Do the plateau and the early damage limit hold on other images?

**Setup.** I run the same protocol on MNIST first, with 4 class sets and a small CNN classifier. `real_mnist.py` already loads the data. CIFAR-10 is the second choice, at 3,072 dimensions and 5,000 images per class. Its small classifier will be weak, so R1 must come first.

**Strengthens.** The plateau sits at 0.9 to 1.5 fine windows, and the limit binds where cross-class pairs exceed 18%.

**Breaks.** The peak leaves the plateau, or the 12.8% and 18% bounds on cross-class pairs fail.

**Cost.** MNIST 1 to 2 hours. CIFAR-10 3 to 4 hours, most of it classifier training. Under 3 GB.

**Priority.** Worth doing. It adds runs to the real-image row and fills no empty cell.

### X4. The learned smoother's best onset is 0.29 fine windows, and the table has no row for it

**Question.** Does a window-based rule predict the best onset when the smoother is a U-Net?

**Setup.** The U-Net's own switch point is 1.05 to 1.40 fine windows. Its best switched onset past near-copy distance is 0.29. These are different quantities, and the talk can blur them. Corollary 15.2 gives each net a copy onset from its Jacobian trace. I use the stored traces in `jac_tail` outputs to predict the onset where the median copy ratio reaches one third. I compare it with the measured best onset of each of the 13 nets.

**Strengthens.** The prediction lands within one grid step for most nets. The table gains a fifth row with all four cells.

**Breaks.** The prediction misses by more than a factor 1.5. Then the learned row is measured only.

**Cost.** Stored outputs only, about 0.5 hours.

**Priority.** Worth doing.

### X5. Past 14 levels needs recentred distances and chunking

**Setup.** The expansion |x|² − 2x·y + |y|² loses the fine gaps near 15 levels. I would recentre each top block on its own centre before the expansion. Near blocks then have small norms. Far blocks need only relative precision, since their weights vanish. Blocks whose weight is below 10⁻³⁰ at the current noise level can be skipped, which also cuts time. A 16-level run at 8 points per class has 262,144 points. It needs chunked distances to stay under the cap.

**Cost.** 2 to 12 hours for 16 levels. 8 to 48 hours for 18.

**Priority.** Parked. I would start it only if the 12- and 14-level runs show a drift. Depth past 14 moves no cell that X1 and X2 do not move more cheaply.

### X6. Stable Diffusion gets a metric, not a best onset

**Setup.** One new pair costs 1.7 to 8 GPU hours in the logs, so I propose no new sampling. I would score the stored switch images with the E3 metric, a distance to each prompt-alone image of the same seed.

**Priority.** Parked. The two-prompt gate makes the mix without smoothing, so the best-onset cells cannot be filled by this route. I would relabel the row as commit levels only.

## Tests

### R1. The 0.8 confidence rule decides where the limit binds

**Question.** Is the FashionMNIST best onset of 0.89 fine windows a property of the data or of the damage rule?

**Setup.** I recompute L on saved outputs under confidence thresholds of none, 0.5, 0.7, 0.8 and 0.9. I train 2 more classifiers with other seeds and score with all 3. I also report the share of real unseen images that fall below each threshold. Two sets have saved outputs now. X1 saves the other 9.

**Strengthens.** The limit still binds before the peak in most sets under every rule.

**Breaks.** With flips alone, the limit moves past the peak in most sets. The base set already suggests this. Then FashionMNIST behaves like the hierarchies, the best onset is the peak, and the "8 of 11" result becomes a statement about confidence. That would simplify the story, but it must be stated.

**Caveat on my quick check.** The saved files hold confidence and category, not the predicted class. So some of the 0.111 may be low-confidence flips. Reclassifying the saved outputs settles it.

**Cost.** Minutes for the 2 saved sets. Classifier training 0.3 hours. With X1's outputs, 2 to 3 hours in all.

**Priority.** Do next. It also settles open decision 3 for images.

### R2. The 2.5 per level rests on 5 samples or fewer above level 3

**Question.** Do changes fall by a constant factor per level?

**Setup.** The level 4 rate of 0.003 is about 5 samples of 1,536. Levels 6 and 7 are 1 sample. I run 6 levels with 16 batches of 512 on each of 3 seeds, which gives 24,576 trajectories. I repeat with 3 branches per level, 31,104 points, in 4 batches.

**Strengthens.** The factor per level holds within its interval over 4 levels, and it moves with branching as T-E predicts.

**Breaks.** The decay is not geometric, or the top-level zeros are sample-size zeros.

**Cost.** About 1 hour for binary branching and 2 hours for 3 branches. Under 1 GB.

**Priority.** Worth doing.

### R3. The peak moves one grid step under 5 copy tolerances

**Question.** Does the claim survive a stricter definition of a new image?

**Setup.** On stored outputs I recompute I for copy tolerances from 0.025 to 0.4 and for depth caps of 0.1, 0.2 and 0.5. For the base set I already have the first half: the peak stays at 1.10 to 1.35 fine windows. The depth cap is the open half. C9 shows interpolants that pass the detector peak at 0.31 fine windows, so a cap near 0.2 should pull the peak down by a factor 3.

**Strengthens.** A stated cap gives a second, lower plateau that T-C predicts.

**Breaks.** Nothing breaks the main claim here. It sets how the claim is worded: 1.2 fine windows gives the most blends, not the most realistic images.

**Cost.** Minutes.

**Priority.** Worth doing.

## Theory

### T-A. Theorem 9 misses the peak by 0.3 to 0.4 fine windows, and unequal distances should close it

**Statement to prove.** Replace the equidistant simplex by competitors at squared distances D²(1 + ε_j), with ε_j drawn from a law F. Then the S-PL interpolation share at onset r₀ is a functional of F, and its maximiser r*(F, K, κ, τ) reduces to Theorem 9 when F is a point mass. I want two things from it. First, r*/h rises with the spread of F. Second, with F read from the measured ratio of second to first neighbour distance, r* lands within 0.1 fine windows of the measured peak in the hierarchies and on FashionMNIST.

**Why it matters.** It is the missing derivation of 1.2. It also predicts the queued controls before they land. The equidistant model gives 1.13, 0.97 and 0.71 fine windows at K = 127, 31 and 7. So I expect the peak to fall as points per class drop from 128 to 8. If it stays at 1.2, the model is wrong in a second way.

**Closest item.** Theorem 9 and Corollary 7.1. T6 for the distance law.

**Difficulty.** Medium. The Monte Carlo of the model takes minutes and gives the numbers. A closed form for r* needs the joint law of the top two order statistics under F, which I expect only as an asymptotic.

**Priority.** Do next, before the controls finish.

### T-B. Damage at the peak is a cross-pair share times a blend factor, and both have closed forms

**Statement to prove.** Part 1. In a tree with M points per class, branching b and ratio R, the share of onset states whose two nearest images differ in class is P(max of the cousin scores beats the second-largest sibling score). Each shell at level j holds (b − 1)b^(j−1)M competitors at squared distance 2 + 2R² + … + 2R^(2j). This gives the share as a sum over shells of Gaussian maxima, as in Theorem 8. Part 2. Given a cross-class pair in the ramp, the output is damaged when its blend weight λ passes the classifier's boundary for confidence c. With λ = ½(1 + u/(1 − κr₀/h)) from T3, the factor is one Gaussian probability in u. I want it to return 0.44 in the hierarchies and 0.52 to 0.64 on FashionMNIST at c = 0.8, and to give the factor at every other c.

**Why it matters.** Part 1 predicts X2: the depth and ratio at which the share crosses 18%. Part 2 predicts R1: how the limit moves with the threshold. Together they give the FashionMNIST best onset from distances and one classifier constant.

**Closest item.** T4 rule 3, T5 and Theorem 8.

**Difficulty.** Low to medium. Part 2 is short. Part 1 needs care with the within-class shell.

**Priority.** Do next.

### T-C. The best onset for shallow interpolants in closed form

**Statement to prove.** In the four-point toy, let I_d(r₀) be the share of outputs with depth between τ and d. Then I_d is a difference of two Gaussian probabilities, and its maximiser is r_d* = 2a / (κ + √(κ² + 2Λ_d)) with Λ_d a function of τ and d. At d = ½ it is T1's 0.60a. I want the ratio r_d*/r* at d = 0.2 and a check against C9's ratio of 0.31 to 1.07.

**Closest item.** T1, Theorem 3 and A2. T9 for why depth sets realism.

**Difficulty.** Low. One afternoon, no machine time.

**Priority.** Worth doing. It turns the realism limit into a predicted second onset.

### T-D. A certificate that no pair change leaves the class

**Statement to prove.** Run S-PL from onset state x at r₀ with nearest image y₁. Define the reach set as the images y with |x − y|² − |x − y₁|² < 4h(h − κr₀) along some admissible partner sequence. Then the endpoint lies in the convex hull of y₁ and the reach set. If every image in the reach set shares y₁'s class, the output keeps the class of a blend of same-class images. So L_blend ≤ P(the reach set holds another class), computed from the onset state alone.

**Why it matters.** The partner changes in 31% to 58% of trajectories. The story lists this as unproved. The team report lists it as open. `events()` solves the flow exactly, so the bound can be checked on stored states in minutes.

**Closest item.** T3, T2 and the adaptive-switching item of the report's Section 12.

**Difficulty.** Medium. The hull statement is easy if the flow stays piecewise linear with a constant target between events. The hard part is bounding the partner sequence without running it.

**Priority.** Worth doing.

### T-E. The per-level factor as a function of branching and ratio

**Statement to derive.** In H10, 71% to 79% of class changes start from a nearest image that is already in another class at the onset. So the level-j change rate is at most P(the nearest image at the onset lies outside the level-j block of the exact completion), times one minus the copy share. Proposition 10 gives the first factor exactly for an SDE completion, as the doubt. I want the maximum over onsets of that bound for level j, and its ratio between levels j and j + 1, as f(b, R, M). The target is 2.5 at b = 2, R = 3.

**Closest item.** T5, Theorem 4 with its factor 1.979 for the box sampler, and Proposition 10.

**Difficulty.** Medium to hard. The ODE completion commits less than the SDE one, so the SDE bound may be loose by a level-dependent amount.

**Priority.** Worth doing, after R2 shows the factor is real.

## Order of work for 3 days of machine time

One heavy job runs at a time, each under the 9.5 GB watchdog.

| When | Machine | Desk |
|---|---|---|
| Before any run | Add the onset-range and start-seed options. If the deep-hierarchy queue has not started, give its runs the dense band too. | T-A Monte Carlo and prediction for the controls. T-B part 2. R3 on stored outputs. |
| Day 1 | Queued 12- and 14-level runs and the controls. Then X1 on the hierarchies, 2 to 4 hours. | R1 on the 2 saved sets. T-B part 1 and its prediction for X2. |
| Day 2 | X1 on FashionMNIST with outputs saved, 2 to 4 hours. The float64 rerun of the forward predictor on the same sets. X2, 3 to 6 hours. | R1 on all 11 sets with 3 classifiers. T-C. |
| Day 3 | R2, 3 hours. X3 on MNIST, 1 to 2 hours. The per-trajectory rule test. | X4 from stored outputs. T-D check with `events()`. Update the headline table. |

I would stop after Day 2 and rewrite the claim if either of two things happens. X1 shows a flat curve from 0.95 to 1.5. Or R1 shows the damage limit is a confidence effect.

## 6 places where the evidence is thinner than the write-up says

1. **Peak location.** "1.18 to 1.23 fine windows" at 10 levels is one grid point. The supported range is 0.95 to 1.5.
2. **Class damage at the peak.** "Almost no sample changes class" holds in the hierarchies, where the class window is 13 or more fine windows up. On FashionMNIST L at the peak is 0.04 to 0.20.
3. **The damage rule.** `PLAN.md` defines L as a class change. `onset_lib.py` also counts a confidence drop below 0.8. On the base set that clause carries about 90% of L at the peak.
4. **Level decay.** The factor 2.5 uses rates that are 1 to 5 samples above level 3.
5. **The constant.** My own Theorem 9 predicts a peak that depends on K and sits 0.3 to 0.4 below the measured one. Nothing yet says 1.2 is universal.
6. **Scope.** 1.2 fine windows is an S-PL result at κ = 0.5. At κ = 1 the peak is near 1.0. With a U-Net below the onset the best onset is 0.29. Interpolants that pass the detector peak at 0.31.
