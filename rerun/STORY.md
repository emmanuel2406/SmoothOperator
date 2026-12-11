# Smooth Operator: the story of the talk

## The story in one paragraph

A perfectly trained diffusion model only copies its training images. Smoothing its score makes new images, but smoothing too early blends classes into ghosts. So the question is when to start smoothing. Diffusion models decide coarse to fine: first the group, then the class, then the exact image. Each decision happens at a noise level, its critical window, that can be computed from distances between training images. Smoothing makes the most new images when it starts just after the class decision and just before the image decision, at about 1.2 fine windows on real data. With class changes capped at 10%, the best start on FashionMNIST is lower, 0.89 fine windows, because the cap comes first. Trained networks stop following the exact score at 1.05 to 1.40 fine windows, near the peak.

## The arc in 4 acts and 15 slides

| Act | Slides | Question it answers |
|---|---|---|
| 1. The problem | 1 to 3 | Why does smoothing need a start time? |
| 2. The theory | 4 to 6 | When should it start, and why there? |
| 3. Real data | 7 to 10 | Does the rule hold, and where does it stop? |
| 4. Practice | 11 to 15 | What do real networks do, and how is it built without the training set? |

For a 10-minute version, merge 4 and 5, 8 and 9, and 13 and 14.

## Act 1. The problem

### Slide 1. Copying

- **Claim.** The ideal diffusion model only copies. The pilot ran 1.6 million trials and found zero new outputs.
- **Why.** The exact denoiser is a weighted average of training images. As noise falls, one weight wins and the sample lands on that image.
- **Figure.** Figure 1, left half: trajectories falling onto training images. FuzeViz gives an animated version.
- **Who.** The team's pilot.
- **Next.** Real models do make new images, so something in them smooths the score.

### Slide 2. Smoothing

- **Claim.** Smoothing makes in-between images, and the start time decides which gaps it fills.
- **Evidence.**
  - Chen's S-PL keeps a core of width κ around each image and blends linearly in between.
  - κ sets how much mass leaves a mode: 1 − Φ(κ), 11.5% at κ = 1.2.
  - The start time sets how far that mass travels relative to the gap.
  - So one start time can fill small gaps and leave large ones alone. In Emmanuel's hierarchy toy the best start gives 12 to 15% within-class blends with at most 1% across classes.
  - Smoothing every gap from 0.5a damages 14% of samples at any separation (A5).
- **Figure.** Fine and coarse gaps filled against the start, in fine half-gaps, at κ = 0.5 (`out/fig_story_e2.png`).
- **Who.** Emmanuel (E1 to E3), on Chen's S-PL.
- **Next.** So everything hinges on when to switch smoothing on.

### Slide 3. Decision moments

- **Claim.** Diffusion decides coarse to fine. Stable Diffusion commits to helicopter vs animal at noise level r = 3.7, cat vs dog at 2.1, and labrador vs poodle at 1.6.
- **Evidence.**
  - Prompt switching: start with one prompt, switch to the other at some step, and find the noise level where the image stops following the switch.
  - My 8-seed rerun keeps the order: helicopter × cat 3.55, cat × dog 1.82, labrador × poodle 1.33. Dragon × donkey, which had no level of its own, commits at 1.88.
  - Labrador × poodle sits 18% below the team's 1.59. The other two match the team's crossings within 7%.
- **Figure.** Figure 8, with example images from a switch.
- **Who.** Emmanuel (prompt switching), Davin (intervals).
- **Next.** The hypothesis: smooth after the class decision and before the image decision.

## Act 2. The theory

### Slide 4. The toy answer

- **Claim.** In the four-point toy the best start is 2a / (κ + √(κ² + 2Λ)), which is 0.60a at κ = 0.5. That is just below the fine window at 1.02a to 1.08a.
- **Evidence.**
  - Starting there gives 28% in-between images. Smoothing from the very start gives at most 0.5%.
  - The closed form lands within 5% of the measured best start at all 5 separations.
- **Figure.** Figure 2, the phase diagram.
- **Who.** Davin (T1, A3).
- **Next.** Does a guarantee hold beyond four points?

### Slide 5. Guarantees

- **Claim.** For any group structure, a band of start times provably gives in-between images and keeps samples in their group. In a deep hierarchy, one trajectory can visit a gap at every level.
- **Evidence.**
  - Kitty's Theorem 5.1 with Corollary 5.2 covers one level. Theorem 8.1 covers many levels.
  - My exact runs find no failed bound in 140 cases.
  - The multilevel result already holds at level ratio 10, where the certificate asks for 94.
  - Each extra level costs a factor of 2.0 in probability, against the bound's 6.86. The staged sampler ends in the finest gaps 15 to 29 times as often as the exact one.
- **Figure.** Figure 3, level selectivity, or the multilevel table as a bar chart.
- **Who.** Kitty (theory report), Davin (exact check).
- **Next.** These results place the start relative to the windows. So where are the windows?

### Slide 6. The window law

- **Claim.** The decision moment follows from distances alone: r = h / √(ln K). Here h is the half-gap to the nearest competitor and K is the number of competing images.
- **Evidence.**
  - Over 91 windows the slope is 1.03 and the correlation 0.999.
  - On FashionMNIST the law lands at 0.96, 0.89 and 0.91 of the measured image, class and group windows. It needs no sampling.
  - The reason is a random energy model. The window is where the source image stops dominating K random competitors.
- **Figure.** Figure 4, windows predicted against measured.
- **Who.** Davin (T6, Theorem 7, C1).
- **Next.** If the window is known, the best start time can be predicted.

## Act 3. Real data

### Slide 7. The headline table

- **Claim.** New images peak at 1.22 fine windows in both data families at κ = 0.5. Under the 10% damage limit the best start is 1.24 fine windows in the hierarchies and 0.89 on FashionMNIST.
- **Evidence.**
  - Fine windows are predicted within 7% in the hierarchies and on FashionMNIST.
  - All 91 windows land at 0.87 to 1.33 times the prediction, median 1.11, slope 1.03.
  - The fine window alone lands within one grid step of the best start in 48 of 54 runs.
  - The numbers depend on the unit. In half-gaps the peak is 0.7 to 0.9 in every dimension. In window units it is about 0.5 in two dimensions and 1.25 from 16 up, because the fine window falls as dimension grows. This reconciles Emmanuel's toy rule with the image results.
- **Figure.** Table 1 and Figure 6.
- **Who.** Davin, on Emmanuel's FashionMNIST setup.
- **Next.** A rule should move when its input moves. Does it?

### Slide 8. The start follows the window

- **Claim.** More training images lower the fine window, and the interpolation peak moves with it.
- **Evidence.**
  - From 100 to 6,000 images per class the fine window falls from 3.18 to 2.10, and peak in-between rate rises from 0.52 to 0.73.
  - Over 11 FashionMNIST sets the interpolation peak follows the class's fine window with slope 0.86.
  - Daniel finds the same thing in his own terms: a longer list reaches the same blending at a lower noise level.
- **Figure.** Figure 6, interpolation peak against fine window.
- **Who.** Davin (C5, Gate 2), Daniel (image runs).
- **Next.** What stops us from starting later and blending more?

### Slide 9. The ceiling

- **Claim.** Class closeness sets the latest safe start. With 21% of nearest pairs across classes the damage limit sits at 0.65 fine windows. With 3% it sits at 2.46.
- **Evidence.**
  - At κ = 0.5 the damage limit comes before the peak in 8 of 11 FashionMNIST sets.
  - Daniel's other-class weight, read at the start, predicts how much crosses.
  - The ratio of nearest other-class distance to nearest same-class distance orders the pairs, from 1.16 for Pullover/Coat to 2.18 for Trouser/Bag.
  - One start time can pick one level only when the class window sits at least 1.6 fine windows up.
- **Figure.** Figure 5, interpolation and damage curves with the windows marked.
- **Who.** Davin (C6, T5), Daniel (Section 4).
- **Next.** So far a level has been one split. What if it is many features at once?

### Slide 10. Many features

- **Claim.** Blending whole examples works only when a sample's nearest examples share all its coarse features.
- **Evidence.**
  - With 16 independent features, a random list of 4,000 puts 38% of samples in gaps between modes.
  - A list with 62 examples per mode fills 20% of features and puts none in gaps.
  - The rule is the same with list distances. Blending starts filling at 0.40 to 0.45 of the same-mode half-distance and stays safe up to 0.27 to 0.43 of the other-mode one.
  - The proof checks out by hand and numerically.
- **Figure.** Daniel's Fig 1, blending with and without same-mode neighbours.
- **Who.** Daniel (Experiment A).
- **Next.** S-PL is the model we can analyse. Are its blends any good as images?

## Act 4. Practice

### Slide 11. Realism

- **Claim.** S-PL blends are cross-fades: 17% pass a blend detector, against 90% of unseen real images.
- **Evidence.** C9 and T9. Midpoint blends pass 8 times as often with 3,000 images per class as with 30.
- **Figure.** S-PL blends of nearest same-class pairs at 75%, 50% and 25%, beside both photos (`out/fig_story_blends.png`).
- **Who.** Davin.
- **Next.** S-PL explains when to smooth. Trained networks show how to do it well.

### Slide 12. Networks smooth on their own

- **Claim.** A trained U-Net follows the exact score down to 1.05 to 1.40 fine windows and then stops committing. That brackets the exact score's interpolation peak at 1.22 fine windows.
- **Evidence.**
  - 22 trained nets switch at 1.05 to 1.40 fine windows, against 0.90 to 1.13 predicted by Proposition 12.
  - Using the U-Net below the start lifts the best in-between rate under the damage limit from 0.70 to 0.99.
  - With the realism yardstick held out, 0.75 of outputs are in-between images that pass.
- **Figure.** Figure 7, learned smoothers and their gain curves.
- **Who.** Davin (D1 to D5, F1 to F8).
- **Next.** The switch can be built from the network alone.

### Slide 13. The gain cap

- **Claim.** S-PL can run with no training data at sampling time. Cap the network's push toward an image at S-PL's gain, Δ / (Δ − κσ).
- **Evidence.**
  - Power iteration on the Jacobian finds the direction where the network commits hardest. The cap shrinks only that direction and leaves detail inside a class alone.
  - Slide 12 predicts the cap acts only above about one fine window, where the network still commits.
- **Figure.** FuzeViz trajectories with and without the cap.
- **Who.** Emmanuel (gain cap, FuzeViz).
- **Next.** Does the same timing story hold in a model trained on billions of images?

### Slide 14. Stable Diffusion

- **Claim.** In Stable Diffusion, timing matters more than the smoother.
- **Evidence.**
  - Emmanuel's per-patch gate treats two prompts as two modes. Each patch follows the prompt it already leans toward, with a ramp of width κ.
  - κ from 0.5 to 4 gives hybrids with at most 17% of patches undecided.
  - Smoothing after commitment changes little, as the window story predicts.
- **Figure.** A cat × dog patch grid at three start times.
- **Who.** Emmanuel.
- **Next.** The summary.

### Slide 15. Takeaways and limits

- **Takeaways.**
  - Diffusion decides coarse to fine, and the decision moments follow from distances.
  - New images peak when smoothing starts just after the class decision and just before the image decision.
  - Trained networks already switch there, at 1.05 to 1.40 fine windows.
- **Speaker note.** The switch point is measured. That this switch is the source of a network's new images is my reading, and the data are consistent with it.
- **Limits.**
  - S-PL blends are not realistic images.
  - Whole-example smoothing fails when coarse features are many and independent.
  - Seeds are checked on one net only: over 3 seeds of the 100-per-class net the switch moves by 0.007 fine windows.
  - Stable Diffusion gives commit levels and qualitative mixes, not a best start.
  - Nobody has proved what happens when the nearest pair changes during the flow.

## 4 team decisions the story depends on

1. **Framing under the sampling rule.** The exact score and S-PL use the training set at sampling time, so they are the theory layer. Slides 12 and 13 are the practice layer. Emmanuel removed the exact-score FashionMNIST sweeps from `main` on 10 December. Slides 7 to 9 need his agreement to stay.
2. **One unit for the onset.** The talk should say "half-gaps" or "fine windows" and give the other once (slide 7).
3. **One smoother per theorem.** Kitty's theorems cover the box smoother, mine cover S-PL, and the gain cap uses S-PL's gain (slides 4, 5 and 13).
4. **One definition of damage and of window.**
   - Damage: outside the group's range in theory, a classifier label change on images, landing in a gap for Daniel.
   - Window: the posterior crossing, the halfway point to chance, and the prompt-switch commit level.

   One slide-free sentence each in the speaker notes is enough.

## Figures by slide

| Slide | Figure | File |
|---|---|---|
| 1 | Switched sampler and windows | `out/fig1_schematic.png` |
| 2 | Fine and coarse gaps filled | `out/fig_story_e2.png` |
| 3 | Stable Diffusion commit levels | `out/fig8_sd_commit.png` |
| 4 | Four-point phase diagram | `out/plan_toy_phase_A10_I_pair_005.png` |
| 5 or 9 | Level selectivity | `out/fig3_selectivity.png` |
| 6 | Windows predicted against measured | `out/gate2_windows.png` |
| 7 and 8 | Best start against window | `out/gate2_best_onset.png` |
| 9 | FashionMNIST I and L curves | `out/fmnist_cond_s2c2_full_curves_event.png` |
| 10 | Blending with and without same-mode neighbours | `experiments/multifeature/out/figR3_partners.png` on `main` |
| 11 | S-PL blends beside real photos | `out/fig_story_blends.png` |
| 12 | Learned smoothers | `out/fig7_learned.png` |
| 13 | Trajectories | FuzeViz, `FuzeViz/assets/example_paths.png` on `main` |
