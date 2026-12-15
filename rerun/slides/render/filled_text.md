<!-- Slide number: 1 -->
![Title: Smooth Operator](Picture 1)

<!-- Slide number: 2 -->
![Project at a glance](Picture 1)
Theory of when samples commit, three toy models, U-Nets trained on FashionMNIST and Stable Diffusion 1.5.
Smoothing makes the most new images when it starts at 1.22 times the noise level that decides the image.
Smooth Operator · 02

### Notes:
Approach and main finding filled in.
The noise level that decides the image is the fine window. The main finding holds at core width kappa = 0.5, on Gaussian hierarchies and FashionMNIST with the exact score.

<!-- Slide number: 3 -->
![Team slide 3](Picture 1)

<!-- Slide number: 4 -->
![Team slide 4](Picture 1)

<!-- Slide number: 5 -->
![Team slide 5](Picture 1)

<!-- Slide number: 6 -->
![Team slide 6](Picture 1)
Smooth Operator · 06

<!-- Slide number: 7 -->
![Team slide 7](Picture 1)

<!-- Slide number: 8 -->
![Team slide 8](Picture 1)

<!-- Slide number: 9 -->
![Team slide 9](Picture 1)

<!-- Slide number: 10 -->
![Team slide 10](Picture 1)

<!-- Slide number: 11 -->
![Team slide 11](Picture 1)

<!-- Slide number: 12 -->
![Team slide 12](Picture 1)
Smooth Operator · 12

<!-- Slide number: 13 -->
THEORY
When each choice is decided
![Measured critical windows against windows predicted from distances](Picture 10)
Window law
r = h / √(ln K)
h is half the distance to the nearest competing image and K the number of competitors. At r the sampler gives its own image half the weight. By 0.81 r it gives 99% (K = 6,000).
Proved for equally spaced competitors.
Distances alone predict all 91 measured windows, with slope 1.03 and correlation 0.999.
Smooth Operator · 13

### Notes:
Who: Davin (Theorem 7).
The window is the noise level where the source image's average posterior weight falls halfway to chance. It uses only pairwise distances, with no sampling. Fine windows land within 7% of the prediction; all 91 windows at 0.87 to 1.33 times it.
For unequal distances the law sum_j exp(-D_j^2 / 4r^2) = (1 - q) / q is measured, not proved: median ratio 1.03 at the fine level over 27 sets.
50% at r, 90% by 0.89 r, 99% by 0.81 r, for K = 6,000.

<!-- Slide number: 14 -->
HEADLINE RESULT
The peak tracks the fine window
![Onset with the most interpolation against each class's fine window](Picture 5)
1.22
fine windows: median interpolation peak at κ = 0.5
48 of 54
runs where the fine window alone lands within one grid step of the best onset
Over 202 classes the interpolation peak follows the class's own fine window, with slope 1.01.
Smooth Operator · 14

### Notes:
Who: Davin, on Emmanuel's FashionMNIST setup.
Each dot is one class in one training set: Gaussian hierarchies (blue) and FashionMNIST with 100 to 6,000 images per class (orange). Exact empirical score above the onset, S-PL below.
Within FashionMNIST the slope is 0.86. Under the 10% class-damage limit the best start is 1.24 fine windows in the hierarchies and 0.89 on FashionMNIST.

<!-- Slide number: 15 -->
![Team slide 13](Picture 1)

<!-- Slide number: 16 -->
![Team slide 14](Picture 1)
Smooth Operator · 16

<!-- Slide number: 17 -->
![Team slide 15](Picture 1)

<!-- Slide number: 18 -->
![Team slide 16](Picture 1)

<!-- Slide number: 19 -->
![Team slide 17](Picture 1)

<!-- Slide number: 20 -->
![Sensitivity to scale separation](Picture 1)
Sensitivity to Scale Separation
![Share between the two points of a pair against the onset](Picture 5)
![Share leaving toward the other group against the onset](Picture 6)
From A/a = 3 to 50 the peak stays at 0.59a to 0.63a. Smoothing every gap passes the 0.1 limit by 0.13a to 0.17a.

### Notes:
Who: Davin (T1 to T3), on the team's four-point toy.
Left: S-PL on the nearest pair only. Right: S-PL on every gap, the coarse one included. The right panel counts runs that end past their pair's inner point, toward the other group. Its label used to read 'wrong group', which overstated it.
So the scale ratio moves nothing. What matters is whether the coarse gap gets smoothed.

<!-- Slide number: 21 -->
![Hierarchical features](Picture 1)
Hierarchical features: one scale per level
![New images, class changes and group changes against the onset, with the three windows marked](Picture 5)
At the peak, 81% of samples are new images and none change class or group. Over 30 hierarchies, onsets between the class and group windows move under 10% to another group.
Smooth Operator · 21

### Notes:
Who: Davin (three-level hierarchies).
One Gaussian hierarchy in 32 dimensions: 2 groups, 2 classes per group, 128 points per class, gaps 1 : 3 : 9, kappa = 0.5, exact score above the onset. The dashed lines are the measured windows: class at 11.3 and group at 27 fine windows.
The peak is at 1.2 fine windows. Class changes start at 2.5 fine windows and level off near 7% (14% with 8 classes per group); group changes stay at or below 1%.
Over 30 hierarchies, an onset between the class and group windows changes the group in at most 9.7% of samples at kappa = 0.5 (6.7% at kappa = 1), while 4% to 35% change class.
Emmanuel's two-level 1D toy (E2) is in the backup. Beyond three levels only theory covers it: Kitty's successive-interpolation theorem for 1D binary hierarchies.

<!-- Slide number: 22 -->
![Scale separation when A is close to a](Picture 1)
![Class damage and interpolation against class distance over within-class distance](Picture 3)
Damage stays under the limit down to class distances 1.3 to 1.4 times the within-class distance.
Smooth Operator · 22

### Notes:
Who: Davin (T5).
Gaussian hierarchies in 32 dimensions: 2 groups, 2 or 8 classes per group, kappa = 0.5. The x-axis is the typical distance between classes over the typical distance within a class.
Left: damage at the interpolation peak passes the 0.1 limit below 1.31 for 2 classes and below 1.41 for 8 classes. That matches the rule that the class window must sit about 1.6 fine windows up.
Right: where the limit binds, the best interpolation under it is at most 0.09 below the peak.
The four-point toy cannot go this close: at A = a its two inner points coincide.

<!-- Slide number: 23 -->
FEATURE SELECTION TOY
# Usually the onset can split the levels: one range of onsets blends a level and keeps everything above it
Large choices settle before small ones. What has settled by the onset is kept. What is still open can be blended.
In the test data each number is −11, −9, 9 or 11. The ±10 part is its group, the ±1 part its fine value: two levels, choices of two sizes.
An onset that blends the fine value and keeps the group exists as long as the group is about twice the size or more.
settled: kept
helicopter or animal
cat or dog
the onset
noise level
labrador or poodle
helicopter
cat
labrador
poodle
still open: can be blended
RAN IT, THEN ARITHMETIC  With groups 10 times the fine values, onsets from 0.40 to 3.53 work (16 features); at 3 times, 0.40 to 0.84; at about 2 times the range closes. For the per-feature smoother.
Smooth Operator · 23

### Notes:
Step 1. The bottom of the range comes from the level itself: below about 0.4 times the fine size the sample falls back as a copy. The top comes from its parent: the noise must not carry a feature across the midpoint between its groups in more than 5% of samples.
The tree is an illustration, not data from the experiment. A low onset blends only fine detail, a higher one blends larger choices.

<!-- Slide number: 24 -->
FEATURE SELECTION TOY
# A cluster cannot be split: features of the same size settle together, so they are kept or blended as one
left hand: up or down
right hand: up or down
A left hand and a right hand are the same size exactly, so they settle together. No onset keeps one and blends the other.
A cluster is a set of features with no break of about 2 times in size between neighbours. All tied, like the hands, is the ideal cluster.
By itself this costs little: the range of onsets narrows slowly as members are added.
![F1_pose_left_up.png](Figure F1_pose_left_up.png)
![F1_pose_right_up.png](Figure F1_pose_right_up.png)
up
down
up
down
any onset is before both or after both
![F1_poses.png](Figure F1_poses.png)
all four poses occur
RAN IT, THEN ARITHMETIC  Latest safe onset at group size 10: 5.99 for 1 feature, 3.53 for 16, 2.68 for 256.   REASONING  Using the factor of about 2 for two features side by side.
Smooth Operator · 24

### Notes:
Step 2. No run here shows that real images contain wide clusters, and how wide real clusters are is not measured.
Why call it k features and not one large feature: it is judged part by part, its parts can be read one at a time (step 6), and its cost depends on k.

<!-- Slide number: 25 -->
FEATURE SELECTION TOY
# Smoothing moves a sample towards a nearby example, its partner, and blends only where they differ. With enough data that is fine
![H1_partner.png](Figure H1_partner.png)
The partner is another training example near the sample. The whole example moves towards it, every number at once.
From (9, 9) with partner (11, 9), halfway is (10, 9): one new fine value. With partner (11, −9) it is (10, 0): the second number is in the gap, where there are no data.
Call one combination of the groups we keep a pattern. With several examples of every pattern, the good partner exists and is the nearest: 2 away against at least 18.
RAN IT  16 tied features, 4000 examples built as 62 in each of 64 patterns: at best 0.20 of features get a new fine value, and no sample lands in the gap.   PROOF  Not yet checked by the theory report's author.
Smooth Operator · 25

### Notes:
Step 3. Where the sample and its partner agree, nothing moves. Where they differ, the result lies in between. A “pattern” of all the groups is what the overview calls a coarse mode.
The proof, for any weighted average of training examples: a fine value can move and leave every group alone only if the weight sits on examples in the same coarse mode. It rests on one condition that was measured, not proved, and it does not cover a trained network.
Two things have to hold: the kept features are covered, and the agreeing partner is clearly the nearest. On real images (FashionMNIST, classes as the groups) the same ratio orders which pairs of classes leak. The list of the evidence line holds 64 of the 65,536 coarse modes, far apart, with many examples in each.

<!-- Slide number: 26 -->
FEATURE SELECTION TOY
# The catch: a list runs out fast. A cluster of k members asks for 2k patterns at once
![H2_list_line.png](Figure H2_list_line.png)
To blend one thing and keep the rest, the list needs a nearby example that differs only in that one thing. Every extra feature to keep doubles the examples needed.
Two hands make 4 patterns. 16 tied features make 65,536, against a list of 4000.
A list is full for a cluster if it holds every pattern of its members several times, and sparse otherwise.
ARITHMETIC  This overview's: 4000 examples cover about 10 features, 1 billion about 28.   RAN IT  16 tied features, a random list of 4000: 0.057 of examples have a neighbour with the same pattern.
Smooth Operator · 26

### Notes:
Step 4. Where full ends is the list line. The onset is yours to place. The list line is the list's. In a tree this is cheap: what runs out is the finest levels, which the onset would blend anyway. A cluster puts all its patterns at one size.
On that random list, samples started from the examples that do have a same-pattern neighbour fill in fine values, and none lands in the gap up to an onset of 2.4. Samples started from the rest copy (0.52) or land in the gap (0.40).
The arithmetic takes four examples per pattern as enough, which is the favourable case. No actual tree was run.

<!-- Slide number: 27 -->
FEATURE SELECTION TOY
# Going feature by feature brings blending back, if the features are independent
The list is sparse only as whole examples. Each feature on its own shows every one of its values about a thousand times. So smooth each feature by itself.
That fills in combinations the list never showed. Right if they were just not collected. Wrong if they are impossible: a dog with a cat's ear.
The list cannot say which. And the smoother has to be handed the features.
![F5_section5_bars.png](Figure F5_section5_bars.png)
RAN IT  16 features, 4000 examples. Whole-example: 0.527 copies, 0.381 in the gap. Per-feature with smoothing: 0.868 new combinations, none in the gap. True by construction: it was handed each feature and its true values.
Smooth Operator · 27

### Notes:
Step 6, and step 4's table of the two readings of an empty pattern. Patterns multiply to 2k, features only add to k. The per-feature smoother never looks at the list. A smoother that reads the values off the list was not run on these data.
In the test data every combination counts as valid, which is not a claim about real data. If features depend on each other, a per-feature smoother makes impossible combinations at the rate they occur among all combinations.
The reverse operation, blending a big feature while a small one stays sharp, is also in step 6: no onset does it, smoothing along the big feature only does, and the smoother that works on a sparse list loses about half its samples when the direction is off by a third of a degree (a two-feature toy, reasoning).

<!-- Slide number: 28 -->
![Team slide 23](Picture 1)

<!-- Slide number: 29 -->
![Hyperparameter selection for end-state mixing](Picture 1)
Effect size
0.021
mixing index C without the cap
+0.022
added by the cap at κ = 0.25
+0.003
added at κ = 2
0
settings that copy training images
A stronger cap mixes more: at κ = 0.25 between-group mixing doubles, and the rise comes between onsets 1.5 and 6.
Smooth Operator · 29

### Notes:
Numbers from Emmanuel's cap_mixing.py README on main (s2c2, 8,192 seeds per cell, paired bootstrap against uncapped D_theta on the same seeds).
Each endpoint scores c(x) = 4p(1-p) when it is not a near-copy, with p = P(shoe | x): 0 for a clean shoe, a clean top or a copy, 1 for a new 50/50 blend. C averages c over seeds.
Matched-seed sample grids (cap_grid_seed*.png) are on the Modal volume, not in the repo; they could replace the Effect size card.

<!-- Slide number: 30 -->
![Trajectory analysis, early onsets](Picture 1)
Onsets from 1.5 to 6 are where the cap adds mixing. Below 1.5 the mixing index stays near the uncapped level.

### Notes:
From the mixing index over 8,192 seeds, not from this one seed. Emmanuel: check against the animation.

<!-- Slide number: 31 -->
![Trajectory analysis, late onsets](Picture 1)
Above an onset of 6 the gain levels off: switching the cap on earlier adds no more mixing.

### Notes:
From the mixing index over 8,192 seeds, not from this one seed. Emmanuel: check against the animation.

<!-- Slide number: 32 -->
TRAINING WITH FASHION MNIST
Where trained networks smooth
![Core width, interpolation and gain of trained networks against the exact score](Picture 5)
21 trained U-Nets leave the exact score at 1.05 to 1.40 fine windows, around the interpolation peak.
Smooth Operator · 32

### Notes:
Who: Davin (D1 to D5, F1 to F8).
Proposition 12 predicts 0.90 to 1.13 fine windows: the exact gain rises about 100-fold below the fine window, and a network's gain stays below 3.
Using the U-Net below the onset lifts the best interpolation under the damage limit from 0.70 to 0.99.
That this switch is where networks get new images is our reading; the switch point itself is measured.

<!-- Slide number: 33 -->
![Large scale modelling: Stable Diffusion 1.5](Picture 1)
![Retention after a prompt switch and commit level by pair](Picture 3)
Stable Diffusion commits coarse to fine: helicopter vs cat at r = 3.55, cat vs dog at 1.82, labrador vs poodle at 1.33. To blend a pair, smoothing must start above its level.
Smooth Operator · 33

### Notes:
Who: Emmanuel (prompt switching), Davin (8-seed intervals).
Switch prompts at noise level r and count how often the image still reads as the first prompt. The commit level is where that falls to one half.
90% intervals: helicopter vs cat 3.19 to 3.99, dragon vs donkey 1.70 to 2.06, cat vs dog 1.65 to 2.01, labrador vs poodle 1.27 to 1.40. The team's 16-seed levels are 3.70, 2.12 and 1.59.
In SD 1.5, r = 1.82 is about timestep 535 and r = 3.55 about timestep 716.

<!-- Slide number: 34 -->
![Team slide 27](Picture 1)

<!-- Slide number: 35 -->
![Team slide 28](Picture 1)

<!-- Slide number: 36 -->
![Team slide 29](Picture 1)

<!-- Slide number: 37 -->
![Team slide 30](Picture 1)

<!-- Slide number: 38 -->
![Team slide 31](Picture 1)

<!-- Slide number: 39 -->
![Team slide 32](Picture 1)

<!-- Slide number: 40 -->
![Next steps](Picture 1)
The window law is proved only for equal distances → prove the general law, and where the best onset sits.
Three levels at most, and no trained network on many features → deeper hierarchies, and a small U-Net on Experiment A's data.
Novelty is only distance from the training set, and Stable Diffusion has no best onset yet → score realism, and run the gain cap in Stable Diffusion.
Smooth Operator · 40

### Notes:
Theory: the general law sum_j exp(-D_j^2 / 4r^2) = (1 - q) / q fits 27 sets but is unproved; the coarse-loss conjecture holds in all 24 groups tested.
Experiments: Daniel's run that would settle Experiment A trains a small network on the 16-feature, 4,000-example data and scores it with the same table.

<!-- Slide number: 41 -->
![Closing](Picture 1)
Creativity has a critical window.
It opens once the class is decided and closes when the image is. Distances predict it, and trained networks smooth inside it.
Smooth Operator · 41

### Notes:
Measured: trained networks stop following the exact score at 1.05 to 1.40 fine windows. Reading that switch as the source of their creativity is our interpretation, and the data are consistent with it.

<!-- Slide number: 42 -->
![Team slide 36](Picture 1)

<!-- Slide number: 43 -->
![Team slide 37](Picture 1)

<!-- Slide number: 44 -->
BACKUP
Two-level toy
![Share ending mid-gap in the fine and coarse gaps against the onset](Picture 5)
At 0.72 fine half-gaps 15% of samples fill the fine gap and 1% reach the coarse gap. The coarse curve is the fine curve moved right by the gap ratio of 3.
Smooth Operator · 44

### Notes:
Who: Emmanuel (E2).
Modes at -5, -3, 3, 5 (fine half-gap 1, coarse half-gap 3), every run starting at -3, kappa = 0.5, 20k particles. 'Mid-gap' is the middle half of each gap.
Smoothing strength sets how much mass leaves a point; the onset sets how far it goes, relative to each gap. So each level fills at its own scale.

<!-- Slide number: 45 -->
FEATURE SELECTION · BACKUP
# On a sparse list a whole-example smoother cannot blend a cluster well: it either copies, or blends something we did not choose
![H8_sparse_options.png](Figure H8_sparse_options.png)
A sparse list has no nearby example that differs only in what we want to blend. There is nothing right to blend with.
A smoother with a limited reach finds nothing in reach and falls back on its own example: a copy.
Nearest-pair blending has no limit. It takes the nearest example however far away and blends towards it: several members at once, picked by the list. It only makes sense on a dense list.
RAN IT  Tied cluster of 12, list with 1/16 of the patterns. With a limit on reach: 0.43 copies and 0.16 members blended per sample. Without: 0.18 copies and 1.80 members. On the full list the two are identical.
Smooth Operator · Backup

### Notes:
Step 4, “What an empty pattern means”, and step 5's run. Nearest-pair blending is the smoother behind nearly every number here. The limited-reach version is the same smoother, except that it uses the exact score where the two nearest examples are too far apart.
Copies are the list's doing: with no smoothing at all, 0.48 of samples on this list are copies, against 0.13 on the full list.
A smoother with a width, the ball average, gave 0.79 to 0.90 copies on another list (8 features, 1000 examples).

<!-- Slide number: 46 -->
FEATURE SELECTION · BACKUP
# A graded cluster does not help much: its large members are favoured only a little, and most of the blending stops
![H7_chart_result.png](Figure H7_chart_result.png)
If members differ in size, the nearest example differs in the small ones. So the large ones should be spared.
They are, but only a little. The noise at this onset is as big as the members, and it scrambles the order.
And the smoother can only blend a difference that is large for the noise. Large members are big enough but not on offer. Small ones are on offer but too small. So little blends at all.
RAN IT  Sizes 10% apart, sparsest list: the largest member ends in between in 0.081 of samples, the smallest in 0.200. The count said 0.003 against 0.44.   RAN IT  Members in between per sample, sparsest list: 2.06 at equal sizes, 0.73 at 20% apart, 0.04 at 2 times apart.
Smooth Operator · Backup

### Notes:
Step 5, “The run of this step”. The count compares list examples with each other. The smoother picks a partner for a sample with noise on it, and at an onset before the cluster that noise is as large as the members, so most of the order by size is lost.
Blending fades because nearest-pair blending only blends between two examples that are far enough apart for the noise level. In the control, sizes 2 times apart, nothing blends and the samples come out as with no smoothing.
So an onset before the whole cluster works as intended only for a tied or nearly tied cluster. The level above the cluster was not touched in any cell.

<!-- Slide number: 47 -->
FEATURE SELECTION · BACKUP
# Trained networks make good new samples from far less data, and there are three readings of why
01  ·  step 6
02  ·  step 5
03  ·  step 4
The network's own features
Real features differ in size
Real features are correlated
Convolutional models mix and match local patches of training images (Kamb and Ganguli). The architecture supplies the features.
Stable Diffusion commits coarse to fine. Then the nearest examples agree on the large features.
Most combinations never occur, so the list can be full for the ones that do.
What would tell them apart. The first makes combinations the data never showed, including impossible ones: every part right and the whole wrong. The other two make new detail inside known combinations.
REASONING  No network was trained. Forty independent two-way features of one size have about 1012 patterns, and models trained on 105 to 109 images make good new ones.
Smooth Operator · Backup

### Notes:
Step 7. Whole-example blending needs several examples of every pattern of what it keeps. So one premise fails for real models: either the network is not a whole-example smoother, or real images do not contain wide clusters of independent, equal-size features. The readings are not exclusive.
The run that would settle it: train a small network on these test data with 16 features and 4000 examples, and score its samples with the table of step 6.
References as the report gives them: Kamb and Ganguli, arXiv:2412.20292. Kadkhodaie, Guth, Simoncelli and Mallat, arXiv:2310.02557. Aithal, Maini, Lipton and Kolter, arXiv:2406.09358.

<!-- Slide number: 48 -->
FEATURE SELECTION · BACKUP
# The onset decides how far a sample goes. The list decides towards what
Features of the same size form a cluster, and the onset can only keep it whole or blend it whole. With a full list, blending it is fine.
01
With a sparse list a whole-example smoother either copies, or blends something we did not choose. A graded cluster does not help much.
02
Going feature by feature brings blending back, if the features are independent and are handed over. Which of these a trained network does is open.
03
NOT SHOWN  No trained network anywhere. Step 5's run has one cluster width and one onset. Only two levels were ever run together. The per-feature smoother was handed the features. Every combination is valid in the test data, so a new combination is never wrong here. The proof is not yet checked by the theory report's author.
Smooth Operator · Backup

### Notes:
Tie back to the two hands. The three ways a real model could escape the catch are the readings of step 7: its own features, sizes that spread, patterns that are few because features are correlated. None is run to the end.
Also not shown: the image runs test step 3 only, and the two-point check has the partner fixed, while on a list the partner can change during the run.
