<!-- Slide number: 1 -->
Smooth Operator
Creativity from interpolating at the right time
Kitty Wang, Emmanuel Rassou, Ketan Raghu, Davin Yin, Daniel Wang  ·  CS 2243

### Notes:
Who: all five of us.
One line: a diffusion model that only copies can be made creative by smoothing its score, and the timing of that switch decides everything.

<!-- Slide number: 2 -->
INTRO
Project at a glance
01
02
03
Research aim
Approach
Main finding
When should a diffusion sampler start smoothing its score, so it makes new images without blending classes?
Theory of decision moments, a two-scale toy, Gaussian hierarchies, FashionMNIST, trained U-Nets and Stable Diffusion.
New images peak just above the fine window: 1.22 fine windows on hierarchies and FashionMNIST.
Smooth Operator · 02

### Notes:
Fine window: the noise level at which the sampler decides which exact training image it is heading to.
The main finding holds at core width kappa = 0.5.

<!-- Slide number: 3 -->
MOTIVATION
Realistic samples.
New combinations.
When does novelty emerge?
A perfectly trained diffusion model only copies its training set. Smoothing its score makes new samples, and the timing decides between new images and ghosts.
Smooth Operator · 03

### Notes:
The team pilot ran 1.6 million trials of the exact score and found zero new outputs.
Smoothing too early blends classes; smoothing too late copies.

<!-- Slide number: 4 -->
MOTIVATION AND PRIOR WORKS
Two lines of work, one open question
How novelty arises
When features emerge
Kamb & Ganguli, 2024
Li & Chen, 2024; Biroli et al., 2024
Locality and equivariance let an ideal denoiser make new images as patch mosaics.
Features appear in narrow noise windows. Samples first commit to a class, then collapse onto training points.
Chen, 2025
Smoothing the empirical score interpolates between training points. We use his S-PL smoother and time its switch.
The gap
Nobody has timed smoothing against these windows. Chen leaves the switch time open.
Smooth Operator · 04

### Notes:
arXiv: Kamb & Ganguli 2412.20292; Chen 2502.19499; Li & Chen 2403.01633; Biroli et al. 2402.18491.
Our literature check found the onset timing law for S-PL apparently new; Chen lists it as future work.

<!-- Slide number: 5 -->
RESEARCH QUESTION
Does creativity itself have a critical window?
Hypothesis: smoothing makes new in-class samples only between the class decision and the image decision. Support: new images peak at an onset that tracks the fine window.
Smooth Operator · 05

### Notes:
Critical window: the noise level at which the sampler commits to one value of a feature (Li & Chen).
We ask whether the moment to switch on smoothing is itself such a window.

<!-- Slide number: 6 -->
THEORY
Formulation and intuition
MODEL AND NOTATION
x = y + r·z,  z ~ N(0, I)
D(x) = Σ_k w_k y_k,  w_k ∝ exp(−|x − y_k|² / 2r²)
exact score above the onset r₀, S-PL below
Intuition
An image is decided once its K look-alikes, each a half-gap h away, stop competing: K·exp(−h²/r²) = 1.
MAIN EQUATION
window      r_w = h / √(ln K)
peak onset  r₀  ≈ 1.2 r_w
Equal spacing, a deterministic sampler, and a fixed nearest pair after the onset.
Smooth Operator · 06

### Notes:
r is the noise level. D is the exact denoiser, a posterior average of training images. S-PL is Chen's smoothed piecewise-linear score: around each image a copy zone of width kappa r, and a straight blend between them.
h is half the distance to the nearest competing image and K the number of competitors. The window law is Theorem 7; the 1.2 is the measured interpolation peak.

<!-- Slide number: 7 -->
THEORY
Predicted critical windows
COARSE WINDOW
FINE WINDOW
Class · r ≈ 4.2
Image · r ≈ 2.1
t = T · pure noise
reverse diffusion
t = 0 · sample
New images peak between the two windows, at about 1.2 fine windows.
This needs the class window at least 1.6 fine windows up. FashionMNIST has 2.0.
Smooth Operator · 07

### Notes:
Numbers are FashionMNIST (Sneaker, Sandal, Shirt, Coat; 6,000 per class): group window 9.19, class 4.22, image 2.10.
Before the class window the sampler has not chosen a class, so a blend can cross classes. After the image window it has chosen its image, so it copies.

<!-- Slide number: 8 -->
THEORY
Windows from distances
![Windows from distances](Image 0)
Distances alone predict all 91 measured windows, with slope 1.03 and correlation 0.999.
Smooth Operator · 08

### Notes:
Each window is measured as the noise level where the source's average posterior weight falls halfway to chance.
The prediction uses only pairwise distances, with no sampling. Fine windows land within 7%; all 91 at 0.87 to 1.33 times the prediction.

<!-- Slide number: 9 -->
THEORY
What we prove
01
02
03
Window law
Safe band
Best onset
As competitors grow, the image decision becomes a sharp switch at h/√(ln K).
For any group structure, a band of onsets gives new samples and keeps the group.
For one gap the best onset is
r₀* = 2a/(κ + √(κ² + 2q)),
which is 0.60a at κ = 0.5.
Smooth Operator · 09

### Notes:
01: Theorem 7 (Davin), proved for equally spaced competitors.
02: Theorems 5.1 and 8.1 of Kitty's theory report, for the box smoother. No bound fails in 140 exact runs; the multilevel result already holds at level ratio 10, where the certificate asks for 94.
03: Theorem 3 (Davin), where q depends only on the copy tolerance. The interpolation peak at 1.2 fine windows on real data is measured, not proved.

<!-- Slide number: 10 -->
TOY EXPERIMENTS
A two-scale toy dataset
D = {−A−a, −A+a, A−a, A+a}
Group A
Group B
−A−a, −A+a  ·  fine gap = 2a
A−a, A+a  ·  fine gap = 2a
coarse separation ≈ 2A
Protocol
Metrics
A/a = 3 to 50. 8,000 trajectories at each of 40 onsets from 0.05a to 3A. κ = 0.25 to 2.
Novelty I: ends 0.05a or more from both points of a pair. Retention: ends in its own group.
Smooth Operator · 10

### Notes:
Exact score above the onset, S-PL below. Script plan_toy.py; closed forms in Theorem 3.
Structure retention is 1 minus the coarse damage L.

<!-- Slide number: 11 -->
TOY EXPERIMENTS
Exact-score baseline
![Exact-score baseline](Image 0)
The exact score sends every trajectory to a training point. S-PL from 0.6a leaves 27% between them.
Smooth Operator · 11

### Notes:
Left: the exact score throughout, 0% of trajectories end between two training points. Right: exact above r0 = 0.6a, S-PL with kappa = 0.5 below; 27% end between the two points of a pair.

<!-- Slide number: 12 -->
TOY EXPERIMENTS
Smoothing onset and strength
![Smoothing onset and strength](Image 0)
The closed form r₀* = 2a/(κ + √(κ² + 2q)) gives the peak, 0.60a at κ = 0.5, within 5% of simulation.
Smooth Operator · 12

### Notes:
Colour: interpolation share, onset on x and core width kappa on y, at A/a = 10. Lines: the closed-form best onset and r0 = a/kappa, where the blend zone closes.
Left panel smooths inside pairs only; right panel smooths every gap, and the grey region marks coarse damage above 0.1.
Starting at the best onset gives 28% in-between samples; smoothing from the very start gives at most 0.5%.

<!-- Slide number: 13 -->
TOY EXPERIMENTS
Sensitivity to scale separation
![Interpolation against onset for A/a = 3, 10, 50](Image 0)
![Coarse damage against onset when every gap is smoothed](Image 1)
From A/a = 3 to 50 the peak stays at 0.57a to 0.63a. Smoothing every gap passes 10% damage by 0.17a.
Smooth Operator · 13

### Notes:
Left: the team's S-PL rule on the two nearest points; the curves for A/a = 3, 10 and 50 lie on top of each other. Its coarse damage stays below 0.08 at every onset.
Right: S-PL applied to every gap, the central one included, damages 14% of samples at 0.5a at any separation (A5).
So the scale ratio moves nothing; what matters is whether the coarse gap gets smoothed.

<!-- Slide number: 14 -->
TOY EXPERIMENTS
Scale separation when A ≈ a
![Class damage and interpolation against the class distance over the within-class distance, for 2 and 8 classes](Image 0)
Damage stays under the limit down to class distances 1.3 to 1.4 times the within-class distance.
Smooth Operator · 14

### Notes:
Who: Davin (T5).
Gaussian hierarchies in 32 dimensions: 2 groups, 2 or 8 classes per group, kappa = 0.5. The x-axis is the typical distance between classes over the typical distance within a class, sqrt(1 + R^2) for separation ratio R.
Left: damage at the interpolation peak passes the 0.1 limit below 1.31 for 2 classes (0.104 at 1.22) and below 1.41 for 8 classes (0.104 at 1.31). That matches the rule that the class window must sit about 1.6 fine windows up.
Right: where the limit binds, the best interpolation under it is at most 0.09 below the peak, 0.60 against 0.68 at 1.12 with 2 classes.
The four-point toy cannot go this close: at A = a its two inner points coincide.

<!-- Slide number: 15 -->
TOY EXPERIMENTS
A hierarchy toy
![A hierarchy toy](Image 0)
At 0.72 fine half-gaps 15% of samples fill the fine gap and only 1% reach the coarse gap.
Smooth Operator · 15

### Notes:
Who: Emmanuel (E1 to E3), on Chen's S-PL.
Hierarchy at plus or minus 4, plus or minus 1: fine half-gap 1, coarse half-gap 3, kappa = 0.5. The shaded band is the interpolation peak of 0.7 to 0.9 half-gaps found in every dimension.

<!-- Slide number: 16 -->
EXPERIMENTS
Setup and evaluation
Model and data
Intervention
Evaluation
Exact empirical score on 16 Gaussian hierarchies and FashionMNIST (4 classes, 100 to 6,000 per class). 21 trained U-Nets. Stable Diffusion 1.5.
Exact score above the onset, S-PL below. Onsets on a grid of 27% to 30% steps, κ = 0.5 and 1. Prompt switching in Stable Diffusion.
Interpolation I and class damage L against the exact completion. Best onset: the most I with L ≤ 0.1. A blend detector for realism.
Smooth Operator · 16

### Notes:
FashionMNIST classes: Sneaker, Sandal | Shirt, Coat (two groups). Damage on images: a classifier label that differs from the exact sampler's from the same start.
The team's sampling rule allows only the trained network at sampling time, so the exact-score runs are the theory layer.

<!-- Slide number: 17 -->
EXPERIMENTS
Qualitative comparison
Exact score
Peak onset
Early onset
![Six matched-seed FashionMNIST samples, exact score](Image 0)
![Six matched-seed FashionMNIST samples, peak onset](Image 1)
![Six matched-seed FashionMNIST samples, early onset](Image 2)
Orange frame: new image
From the same 24 noises: 0 new images, then 19 with no class change, then 17 with 6 class changes.
Smooth Operator · 17

### Notes:
Same six starting noises in every column (the first 6 of 24; counts are over all 24).
Peak onset: S-PL from 1.22 fine windows (r = 2.56), the median interpolation peak over both data families. This set's own best onset under the damage limit is 0.89 fine windows (r = 1.87). Early onset: from 3 fine windows (r = 6.3), above the class window.
New image: farther than 2.5% of the gap from its nearest training image. Class change: the nearest training image is in a different class from the exact sampler's.

<!-- Slide number: 18 -->
EXPERIMENTS
Quantitative results

| Setting | Runs | Window measured | Window predicted | Best onset measured | Best onset predicted |
| --- | --- | --- | --- | --- | --- |
| Four-point toy | 5 | 1.02a to 1.08a | 0.95a | 0.57a to 0.63a | 0.60a |
| Gaussian hierarchies | 16 | 0.30 to 0.32 | 0.28 to 0.30 | 0.33 to 0.43 | 0.33 to 0.41 |
| FashionMNIST | 11 | 1.89 to 3.18 | 1.84 to 3.14 | 1.30 to 2.71 | 1.10 to 2.71 |
| Stable Diffusion | 4 pairs | 1.33 to 3.55 | – | – | – |

Predicted best onsets match in 51 of 54 runs. The fine window alone lands within one grid step in 48.
Smooth Operator · 18

### Notes:
kappa = 0.5. Windows in units of a for the toy and of noise level r elsewhere.
Best onset predicted: the exact solution of the S-PL flow from the exact sampler's state at each onset. The three misses are one grid step each.
Stable Diffusion: commit levels from prompt switching, 8 seeds per pair (helicopter x cat 3.55, dragon x donkey 1.88, cat x dog 1.82, labrador x poodle 1.33). Its best-onset cells stay empty because the two-prompt gate mixes images with no smoothing.

<!-- Slide number: 19 -->
EXPERIMENTS
Interpolation peak by class
![Interpolation peak by class](Image 0)
Each class's interpolation peak follows its own fine window. At κ = 0.5 it sits at 1.22 fine windows.
Smooth Operator · 19

### Notes:
Each dot is one class in one training set. Over 202 classes the interpolation peak follows the class's fine window with slope 1.01.
Within FashionMNIST the slope is 0.86. From 100 to 6,000 images per class the fine window falls from 3.18 to 2.10 and the peak moves with it.

<!-- Slide number: 20 -->
EXPERIMENTS
Class closeness
![Class closeness](Image 0)
The peak stays at the fine window. The damage limit falls to 0.65 fine windows when classes touch.
Smooth Operator · 20

### Notes:
Damage limit: the latest onset with L at most 0.1. With 21% of nearest pairs across classes it sits at 0.65 fine windows; with 3% at 2.46.
One onset keeps the class and blends within it only if the class window sits at least 1.6 fine windows up.

<!-- Slide number: 21 -->
EXPERIMENTS
Many independent features
![Many independent features](Image 0)
Whole-example blending needs same-pattern partners: 62 per pattern fill 20% of features with no invalid samples.
Smooth Operator · 21

### Notes:
Who: Daniel (Experiment A).
With 16 independent features a random list of 4,000 puts 38% of samples in gaps between modes. Blending whole examples works only when a sample's nearest examples share all its coarse features.

<!-- Slide number: 22 -->
EXPERIMENTS
Trained networks
![Trained networks](Image 0)
21 trained U-Nets leave the exact score at 1.05 to 1.40 fine windows, around the interpolation peak.
Smooth Operator · 22

### Notes:
Who: Davin (D1 to D5, F1 to F8).
Proposition 12 predicts 0.90 to 1.13 fine windows: the exact gain rises about 100-fold below the fine window, and a network's gain stays below 3.
Using the U-Net below the onset lifts the best interpolation under the damage limit from 0.70 to 0.99.
That this switch is where networks get new images is our reading; the switch point itself is measured.

<!-- Slide number: 23 -->
EXPERIMENTS
Stable Diffusion
![Stable Diffusion](Image 0)
Commit levels run coarse to fine: helicopter vs cat 3.55, cat vs dog 1.82, labrador vs poodle 1.33.
Smooth Operator · 23

### Notes:
Who: Emmanuel (prompt switching, per-patch gate), Davin (8-seed intervals).
Our 8-seed levels with 90% intervals: helicopter vs cat 3.55 (3.19 to 3.99), dragon vs donkey 1.88 (1.70 to 2.06), cat vs dog 1.82 (1.65 to 2.01), labrador vs poodle 1.33 (1.27 to 1.40).
The team's levels are first crossings of one half: 3.7, 2.12 and 1.59. The same crossing on our seeds gives 3.45, 1.99 and 1.31. Labrador vs poodle sits 18% below the team's value; we used 25 sampling steps, the team 50.
Order matters: cat then dog commits at 2.73, dog then cat at 1.21.
Divided by each pair's commit level, three pairs fall on one retention curve within 0.12. Cat vs dog sits 0.33 off it because its order effect doubles the width of its transition.

<!-- Slide number: 24 -->
EXPERIMENTS
Realism
![S-PL blends of nearest same-class FashionMNIST pairs](Image 0)
17%
of S-PL blends pass a blend detector
90%
of unseen real images pass
S-PL blends read as cross-fades. Midpoint blends pass 8 times as often with 3,000 images per class as with 30.
Smooth Operator · 24

### Notes:
C9 and T9. The detector is trained to tell real images from double exposures.
S-PL explains when to smooth; trained networks show how to smooth well.

<!-- Slide number: 25 -->
FUTURE EXTENSIONS / DIRECTIONS
Where we go next
Coarse damage has no formula → prove the best onset lies between fixed multiples of the fine window.
Theory
No best onset in Stable Diffusion yet → test Emmanuel's gain cap on trained networks and on Stable Diffusion.
Experiments
Blends pass the detector 17% of the time → a realism measure beyond cross-fades, and more seeds per trained net.
Evaluation
Smooth Operator · 25

### Notes:
Theory: Conjecture 6 (coarse loss rises with the onset) holds in all 24 groups tested but is unproved; the case where the nearest pair changes during the flow is also open.
Gain cap: cap the network's push toward an image at S-PL's gain, so smoothing needs no training data at sampling time.

<!-- Slide number: 26 -->
CLOSING
Creativity has a critical window.
It opens once the class is decided and closes when the image is. Distances predict it, and trained networks already smooth inside it.
Questions
Smooth Operator · 26

### Notes:
Measured: trained networks stop following the exact score at 1.05 to 1.40 fine windows. Reading that switch as the source of their creativity is our interpretation, and the data are consistent with it.
