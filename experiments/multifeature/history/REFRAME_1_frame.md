> **Moved to `history/` on 2026-12-10. An older document.** The current account of Experiment A is [`REPORT_experiment_A.md`](../REPORT_experiment_A.md), and [`README.md`](../README.md) says what in this document still stands and what is out of date. It is kept as a record and has not been updated. File paths in it are written from `experiments/multifeature/`, one folder up.

# Experiment A: the frame (review step 1 of 3)

Written 2026-12-09 as step 1 of a three-step review. This file is the only input the next step gets about the
frame, so every term is defined here. It contains no run design.

**Status: superseded in seven places by step 3** (`REFRAME_3_alignment.md`, which holds the current plan). The text
below is left as written.

- R5 and Section 1.5: "no valid in-between values without siblings" holds for weights, not for positions. A small
  blend with a non-sibling can read as in between (step 3, Section 5.1).
- Section 1.5: "the width of the level being smoothed does no harm" is right for validity and wrong for the onset
  scale (step 3, Section 5.3).
- R6: outputs are averages of training examples in general. "On a line between two" is the special case.
- Sections 1.5 and 5: the ball is not a second way to fail of equal weight. It was one radius below the neighbour
  distance, so it copies almost by construction.
- Section 1.5 table: "15–29% invalid" is the range at the window's onsets only. Over all onsets it runs from
  $0.10$ to $0.82$.
- Section 3, evidence against, item 2: "nearest pair moves one feature in $k$" is a property of the complete
  list. With a sibling on a sparse list it moves a share of features.
- Section 1.3 table: do not call a level with several modes a "poorly separated tree".

**How to read the labels.** *Proved* means a theorem in the team's theory report. *Measured* means a number from
runs already made. *By construction* means the result follows from how the data or the smoother was built, so a run
could only confirm the code. *Reasoning* means an argument made here and not yet tested.

## 0. Background in ten lines

A diffusion sampler turns noise into a sample by following a *score*. The exact score of a finite training list
returns training points: it copies. To make anything new the score must be *smoothed*, which means averaged over a
neighbourhood. The project asks when smoothing should start and what it should do.

The team's one-feature result: let the data have coarse groups a distance $2A$ apart and, inside each group, fine
values a distance $2a$ apart, with $A \gg a$. As the noise level $r$ falls, the group is decided first (near
$r \approx A$) and the fine value later (near $r \approx a$). If smoothing starts between the two, the sample keeps
its group and can end *between* two fine values. That range of starting points is the *window*.

Experiment A asks what happens with many features. Its test data: $k$ coordinates, each taking the four values
$\pm A \pm a$ with $a = 1$, all independent. So there are $4^k$ possible combinations. The training list is either
all of them or a random $N$ of them ($N \le 4000$). A sample starts at a training point, noise of size $r_0$ (the
*onset*) is added, and the smoother runs from there down to almost zero noise.

## 1. The insights, tested

Summary first, reasons after.

| # | Insight | Verdict |
|---|---|---|
| 1 | The data are one tree of splits ordered by size; a level is a size and an onset time | **Holds with conditions.** The tree fixes timing only. It leaves out two things that decide everything else, and there are two trees, not one |
| 2 | Smoothing at a level keeps levels above, merges that level, blurs below; width picks the level, onset has a window; one choice | **Holds with conditions.** "One choice" is right. "Width picks the level" and "blurs below" are true only for some smoothers |
| 3 | Depth and width; features are the splits sharing a level; different sizes are two levels, not a third case | **Partly wrong.** Depth and width mix two separate properties. Different-sized features are a third case for everything except timing |
| 4 | Neither width nor timing can pick among splits of one size; that needs directions | **Holds, by symmetry.** But it names the wrong benefit of knowing directions |
| 5 | A wide level has $4^k$ modes, data never covers it, whole-example blending crosses gaps; per-feature smoothing avoids this and makes new combinations | **Holds with a correction.** The count that matters is $2^k$ cells of the level *to be kept*, not $4^k$. New combinations come from separating features, not from smoothing |
| 6 | Whether sub-splits repeat across branches decides whether an unseen combination means anything | **Holds, untested.** In the test data everything repeats, so the experiment cannot tell |
| 7 | Upper edge depends on the number of splits to protect; lower edge barely on the number smoothed | **Holds as arithmetic.** It follows from how a valid sample is defined. It is false for smoothers that work on the training list |
| 8 | A finisher other than the exact score may repair the blur | **Half holds.** The exact score as finisher destroys all novelty (measured by a teammate). The repair half is not a new idea: it needs the same knowledge as rule R7 below |
| 9 | Much of what was measured is true by construction | **Holds.** Section 5 lists which parts |

### 1.1 The tree (insight 1)

What holds. Any finite set of points has a tree of this kind: join the closest points first, then the closest
groups, and so on. The height at which two groups join is their separation. The theory report proves that
separations order the noise levels at which splits become distinguishable (*proved*, one dimension, any branching).
So "a level is a size and a time" is sound.

Three conditions.

- **Time is size divided by a factor that grows with the number of splits to keep.** With $k$ splits in the level
  above, all must be kept, so the usable noise level falls from about $(A - a)/1.4$ at $k = 1$ to $(A - a)/3.0$ at
  $k = 64$ (5% loss budget). Section 1.7 gives the formula.
- **The tree does not record directions.** A node with $2^k$ children could be the corners of a cube ($k$
  independent two-way choices) or $2^k$ unrelated points. The tree looks the same. Only the first is "features".
- **The tree does not record whether a sub-split is shared.** A split under one branch may or may not exist, with
  the same size and direction, under the sibling branch. Again the tree looks the same.

One thing the insight misses: **there are two trees.** One is the tree of the true data (all valid combinations).
The other is the tree of the training list. With $N$ random points out of $4^k$ and $k$ large, list points are all
about equally far from each other, and that distance is much larger than $A$. So the list's tree has a single level,
at the neighbour distance, and the levels at $A$ and $a$ are not in it. They exist only in each coordinate taken
alone (the *marginal*), where four values are each seen about $N/4$ times. A smoother acts on whichever tree its
score is computed from. This is the centre of the frame (rule R4).

Evidence that the list has its own tree (*measured*, one smoke run, so weak): the exact score over a list of 4000
points at $k = 64$ loses no sample's group even at onset $r_0 = 12$, where the per-coordinate rule predicts heavy
loss. A rough estimate agrees: at $A = 10$ the nearest list point is about 85 away.

### 1.2 Keep, merge, blur; one choice (insight 2)

What holds. Three failure cases are measured, each breaking one condition.

- Right width, onset too high: the group is lost at the same rate for every smoother tried. Onset too low: copies.
- Right onset, width too large (the smoother also fills the gap between groups): 5–22% of features end outside
  every group, and there is no window at any $k$.
- A teammate's tree runs: smoothing at one level keeps every coarser level and collapses everything finer onto the
  node's centre.

So a level fixes both settings. Each has slack. "One choice, not two" is right if the choice is *which level*.

Conditions.

- **Which setting carries the choice depends on the smoother.** A smoother with a fixed width (a box average of
  half-width $h$) has its level picked by $h$, and the onset must follow. A smoother that reads its width from the
  data (blending the two nearest training points) has no width to set: the onset picks the level, and the data
  pick the width. Under sparse data that width is the neighbour distance, which nobody chose.
- **The onset still matters inside the window.** It sets how much is new: the share of features ending in between
  rises from 0 to a plateau of about 0.25 across the lower part of the window (box average).
- **"Blurs what is below" is true only for a smoother with one width in all directions.** A smoother with its own
  width per direction leaves a smaller split in another direction untouched.
- **"Below" covers two different things.** Structure nested inside the split being merged is lost on purpose; that
  loss is the interpolation. A smaller split along another direction is a bystander; losing it is damage.

### 1.3 Depth and width (insight 3)

A pair of splits has two separate properties.

- **Size:** about equal, or clearly different.
- **Relation:** *nested* (the second split exists only inside one side of the first) or *crossed* (the second split
  is the same on both sides of the first, so all four combinations are possible).

| | Clearly different sizes | About equal sizes |
|---|---|---|
| **Nested** | A deep tree. The theory report's subject | Poorly separated tree. Not covered by anyone |
| **Crossed** | **The third case** | A wide level. Experiment A's subject |

"Depth" is the top-left cell and "width" the bottom-right. The insight puts the bottom-left cell under depth. That
is right for timing: the larger split settles first, whatever the relation. It is wrong for the rest:

- Crossed splits allow unseen combinations whatever their sizes. Nested splits never do.
- With crossed splits of different sizes one may want to blend the large one and keep the small one sharp. With
  nested splits that wish makes no sense, since the small one lives inside the large one.

The test data sit in the crossed row entirely. Each coordinate is $\sigma A + \tau a$ with independent signs, so the
fine split is crossed with its own coarse split and with every other coordinate's splits. **Nothing in Experiment A
is nested.** It is a tree only by size.

"Width" also needs a careful definition. Ten classes at one scale are one ten-way split: ten cells, easily covered.
Ten independent two-way splits give $2^{10}$ cells. Width must mean the number of *crossed* splits in a level.

One true and useful statement survives from this insight (*reasoning*, it fits the measurements). A binary tree of
depth $K$ and a level of width $K$ both have $2^K$ leaves. They differ in one way: **with distinct sizes, distance
sorts the splits, so the nearest training points agree on all the large ones. With equal sizes, distance cannot
sort them, so the nearest points differ in a random handful.** Sparse data therefore degrade a deep tree gently
(the list still shows the top levels) and a wide level abruptly.

### 1.4 Picking among equal splits (insight 4)

True, and close to a tautology: if the data look the same after swapping two splits, no number that ignores
direction can treat them differently. One correction: a direction-blind smoother on a finite list *does* single
out splits. Blending the two nearest points moves exactly the splits in which those two differ. Noise and the list
make the pick; no setting controls it.

The larger point: the per-feature smoother does not pick among splits either. It smooths all $k$ alike. What
directions buy is something else. They turn one $k$-dimensional problem, which no list covers, into $k$
one-dimensional problems, which any list covers. That is the benefit to name.

### 1.5 Coverage and whole-example blending (insight 5)

Holds, with the count corrected. Call two training points *siblings at a level* if they agree on every split above
it. A blend of whole training points gives a valid new value at a level only if the points blended are siblings
there (*reasoning*: otherwise some coordinate of the blend lies between two groups). So what matters is how many
list points fall in each cell of the level **to be kept**. With $k$ crossed two-way splits above, there are $2^k$
cells and about $N/2^k$ list points in each. The width of the level being smoothed does no harm.

This fits the measurements at $N = 4000$:

| $k$ | List points per cell above, $N/2^k$ | Nearest pair crosses the level above | Blending the nearest pair |
|---|---|---|---|
| 6 | 62 | rarely | works |
| 8 | 16 | sometimes | partly |
| 16 | 0.06 | 94–100% | 15–29% of samples invalid; under 0.2% of features validly in between |
| 64 | $10^{-16}$ | 94–100% | the same |

Rule of thumb (*reasoning*): a random list of $N$ points resolves about $\log_2 N$ two-way splits, counted from
the largest. Blending whole examples acts at the first level the list does not resolve.

Conditions.

- Siblings must also be *nearer* than non-siblings. That needs the level above to be well separated ($A/a$ large).
- All of this assumes a random list. Real data need not be like that. On FashionMNIST the two nearest images
  differ in class in 6–31% of cases for similar classes and under 4% for dissimilar ones (*measured*). But class
  is one many-way split, width 1. That check says images are not wide at the class level. It says nothing about
  finer levels, where many independent parts might sit.
- The share of nearest pairs that cross the kept level does not by itself predict the damage. At a share above
  0.9 the invalid share runs from 0.001 to 0.88, rising with onset (*measured*).
- The two direction-blind smoothers tried fail differently (*measured*). Blending the nearest pair goes off the
  data. A ball average with one radius mostly returns the training point (79–90% copies, one
  setting). The reason is the same:
  on a sparse list the only scale is the neighbour distance. A width below it does nothing; a width above it
  blends non-siblings.

"Per-feature smoothing makes new combinations" needs splitting. Treating features separately with **no smoothing**
already gives new combinations in 60–100% of samples, with no in-between values. Smoothing adds in-between values.
The two come from two different properties of the smoother.

### 1.6 Repeating sub-splits (insight 6)

Holds as a statement about the true data: an unseen combination is valid exactly when the splits are crossed. Two
cautions. A training list cannot show which case holds, because a missing combination may be impossible or merely
unseen. And "the same split" must hold in direction as well as size: a teammate measured that new combinations
collapse once the directions are off by an angle of about (small size)/(large size).

Experiment A cannot test this. Its true data are every combination, so each unseen combination is valid *by
construction*.

### 1.7 The window's edges (insight 7)

Holds, as arithmetic on per-split rates.

- **Upper edge.** A sample is counted lost if *any* of the $k_\text{above}$ splits to keep is lost. Splits are
  independent, so the edge is where the per-split loss rate equals about $\varepsilon/k_\text{above}$. That gives
  $r_0^{\max} \approx (A - a)/\Phi^{-1}(1 - 2\varepsilon/k_\text{above})$, which matches the exact solution within
  6% for $k \ge 4$ and 2% for $k \ge 16$. It falls like $1/\sqrt{\ln k}$: by half from $k = 1$ to $64$.
- **Lower edge.** If the test is "a fixed share $c$ of the smoothed features end in between", the needed
  per-feature rate is about $c$ at any large $k$. The edge stays near $0.4a$ for $c = 0.1$.

Three cautions.

- The dependence on $k$ is a consequence of the definition "one lost split loses the sample". Per-split rates do
  not depend on $k$ at all (*measured*, differences under 0.008). Per-split rates are the real quantity.
- The numbers of splits above and below were never varied apart. In the test data both equal $k$.
- The formula holds for a score computed per coordinate or from the full data. For the exact score over a sparse
  list it fails, because the list has a different tree (Section 1.1).

A side note for whoever uses the existing write-ups: they quote the upper edge as $A/\sqrt{2\ln(2k/\varepsilon)}$.
That form is a scaling law only. At $k = 64$, $A = 10$ it gives 2.52 against the exact 3.03.

### 1.8 The finisher (insight 8)

The negative half holds. A teammate ran a sampler that makes new combinations down to noise level $w$ and then
hands over to a copying score. For the exact score, every sample ended on a training image for every $w$ from 2.9
down to 0.008 (*measured*). So the exact list score may never finish a run.

The positive half is that some other finisher could sharpen small features and leave a large in-between feature
alone. Such a finisher is exact for the small splits and smooth for the large one. That is a smoother with a width
per split, applied one after the other in time. It needs to know which splits are which, so it is rule R7 again,
not a way around it. Nothing measures it.

## 2. The frame

### 2.1 Objects

- **Split.** A choice between a few alternatives that the data make, such as left or right. It has a *size*: half
  the distance between its sides. It has a *direction*: the line along which its sides differ.
- **Nested, crossed.** Two splits are *crossed* if each exists, with the same size and direction, on every side of
  the other, so every combination of their sides is valid. They are *nested* if one exists only inside one side of
  the other.
- **Level.** The splits of about one size. "About" means close enough to share a window (defined below).
- **Tree.** The splits arranged by size, largest at the top. It records sizes. It does not record directions or
  which splits are crossed. There is one tree for the true data and another for the training list.
- **Depth.** The number of levels.
- **Width of a level.** The number of crossed splits in it. A level of width $k$ with two-way splits has $2^k$
  *cells*.
- **Feature.** One of the crossed splits in a level, or one direction carrying a split at each of several levels.
- **Training list.** The $N$ examples the sampler may use. *Coverage* is the share of valid combinations that are
  in the list.
- **Siblings at a level.** Two training examples that agree on every split above that level.
- **Smoother.** A rule that replaces the exact score by a local average. Two kinds matter here.
  - *Whole-example:* it uses only distances between the current point and whole training examples. Its output is a
    weighted average of training examples. It has one width for all directions, set by hand or read from the data.
  - *Per-split:* it is given the directions and smooths along each one separately, using only the list's values
    along that direction.
- **Onset $r_0$.** The noise level at which the smoother takes over.
- **Target level.** The level the user wants merged. Every level above it is *kept*.
- **Outcomes of one sample,** judged against the target level:
  - *copy:* a training example;
  - *in-between value:* some split of the target level ends between two of its sides, and every kept split is
    intact;
  - *new combination:* every split sits on a side seen in training, but the combination is not in the list;
  - *source loss:* a kept split ends on a different side than it started;
  - *validity loss:* a kept split ends between its sides, where there is no data.
- **Window.** The onsets at which both losses stay within a budget and enough of the target level is in between.

### 2.2 Rules

**R1. Timing.** A split of size $s$ is decided when the noise falls to about $s$ divided by a factor of 1.5 to 3.
The factor grows like $\sqrt{\ln k}$ with the number $k$ of splits that must all be kept. *Proved in one
dimension; per-split rates measured to be independent of $k$.*

**R2. One target, two settings.** Choosing the target level fixes the smoothing width (about the target's size,
below the size above) and confines the onset to the window (after the level above is decided, before the target
is). The onset then sets how much is new. *Measured for per-split smoothers.*

**R3. What smoothing does.** It keeps the levels above the target and fills the target's gaps. Finer structure
nested inside the target is lost. Smaller splits in other directions are lost only if the smoother has one width
for all directions. *Partly measured; the last sentence is reasoning.*

**R4. A smoother works on the tree its score comes from.** A whole-example smoother works on the list's tree. A
per-split smoother works on each direction's own tree. The two trees agree only where the list has siblings.
*Reasoning; consistent with every measurement so far.*

**R5. The sibling rule.** A whole-example smoother gives valid in-between values at the target level only by
blending siblings. A list has about $N$ divided by (number of cells above the target) siblings per cell. Each
crossed split added to a kept level halves that. Distinct sizes do not cost siblings, because distance then sorts
the splits. *Reasoning; fits the measured regimes in Section 1.5.*

**R6. What a whole-example smoother can reach.** Its outputs lie on lines between training examples. Blending two
examples moves every split in which they differ by one shared fraction. With every combination present the two
nearest differ in exactly one split, so one feature moves at a time (*measured*: never two). It never produces a
new combination (*by construction*; measured at most 0.4%).

**R7. What a per-split smoother can reach, and its price.** Each split moves on its own, so the outputs fill the
whole product of gaps, at any coverage and any width. Unseen combinations appear as a by-product. The price is an
assumption: the splits are crossed. If they are nested or dependent, the same mechanism produces impossible
combinations. The list cannot check the assumption. *By construction.*

**R8. Two kinds of new, two causes.** In-between values come from smoothing. New combinations come from treating
splits separately. A smoother can have either property without the other. *Measured.*

### 2.3 What the frame does not cover

- **Features without gaps.** A feature that varies continuously (pose, thickness) has no split and no level to
  protect. Real images have many.
- **Partial dependence.** Real features are neither fully crossed nor nested. The frame has only the two ends.
- **Directions that change from branch to branch,** or features that are not straight lines in the data space.
- **Unequal weights.** A rare side of a split is decided at a different noise level than a common one.
- **Sizes that are close but not equal.** A level is defined by a tolerance, and its edge is fuzzy.
- **Where the directions come from.** The per-split smoother is handed them.

## 3. Question, claim, evidence

**Question.** When one level of the data is made of $k$ independent splits of the same size, does smoothing at the
right time still give valid new samples as $k$ grows, and what must the smoother know besides when to start?

**Claim it could support.** Timing carries over to many splits almost unchanged; the smoother does not. A
smoother that sees only whole training examples works on the list's own geometry, which stops showing a level
once the level above it is wide, so it copies or blends across splits that should be kept. A smoother that works
along each split's direction keeps the one-feature window at any width and any coverage, and it does so by
assuming the splits are independent.

In one line: **timing says when; with many independent splits the smoother must also know along which
directions, because a training list shows a wide level only one direction at a time.**

**Evidence for.**

1. Per-split loss and in-between rates are the same at every $k$ and every coverage, and the window's upper edge
   moves only as R1 says. This is mostly by construction. It checks the code more than the claim.
2. A whole-example smoother's valid in-between share falls to zero as the number of list points per kept cell
   falls below about one, at every onset and width tried.
3. **The decisive kind:** at fixed $k$ and fixed $N$, giving the list siblings (fewer kept cells occupied, more
   points in each) restores valid in-between values for a whole-example smoother. This separates "wide" from
   "sparse" and from "many dimensions". Without it the claim is an observation, not a mechanism.
4. Outside the test data: a measure of sibling shortage predicts invalid outputs of a whole-example smoother on
   real images.

**Evidence against.**

1. Any whole-example smoother, at any width and onset, that gives valid in-between values in a fixed share of
   features on a list with no siblings. Only two such smoothers were tried, each at few settings. This is the
   claim's weakest side. A proof from R6 (outputs are averages of non-siblings) would close it better than more
   smoothers.
2. A whole-example smoother that still fails when siblings are plentiful and are its nearest neighbours. Then the
   failure belongs to that smoother, not to width. Partial evidence of this exists: with every combination
   present, blending the nearest pair moves one feature in $k$, and so fails any "share of features" test for
   $k > 10$ while passing "at least one feature".
3. Per-split smoothing failing at large $k$ for a reason other than R1's $\sqrt{\ln k}$.
4. Real data turning out to have siblings at every level of interest. The claim would be true and beside the point.

**A warning about tests.** Two results in the existing work depend on the pass mark more than on the smoother.
"Share $c$ of features in between with probability at least $1/2$" cannot be passed by nearest-pair blending for a
reason unrelated to width: at the strength used it puts only a third to a half of samples on a blend. And "at
least one feature in between" gets easier as $k$ grows. Rates (invalid share, in-between share per split, copy share) carry the claim.
Windows built from pass marks should be secondary.

## 4. Where it sits

| Part | What it has | Relation to Experiment A |
|---|---|---|
| Theory report (one dimension) | Proofs: the window exists for one split; loss of the kept level is bounded with no factor in the number of groups; one path can visit every level of a deep tree. Lists "higher-dimensional mixtures" as open | A is the many-dimension case. It adds no proof. R1's $\sqrt{\ln k}$ is a short corollary of the report's loss bound |
| Teammate's composition results | New combinations of two parts from pure noise, on synthetic data, two-digit images and trained networks. Half of 100 pairs unseen. A tolerance law for wrong directions. Networks that act locally compose; a network with one global layer memorises | Same mechanism as R7 and R8, at width 2 with ten values per part. A adds growth in $k$, the collapse of coverage, in-between values alongside new combinations, and the failure of whole-example smoothers |
| Teammate's tree runs | Smoothing at one level of a ten-child tree keeps coarser levels and collapses finer ones | The nested, different-size cell of Section 1.3. A does not touch it |
| Image experiments (FashionMNIST, Stable Diffusion) | Onset sweeps with nearest-pair blending and with trained networks; classes as the kept level | They use a whole-example smoother. R5 says when that is safe (nearest images are siblings) and R6 says what its novelty looks like (a blend of two images). A predicts; it has not been checked there |

**What Experiment A does not cover.** Dependent features. Trained networks. Sampling from pure noise (it starts
from a noised training point). Finding the directions. More than two levels. Features without gaps. Whether real
images have wide levels at all.

## 5. How large the contribution is

Modest. Sorted by how much each part was open before it was run:

- **True by construction.** Per-split smoothers are blind to coverage. The exact list score copies. Averages of
  training examples make no new combinations. Counts across independent features are binomial. New combinations
  are valid. With every combination present, the nearest pair differs in one split.
- **Arithmetic.** The $\sqrt{\ln k}$ fall of the upper edge and the flat lower edge.
- **Already shown by a teammate at width 2.** Separate treatment of parts gives new combinations.
- **Measured and not known in advance.** What whole-example smoothers do on a sparse wide level: one goes off the
  data from the smallest onsets, the other copies; neither interpolates validly once siblings run out. The share
  of nearest pairs crossing the kept level tracks this but does not predict it alone. On images that share is low
  at the class level.

So the experiment is a controlled demonstration with one open cell, plus an organising statement (R4 and R5) that
the team's other results fit. It is not a new phenomenon. Its value to the project is explaining why the one-feature
theory needs a smoother that knows the features before it applies to many, and why whole-image blending works on
images at the class level anyway.

**The single addition that would raise it most: one prediction from the frame, tested on real images.** Everything
above lives inside test data built to show it. The frame gives a number that can be measured on any dataset: how
often a whole-example smoother's neighbours are not siblings at the kept level. If that number predicts the invalid
share of nearest-pair outputs on images, across class sets, data sizes and onsets, the experiment explains
something the image experiments observe. So far only the precondition was measured; the blends were not examined.

Runner-up: test data with dependent features. It would show the cost side of R7. But the outcome is again fixed
by construction, so it adds completeness more than weight.

## 6. Open questions

1. **Do real images have wide levels?** Many independent parts of one scale would make one. The only measurement
   is at the class level, which is width 1.
2. **Can any whole-example smoother beat the sibling rule,** or does R6 give a proof that none can?
3. **Where do the directions come from?** Standard methods for finding parts failed in a teammate's tests. Local
   networks get them from the pixel grid. Is locality the only source?
4. **What replaces "crossed or nested" when features are partly dependent,** and how should a per-split smoother
   weaken its assumption?
5. **What should run at low noise after smoothing?** The exact list score erases everything new. What a trained
   network does there is not known.
