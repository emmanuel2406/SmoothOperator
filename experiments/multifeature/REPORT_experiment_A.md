# Experiment A: smoothing when one level of the data is made of many features

Written 2026-12-09 and 2026-12-10.

This report stands alone. The record behind it is `history/REPORT_experiment_A_full.md`: every table, the image
runs told one by one, the audit, and the source file and command for the numbers up to the third image run.
`README.md` lists what else is in the folder and which documents are out of date.

**Labels.** *By construction*: follows from how the data or the smoother was built. *Measured*: a number from a
run. *Proved*: a written proof. *Argued*: reasoning with no run. *Post hoc*: read off after the results were seen,
so a reading and not a test.

## The result in short

**Smoothing averages a sample with nearby training examples. That fills in detail only if those examples are in
the same group on every feature. With many independent features of equal size, they are not.**

**Where this sits.** The earlier theory is about *nested* levels: a fine split inside the sides of a coarse
split, along one direction. Noise settles the larger split first, so the *onset*, the noise level at which
smoothing starts, picks the level. Smoothing that starts between the two keeps the coarse group and fills in
between the fine values. Sections 1 to 5 study that operation: keep the larger, fill in the smaller.

This experiment adds *crossed* features: splits along directions of their own, each the same whichever side of
the others a sample is on, so that every combination occurs. The test data's features also lie along orthogonal
directions and take their values independently, and "independent" in this report means crossed in that strict
sense. Crossed
features of clearly different sizes act like nested levels, because the onset still separates them; that holds
for the true data and for a per-feature smoother, and Section 3 says how far it holds for a list. Crossed
features of equal size have no order. That is the new case, and the title's "one level made of many features".

**What changes in it.** The training set is a *list* of examples. Timing still says when to smooth. In the
one-feature theory, smoothing works because each group holds several training examples to fill between. With
$k$ features the groups multiply into $2^k$ *coarse modes*, one for each pattern of groups, and a list runs out
of examples per mode. Two kinds of smoother are compared throughout: one that uses only distances to *whole*
training examples, and one that smooths along each *feature* on its own.

**What is arithmetic and what the runs found.** That a blend of examples from different coarse modes lands
between the modes is arithmetic: the output is an average, and Section 2's proof is short. The results that could
have come out otherwise say *when* a sample's nearest examples share its mode. They are the ones to take away:

- **The usable onsets are set by the list, not by the sizes of the features.** Whole-example blending starts to
  fill in at $0.40$ to $0.45$ times the half-distance to the nearest example in the same mode, and stays safe up
  to $0.27$ to $0.43$ times the half-distance to the nearest in another mode (five of the six built lists; on
  the sixth the grid of onsets ends first, at $0.46$). So the one-feature rule (smooth
  above the fine scale and below the coarse one) holds with those two distances as the scales, and both change
  with the list. *Measured on the lists built with several examples per mode.* (Section 2)
- **A small spread in feature sizes is enough, and a list covers only so many features.** With sizes 10% apart
  the nearest example agrees on the eight largest of 24 features for $0.95$ of examples; with equal sizes there
  is no feature it agrees on that often. However wide the spread, 4096 examples cover about ten features, two
  short of $\log_2 4096 = 12$. *A count; the list size was not varied.* (Section 3)
- **More examples help only at an equal amount of blending,** and in three of four class pairs mostly because
  the same blending is then reached at a lower noise level. *Measured and predicted in advance; the reason is
  post hoc.* (Section 4)

The six findings, in the order of the sections:

1. **What decides whether blending whole examples is valid is whether a sample's nearest training examples are in
   its own coarse mode, not the size of the list.** Same data, same list size, same smoother: a list built with
   62 examples per mode fills in $0.20$ of features with nothing in a gap; a random list, in which almost every
   example is alone in its mode, fills in $0.004$ and puts $0.38$ of samples in a gap. *Measured. The mechanism is
   proved in terms of weights, for smoothers whose output is a weighted average of training examples: with no
   weight on same-mode examples, a fine value cannot move unless some group moves further, provided the heaviest
   other-mode example carries more than $a/A$ of the other-mode weight. That proviso is measured, for
   nearest-pair blending on two lists. The proof is not yet checked by the theory report's author.*
   (Section 2)
2. **Whether they are depends on the data, and the synthetic test data are the worst case.** Many independent
   features of exactly equal size leave almost every example of a random list alone in its mode. A spread of
   sizes puts the nearest example in the same mode on the largest features (*a count, with a sampler check*);
   so do classes that are far apart compared with the spacing inside them (*images*). (Section 3)
3. **On images the same quantity decides: the weight an output puts on images of another class.** It can be
   computed at the onset, and it tracks how much of the output ends up on other classes. How much crosses
   follows how close the classes are; with all ten classes in one list it is what the closest classes give.
   The image runs have width one (classes are one split with several sides), so they test this rule and not
   the many-features claim. *Measured. The predictor failed its first test, then held on three new pairs
   and, committed in advance, on
   the ten-class list. For the closest classes the judge is too weak to say.* (Section 4)
4. **More examples make blending safer only at an equal amount of blending.** (Blending is the share of an
   output that comes from examples other than its main one.) At an equal onset they do not. *Measured,
   predicted in advance.* *Post hoc:* a count made afterwards shows where the gain is: a longer list reaches the same
   blending at a lower noise level, where the noise carries fewer starts next to another class. That accounts
   for most of the gain in three of four class pairs and half in the fourth. *A reading:* set the onset
   by how much blending is wanted, not by a noise level. (Section 4)
5. **Smoothing each feature on its own does not need same-mode neighbours, but it was handed the features.** That it
   works is true by construction here. Its two costs are knowing the directions, tested only in a two-feature toy
   and only for the reverse operation (Section 6), and assuming independence, whose price is known without a run.
   (Section 5)
6. **The reverse operation needs a direction, whatever the list.** With crossed features one can also fill in
   a larger feature and keep a smaller one sharp. No onset and no single smoothing radius does that. A smoother
   along the larger feature's direction does, and finding 1 applies to it. If it averages the list's own score,
   the list must hold the example that differs from the sample's nearest one in that feature alone. If it takes
   each direction's values on their own, it needs no such example, but it needs the direction far more
   accurately. Where sizes differ, the list's covariance gives a direction. In a two-feature toy with lists of
   400 that is good enough for the first kind and leaves the second kind's kept feature about 5% off. *Argued.
   The toy agrees with every step it tests and is not representative of many features.* (Section 6)

**How this differs from the claim the experiment started with.** That claim was: timing says when to smooth, and
with many independent features the smoother also has to know along which directions. For the operation that
Sections 1 to 5 study, the evidence supports it as one case, not as the rule. It is the case where a sample's
nearest examples are in other modes, and there the only smoother that worked was the one handed the features.
Where the nearest examples share the mode, no directions are needed. For the reverse operation the claim is the
rule: to fill in the larger of two features and keep the smaller, no timing and no single smoothing radius is
enough (*argued*, Section 6). Two tests that the directions claim would need are missing: how accurately the
directions must be known, measured only in Section 6's two-feature toy and only for the reverse operation, and
what a trained network does. What
happens when features depend on each other needs no run: the per-feature smoother's invalid share is the share
of impossible combinations (Section 5).

**What it means for real diffusion models** is in Section 7. In short: they sample well to the extent that
their smoothing is unlike averaging whole examples, and their two known failures, copying and samples that fall
between modes, are the two failures seen here. *Argued; no trained network was run.*

## 1. Setting, and what carries over from one feature

The one-feature theory in `EXPERIMENTS.md` (at the repo root) has coarse groups a distance $2A$ apart and, inside
each group, fine values $2a$ apart. Start smoothing after the group has settled and before the fine value has,
and the sample keeps its group and can end between two fine values. This experiment asks what happens with $k$
such features at once.

**Crossed and nested.** Two splits are *nested* if the smaller sits inside the sides of the larger: it exists
on one side only, or differs from side to side, or repeats on both sides along the larger split's own direction,
as the fine values of the one-feature theory do. They are *crossed* if the smaller lies along a direction of its
own and is the same on both sides, so that all four combinations occur and a move along one split leaves the
other alone. The one-feature theory and the teammate's tree runs are about nested splits (for the tree runs,
`history/REFRAME_1_frame.md`, Section 1.3). In this experiment each feature is one direction carrying two nested
levels, its group and its fine value, and the $k$ features are crossed with each other. They also lie along
orthogonal directions and take their values independently of each other; "independent" in this report means
crossed in that strict sense.

A crossed split of clearly different size is a sub-split repeated identically under each branch of the larger one.
For keeping the larger split and filling in the smaller, that is the nested case, and the onset separates the two in
the same way, though not at identical noise levels. *Argued; it holds for the true data and for a per-feature
smoother, since each independent feature follows its own one-coordinate flow.* The case the nested results do not
cover is crossed features of equal size, which have no order. That is this experiment's subject. Such a set of
crossed features of one size is a *level*, and its *width* is the number of features in it, not the number of
combinations. Ten independent two-way features have width ten. Ten image classes are one split with several sides
and have width one.

The reduction holds in one direction only. Filling in the larger of two crossed features while keeping the smaller
one sharp has no nested counterpart, and no onset reaches it. Section 6 takes it up.

**Setting.** The test data have $k$ coordinates. Each takes one of the four values $\pm A \pm a$ with $a = 1$: the
sign of $A$ is the feature's *group*, the sign of $a$ its *fine value*. The features are independent, so all $4^k$
combinations are valid. The groups are the level to keep and the fine values the level to fill in. The training
list is all combinations or a random $N \le 4000$ of them. A sample starts from a training example, gets noise of
size $r_0$ (the *onset*), and the sampler runs from there to almost zero noise with a smoothed score. The
sampler is deterministic: Heun steps on the probability-flow equation, with no noise added after the onset
(Section 8 says what that leaves out).

Two kinds of smoother are compared.

- A *whole-example* smoother uses only distances to whole training examples. The one run most is nearest-pair
  blending: it blends the two training examples nearest the current point, at one strength ($\kappa = 0.5$ in
  Chen's smoothed score; every nearest-pair figure in this report is at that value). Its output is a weighted
  average of training examples, which is what Section 2's proof is about; a whole-example smoother need not be
  one.
- A *per-feature* smoother is given the directions of the features and smooths along each on its own.

A sample is a *copy* (a training example), has a *valid in-between value* (some feature between its two fine
values, every group intact), is a *new combination* (its features that have settled on a training value make a
combination that is not in the list), or is *invalid*: some feature in the *wrong group*, or *in a gap* between
groups where no data lies. Each sample gets one label, and a new combination keeps that label even if some of
its other features are in between. An in-between value and a new combination are two kinds of new sample with
different causes (Section 5).
Samples were scored with a strict and a loose set of tolerances; this report uses the strict one, so some figures
are smaller than in earlier write-ups ($0.08$ where they have $0.11$).

**Timing carries over.** *Measured per feature, then arithmetic; a Gaussian-tail formula with no run agrees
within $0.05$ (Section 7).* Per feature nothing depends on $k$. A sample is lost
if any one of its features changes group, so the latest safe onset falls slowly as features are added:

| Features to keep | 1 | 16 | 64 | 256 |
|---|---|---|---|---|
| Latest safe onset, $A = 10$ | 5.99 | 3.53 | 3.02 | 2.68 |
| Latest safe onset, $A = 3$ | 1.56 | 0.84 | 0.72 | 0.64 |

This is for the per-feature smoother. A whole-example smoother's timing follows the list, not $A$ (Section 2).

**Modes outnumber the list.** An example's pattern of groups over all $k$ features is its *coarse mode*. Two
examples in the same mode agree on the whole level to keep and differ only in fine values. A level of $k$
independent features has $2^k$ modes, and a list of $N$ examples holds at most $N$ of them. For a random list of
4000:

| $k$ | Coarse modes, $2^k$ | Examples per mode | Examples that share their mode with another |
|---|---|---|---|
| 6 | 64 | 62 | 1.000 |
| 8 | 256 | 16 | 1.000 |
| 16 | 65,536 | 0.06 | 0.057 |
| 64 | $1.8 \times 10^{19}$ | $2 \times 10^{-16}$ | 0.000 |

The $k = 16$ row is the $A = 10$ list; the $A = 3$ list gives $0.060$.

## 2. What blending whole examples needs

**Two examples in the same coarse mode blend into a valid in-between value. Two in different modes blend into
a gap. So an output is invalid to the extent that the smoother's weight sits on examples from other modes.**

**The decisive comparison.** $k = 16$, $N = 4000$ and nearest-pair blending are fixed; only how the list is built
changes. $h_s$ and $h_c$ are the median half-distances to the nearest example in the same mode and in another mode.

| $A$ | Examples per coarse mode | $h_s$ | $h_c$ | Features in between, at best | In a gap there | Safe up to onset |
|---|---|---|---|---|---|---|
| 10 | 1000 | 1.41 | 21.1 | 0.162 | 0.000 | 8.06 |
| 10 | 62 | 2.00 | 18.6 | 0.198 | 0.000 | 8.06 |
| 10 | 4 | 2.45 | 13.6 | 0.120 | 0.000 | 5.41 |
| 10 | 1 in nearly every occupied mode (random list) | 2.83 | 10.5 | 0.004 | 0.38 | none |
| 3 | 1000 | 1.41 | 6.6 | 0.157 | 0.000 | 3.00, the grid's end |
| 3 | 62 | 2.00 | 5.1 | 0.205 | 0.003 | 2.15 |
| 3 | 4 | 2.45 | 4.1 | 0.092 | 0.07 | 1.11 |
| 3 | 1 in nearly every occupied mode (random list) | 2.83 | 4.0 | 0.002 | 0.59 | none |

"Safe" means at most $0.05$ of samples in a gap and at most $0.05$ in the wrong group. For comparison, the
per-feature smoother fills in $0.26$ and is safe up to onset $2.44$ at $A = 10$ ($0.79$ at $A = 3$): the last
onsets of the grid below Section 1's $3.53$ and $0.84$.

![Blending whole examples, with and without same-mode neighbours](out/figR3_partners.png)

*Fig 1. 16 features, 4000 examples, $A = 10$. Left: share of features validly in between; right: share of samples
that are invalid; both against the onset. To see: per-feature smoothing reaches $0.26$; whole-example blending
reaches $0.20$ on a list built with 62 examples per mode, $0.08$ for the starts of a random list that happen to
share their mode with another example, and nothing for the starts alone in their mode. On the right, the starts
alone in their mode are invalid from the smallest onsets, while every other curve stays at zero up to onset
$2.4$. The figures call an example in the same coarse mode a "partner".*

**The same split inside one random list** ($k = 16$, $N = 4000$, $A = 10$). About 230 of its 4000 starts happen to
share their mode with another example:

| Onset $r_0$ | 0.33 | 1.10 | 2.44 | 3.63 |
|---|---|---|---|---|
| **Alone in its mode**: in a gap | 0.181 | 0.271 | 0.403 | 0.505 |
| copy | 0.690 | 0.617 | 0.515 | 0.429 |
| **Mode shared**: in a gap | 0.000 | 0.000 | 0.000 | 0.010 |
| features validly in between | 0.000 | 0.038 | 0.083 | 0.037 |

For a start alone in its mode the smoother copies or blends into a gap, from the smallest onsets on.

**Why** (`PROOF_whole_example.md`; **not yet checked by the theory report's author**). The smoother's output is
a weighted average of training examples, and the sampler's steps keep the sample one, up to the leftover noise
(about $0.01$ per coordinate at the end of the run) and a pull of at most $0.07$ of the move back towards the
start. Each level of a feature, its group and its fine value, therefore moves by the share of its gap equal to
the weight, averaged over the run, on the examples that differ from the start in that level. So a fine value can
move and leave every group alone only if the weight sits on examples of the same mode. Where there are none, any
move of a fine value comes with a larger move of some group, provided the heaviest other-mode example carries
more than $a/A$ of the weight on other modes. Ten or more equally weighted other-mode examples at $A = 10$, or
three or more at $A = 3$, each differing from the start in one group, fail that proviso. The proviso is
measured, not proved: with weights tracked through the sampler on two random lists ($k = 16$, $N = 4000$,
$A = 10$ and $A = 3$), it held in every sample that moved from a start alone in its mode. The smallest share
was $0.50$ and $0.42$, against $a/A = 0.10$ and $0.33$. Section 6 applies the same
arithmetic to a smoother that averages the list's score along one direction.

**What qualifies it.**

- **A same-mode example is necessary, not sufficient: the weight must also stay on it.** For that the other
  modes must be far away compared with the spacing inside a mode. At $A = 3$ with 4 per mode, $h_s = 2.45$ is
  close to $h_c = 4.1$, and $0.07$ of samples are in a gap though every start has same-mode examples. On random
  lists at $A = 3$, starts that share their mode have $0.02$ to $0.29$ of their samples in a gap at the onset
  where their in-between share is largest (ten lists; above $0.05$ on nine).
- **The width that counts is that of the level to keep.** The built lists keep all 16 features in the level to
  fill and cut the level to keep to 4, 64 or 1000 modes. Many features in the level to fill do no harm.
- **Timing follows the list.** Whole-example blending starts to fill in at $0.40$ to $0.45$ times $h_s$ and stays
  safe up to $0.27$ to $0.43$ times $h_c$. That leaves out the list with $A = 3$ and 1000 per mode, which is
  still safe where the grid ends, at $0.46$ times $h_c$.
- **Thin and empty modes.** A start alone in its mode copies at low onset and lands in a gap more as the
  onset rises. Under nearest-pair blending no sample ends in a mode with no training example, on any of the 30
  lists.
- **The outcome can be predicted at the onset.** Take the pair nearest the noised start and hold it fixed
  (Theorem 11.1 of `theory/final_theory_report.pdf` gives the blend for a fixed pair). With nothing fitted, on
  the list of Section 5 ($k = 16$, $N = 4000$, $A = 10$) this follows the measured invalid share within $0.01$
  up to onset $0.5$ and runs too high above it (by up to $0.11$). Other lists are less close: over all 30 the
  largest gap runs from $0.001$ to $0.20$ and the median gap from $0.000$ to $0.066$. It is worst at $k = 64$,
  where at $A = 10$ it is also up to $0.02$ too low below onset $0.5$. It runs high where the pair changes
  during the run, which that report's Proposition 11.2 shows can happen. The image runs use this predictor.

**How strong.** The built lists are the evidence: six lists, measured. They change two things at once: how many
examples a mode holds, and how near the nearest neighbour is. The split inside one random list holds the list
fixed and compares starts with and without a same-mode example, which separates the two. In that split, "nothing
validly in between for a start alone in its mode" is by construction of the count; the measured part is the gap
rows. The scoring leaves a small exception: a coordinate's position mixes its group and its fine value, so up to
$0.06$ of samples from starts alone in their mode are scored as in between. The proof covers smoothers whose
output is a weighted average of training examples, and its conclusion needs the proviso above. It does not cover
a trained network, the fixed-distance average as coded (one call of it is not such an average), or weight spread
over many other-mode examples that each differ from the start in few groups.

## 3. When nearby examples share the mode

**The test data are the worst case. Nearby examples share the mode when few modes are in play: because the
level has few features, because the features differ in size, or because the data come in classes.**

**A spread of feature sizes.** Features of clearly different size are different levels, and timing separates
them (Section 1, *Crossed and nested*). That argument is about the onset. A whole-example smoother needs
something else as well: that its nearest examples agree on the larger features. That is what is counted here,
and the question is how close in size features must be to act as one level. *A count on random lists
of 4096 examples with 24 two-way features.* The sizes fall by a fixed ratio from one
feature to the next. $\pi$ is the share of examples whose nearest neighbour differs from them at a feature.

| Size ratio between neighbouring features | $\pi$, features 1–8 (largest) | $\pi$, features 17–24 (smallest) | Nearest neighbour agrees on the top $L$ features for 0.95 of examples |
|---|---|---|---|
| 1 (all equal, as in the test data) | 0.146 | 0.147 | $L = 0$ |
| 1.02 | 0.080 | 0.227 | $L = 1$ |
| 1.05 | 0.028 | 0.340 | $L = 4$ |
| 1.1 | 0.003 | 0.434 | $L = 8$ |
| 1.2 | 0.000 | 0.484 | $L = 10$ |
| 1.41, 2, 3 | 0.000 | 0.499 | $L = 10$ |

With equal sizes the nearest neighbour differs in a random few features of any size, so it is in another mode.
With sizes only 10% apart, distance sorts the features, and the nearest neighbour agrees on the eight largest.
The sorting comes in gradually: four features at 5% apart, one at 2%. A list of 4096 resolves about ten features
from the top.

![When nearby examples share the mode](out/figR4_sizes.png)

*Fig 2. Left: the count above, one curve for each of four size ratios (1, 1.1, 1.2 and 2). To see: flat at
$0.15$ for equal sizes; at a ratio of $1.1$ zero for the largest features and rising to $0.47$ for the smallest;
at a ratio of 2 a step, zero for the nine largest features and $0.5$ from the sixteenth on. Right: one point
per training list, nearest-pair blending. Plotted: the best share of features validly in between against the
share of examples that share their mode with another. To see: rising with that share.*

This is the result that says how far the failure in Section 2 reaches. It reaches lists whose features are all
the same size, or within a few percent of it. And whatever the spread, a list of this size protects only about
its ten largest features.

The same spread of sizes makes the features findable. From a ratio of $1.1$ the eigenvectors of the list's
covariance lie along the features, and at equal sizes they do not (*a count*, Section 6, which also says how
accurately a smoother needs them).

**The sampler shows the same pattern as the count** (*a check made afterwards on one list per ratio, 800 samples*).
Nearest-pair blending was run on these lists, and a feature counted as moved when it ends more than 5% of the way
to its other value. At an onset of half the list's nearest-neighbour spacing:

| Size ratio | Blending | Moved, features 1–8 (largest) | Features 9–16 | Features 17–24 (smallest) |
|---|---|---|---|---|
| 1 | 0.32 | 0.228 | 0.237 | 0.242 |
| 1.05 | 0.24 | 0.074 | 0.174 | 0.274 |
| 1.1 | 0.14 | 0.014 | 0.123 | 0.221 |

With equal sizes every feature is moved alike. With sizes 10% apart the smallest features are filled in about as
often as with equal sizes ($0.22$ against $0.24$), while the largest move in $0.014$ of samples against $0.228$.
That is what valid blending needs. The protection wears off at later onsets ($0.115$ for the largest features at
ratio $1.1$ and an onset of the full spacing), as the starting noise carries samples further.

## 4. Images

**On images the same quantity decides: the weight an output puts on images of another class. It can be computed
at the onset, and at equal blending a longer list carries less of it. Both were predicted in advance. A
count made afterwards locates most of that gain: in three of four pairs a longer list lowers the weight about as
much as it lowers the share of starts that the noise carries next to another class.**

FashionMNIST. The class is the level to keep, so the classes are the coarse modes. That is width one (Section
1): these runs test Section 2's rule on real images, not what happens with many features. Nearest-pair blending
in pixel distance, started from a noised list image.

- *Blending* is the weight an output puts on images other than its largest one.
- The *other-class weight* is the weight it puts on images of another class. It is tracked exactly through the
  sampler and needs no judge. *Read at the onset* means computed from the two list images nearest the noised
  start, before the sampler runs (the predictor of Section 2).
- *Judged invalid* means a small classifier says the class changed, or its confidence fell below $0.8$.
- A *cell* is one list (a class pair or all ten classes), one list size and one onset.

In the synthetic test data a gap is defined exactly. For images it is not: a class is a set of labelled examples,
not a region with an edge. So the exact statements here are about weights. That an average of same-class images
is itself a valid image of the class is an assumption, checked only by the judge (4.3).

**1. The other-class weight read at the onset predicts how much of an output ends up on other classes.** It
failed its first test: in the first run it did not beat two fitted baselines. It then held on three new pairs,
and, committed in advance, on the ten-class list (4.1, 4.2). For the ten-class list as a whole, the share of
outputs judged to have left their class matches that weight, partly through judge errors that cancel. For the
closest classes the two part ways: the judge calls changes on outputs that carry no other-class weight. The
check in 4.3 finds that blending makes few of those in three clothing pairs and leaves Sandal/Sneaker open.

**2. At equal blending a longer list is safer; at an equal onset it is not.** The first half was predicted in
advance in the third run and in the ten-class run. From 100 to 1000 per class the other-class weight at blending
$0.20$ falls by a factor of 4 to 5 for far-apart pairs, about $1.7$ for close pairs and $1.5$ for the ten-class
list. For the close pairs one interval crosses its pass mark and one ends just under it; for the ten-class list
the interval ends just under it. The second half: at an onset scaled to each
list's own spacing, list size changes the other-class weight by at most $0.04$, down for the two far pairs and
up for the two close ones (third run, predicted). At the same onsets in absolute units a longer list was less
safe in all six comparisons of the second run. *A reading, not tested as a rule:* set the onset by the amount of
blending wanted, not by a noise level.

**3. How much crosses follows how close the classes are.** The measure is the distance to the nearest image of
another class over the distance to the nearest of the same class. Over the ten class pairs it runs from $1.16$
(Pullover/Coat) to $2.18$ (Trouser/Bag), and within each run the pairs come out in its order. Only one of those
orderings was a prediction, on three pairs whose order was easy to guess, and no threshold was tested. A longer
list raises the ratio little for a close pair ($1.11$, $1.16$, $1.19$ for Pullover/Coat at 100, 1000 and 3000
per class) and more for a far one ($1.64$, $1.78$, $1.88$ for Bag/Ankle boot); measured, not predicted. In a
list with many classes the distance that counts is to the nearest other class, whichever it is: with all ten
classes in one list the other-class weight sits where the closest pairs sat on their own (4.2). This is the
distance condition of Section 2 again.

**4. A count made afterwards: part of the other-class weight is the starting noise, and for three of the four
pairs that is the part a longer list reduces.** An output can get other-class weight in two ways. The noise can
carry the start next to an image of another class, and the output then switches class. Or the blending mixes an
other-class image into an output that stays near its own class. Without smoothing only the first happens: the
output is a copy of a list image, nearly always the one nearest the noised start. So the first part can be
counted without a sampler, as the share of noised starts whose nearest list image is already of another class
(*post hoc, from saved files*). At blending $0.20$ in the third run:

| Pair | Images per class | Onset that gives blending $0.20$ | Other-class weight | Nearest image already other-class | Remainder (95% interval) |
|---|---|---|---|---|---|
| Bag/Ankle boot | 100 | 3.23 | 0.018 | 0.010 | 0.008 (0.004 to 0.012) |
| | 1000 | 2.16 | 0.004 | 0.003 | 0.001 (0.000 to 0.003) |
| | 3000 | 1.86 | 0.002 | 0.001 | 0.001 (0.000 to 0.002) |
| Trouser/Dress | 100 | 2.65 | 0.049 | 0.040 | 0.009 (0.004 to 0.014) |
| | 1000 | 1.68 | 0.012 | 0.007 | 0.005 (0.002 to 0.009) |
| | 3000 | 1.43 | 0.008 | 0.005 | 0.003 (0.001 to 0.006) |
| Sandal/Sneaker | 100 | 2.34 | 0.045 | 0.029 | 0.016 (0.011 to 0.021) |
| | 1000 | 1.70 | 0.026 | 0.012 | 0.013 (0.009 to 0.018) |
| | 3000 | 1.50 | 0.019 | 0.006 | 0.013 (0.008 to 0.017) |
| Coat/Shirt | 100 | 2.71 | 0.085 | 0.059 | 0.026 (0.019 to 0.033) |
| | 1000 | 1.90 | 0.051 | 0.025 | 0.027 (0.021 to 0.033) |
| | 3000 | 1.64 | 0.045 | 0.020 | 0.025 (0.019 to 0.031) |

Remainders are taken before rounding. Intervals resample the 200 start images of a pair.

- **The count is a third to four fifths of the weight at blending $0.20$:** over half at 100 per class, under
  half for the two close pairs at 1000 and 3000.
- **A longer list reaches the same blending at a lower onset, and the count falls with it.** From 100 to 1000
  per class the count's fall is $1.03$ of the weight's fall for Coat/Shirt (interval $0.80$ to $1.29$), $0.86$
  for Sandal/Sneaker ($0.55$ to $1.19$), $0.89$ for Trouser/Dress ($0.72$ to $1.04$) and $0.51$ for Bag/Ankle
  boot ($0.20$ to $0.82$).
- **For the two close pairs the remainder is above zero at every list size and does not change with it:** from
  100 to 1000 per class by $-0.003$ ($-0.009$ to $+0.003$) and $+0.001$ ($-0.007$ to $+0.009$). For Bag/Ankle
  boot it falls ($-0.007$, interval $-0.011$ to $-0.003$) to a level not distinguishable from zero.
- **How far to trust it.** The count was checked against the thing it stands for, a sampler with no smoothing,
  on one pair and list size (Sandal/Sneaker, 100 per class, three onsets): other-class weights of $0.000$,
  $0.034$ and $0.228$ against counts of $0.000$, $0.033$ and $0.239$, with every output a copy. At blending
  $0.20$, interpolated from those three onsets, the remainder measured against that run is $0.015$ ($0.010$ to
  $0.020$), against $0.016$ from the count. At the latest onset the count is not precise enough to split the
  weight: there it is $0.011$ above the run without smoothing. A separate figure points the same way as the
  split: in the first two runs, pooled over onsets and list sizes, 64 to 86% of the other-class weight comes
  from outputs that are at least $0.9$ other-class images, which are switches and not blends.

### 4.1 Three runs on class pairs

Two classes at a time, with 100, 1000 and 3000 images per class.

| Run | Class pairs | Predictions | Outcome | What it did to the claim |
|---|---|---|---|---|
| First | Trouser/Bag, Sneaker/Ankle boot, Pullover/Coat | Four, written before the run | **Three failed.** A half blend with the nearest other-class image was to be invalid at least half the time: $0.05$, $0.17$, $0.42$. The predictor was to beat two baselines: it did not. Far-apart classes with a long list were to keep the other-class weight under $0.05$: $0.167$. One held: at equal other-class weight the invalid share does not depend on list size | The claim was that blending is valid wherever a group is well populated. Pullover/Coat with 3000 per class is well populated and $0.4$ of its outputs are invalid. Reworded: valid only for far-apart classes; more examples change nothing |
| Second | Sandal/Dress, T-shirt/Dress, T-shirt/Shirt | Five, restating the first run's post hoc readings | **All five held as written.** An audit afterwards leaves one as a real test: the other-class weight read at the onset predicts the invalid share, with a median error of $0.022$ against $0.045$ and $0.051$ for two fitted baselines. Two could hardly fail. One passed largely on cells where no output leaves its class, and all its misses are T-shirt/Shirt. One ("more examples do not make blending safer") held as written, but every list was run at the same onsets, so it does not show what it was read to show | Reworded: more examples make a given amount of blending safer. Post hoc at the time |
| Third | Bag/Ankle boot, Trouser/Dress, Sandal/Sneaker, Coat/Shirt | Four, three in weights and one in judged shares, committed in git before the launch | **All four held on the point estimates.** At blending $0.20$, the other-class weight at 1000 per class is $0.20$, $0.25$, $0.57$ and $0.61$ times that at 100 per class, against a pass mark of $0.7$. For the two close pairs the 95% intervals are $0.45$ to $0.71$ and $0.52$ to $0.70$, so the first crosses the mark and the second ends just under it. At an onset set from each list's own spacing, list size makes no difference (within $0.04$) | Supports the second rewording: clearly for far-apart pairs, marginally for close ones |

![Third image run](out/figR7_images_sizes.png)

*Fig 3. Third image run, one panel per pair. Plotted: other-class weight (logarithmic axis) against blending, one
line per list size, one point per onset. To see: at any amount of blending the 100-per-class line lies above the
other two. The gap is large for the two far pairs on the left and small for the two close pairs on the right.*

### 4.2 All ten classes in one list

Two classes at a time could have been a best case, so a fourth run put all ten classes in one list, at 100, 300
and 1000 images per class. Five predictions were committed in git before the launch, with pass marks taken from
the class-pair runs. **All five held.**

| Prediction | Pass mark | Result |
|---|---|---|
| T1. The other-class weight read at the onset tracks the measured one, in cells where it is at least $0.05$ | Ratio $0.8$ to $1.3$ | $1.02$ to $1.27$ in 25 cells |
| T2. Judged class changes track the other-class weight, in the same cells | Ratio $0.7$ to $1.3$ | $0.90$ to $1.03$ |
| T3. At blending $0.20$ and 1000 per class, the other-class weight is above a middling pair's but bounded | $0.04$ to $0.15$ | $0.067$ (95% interval $0.057$ to $0.076$) |
| T4. At blending $0.20$ it falls from 100 to 300 to 1000 per class | Falling; 1000 at most $0.75$ of 100 | $0.101$, $0.080$, $0.067$; ratio $0.66$ (interval $0.58$ to $0.745$) |
| T5. The four upper-body classes (T-shirt, Pullover, Coat, Shirt) do the crossing | They carry at least $0.55$ of the other-class weight; at least $0.65$ of theirs stays among the four | $0.68$ and $0.85$ |

![All ten classes in one list](out/figR8_images_ten.png)

*Fig 4. Left: other-class weight (logarithmic axis) against blending. Blue: the ten-class list at three sizes.
Grey: each of the ten class pairs on its own, 1000 per class. To see: the blue lines run along the top of the grey
ones, beside Pullover/Coat, with the 100-per-class line highest. Right: at blending $0.20$ and 1000 per class, the
mean weight a start class (row) puts on each other class (column). To see: two blocks, the upper-body classes
with Dress at their edge, and the three shoe classes; nothing between the blocks.*

- **The full list behaves like the closest pairs.** It sits where they sat on their own: $0.067$ at
  blending $0.20$, against $0.001$ to $0.073$ over the ten pairs (median $0.024$). It differs by class: Shirt
  $0.168$, Coat $0.137$, Pullover $0.101$, the other seven $0.024$ to $0.049$.
- **Classes that were far apart as a pair may lose more in the full list.** Trouser and Bag lose $0.028$ and
  $0.024$ there, where the pair on its own lost about $0.001$. With 25 starts per class, per-class figures are
  good to about $\pm 0.03$, so this is at the edge of the noise.
- **More examples still help, at about the close pairs' rate:** a factor of $1.5$ from 100 to 1000 per class,
  against 4 to 5 for the far pairs.
- **Two held narrowly.** T1 depends on its cut-off: in the eight cells below $0.05$ the ratio is $1.24$ to
  $1.52$, because the predictor is $0.006$ to $0.017$ too high in every cell. T4's interval reaches $0.745$
  against a mark of $0.75$.
- **T2 holds for the list as a whole, not per class** (post hoc). The judge's accuracy is $0.88$ overall and
  $0.68$ on Shirt, and per start class the judged share is off by up to $0.087$; the errors partly cancel.
- One list seed, 25 start images per class, lists up to 1000 per class.

### 4.3 The judge for close classes

For close classes the judge calls some outputs a change of class although they carry no other-class weight. A
check after the runs asked whether that is the judge's error or real ambiguity. No sampler was run, and the
criteria were committed before any new judge was trained.

- **No clearly stronger judge could be trained** from the images held back for judging: accuracy on
  T-shirt/Shirt stays near $0.86$ whatever the recipe. The planned test, whether the cases shrink as the judge
  improves, is therefore undecided for all four close pairs.
- **T-shirt/Shirt, Pullover/Coat, Coat/Shirt: blending makes few of these class changes.** A second judge of the
  same strength scored the same outputs. Of the first judge's cases, 44 to 61% are not repeated by the second;
  35 to 52% sit on real images that the second judge itself does not read as one class; about 4% are changes
  that appear although it reads every real image involved as one class.
- **Sandal/Sneaker: undecided.** There 37% of the cases look made by blending, and the second judge calls more
  changes than the first. All 155 such outputs start from a Sandal and are called a Sneaker. Twelve of them are
  drawn in `out/blends_sandal_sneaker.png`. Whether such an output is a Sandal or a Sneaker is a matter of
  labelling. More likely it is neither: a straight pixel average of two sandals is often not a clean image of
  any class. None of the results stated in weights depends on it.
- The T-shirt/Shirt outcome was foreseeable from the script's self-test before the criteria were committed.

## 5. Smoothing each feature on its own

**It does not need same-mode neighbours, because each feature alone is well covered by any list. Here that is
true by construction: the smoother is handed each feature's directions and true values and never sees the
list.**

What the samples are, at $k = 16$, $N = 4000$, $A = 10$, onset $2.44$ (the list holds $9 \times 10^{-7}$ of all
combinations):

| Smoother | In a gap | Copy | New combination | In between only | Other valid |
|---|---|---|---|---|---|
| Exact score over the list | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| Whole examples: nearest-pair blending | 0.381 | 0.527 | 0.004 | 0.009 | 0.079 |
| Features separately, no smoothing | 0.000 | 0.001 | 0.999 | 0.000 | 0.000 |
| Features separately, with smoothing | 0.000 | 0.000 | 0.868 | 0.132 | 0.000 |

Treating the features separately gives the new combinations; smoothing adds the in-between values. New
combinations are labelled first, so the $0.132$ is not all that smoothing fills in: in the last row $0.258$ of
all features are in between, and the samples labelled new combinations hold at least $0.126$ of that. This is
the favourable case: at $A = 3$ the last row has $0.037$ in a gap.

**What it costs.**

- **Knowing the directions.** The smoother is handed them. How accurately they must be known is a teammate's
  separate result (Davin's tilt law, cited in `history/PLAN.md`; it is not in this folder and was not re-run here).
  Whether a smoother can estimate the directions from the list was not run on these data. Section 6 argues
  when the list's covariance can supply them and how accurately two kinds of smoother need them, with a
  two-feature toy and a count for 24 features.
- **Assuming independence.** *Known without a run: the invalid share is the share of impossible combinations,
  which whoever builds the data chooses.* Here every combination is valid, so a new combination is right by
  construction. Where features depend on each other, a per-feature smoother puts weight on impossible
  combinations. If a fine split exists on one side of a coarse split only, half of the outputs on the other side
  are impossible. If only patterns whose signs multiply to $+1$ are allowed, the impossible share tends to one
  half, and no count of pairs or triples in the list would show the dependence.

## 6. The reverse operation: filling in a larger feature and keeping a smaller one

*Argued. A two-feature toy (`rectangle_toy.py`) agrees with every step it tests, but it is an illustration and
not evidence for many features; what it leaves untested is listed at the end of the section.*

**Sections 2 to 5 keep the larger split and fill in the smaller. With crossed features one can ask for the
reverse: fill in a larger feature and keep a smaller one sharp. No onset and no single smoothing radius reaches
it. A smoother along the larger feature's direction does, because the score of crossed data is a sum over the
features. If that smoother averages the list's own score, Section 2's rule returns and it needs the same kind of
neighbour. If it takes each direction's values on their own, it does not, but it needs the direction far more
accurately.**

**The operation exists only for crossed features.** A nested small split that exists on one side only, or
differs between the sides, gives "halfway along the large feature, with the small one sharp" no place to be. One
that repeats along the large split's own direction, as in the main test data, has such a place on paper, but any
average along that direction blurs the small split together with the large one. A crossed small split lies along
its own direction and is the same on both sides. For two features the data are the corners of a
rectangle, and the place is a long edge. *Sharp* means the small feature ends on one of its two values, not
that it keeps the start's value: the onset is far above the small feature's size.

**No onset and no single smoothing radius reaches it.**

- **Radius.** Under a kernel that is the same in all directions, every feature sees the same one-coordinate
  average. An in-between value of the large feature needs that average to reach about the large half-size. A
  sharp small feature needs it to stay inside the small half-size. Both cannot hold at once. A radius that changes
  with the noise does not help either: the small feature ends sharp only if the kernel is narrower than its
  half-size over the last stretch of the run, and under such a kernel the large feature closes on a list value
  at the same rate (third point). Where the large feature ends does depend on the earlier radii.
- **Timing.** An onset selects features by size from the top down. It cannot take the larger and leave the
  smaller.
- **A final exact stage.** Under the exact score, once the weight is on one example, the sample's distance to
  that example shrinks in proportion to the noise. The sample ends on it. That undoes the blend, and it is a
  copy.

**Along the larger feature's direction it works, because the score is a sum.** Write $p_t$ for the data's
density after noise of variance $t$. For crossed features along orthogonal directions, with every combination
weighted as the product of its features' weights, $p_t$ is a product over the features, so

$$\log p_t(x) = \ell_L(x_L) + \ell_S(x_S), \qquad \partial_S \log p_t = \ell_S'(x_S).$$

The small feature's part of the score does not depend on the large coordinate. Averaging the score exactly
along the large direction changes $\ell_L'$ and leaves $\ell_S'$ as it is. The small coordinate follows the
exact flow of a two-point distribution and ends on one of its two values, wherever the sample sits along the
large feature. It is never smoothed. In effect the small coordinate sees the data with the large feature
divided out.

This does not depend on the shape of the average. Any kernel that averages along the large direction and not
across it leaves $\ell_S'$ as it is, for the same reason.

- **Exact in one coordinate is not a copy.** The sample ends sharp on the small feature and in between on the
  large one, which is not a list example.
- **Nested data have no such score.** There the small feature's part of the score depends on the branch. Between
  the branches there is no one small score to follow.
- **The number of features does not enter.** Each coordinate follows its own flow (Section 1).
- **A list's weights are a product only roughly.** Then the small feature's score depends a little on the large
  coordinate. In the toy this changed nothing.

**With the list's own score, Section 2's rule applies.** Averaging the list's score over a region centred on the
sample gives a target, the point the score pulls the sample towards, that is a weighted average of list examples;
this is the arithmetic of Section 2 applied to an average along one direction. The examples that carry the weight
are those within the average's reach along that direction. Their blend is the wanted one only if they agree on every
other feature. For that the list must hold the *mirror image* of the example the sample sits nearest: the one that
differs from it in the feature being filled and in nothing else. A random list of $N$ out of the $2^k$ combinations
of $k$ two-way features holds it with probability about $N/2^k$ when $N$ is far below $2^k$. Without it, the
examples in reach differ on features that were to be kept, and those come out blended; or nothing is in reach and
the sample is a copy.

A *factored* smoother, whose score is a sum of one-coordinate scores each built from the list's values along
that direction alone, needs no mirror image: each direction alone shows both of its values. This is Section 5's
smoother with the values read off the list instead of handed over, at Section 5's price: the directions, and the
assumption that every combination is valid.

**The two smoothers need the direction to different accuracy.** The list's own score is anchored to the list:
averaged along a slightly wrong direction, it still pulls the small coordinate to the list's true values. With an
average of half-length about $A$, on a list that holds every combination, it loses nothing while the direction
error is well below $a/A$ and about half of the samples at $a/A$. The factored smoother ends each coordinate on
one of the list's values *along its own direction*. A direction off by an angle $\varepsilon$ leaves the kept
feature off by $\varepsilon$ times the sample's distance, along the large direction, from the list example whose
value the kept coordinate lands on. For an in-between sample that distance is between $0.5A$ and $1.5A$, so the
error is about $\varepsilon A$. A sample whose large feature ends on a value is off by nothing or by
$2\varepsilon A$. To keep the small feature within a few percent of $a$ the factored smoother needs
$\varepsilon$ a few percent of $a/A$. So the smoother that tolerates a wrong direction needs the mirror image,
and the one that needs no mirror image needs the direction far more accurately. *Argued; the toy measures both.*

**Where the direction can come from.**

- **The list's covariance.** *Argued; the toy and a count test parts of it.* For crossed features along
  orthogonal directions, with uncorrelated values each about equally common, the eigenvalues are the squared
  half-sizes and the eigenvectors the feature directions. It needs second moments only. For a random list of
  $N$ its direction error between two features is about $(a/A)/\sqrt{N}$ when $a \ll A$, and grows as
  $1/(1 - (a/A)^2)$ as the sizes approach. With many features the errors from each of the others add. For two
  features that is well inside what the list's own score tolerates, and it leaves a factored smoother's kept
  feature off by about $a/\sqrt{N}$. It fails at equal sizes, where the eigenvalues tie, and on a list that
  makes the features look correlated.
- **The score's own Jacobian.** *Argued, not run.* With $D_t(x)$ the exact score's target at $x$,
  $\nabla D_t(x) = \mathrm{Cov}[x_0 \mid x_t]/t$. Its top eigenvectors at a given noise are the directions still
  undecided near the sample, largest first. It is computed from the list, so where the list is sparse it shows
  the list's geometry (Section 2).
- **Locality.** *Argued, not run.* Smoothing patch by patch assumes features are local in the image. Its price
  is Section 5's, independence: combinations of patches can be impossible as a whole (Section 7).

So the sizes that let timing separate two crossed features also give a direction for filling in the larger one.
Equal sizes are again the hard case: timing cannot order the features and the covariance cannot find them.

**The toy.** Two crossed two-way features: the corners of a rectangle with half-sides $A = 10$ and $a = 1$. The
list is 400 draws from the corners and the onset is $0.6A$. The average is a box, an even average over a
window, as in the first test-data runs. Rows have 2000 samples, and 1000 in the four sweeps (radii, switch-back points, other onsets, turned
directions) and in the twelve-list row. "In between" is within $0.5A$ of the large feature's midpoint, and "sharp" is within $0.05a$ of a
small value, counted among the in-between samples. Predictions were written before each run, with these exceptions
(Section 9): the factored smoother's rows on lists that hold every corner, including its direction sweep and the
twelve-list row, had none; the sweep over other onsets and the covariance's direction error against list size
have none in the script's header; and in the 24-feature count the component along the own feature was added after the
prediction for equal sizes failed. The full tables are in `out/rectangle_toy.txt`.

| Step of the argument | In the toy |
|---|---|
| One radius in all directions | No sample has the large feature in between and the small one sharp, at any of seven radii |
| Exact, smoothed, exact | None either. After the switch back to the exact score, the median distance to the nearest example shrinks in proportion to the noise at all four switch-back points |
| The list's own score along the large direction, direction handed over | In between for $0.190$ of samples, which the onset sets ($0.196$ predicted); sharp in $1.000$ of those |
| The same, direction and half-size from the list's covariance ($0.0028$ rad off, half-size $9.945$) | $0.181$, lower because of the half-size ($0.190$ with the true one); sharp in $1.000$ |
| Factored, directions handed over | $0.191$; sharp in $1.000$ |
| Factored, directions and half-size from the list's covariance | $0.181$; sharp in $0.945$ on this list |
| Both smoothers with the covariance's direction and half-size, on twelve lists of 400 | Direction error $0.0010$ to $0.0087$ rad. The list's own score: sharp in $0.995$ to $1.000$. Factored: sharp in $0.108$ to $1.000$, median $0.585$; the small feature's median error is $0.011a$ to $0.086a$, median $0.046a$, so the $0.05a$ that counts as sharp falls in the middle of the range |
| The list's own score, direction turned by an angle | Sharp in $1.000$ up to $0.02$ rad, $0.953$ at $0.05$ and about half ($0.516$) at $0.1$, which is $a/A$ |
| Factored, direction turned by an angle | Sharp in $0.927$ at $0.0028$ rad, $0.461$ at $0.005$ and $0.036$ at $0.01$. The small feature's median error is $0.106a$ at $0.01$ rad and $0.517a$ at $0.05$, about $\varepsilon A$ |
| A list with one corner missing, the list's own score | Sharp in $0.844$; $0.918$ of the others lie on the line between the two examples in reach; no sample at the missing corner |
| That list, factored, directions handed over | Sharp in $1.000$; $0.053$ of all samples end at the missing corner |
| That list, factored, directions and half-size from its covariance | Sharp in $0.000$. The missing corner makes the features look correlated and turns the covariance's direction by $0.052$ rad, far beyond what the factored smoother tolerates |

One count goes beyond two features: 24 crossed features, 4096 random examples, 5 lists, the 8 largest features.
The covariance's eigenvectors lie along the features from a size ratio of $1.1$ (median component along the own
feature $0.99$) and not at equal sizes ($0.17$); that component is a measure added after the predicted one
failed (Section 9). Moving one half-size along an estimated direction displaces the worst-hit other feature by
$0.09$ of its own half-size at a ratio of $1.1$, $0.05$ at $1.2$ and $0.03$ at $2$ (medians over features and
lists). That is about the error a factored smoother would leave in that feature. A list this sparse rules out
the list's own score whatever the direction, since the mirror image is not there.

**What the toy does not show.**

- **It understates the failure of the list's own score.** A two-feature list can miss one corner of four, and the
  toy loses the small feature in $0.16$ of in-between samples. With many features and a sparse list the mirror
  image is almost never there.
- **It keeps one feature sharp.** With many kept features, errors in an estimated direction add up over all of
  them. No sampler was run on that.
- **It has one split per direction.** In the main test data each coordinate carries a coarse and a fine split,
  and filling in the coarse one would blur the fine one on the same axis.
- **Its missing-corner list is a bad case for the covariance.** A random sparse list keeps each pair of
  features nearly uncorrelated.
- **Steps it does not test:** the Jacobian and locality routes, the $N/2^k$ count, that the number of features
  does not enter, that the shape of the average does not matter, and a radius that changes with the noise other
  than by a switch to the exact score. The box was the only kernel run.
- **Orthogonal features, one size ratio, one seed for the starts, and one list outside the twelve-list row.**

## 7. What this means for real diffusion models, and for the project

*Argued throughout. Experiment A ran no trained network. The outside results are taken from the papers (their
abstracts, and the full text for the $10^5$ figure) and were not re-derived.*

**The puzzle.** If smoothing mixes examples that should not be mixed, how do diffusion models sample well? The
experiment shows that one kind of smoothing mixes badly: averaging whole training examples by their distance.
It does not show that all smoothing does. The per-feature smoother, on the same lists, does not.

**Why real models can sample well.**

- **A network smooths in its own features, not across whole examples.** Kamb and Ganguli argue that
  convolutional models make new images because of locality and equivariance, by mixing and matching local
  patches of training images. That is the per-feature smoother of Section 5 with patches as the features. The
  starting claim of this experiment, that the smoother has to know the features, then reads as: the
  architecture supplies them. Section 6 argues a second reason they must come from somewhere: to fill in a
  larger feature and keep smaller ones sharp, no single smoothing radius works.
- **The amount of data points the same way.** Kadkhodaie and others report that about $10^5$ images are enough
  for two networks trained on separate parts of a dataset to learn nearly the same score (for $80 \times 80$
  face images; they say the number depends on the architecture and image size). By Section 1's
  count, averaging whole examples would need a number of examples that grows like $2^k$.
- **Real data are not the worst case.** The failure needs features of equal size. Stable Diffusion commits
  coarse to fine (the project's own measurement), so real features differ in size, and Section 3 says a small
  spread already puts the nearest example in the same mode on the largest features. A spread of sizes also
  lets second moments find the feature directions, to the accuracy Section 6 gives.
- **If a network's last steps sharpen detail without copying, they are not an exact stage.** A last stage with
  the list's exact score heads for a copy (Section 6). By the first point such steps would act locally: small
  features come out sharp, and nothing checks the large arrangement, which is the patchwork that mixing and
  matching patches can give.

**Real models fail in the same two ways.** Small training sets give copies (Kadkhodaie and others). Samples that
fall between modes and match nothing real have been described as interpolation between nearby modes (Aithal
and others). These are the "copy" and "in a gap" outcomes of Section 2.

**Two kinds of new sample.** The table in Section 5 separates them. Treating features separately gives new
combinations with no smoothing at all ($0.999$ of samples). Smoothing adds values between training values
($0.258$ of features; the table's $0.132$ counts only samples not already labelled new combinations). So "creative" covers two things with different causes: mixing and matching needs a factored model
and no timing; interpolating needs smoothing at the right time.

**For the project's method** (mixing two prompts in Stable Diffusion with a smoothed gate per patch):

- **It is a smoother that is handed its direction.** The two prompts fix what is blended, and each patch is
  gated on its own. In this experiment's terms it is on the per-feature side, so it does not need neighbours in
  the same mode. Mixing two prompts while the rest of the image stays sharp is the operation of Section 6
  whenever what is mixed is larger than what is kept. There no onset and no single smoothing radius would do,
  and a handed direction does, under Section 6's conditions.
- **Its price is the one in Section 5: independence.** Patches are gated separately, so combinations of patches
  can be impossible as a whole. A dog with a cat's ear is a new combination. Whether it is a valid one depends
  on how strongly the patches depend on each other, which the test data cannot show.
- **Close levels leave a narrow range of onsets and, for 16 features, below a ratio of about 2 none.** At a
  ratio of 3 between the levels the usable range for 16 features is onsets $0.40$ to $0.84$, a factor of 2. The
  lower end, where 16 features start to fill in, is set by the fine spacing: it is $0.40$ at both ratios run.
  The upper end at any ratio is arithmetic: a feature changes group when the noise carries it across the
  midpoint, which is a Gaussian tail, and that formula reproduces Section 1's table to within $0.05$ (within
  $0.01$ at $A = 10$, $0.03$ to $0.04$ low at $A = 3$). Its figures are in no output file; the formula is in
  `r1_product.py`. For 16
  features it gives $0.44$ at a ratio of $2.1$, $0.40$ at $2.0$ and $0.32$ at $1.8$, so with the lower end at
  $0.40$ the range closes at a ratio of about 2. (At that ratio the gap between groups equals the fine
  spacing.) The project's measured commit levels (helicopter or animal $3.7$, cat or dog $2.1$, labrador or
  poodle $1.6$) are a factor of 1.3 to 1.8 apart; how those ratios map onto the test data's is not established.
- **A check to make before blending whole examples of any dataset:** how far the nearest example of another
  mode is, compared with the nearest of the same mode. On FashionMNIST pairs that ratio runs from $1.16$ to
  $2.18$, and only the top of that range blends safely.

**The run that would connect the two.** Train a small network on the synthetic test data at $k = 16$,
$N = 4000$ and score its samples as in the table of Section 5. If it makes new combinations, it behaves like the
per-feature smoother. If it copies or lands in gaps, it behaves like the whole-example ones. The plan left this
to a teammate's work and not to Experiment A: `history/PLAN.md` cites Davin's trained networks, where a plain
U-Net makes new combinations and a U-Net with a global layer memorises. Those results are not in this folder
and were not checked here.

References: Kamb and Ganguli, *An analytic theory of creativity in convolutional diffusion models*,
arXiv:2412.20292 (ICML 2025). Kadkhodaie, Guth, Simoncelli and Mallat, *Generalization in diffusion models
arises from geometry-adaptive harmonic representations*, arXiv:2310.02557 (ICLR 2024). Aithal, Maini, Lipton
and Kolter, *Understanding hallucinations in diffusion models through mode interpolation*, arXiv:2406.09358
(NeurIPS 2024). The smoothed score this project builds on: Chen, arXiv:2502.19499.

## 8. Limits

Test data and method:

- No trained network anywhere. The proof covers averages of training examples, which a network is not.
- Every combination is valid by construction, so a new combination is never wrong here.
- The per-feature smoother is handed the directions and the true values.
- Sampling starts from a noised training example, not from pure noise.
- The sampler is deterministic, as in the theory report and the rest of the project. With the exact score it
  reproduces the noised data's distribution at every noise level. With a smoothed score it does not solve for
  the distribution of any diffusion: the outputs are the onset distribution carried along a changed flow, and a
  sampler that adds noise at each step would give a different distribution with the same score. None was run
  with smoothing. The onsets of Sections 1 and 2 and the predictor read at the onset are for this sampler.
- Nearest-pair blending at one strength ($\kappa = 0.5$). An average over all examples within a fixed distance was run at one
  radius on one list, where it copies.
- The proof is not yet checked by the theory report's author.
- Most settings use one list. Two levels only.
- Section 6, on filling in a larger crossed feature while keeping a smaller one, is argued. Its only runs are
  a two-feature toy, which is not representative of many features, and a count of direction error.
- The fine spacing is fixed at $a = 1$ and every feature has the same two sizes. Only the ratio $A/a$ matters,
  because every length scales together; two ratios were run, 3 and 10. Lists whose features differ in size were
  counted, and sampled on one list per ratio as a check (Section 3).

Images:

- **Width one.** The image runs test Section 2's rule at the class level. They say nothing about whether images
  have levels made of many independent features.
- **Ten class pairs and one ten-class list.** The unit of evidence is the pair or the start image, not the
  cell. The ten-class run has one list seed, 25 start images per class and lists up to 1000 per class.
- **One smoothing strength, pixel distance, one dataset.** Sampling starts from a noised training image and is
  deterministic.
- **The split into starting noise and blending was made afterwards,** on the third run's four pairs at one
  amount of blending. The sampler without smoothing was run on three cells only, where it matched the count.
- **The judge is weak for the closest classes, and no stronger one could be trained** (4.3). Judged results for
  close pairs, and per class in the ten-class run, carry that error.
- **Pass marks were calibrated on earlier pairs.** Only the outcomes on new pairs count as evidence.

## 9. How the predictions fared

One row per run. The detail behind each row is in the full record; the rectangle toy's is in its script's header
and output.

| Run | Outcome | Fixed before the results? How that is known |
|---|---|---|
| First test-data runs (Section 5) | Most of the plan's predictions held; two held only in part | Stated in `history/PLAN.md`; the order rests on that document |
| Split by whether the start shares its mode (Section 2) | Nothing validly in between for a start alone in its mode: holds, but by construction. About $0.08$ of features otherwise: roughly, as a peak and not the predicted level. A formula for the invalid share: **fails** ($0.40$ measured against a cap of $0.31$) | Written before the split was computed, but the samples already existed. Not committed |
| Lists built with several examples per mode (Section 2) | A stop rule passed | Not confirmable: the document that states it was edited after the run |
| Count with different sizes (Section 3) | Flat when sizes are equal and a step at ratio 3: both hold | By file times: plan 19:47, count 20:35. Not committed |
| First image run (4.1) | **Three of four fail** | By file times only: predictions 20:44, first result 20:48. Committed after the results (`16fff3a`), unchanged since |
| Second image run (4.1) | All five hold as written; the audit leaves one as a real test | By file times only: predictions 21:22:42, first result 21:22:50. Committed after the results (`16fff3a`), unchanged since |
| Audit of the two image runs | Post hoc throughout | Not applicable |
| Third image run (4.1) | All four hold on the point estimates; one interval crosses the pass mark and one ends just under it | By a git commit (`a145aca`, 22:07:50) made before the first result (22:09:10). The commit was pushed only on 2026-12-10, after the results, so its time is the author's machine's |
| Ten-class image run (4.2) | All five hold; one interval reaches its pass mark, and one result depends on its cut-off | By a git commit (`e52c8ef`, 23:09:49) made before the first result (23:14). Pushed only on 2026-12-10, after the results. Pass marks came from the class-pair runs |
| Judge check (4.3) | The planned test is undecided: no stronger judge. A second reading, by criteria fixed in advance, says blending makes few of the cases in three pairs | By a git commit (`4393b70`, 23:26:26) made before the new judges were trained (results 23:44). One outcome was foreseeable from a self-test |
| Rectangle toy (Section 6) | Schedules: all five hold on the success share, and a sixth for the control (every column within $0.005$). Missing-corner list: all three hold. Many-feature count: three of four hold; the one for equal sizes **fails** (leak predicted above 1, measured $0.43$). The covariance row was predicted to equal the handed one within sampling noise; it is $0.009$ lower, a systematic gap from its half-size estimate and about one standard error of a share on 2000 samples, so that one holds only narrowly. Not predicted: samples stopping short of a copy at the lowest switch-back point. No prediction in the script's header: the sweep over other onsets and the covariance's direction error against list size. Run after two reviews, with no prediction: the factored smoother's rows on lists that hold every corner, its direction sweep and the twelve-list row. The count's own-component column was added after the equal-sizes prediction failed | Written in the script's header before each run. Not committed beforehand, so not confirmable from git |
| Checks made afterwards: the starting-noise count (Section 4), the sampler on lists with graded sizes and the count at ratios 1.02 and 1.05 (Section 3) | Post hoc: made after every run was in. No predictions | Not applicable |

## Sources

All in `experiments/multifeature/`; `README.md` there lists every document and script. The command that
regenerates each file is in `history/REPORT_experiment_A_full.md`, except for the last runs: the ten-class
commands are in `RESULTS_image_ten.md`, the judge check's stages are in the header of `image_judge_check.py`, and
the four below are run from the repo root.

```bash
MPLCONFIGDIR=$TMPDIR/mpl .venv/bin/python experiments/multifeature/image_noise_baseline.py > experiments/multifeature/out/image_noise_baseline.txt
```

```bash
MPLCONFIGDIR=$TMPDIR/mpl .venv/bin/python experiments/multifeature/image_blend_sheet.py sandal_sneaker
```

```bash
.venv/bin/python experiments/multifeature/ladder_sampler_check.py
```

```bash
.venv/bin/python experiments/multifeature/rectangle_toy.py
```

| Item | Source file |
|---|---|
| Figures | `figures_reframe.py` and `figures_image_ten.py`, from the files below |
| §1 timing table; §7 lower end of the onset range ($0.40$) | `out/width_analysis.txt`, section 2 |
| §1 patterns table; §2 built-lists table | `out/reframe_report.txt`, sections 1, 3 and 6; `out/s1c_report.txt` |
| §2 split table; the exception | `out/reframe_report.txt`, section 2 |
| §2 tracked weights | `out/proof_check.txt` |
| §2 starts that share their mode, at $A = 3$; thin and empty modes | `out/reframe_summary.json`; `out/reframe_report.txt`, section 2b |
| §2 predictor | `out/reframe_report.txt`, section 4 |
| §3 size table | `out/ladder_count.txt`; ratios 1.02 and 1.05 and the sampler check in `out/ladder_sampler_check.txt`, from `ladder_sampler_check.py` |
| §4 noise and blending table | `out/image_noise_baseline.txt`, from `image_noise_baseline.py`; the 64 to 86% is in `out/image_audit.txt`; the three-cell check is `out/image3ns_smoke_report.txt`, from `image_nosmooth.py --stage smoke` |
| §4.3 sheet of Sandal/Sneaker blends | `out/blends_sandal_sneaker.png` and its counts in `out/blends_sandal_sneaker.txt`, from `image_blend_sheet.py` |
| §4.1 first run | `out/image_report.txt`, `out/image_predictions.txt` |
| §4.1 second run and its audit | `out/image2_report.txt`, `out/image2_predictions.txt`, `out/image_audit.txt` |
| §4.1 third run | `out/image3_report.txt`, `out/image3_predictions.txt` |
| §4.2 ten-class run | `out/image10_report.txt`, `out/image10_predictions.txt`; summary and post hoc readings in `RESULTS_image_ten.md` |
| §4.3 judge check | `out/image_judge_check.txt`, `out/image_judge_predictions.txt`; summary in `RESULTS_image_judge.md` |
| §5 table | `history/RESULTS_S1_R2a.md`, from `out/s1_r2a_report.txt` |
| §6 every number | `out/rectangle_toy.txt`, from `rectangle_toy.py` |
| §7 project figures | `README.md` at the repo root (commit levels; what the method does) |
| §9 times | file modification times in `out/`; `git log` for commits `16fff3a`, `a145aca`, `e52c8ef` and `4393b70` |
