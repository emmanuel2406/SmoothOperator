> **The full record behind [`REPORT_experiment_A.md`](../REPORT_experiment_A.md), as of 2026-12-10 01:00; moved to `history/`.** Kept for the run-by-run history, the audit and the command for every number. It uses the older word "partner" (an example in the same coarse mode), and it does not have the report's split of the image result into starting noise and blending. Where the two differ, the report is current. File paths are written from `experiments/multifeature/`, one folder up.

# Experiment A: smoothing when one level of the data is made of many features

Written 2026-12-09. This is the full record behind the short report `REPORT_experiment_A.md`: every table, the image
runs told one by one, the audit, and the source of every number. The ten-class run and the judge check were finished afterwards and are written up in the
short report only (Sections 4.2 and 4.3).

**How to read the labels.** Each result says what it rests on. *By construction*: it follows from how the data or
the smoother was built, so a run could only confirm the code. *Measured*: a number from a run. *Proved*: a written
proof (here one, not yet checked by the theory report's author). *Argued*: reasoning with no run. *Post hoc*: read
off after the results were seen, so it is a reading and not a test.

Every number is copied from a file named in "Sources" at the end.

**Two rulers.** Every test-data sample was scored twice, with a strict and a loose set of tolerances. The samples
are the same; only the ruler differs.

| | Strict (the "$0.5a$ band") | Loose (the "$0.8a$ band") |
|---|---|---|
| On a training value | within $0.05a$ | within $0.2a$ |
| Off the data | more than $0.1a$ outside the group | more than $0.2a$ outside |
| In between | within $0.5a$ of the group's centre | within $0.8a$ of it |

The loose ruler counts more features as in between and more samples as copies, and fewer as in a gap. This report
and its figures use the strict ruler throughout. Earlier write-ups in this folder quote some results on the loose
one, so their figures are larger (for example $0.11$ of features in between where this report has $0.08$). Where a
conclusion depends on the ruler, the text says so.

## 0. Claim

**Timing says when to smooth; with many independent features the smoother also has to know along which
directions.**

The second half holds under a condition that the rest of the report spells out: the list has no partners (step
3), and the smoother blends whole examples with its weight on a few of them. It is shown on test data. The image
runs test the partner mechanism at the level of classes; they do not show a level of many features in real
images.

The one-feature theory in `EXPERIMENTS.md` has coarse groups a distance $2A$ apart and, inside each group, fine
values $2a$ apart. Start smoothing after the group has settled and before the fine value has, and the sample keeps
its group and can end between two fine values. This experiment asks what happens when the data have $k$ such
features at once.

**Setting.** The test data have $k$ coordinates. Each takes one of the four values $\pm A \pm a$ with $a = 1$: the
sign of $A$ is the feature's *group*, the sign of $a$ its *fine value*. The features are independent, so all $4^k$
combinations are valid. The groups are the level to keep and the fine values the level to fill in. The training
list is all combinations or a random $N \le 4000$ of them. A sample starts from a training example, gets noise of
size $r_0$ (the *onset*), and the sampler runs from there to almost zero noise with a smoothed score.

Two kinds of smoother are compared.

- A *whole-example* smoother uses only distances to whole training examples. The one run most is nearest-pair
  blending: it blends the two training examples nearest the current point, at one strength ($\kappa = 0.5$).
- A *per-feature* smoother is given the directions of the features and smooths along each on its own (a box
  average).

A sample is judged against the level to fill. It is a *copy* (a training example), has a *valid in-between value*
(some feature between its two fine values, every group intact), is a *new combination* (every feature on a
training value, the combination not in the list), or is *invalid*: some feature in the *wrong group*, or *in a
gap* between groups where no data lies.

**The argument in five steps, and what each rests on.**

| Step | Statement | Rests on |
|---|---|---|
| 1 | A feature's size sets when it settles, so the onset picks the level | The team's theory; a baseline run that is largely true by construction |
| 2 | A level of $k$ independent features has $2^k$ patterns; a list holds at most $N$ of them | How the data are built |
| 3 | Blending whole examples is valid only between examples that match on the level above (*partners*), and with many features a list has almost none | A proof, not yet checked by the theory report's author; weights tracked through the sampler |
| 4 | Smoothing each feature on its own avoids this; the price is knowing the directions and assuming independence | Runs that are mostly true by construction; the price is argued, not run |
| 5 | Real data need not be random: where examples have partners, whole-example blending can be valid, if the weight stays on partners and the groups are far apart compared with the spacing inside them | Test lists split by group size; three image runs with predictions written first, of which the first failed three of four. Images test two classes at a time |

## 1. Levels: when to smooth

**A split's size sets when it settles, so smoothing that starts between two sizes keeps the larger split and fills
in the smaller. With many features this holds unchanged for the per-feature smoother.**

![One feature: where it ends, by onset](../out/figR1_one_feature.png)

*Fig 1. Per-feature box smoother, $A = 10$, every combination in the list, 256,000 features per onset. Plotted:
the share of features that end on a training value (dotted), between their two fine values (solid), and in the
wrong group (dashed), against the onset. To see: the in-between share rises from 0 near onset $0.2$ to $0.25$ by
onset 1 and stays there up to about onset 6; the wrong-group share is 0 until about onset 3 and then climbs. The vertical lines are
the latest safe onset for 1, 16, 64 and 256 features.*

Per feature, nothing depends on $k$: the wrong-group and in-between rates at $k = 6, 8, 16, 64$ differ by at most
$0.007$ at any onset. The sample as a whole does depend on $k$, because it is lost if any one of its features
changes group. The latest onset at which at most $0.05$ of samples lose a group:

| Features to keep | 1 | 16 | 64 | 256 |
|---|---|---|---|---|
| Latest safe onset, $A = 10$ | 5.99 | 3.53 | 3.02 | 2.68 |
| Latest safe onset, $A = 3$ | 1.56 | 0.84 | 0.72 | 0.64 |

The earliest useful onset (half the samples have at least a tenth of their features in between) is $0.36$ to
$0.41$ from $k = 6$ up.

**What it rests on.** Independence across features and the fall of the safe onset with $k$ are by construction
and arithmetic: the table is computed from the measured per-feature rates, not measured sample by sample. The
measured parts are the per-feature rates themselves (the wrong-group rate matches its formula with a median
deviation of 0.7%) and one failure case: a smoother wide enough to also fill the gap between groups pushes 5 to
22% of each feature outside the range its group covers and has no usable onset at any $k$.

**One qualification, measured.** "Unchanged" is for the per-feature smoother. A whole-example smoother's timing
follows the list, not $A$. On the six lists built with partners it starts to fill in at $0.40$ to $0.45$ times
the half-distance to the nearest partner, and it stays safe up to $0.27$ to $0.43$ times the half-distance to the
nearest example in another group (step 5, second table).

## 2. A level made of many features

**With $k$ independent features a level has $2^k$ patterns, and a list of $N$ examples holds at most $N$ of
them.**

Call two training examples *partners* if they have the same pattern of groups, that is, they match on the whole
level above the one to fill. For a random list of 4000:

| $k$ | Patterns of groups, $2^k$ | Examples per pattern, $4000 / 2^k$ | Patterns present in the list | Examples that have a partner |
|---|---|---|---|---|
| 6 | 64 | 62 | 64 | 1.000 |
| 8 | 256 | 16 | 256 | 1.000 |
| 16 | 65,536 | 0.06 | 3884 | 0.057 |
| 64 | $1.8 \times 10^{19}$ | $2 \times 10^{-16}$ | 4000 | 0.000 |

The first three columns are arithmetic; the last two are counted on the lists used.

Two points of wording. *Width* means the number of independent features in a level, not the number of modes: ten
independent two-way features have width ten and $2^{10}$ patterns. A level with several modes that does not
factor into features, such as ten image classes, is one split with several sides and has width one.

## 3. Blending whole examples needs partners

**Two partners blend into a valid in-between value; two examples that differ on the level above blend into a gap;
and with many features a list has almost no partners.** So without partners the smoother mostly blends across a
gap (invalid) or stays on its starting example (a copy): together $0.87$ to $0.93$ of samples in the table below.
The rest have a feature pushed off its training value without reaching a gap.

### The proof, in words

`PROOF_whole_example.md`. **It has not yet been checked by the theory report's author.** An independent review
found the mathematics correct and found two of its "measured" rows true by construction; those were replaced by
the tracked-weight check below.

- *Premise 1.* The smoother's output at every step is a weighted average of training examples, with weights that
  are non-negative and sum to one. Nearest-pair blending, the exact list score and a plain neighbourhood average
  all have this form. The sampler's steps keep it, so every final output is such an average (plus a remainder of
  about $0.01$ per coordinate).
- *Consequence.* A feature moves by exactly the weight on the examples that differ from the start in that
  feature. So a fine value can move and leave every group alone only if the weight sits on partners.
- *Premise 2, for the case with no partners.* The weight on non-partners is not spread thinly: the heaviest one
  holds more than a share $a/A$ of it.
- *Claim.* Under both premises, if any fine value has moved by some distance, some group has moved by more.
- *What it does not cover.* A trained network (not an average of training examples); a neighbourhood average
  whose weight is spread over many non-partners that each differ in few groups, which can stay valid; and the ball
  smoother as coded, whose single call is not an average of examples.

### Measured support

The weight on every training example was tracked through the sampler on four lists, 1000 samples at each of 5 or 6
onsets (`proof_check.py`).

| | Starts without a partner | Starts with a partner |
|---|---|---|
| Premise 2 holds | In every sample that moved, at every onset, at $A = 10$ and $A = 3$ | not needed |
| Where a fine value moved $0.2a$ or more | A group moved more in every sample. Smallest ratio of group to fine movement: $5.0$ at $A = 10$, $1.5$ at $A = 3$ | The fine level moved alone in up to $0.44$ of samples on the random list ($k = 16$), $0.49$ at $k = 8$, and $0.94$ on a list built with 62 partners per example |
| Weight on non-partners in those samples | all of it | at most $0.015$ |

How much of this is a test. For nearest-pair blending whose pair never changes, all the non-partner weight is on
one example, so Premise 2 holds and the group moves exactly $A/a$ times as far as the fine value. That is an
identity, and it covers 79 to 100% of the samples. The measured part is the rest, whose pair changed during the
run: there the heaviest non-partner still holds at least $0.50$ of the weight at $A = 10$ and $0.42$ at $A = 3$
(needed: more than $0.10$ and $0.33$), and the smallest ratios in the table come from them. Premise 2 was not
tested on a smoother that can spread its weight over many examples. The starts with a partner on the random
$k = 16$ list are few: 45 to 64 samples per onset.

![How far the level to keep moved against the level to fill](../out/figR2_movement.png)

*Fig 2. 16 features, 4000 random examples, $A = 10$, onset $1.10$; one dot per sample. Plotted: the largest move
of any fine value against the largest move of any group. To see: per-feature smoothing (left column) moves fine
values by up to the full $2a$ with no group movement; whole examples with a partner (220 samples) also move fine
values with no group movement, but most stay at zero and the largest move is about $1.5a$; whole examples without
a partner lie on one line, fine move $= (a/A) \times$ group move, and 63% of the plotted ones sit at the origin. The line itself is true by construction: for these samples the moves are computed
from the blend weight of a pair that never changed. The evidence is the tracked-weight table above, which covers
every sample.*

![Blending whole examples with and without partners](../out/figR3_partners.png)

*Fig 3. 16 features, 4000 examples, $A = 10$. Left: share of features validly in between; right: share of samples
that are invalid; both against the onset. To see: per-feature smoothing reaches $0.26$; whole-example blending
reaches $0.20$ on a list built with 62 partners per example, $0.08$ for the starts of a random list that happen to
have one partner, and nothing for the starts with none. On the right, the no-partner starts are invalid from the
smallest onsets, while every other curve stays at zero up to onset $2.4$.*

The same split in numbers, one random list, $k = 16$, $N = 4000$, $A = 10$:

| Onset $r_0$ | 0.33 | 0.74 | 1.10 | 1.64 | 2.44 | 3.63 |
|---|---|---|---|---|---|---|
| **No partner** (about 3780 samples): in a gap | 0.181 | 0.249 | 0.271 | 0.319 | 0.403 | 0.505 |
| copy | 0.690 | 0.648 | 0.617 | 0.583 | 0.515 | 0.429 |
| features validly in between | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| **With a partner** (about 220 samples): in a gap | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.010 |
| samples with a valid in-between value | 0.000 | 0.005 | 0.090 | 0.099 | 0.163 | 0.062 |
| features validly in between | 0.000 | 0.001 | 0.038 | 0.048 | 0.083 | 0.037 |
| Per-feature smoother, all starts: features in between | 0.064 | 0.224 | 0.256 | 0.258 | 0.258 | 0.241 |

**How strong.** The zeros in the third row are by construction: a feature is counted as validly in between only
where the blended pair are partners. The measured content is the contrast in the gap rows ($0.18$ to $0.50$
against $0.00$ to $0.01$) and the tracked weights. By position alone, in-between values are not quite confined to
starts with a partner (see "The small exception"). On the loose ruler the same list gives up to $0.11$ of features
in between for starts with a partner and $0.10$ to $0.39$ of samples in a gap for starts without, over onsets
$0.33$ to $2.44$.

**This table is the favourable case, $A = 10$.** With the groups closer, $A = 3$, starts with a partner are no
longer safe: on the ten random lists that have such starts, $0.02$ to $0.29$ of their samples are in a gap at
the onset where their in-between share is largest, and above $0.05$ on nine of the ten. A partner is necessary
for a valid blend, not sufficient; step 5 gives the second condition.

This is one list. A control that sets the partners by design, at fixed $k$, $N$, $A$ and smoother, is in step 5.

### The best case: every combination in the list

By construction. With all $4^k$ combinations present the two nearest examples differ in exactly one fine value, so
the blend is valid (while the onset is inside the safe range) and moves one feature in $k$.

| | Measured |
|---|---|
| Two or more features in between in one sample | $0.0000$ in all 18 settings |
| Largest share of features in between, $k = 6, 8, 16, 64$ ($A = 3$) | $0.096$, $0.086$, $0.054$, $0.016$ |

A complete list cannot exist at large $k$ in any case.

### The small exception

*Measured.* In the test data one coordinate carries a group and a fine value at once, so a position does not show
which of the two moved. A blend that is mostly the start and a little of a non-partner slides a coordinate inward
from an outer value, and it can stop where a valid in-between value would be. Starts without a partner, counted by
position alone:

| List | Samples that read as in between, largest | Share of features, largest | For comparison: features in between, starts with a partner |
|---|---|---|---|
| $k = 16$, $N = 4000$, $A = 10$ | 0.047 | 0.003 | 0.083 |
| $k = 8$, $N = 250$, $A = 10$ | 0.032 | 0.004 | 0.078 |
| $k = 16$, $N = 4000$, $A = 3$ | 0.034 | 0.006 | 0.035 |
| $k = 8$, $N = 250$, $A = 3$ | 0.051 | 0.012 | 0.064 |

It is rare and it moves one feature at a time. It comes with more invalid samples than valid ones, because the
same blend from an inner value falls into the gap: at $k = 16$, $A = 10$ the gap share is $0.18$ to $0.50$ at the
onsets where the exception appears. Whether it grows when the levels get
closer depends on how it is measured. From $A = 10$ to $A = 3$, on the three $k = 16$ lists, it grows by a factor
of 1.0 to 1.8 as a share of features (2.1 to 2.4 on the loose ruler) and does not grow as a share of samples. On
the $k = 8$ list both grow, by 2.9 and 1.6 times. Set against what starts with a partner achieve, it rises from
4–5% to 6–18% on the three lists that have such starts, partly because that reference falls at $A = 3$. The
proof's statement is about weights and has no exception.

## 4. Smoothing each feature on its own

**Each feature alone is well covered by any list, so its smoothing works at every $k$ and $N$. New combinations
come from treating the features separately; in-between values come from the smoothing. The price is knowing the
directions and assuming the features are independent.**

In this experiment the first sentence is true by construction: the per-feature smoothers are handed each
feature's true values and never see the list.

What the samples are, at $k = 16$, $N = 4000$, $A = 10$, onset $2.44$ (the list holds $9 \times 10^{-7}$ of all
combinations). Each row sums to one.

| Smoother | Invalid | Copy | New combination | In between only | Other valid |
|---|---|---|---|---|---|
| Exact score over the list | 0.000 | 1.000 | 0.000 | 0.000 | 0.000 |
| Whole examples: nearest-pair blending | 0.381 | 0.527 | 0.004 | 0.009 | 0.079 |
| Whole examples: ball average ($k = 8$, $N = 1000$, $A = 3$, onset $0.79$) | 0.002 | 0.845 | 0.000 | 0.014 | 0.140 |
| Features separately, no smoothing | 0.000 | 0.001 | 0.999 | 0.000 | 0.000 |
| Features separately, with smoothing | 0.000 | 0.000 | 0.868 | 0.132 | 0.000 |

"New combination" is counted on the features that sit on training values; "in between only" is a valid sample
that is neither a copy nor new and has a feature in between. The last row's features are in between at a rate of
$0.258$. "Invalid" in this table is "in a gap" only; the "new combination" shares of the last two rows include
$0.001$ of samples in which a feature changed group.

The table is the favourable case, $A = 10$. At $A = 3$ (same $k$ and $N$, onset $0.79$) the smoothed per-feature
row reads $0.037$ invalid, $0.113$ new combination and $0.838$ in between only.

- **Two kinds of new, two causes.** Treating the features separately with no smoothing already gives new
  combinations in almost every sample and no in-between values. Smoothing adds the in-between values.
- **The list does not matter to it.** At $k = 64$, $A = 10$ the per-feature smoother's best in-between share is
  $0.257$ with 4000 examples out of $4^{64}$ and $0.257$ with all of them.
- **The ball is one setting.** It copies: $0.79$ to $0.90$ of samples at every onset. The likely reason, argued
  and not stated in the results file, is that its radius was below the distance to the nearest example. That is
  close to true by construction and is not a second way to fail.

**What it rests on.** Mostly by construction. The per-feature smoothers here are handed the four true values of
each coordinate with equal weights, so they cannot see the list at all. A smoother that estimated those values
from the list would see each one about 62 times or more at $N \ge 250$; that version was not run. The exact score
copying, and averages of examples making no new combinations (at most $0.0035$ in 352 runs), were known in
advance.

**The price, part 1: the directions.** The smoother is handed them. How accurately they must be known was to be
one optional run with tilted directions; it was not made, so there is no figure for it. A teammate's separate
result, quoted from `PLAN.md` and not re-measured or checked here, is that half of the new combinations are lost
once the directions are off by an angle proportional to (small size)/(large size).

**The price, part 2: independence.** *Argued, not run.* In this test data every combination is valid, so a new
combination is right by construction. A per-feature smoother treats the data as the product of its one-feature
distributions, and where features depend on each other that product puts weight on impossible combinations:

| If the features are not independent | Share of impossible outputs |
|---|---|
| A fine split exists on one side of a coarse split only | Half of the outputs on the other side |
| Only patterns whose signs multiply to $+1$ are allowed, and each sign flips with probability $p$ | $\tfrac12\bigl(1 - (1 - 2p)^k\bigr)$, which tends to one half |

A list can show the first kind of dependence, in its counts of pairs of features. It cannot show the second,
where every pair and triple looks independent.

## 5. Real data need not be random

**Where examples have neighbours in their own group, blending whole examples can be valid, on two conditions: the
weight stays on partners, and the groups are far apart compared with the spacing inside them. A longer list makes
a given amount of blending safer. Thin groups copy or blend invalidly, and an empty group is never reached.**

What each part rests on: the two conditions, on test data (5.1, 5.2) and on images; "a longer list makes a given
amount of blending safer", on images only, two classes at a time (5.8); thin and empty groups, on test data only.

This step was reworded twice after image results contradicted it. Both rewordings are given below where they
happened.

### 5.1 Test data: outcomes by group size

A random list has unequal groups by chance. One random list, $k = 8$, $N = 250$, $A = 10$, nearest-pair blending;
$m$ is the number of training examples in the start's group pattern.

| Onset | $m$ | Copy | Valid in-between sample | Features validly in between | In a gap | Ends in an empty group |
|---|---|---|---|---|---|---|
| 0.33 | 1 (alone) | 0.581 | 0.000 | 0.000 | 0.320 | 0.000 |
| | 2 | 0.755 | 0.002 | 0.001 | 0.000 | 0.000 |
| | 3–4 | 0.759 | 0.007 | 0.001 | 0.000 | 0.000 |
| | 5 or more | 0.686 | 0.016 | 0.003 | 0.000 | 0.000 |
| 1.10 | 1 (alone) | 0.440 | 0.000 | 0.000 | 0.473 | 0.000 |
| | 2 | 0.714 | 0.114 | 0.055 | 0.000 | 0.000 |
| | 3–4 | 0.649 | 0.190 | 0.085 | 0.000 | 0.000 |
| | 5 or more | 0.527 | 0.297 | 0.120 | 0.000 | 0.000 |
| 2.44 | 1 (alone) | 0.304 | 0.000 | 0.000 | 0.638 | 0.000 |
| | 2 | 0.821 | 0.091 | 0.047 | 0.000 | 0.000 |
| | 3–4 | 0.819 | 0.121 | 0.069 | 0.001 | 0.000 |
| | 5 or more | 0.855 | 0.070 | 0.025 | 0.000 | 0.000 |

The per-feature smoother on the same samples has $0.24$ to $0.26$ of features in between at onsets $1.10$ and
$2.44$, at every $m$.

- A start with partners gets valid in-between values, more with more partners at onset $1.10$. This list has
  $A = 10$; at $A = 3$ such starts also land in a gap (step 3).
- A start alone in its group gets none. It copies at low onset and blends into a gap more and more as the onset
  rises.
- No nearest-pair sample ends in a group with no training example: $0.000$ on all 30 lists, at every onset. For
  nearest-pair blending this can be argued: a blend of two examples that both lie outside a group has a feature at
  least half-way out of it. The per-feature smoother does reach empty groups, but only when a feature changes
  group, which the onset causes ($0.001$ of samples at onset $2.44$, $0.057$ at $3.63$; $k = 16$, $A = 10$).

### 5.2 Test data: partners set by design

The control. $k = 16$, $N = 4000$ and the smoother are fixed; the list is built with a set number of examples
per group pattern. That changes two things at once: starts get partners, and their nearest neighbour comes
closer while the non-partners move away.
$h_s$ and $h_c$ are the median half-distances to the nearest partner and the nearest non-partner.

| $A$ | Examples per group pattern | $h_s$ | $h_c$ | Features in between, at best | At onset | In a gap there | Fills in from, in units of $h_s$ | Safe up to onset |
|---|---|---|---|---|---|---|---|---|
| 10 | 1000 | 1.41 | 21.1 | 0.162 | 1.10 | 0.000 | 0.45 | 8.06 |
| 10 | 62 | 2.00 | 18.6 | 0.198 | 1.64 | 0.000 | 0.42 | 8.06 |
| 10 | 4 | 2.45 | 13.6 | 0.120 | 2.44 | 0.000 | 0.45 | 5.41 |
| 10 | about 1 (random list) | 2.83 | 10.5 | 0.004 | 2.44 | 0.38 | | none |
| 3 | 1000 | 1.41 | 6.6 | 0.157 | 1.11 | 0.000 | 0.45 | 3.00, the grid's end |
| 3 | 62 | 2.00 | 5.1 | 0.205 | 1.54 | 0.003 | 0.43 | 2.15 |
| 3 | 4 | 2.45 | 4.1 | 0.092 | 1.54 | 0.07 | 0.40 | 1.11 |
| 3 | about 1 (random list) | 2.83 | 4.0 | 0.002 | 1.54 | 0.59 | | none |

"Fills in from" is the onset at which the in-between share reaches half its best. "Safe" means at most $0.05$ of
samples in a gap and at most $0.05$ in the wrong group. The per-feature smoother reaches $0.26$ at $A = 10$ and is
safe up to onset $2.44$ ($0.79$ at $A = 3$).

- **Lists built with partners have valid in-between values.** *Measured.* At $A = 10$ the best share is $0.004$
  on the random list and $0.12$, $0.20$ and $0.16$ with 4, 62 and 1000 per pattern. The run does not separate
  "has a partner" from "has a nearer neighbour": the planned check at equal neighbour distance was not run. A
  stop rule (in a gap at most $0.05$ and a best share of at least $0.05$ at $A = 10$ with 62 and 1000 per
  pattern) passed. The document that states it was last edited after the run, so file times cannot confirm it
  was written first.
- **The groups must be far apart compared with the spacing inside them.** At $A = 3$ with 4 examples per pattern,
  $h_s = 2.45$ is close to $h_c = 4.1$, and $0.07$ of samples are in a gap even though every start has partners.
- **The whole-example smoother's safe range is set by the list.** On the lists built with partners it stays safe to
  onsets 1.4 to 4 times later than the per-feature smoother. It is safe there, not productive: at onset $5.4$
  ($A = 10$, 62 per pattern) $0.003$ of features are in between and $0.99$ of samples are copies.

![What gives a list partners](../out/figR4_sizes.png)

*Fig 4. Left: 24 two-way features whose sizes fall by a fixed ratio from one to the next, 4096 random examples,
no sampler. Plotted: for each feature, the share of examples whose nearest neighbour differs from them there. To
see: with equal sizes the curve is flat at $0.15$, so the neighbour differs in a random few features of any size;
with a ratio of $1.1$ it is a ramp, zero for the largest features and rising to $0.47$ for the smallest; from a
ratio of $1.41$ it is a step. Right:
one point per training list, nearest-pair blending. Plotted: the best share of features validly in between
against the share of examples that have a partner. To see: nothing without partners (true by the counting rule,
which needs a partner), rising with the share. The two highest points are lists built with partners (squares);
one built list ($0.09$) lies below the best random lists (up to $0.12$).*

### 5.3 Test data: features of different sizes

*Measured by counting on random lists; the sampler was not run on them.* A list of many features has partners at
the top levels as soon as the features differ in size, because distance then sorts them. $\pi$ is the share of
examples whose nearest neighbour differs from them at a feature.

| Size ratio between neighbouring features | $\pi$, features 1–8 (largest) | $\pi$, features 17–24 (smallest) | Nearest neighbour agrees on the top $L$ features for 0.95 of examples |
|---|---|---|---|
| 1 (all equal) | 0.146 | 0.147 | $L = 0$ |
| 1.1 | 0.003 | 0.434 | $L = 8$ |
| 1.2 | 0.000 | 0.484 | $L = 10$ |
| 1.41, 2, 3 | 0.000 | 0.499 | $L = 10$ |

A list of 4096 resolves about ten features from the top ($\log_2 N - 2$). At a ratio of $1.1$ the top eight
features are already sorted, and below them $\pi$ rises as a ramp ($0.09$ at feature 10, $0.25$ at 13, $0.47$ at
24); it is a step from $1.41$. A ratio of $1.1$ already spreads the sizes over a factor of about 9, and no ratio
between 1 and $1.1$ was counted, so how close to equal the sizes must be for the flat case is not known. That whole-example blending is then valid down to the level the list
resolves is argued from the proof's consequence, not run.

### 5.4 Test data: the weight can be read at the onset

For nearest-pair blending the proof shows the partner's weight is fixed at the onset while the pair stays the
same. So a predictor with no fitted number is: find the pair nearest the noised start, hold it fixed, compute
where the sample ends. On the random list of step 3 ($k = 16$, $N = 4000$, $A = 10$):

| Onset | 0.15 | 0.33 | 0.50 | 0.74 | 1.10 | 2.44 | 3.63 |
|---|---|---|---|---|---|---|---|
| Nearest pairs that differ in group | 0.95 | 0.94 | 0.94 | 0.95 | 0.95 | 0.95 | 0.95 |
| Invalid share, predicted | 0.072 | 0.174 | 0.214 | 0.256 | 0.294 | 0.446 | 0.579 |
| Invalid share, measured | 0.081 | 0.171 | 0.207 | 0.236 | 0.256 | 0.381 | 0.479 |

How often the nearest pair differs in group is flat while the invalid share runs from $0.08$ to $0.48$, so that
count alone predicts nothing. The predictor follows the invalid share, within $0.01$ up to onset $0.5$ and too
high above it (by up to $0.11$ on this list and $0.20$ at $k = 64$), where the pair changes during the run in 10
to 25% of samples (up to 37% at $k = 64$). A simpler population formula with one typical distance fails: it caps at $0.31$, and the
measured share passes it. This predictor is what the image runs test.

### 5.5 Images: what was run

FashionMNIST, two classes at a time, with lists of 100, 1000 and 3000 images per class. The class is the level to
keep. Nearest-pair blending in pixel distance at $\kappa = 0.5$, started from a noised list image, 1600 samples per
list and onset. Four quantities:

- **Blending:** the mean weight an output puts on images other than its largest one.
- **Other-class weight:** the weight an output puts on images of the other class. It is tracked exactly through
  the sampler and needs no judge.
- **Predicted other-class weight:** the same, read at the onset from the pair nearest the noised start, held
  fixed.
- **Judged invalid:** a small classifier trained on held-out images says the output's class changed, or its
  confidence in the start's class fell below $0.8$.

On images "invalid" mostly means the output switched to images of the other class: 64 to 86% of the other-class
weight comes from outputs that are at least $0.9$ other-class images. The runs therefore test "the sample leaves
its class" and say little about blends that land in a gap. The judge is weak for the closest classes (held-out
accuracy $0.86$ to $0.90$, against $0.95$ to $1.00$ for the others). For both reasons the image claims below are
stated in weights, and all of them are results for two classes at a time.

### 5.6 First image run: three of four predictions failed

Pairs: Trouser/Bag (far apart), Sneaker/Ankle boot and Pullover/Coat (close). 8 onsets from $0.02h$ to $2h$,
where $h$ is the median half-distance to the nearest image in the 1000-per-class list. The predictions were
written before the run.

| Prediction | Outcome |
|---|---|
| 1. A half blend with the nearest same-class image is invalid at most $0.1$ of the time; with the nearest other-class image, at least $0.5$ | **Fails.** Same class: $0.008$, $0.042$, $0.129$. Other class: $0.050$, $0.170$, $0.418$ |
| 2. The predicted invalid share per cell is within $0.03$ (median) and under half the error of two baselines | **Fails** on the second half: median $0.005$, against $0.004$ for the onset alone |
| 3. At equal other-class weight the invalid share is the same for every list size, within a factor of 2 | **Holds.** Largest ratio $1.75$ |
| 4. Far-apart classes with 3000 per class keep the other-class weight under $0.05$ at every useful onset; smaller lists and closer classes raise it | **Fails.** $0.167$ at the last onset. Closer classes raise it; smaller lists do not |

![First image run](../out/figR5_images.png)

*Fig 5. First image run. Left: blending against the onset. Middle: share of outputs judged invalid. Right: judged
invalid share against the predicted other-class weight, one point per pair, list size and onset. To see: blending
peaks near onset $h$ at $0.22$ to $0.31$ for every pair; the invalid share at that onset is near $0.04$ for
Trouser/Bag and near $0.4$ for Pullover/Coat; in the right panel the points lie on or above the line of
equality, and the Pullover/Coat points lie furthest above. The right panel's comparison was chosen after the
results were seen.*

What the run showed, **all post hoc**:

- Per cell, the share of outputs judged to have changed class equals the mean other-class weight to within
  $0.03$.
- That weight is known at the onset: exactly where the pair did not change (70 in 100 samples), and with
  correlation $0.94$ where it did.
- The damage follows how close the classes are. At onset about $h$ with 1000 per class the invalid share is
  $0.04$, $0.16$ and $0.39$ for the three pairs.
- Only the far-apart pair has a useful range: Trouser/Bag blends $0.22$ to $0.26$ with $0.003$ to $0.04$ invalid;
  for Pullover/Coat the same blending comes with $0.15$ to $0.39$ invalid.

Two faults in the design, also found afterwards:

- **Prediction 1 was measured on the wrong partners.** The nearest other-class image is a look-alike that the
  judge itself is unsure of. With a random other-class image a half blend is invalid in $0.61$ to $0.66$ of cases
  in every pair and list size, which would have met that half of the prediction. The same-class half still fails
  for Pullover/Coat ($0.129$).
- **Prediction 2 was a bad test.** In 45 of the 72 cells under $0.02$ of outputs are invalid, so every predictor
  has a median error near zero. On the 27 cells with an invalid share of at least $0.02$ the median errors are $0.063$
  for the run's predictor, $0.081$ for the onset alone, $0.050$ for the share of pairs that cross classes, and
  $0.033$ for the predicted other-class weight used as it is. That last predictor was not specified in advance.

**First rewording of step 5.** Before this run the step said blending whole examples is valid wherever a group is
well populated. The run contradicted that: Pullover/Coat with 3000 images per class is well populated and $0.4$
of its outputs are invalid at onset $h$. The step was reworded to: valid only for classes that are far apart, and
more examples per class change nothing.

### 5.7 Second image run: all five predictions held as written; the audit leaves one as a real test

Pairs the first run did not use: Sandal/Dress, T-shirt/Dress, T-shirt/Shirt. The predictions restate the first
run's post hoc readings, with pass marks set from the first run. They were written before any result of this run.

| Prediction | Pass mark | Result | What the audit says |
|---|---|---|---|
| C1. A half blend with a random other-class image is invalid | At least $0.5$, and at least twice the same-class share | **Holds.** $0.64$, $0.65$, $0.58$ against $0.003$, $0.068$, $0.131$ | Could hardly fail: it was $0.61$ to $0.66$ in the first run |
| C2. The predicted other-class weight, with nothing fitted, predicts the invalid share | Median error at most $0.05$ on cells with invalid share at least $0.02$, and below two fitted baselines | **Holds.** $0.022$ on 31 cells, against $0.045$ and $0.051$ | The real test. See below |
| C3. The share of outputs that changed class equals the predicted weight | Within $0.03$ in $0.9$ of the cells, within $0.06$ in all | **Holds as written.** $0.903$ of 72 cells; largest $0.056$ | Passes largely on idle cells. See below |
| C4. More examples per class do not make blending safer | 3000 per class never more than $0.02$ below 100 per class, last two onsets | **Holds as written.** Higher by $0.02$ to $0.10$ in all six cases | The reading does not follow. See below |
| C5. Closer pairs have more invalid outputs | Ordered by the measured distance ratio, last two onsets | **Holds.** Ratios $1.93$, $1.37$, $1.23$; invalid $0.06$, $0.23$, $0.31$ and $0.19$, $0.40$, $0.49$ | Could hardly fail: the order of these three pairs is common knowledge |

![Second image run](../out/figR6_images_confirm.png)

*Fig 6. Second image run, same panels as Fig 5. To see: the same picture on new pairs. Sandal/Dress, the
far-apart pair, lies on the line of equality in the right panel; T-shirt/Dress and T-shirt/Shirt lie above it by
up to about $0.1$. Here the right panel's comparison was fixed in writing before the run.*

**The audit.** Made after both runs from the saved samples, so everything in it is post hoc. Both reports
reproduce from the saved per-sample files.

- **C2 holds, and the predictor is a lower bound.** It is below the judged invalid share in all 31 active cells
  (and in all 27 of the first run), by $0.022$ at the median and up to $0.11$. Against class changes alone its
  median error is $0.007$. On mean error it beats both baselines at every cut-off. On the median it wins only
  from the cut-off of $0.02$ up: at a cut-off of $0.01$ the onset alone has $0.007$ against $0.014$. The cut-off
  of $0.02$ was the one written down beforehand.
- **C3 passes largely on idle cells.** 41 of the 72 cells have almost no class changes and pass trivially. This
  is the flaw that made the first run's prediction 2 a bad test. Of the 24 cells with class changes, 17 are
  within $0.03$, and all 7 misses are T-shirt/Shirt.
- **All the misses are in the pair with the weakest judge.** For T-shirt/Shirt (judge accuracy $0.855$) outputs that are at least $0.9$
  other-class images are judged as changed only $0.60$ of the time ($1.00$ for Sandal/Dress, $0.91$ for
  T-shirt/Dress), and 27% of its class changes come from outputs with no other-class weight at all. So for close
  classes "invalid to the extent the weight sits on other-class images" is incomplete as a statement about the
  judged outcome, and this judge cannot separate real ambiguity from its own errors. Whether the judge causes the misses is not
  shown.
- **C4's explanation is post hoc, and part of it depends on the judge.** Every list of a pair was run at the same
  onsets in absolute units, set from the 1000-per-class list. The 3000 list's own spacing is 18 to 25% smaller
  than the 100 list's, so the same onset is a later one for it. At that fixed onset the difference is real. But
  compared at blending $0.20$, the judged invalid share falls from 100 to 1000 per class by a factor of 1.5 to 10
  in all six pairs of the two runs. At blending $0.15$ the fall is 2.5 to 3 for the two far pairs and only 1.1 to
  1.2 for the four closer ones, and at $0.05$ T-shirt/Shirt does not fall at all ($0.023$ to $0.024$). That
  re-reading was made after the results, on onsets a factor $1.9$ apart, and uses the judge. The third run tests it in weights.
- **The evidence is three class pairs, not 72 cells.** The cells of a pair share 200 starts and their noise.

**Second rewording of step 5.** "More examples per class change nothing" came from measuring every list at the
same onset in absolute units. It was replaced by: more examples move the ratio of class distance to spacing
little, but make a given amount of blending safer. At the time this was a post hoc reading.

### 5.8 Third image run: all four predictions held on the point estimates

Four pairs no run had used: Bag/Ankle boot, Trouser/Dress, Sandal/Sneaker, Coat/Shirt. 11 onsets per list, set
from that list's own spacing $h_n$. The main measure is the other-class weight, which needs no judge.
"At blending $0.20$" is the onset at which a list's blending first reaches $0.20$. The predictions were committed
in git before the launch. Their pass marks were calibrated on the pairs of the first two runs, which is
therefore not evidence.

| Prediction | Pass mark | Bag/Ankle boot | Trouser/Dress | Sandal/Sneaker | Coat/Shirt |
|---|---|---|---|---|---|
| E1. At blending $0.20$: other-class weight at 1000 per class, over that at 100 | At most $0.7$ | 0.20 | 0.25 | 0.57 | 0.61 |
| E1b. The same with the judge: invalid share, 100 to 1000 per class | Lower | 0.019 to 0.003 | 0.059 to 0.018 | 0.086 to 0.056 | 0.137 to 0.091 |
| E2. Other-class weight, 3000 minus 1000 per class, at blending $0.20$ / $0.25$ | At most $+0.01$; lower in most pairs at $0.25$ | −0.001 / −0.004 | −0.004 / −0.016 | −0.007 / −0.014 | −0.006 / −0.011 |
| E3. Other-class weight at onset $h_n$, 3000 minus 100 per class | Within $0.05$ | −0.034 | −0.037 | +0.026 | +0.029 |
| Not a prediction: nearest other-class over nearest same-class distance, 100 / 1000 / 3000 per class | | 1.64 / 1.78 / 1.88 | 1.48 / 1.71 / 1.77 | 1.30 / 1.26 / 1.28 | 1.21 / 1.18 / 1.21 |

![Third image run](../out/figR7_images_sizes.png)

*Fig 7. Third image run, one panel per pair. Plotted: other-class weight (logarithmic axis) against blending, one
line per list size, one point per onset. To see: at any amount of blending the 100-per-class line lies above the
other two. The gap is large for the two far pairs on the left and small for the two close pairs on the right. The
3000 line lies at or just below the 1000 line.*

- **At equal blending a longer list puts less weight on the other class, in every pair.** From 100 to 1000 per
  class the weight falls by a factor of 4 to 5 for the two far pairs and about 1.7 for the two close ones. For
  the close pairs the result is not clear of the mark of $0.7$: the 95% intervals over starts are $0.45$ to
  $0.71$ (Sandal/Sneaker, which crosses it) and $0.52$ to $0.70$ (Coat/Shirt, which reaches it).
- **It keeps improving to 3000 per class,** by a small amount: lower in all four pairs at both blending levels.
- **E3 holds on the point estimates, but "about the same" hides a pattern** (post hoc). Against its mark of
  $0.05$ the interval for Trouser/Dress runs to $-0.051$ and that for Coat/Shirt to $+0.049$. At an onset in the list's own spacing, more
  examples lower the other-class weight for the far pairs and raise it for the close ones, and all four
  intervals exclude zero.
- **A small list cannot blend much.** The 100-per-class list never reaches blending $0.25$ in three of the four
  pairs.
- **One sentence of the audit was too strong.** It said the class distance relative to the spacing does not
  change with list size. For these two far pairs it rises by 15 to 20% (last row).

### 5.9 What the image runs support

Stated in weights, for two classes at a time, nearest-pair blending in pixel distance:

1. **The other-class weight read at the onset predicts the judged invalid share.** Predicted in advance in the
   second run (C2) and held: median error $0.022$ on three new pairs. That it is a lower bound was seen
   afterwards (post hoc), in every active cell of both runs. The stronger statement, that the share of outputs
   judged to have left their class equals that weight (C3), holds for the two pairs with a good judge and fails
   for the closest pair.
2. **The weight that crosses is ordered by how far apart the classes are, compared with the spacing inside
   them.** The ratio runs from $1.16$ (Pullover/Coat) to $2.18$ (Trouser/Bag) over the ten pairs at 1000 per
   class. Within each run the pairs come out in the order of their ratios: invalid $0.04$, $0.16$, $0.39$ in the
   first; C5 in the second; and in the third, at onset $h_n$ with 1000 per class, other-class weights of
   $0.098$, $0.112$, $0.205$, $0.254$ for ratios $1.78$, $1.71$, $1.26$, $1.18$. Only C5 was a prediction, on
   three pairs whose order was easy to guess. This is an ordering over ten pairs; no threshold was tested, and
   the ratio is not shown to be the cause. For comparison, the test list that lost validity with full groups
   ($A = 3$, 4 per pattern) has a ratio of $4.1 / 2.45 \approx 1.7$.
3. **At equal blending a longer list is safer.** Predicted in advance in the third run, in weights. It held on
   the point estimates in all four new pairs, clearly for the two far pairs (ratios $0.20$ and $0.25$ against a
   mark of $0.7$); for the two close pairs the interval reaches or crosses the mark.
4. **More examples barely move a close pair's ratio.** Measured, not predicted. At 100, 1000 and 3000 per
   class: $1.11$, $1.16$, $1.19$ for Pullover/Coat and $1.21$, $1.18$, $1.21$ for Coat/Shirt.

What they do not support: that a blend of two same-class images is a valid image in any sense beyond "the judge
still says the class", or anything about blends that land between classes.

*The ten-class run is done: see Section 4.2 of `REPORT_experiment_A.md` and `RESULTS_image_ten.md`. All five of its predictions held; the full list behaves like the closest class pairs. The "two classes at a time" statements in this file predate it.*

## 6. Limits

**The test data are built so that every combination is valid; sampling starts from a noised training example;
nearest-pair blending was run at one strength and the ball at one radius; and an image class is a level of width
one.**

Test data and method:

- Every combination is valid by construction, so a new combination is never wrong here. The cost of a wrong
  independence assumption is argued, not run.
- Sampling starts from a noised training example, not from pure noise.
- The per-feature smoother is handed the directions and the true values. How well the directions must be known
  was not run.
- Nearest-pair blending at $\kappa = 0.5$ only on the sparse lists. The ball at one radius, on one list.
- The proof is not yet checked by the theory report's author, and does not cover a trained network or a
  neighbourhood average whose weight is spread thinly over many non-partners.
- Most settings use one list. List-to-list spread was measured at one setting ($k = 8$, $N = 1000$): at most
  $0.017$ in any measure.
- The test of features of different sizes is a count on lists; no sampler was run on them.
- Two levels only, and no trained network anywhere.

Images:

- **Width one.** An image class is one split with several sides. The image runs test steps 3 and 5 at the class
  level. They say nothing about whether images have levels made of many independent features.
- **Two classes at a time.** Ten pairs in all, three or four per run. The unit of evidence is the pair, not the
  cell.
- **One smoothing strength** ($\kappa = 0.5$), **pixel distance**, and **one dataset** (FashionMNIST).
- **Sampling starts from a noised training image.**
- **"Invalid" mostly means a switch of class.** Blends that land between classes are a small part of what was
  measured.
- **The judge is weak for the closest classes.** 27% of T-shirt/Shirt's judged class changes come from outputs
  with no other-class weight, and 16% of Pullover/Coat's and of T-shirt/Dress's (1 to 10% for the other three
  pairs of the first two runs). Confidence drops on such outputs are common in every pair (23 to 54% of all
  drops), so they do not single out the close pairs. Judged results for close pairs (E1b for Coat/Shirt, C3 and C4 for T-shirt/Shirt) carry that error.
- **Coarse onsets in the first two runs:** 8 onsets a factor $1.9$ apart, set from one list size. Equal-blending
  figures from those runs are interpolated and approximate. The third run fixed this.
- **Pass marks were calibrated on earlier pairs.** Only the outcomes on new pairs count as evidence.

*The judge check is done: see Section 4.3 of `REPORT_experiment_A.md` and `RESULTS_image_judge.md`. No stronger judge could be trained; for three clothing pairs blending makes few of the unexplained class changes. The judge bullet above predates it.*

## 7. How the predictions fared

| Run | Predictions | Outcome | Fixed before the results? How that is known |
|---|---|---|---|
| First sparse-list runs (step 4 tables) | The plan's predictions for the exact score, the per-feature smoothers and nearest-pair blending | Most held. Two did not as written: where nearest-pair blending starts to fill in (partly), and "mostly copies" at low coverage (weaker than stated) | Stated in `PLAN.md`; the order rests on that document |
| Split by partner, on saved samples (step 3) | (a) nothing validly in between without a partner; (b) about $0.08$ of features with one; (c) the invalid share follows a one-distance formula, at most $0.31$ | (a) holds by weights and is by construction under the counting rule; it fails by position (the small exception). (b) roughly: the best share is $0.08$ to $0.12$ on the ten random lists at $A = 10$ and $0.04$ to $0.10$ at $A = 3$, as a peak at one onset and not the predicted level; the prediction was worked out for a different list. (c) **fails**: $0.40$ at onset $2.4$ and $0.82$ at onset $8$ | Written in the review's plan before the split was computed, but the samples already existed. Not committed; rests on the documents |
| Partners by design (5.2) | Stop rule: in a gap at most $0.05$ and a best share of at least $0.05$ with 62 and 1000 per pattern | Passes | Not confirmable. The document that states the rule was last edited at 22:56, after the run (results 20:19), and is not committed |
| Count with different sizes (5.3) | Flat when sizes are equal; a step at ratio 3 | Both hold. An expectation that the step forms gradually up to ratio $1.41$ was partly wrong: at $1.1$ the top eight features are already sorted, though the change below them is still a ramp | Written in the review's plan (file time 19:47) before the count (20:35). Not committed |
| First image run (5.6) | 1 to 4 | **1 fails, 2 fails, 3 holds, 4 fails** | Yes, by file times only: predictions file 20:44, first result file 20:48, report 21:07. Committed at 22:05, after the results; `git diff` shows the predictions file and the script unchanged since |
| Second image run (5.7) | C1 to C5 | All five hold as written. The audit: C1 and C5 could hardly fail; C3 passes largely on idle cells; C4's reading does not follow | Yes, by file times only: predictions file 21:22:42, first result file 21:22:50. Committed at 22:05, after the results; unchanged since. The script's smoke test used Sneaker/Ankle boot, a first-run pair, and none of the new pairs |
| Audit of the two image runs | none | Post hoc throughout | Not applicable |
| Third image run (5.8) | E1, E1b, E2, E3 | All four hold on the point estimates. E1's interval crosses its mark for Sandal/Sneaker and reaches it for Coat/Shirt; E3's reaches its mark for Trouser/Dress | Yes, by a git commit: `a145aca` at 22:07:50 holds the predictions and the script; the first result file is from 22:09:10. The commit is local and not pushed, so the order rests on this machine's clock |

## Sources

All paths are relative to `experiments/multifeature/`. Commands run from the repo root.

| Item | Source file | Regenerate with |
|---|---|---|
| Fig 1 to Fig 7 (`out/figR1` to `figR7`) | drawn from the report and summary files below; Fig 1 from `out/r1_runs.json`, its vertical lines from the one-feature formula | `MPLCONFIGDIR=$TMPDIR/mpl uv run --no-project --with numpy --with scipy --with matplotlib python experiments/multifeature/figures_reframe.py` |
| §1 table (latest safe onset); per-feature rates across $k$ | `out/width_analysis.txt`, part 2 | `MPLCONFIGDIR=$TMPDIR/mpl uv run --no-project --with numpy --with matplotlib python width_analysis.py` (from `experiments/multifeature/`) |
| §1: wrong-group formula (0.7%), the too-wide smoother (5 to 22%) | `README.md` | not regenerated here |
| §2 table, last two columns; §5.2 $h_s$, $h_c$ | `out/reframe_report.txt`, section 1 | `python3 experiments/multifeature/report_reframe.py --jobs 4` |
| §3 tracked-weight table | `out/proof_check.txt`; `PROOF_whole_example.md`, Section 5 | `uv run --no-project --with torch --with numpy --with scipy python experiments/multifeature/proof_check.py` |
| §3 split table; §3 exception table (largest value per list over onsets) | `out/reframe_report.txt`, section 2 | as above (`report_reframe.py`) |
| §3 wide-band figures ($0.11$; $0.10$ to $0.39$) | `out/reframe_report.txt`, section 2, band $0.8a$ | as above |
| §3 exception: growth from $A = 10$ to $A = 3$; §3 starts with a partner in a gap at $A = 3$; §7 best shares per list | `out/reframe_summary.json` (largest value over onsets per list); `PROOF_whole_example.md`, Section 5 | as above |
| §4 tilt result | `PLAN.md`, "Tilt" (quoted, not checked) | none |
| §3 complete-list table; §4 table; ball; "0.257"; "0.0035 in 352 runs"; list spread | `RESULTS_S1_R2a.md` (from `out/s1_r2a_report.txt`) | `cd experiments/multifeature && MPLCONFIGDIR=$TMPDIR/mpl uv run --no-project --with numpy --with scipy --with matplotlib python report_s1_r2a.py` |
| §4 dependence table | `REFRAME_2_ideal_plan.md`, Section 7 (closed forms, no run) | none |
| §5.1 table | `out/reframe_report.txt`, section 2b | as above (`report_reframe.py`) |
| §5.1 empty groups over every onset; per-feature $0.001$ and $0.057$ | `out/reframe_summary.json` | as above |
| §5.2 table | `out/reframe_report.txt`, sections 3 and 6; `out/s1c_report.txt` | `report_reframe.py` as above; `MPLCONFIGDIR=$TMPDIR/mpl uv run --no-project --with numpy --with scipy --with matplotlib python experiments/multifeature/report_s1c.py` |
| §5.3 table | `out/ladder_count.txt` | `python3 experiments/multifeature/ladder_count.py` |
| §5.4 table | `out/reframe_report.txt`, section 4 (band $0.5a$) and section 5 | as above (`report_reframe.py`) |
| §5.5 judge accuracies; §5.9 distance ratios | `out/image_report.txt`, `out/image2_report.txt`, `out/image3_report.txt`, `out/image_audit.txt` | see the three runs below |
| §5.6 table and bullets | `out/image_report.txt`; predictions in `out/image_predictions.txt` | `uv run --no-project --with torch --with numpy --with scipy python experiments/multifeature/image_run.py --stage report` (the run: `--stage all --resume`) |
| §5.6 design faults | `out/image_followup.txt` | `uv run --no-project --with torch --with numpy --with scipy python experiments/multifeature/image_followup.py` |
| §5.7 table | `out/image2_report.txt`; predictions in `out/image2_predictions.txt`; pass marks from `out/image2_calibration.txt` | `uv run --no-project --with torch --with numpy --with scipy python experiments/multifeature/image_confirm.py --stage report` (the run: `--stage all --resume`) |
| §5.7 audit; §6 judge figures | `out/image_audit.txt` | `for p in cells lists margins; do uv run --no-project --with torch --with numpy --with scipy python experiments/multifeature/image_audit_$p.py; done > experiments/multifeature/out/image_audit.txt` |
| §5.8 table and bullets | `out/image3_report.txt`; predictions in `out/image3_predictions.txt`; pass marks from `out/image3_calibration.txt` | `uv run --no-project --with torch --with numpy --with scipy python experiments/multifeature/image_sizes.py --stage report` (the run: `--stage all --resume`) |
| §7 times | file modification times in `out/`; `git log` for commits `16fff3a` and `a145aca` | `git log --date=iso -- experiments/multifeature/out/image3_predictions.txt` |
