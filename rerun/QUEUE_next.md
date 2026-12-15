# Machine queue after the 4-level X2 batch

This file follows `PLAN_next.md`. It orders the next 24 hours of machine time. I wrote every prediction in it before reading any X2 output. The one section that reads X2 outputs is marked.

## The claim to test is 0.77 half-gaps, and 4 cells of the headline table move

K1 replaced "1.2 fine windows" by "0.77 half-gaps". The queue tests that constant where it has not been tested. Each batch names its cell.

| Cell of the headline table | What is missing | Batches |
|---|---|---|
| Hierarchy, best onset measured | Crowded windows at depth 6, 8 and 10 | Q2, Q3, Q4, Q9 |
| Hierarchy, best onset predicted | κ dependence, and T-A against the dense band | Q1 |
| FashionMNIST, best onset measured | Peak resolved to 8% on 11 sets, 2,048 trajectories on 7 | Q5, Q7 |
| FashionMNIST, best onset predicted | Half-gap rule and T-A on the dense band, and the damage rule | Q5, Q6 |

## The queue is 11 batches and 10 to 14 hours

Every batch runs from `rerun/` with `export OMP_NUM_THREADS=2 ONSET_DEVICE=cpu`. One run at a time. Q5, Q7 and Q11 wrap each run in `./mem_watch.sh 9.5`. `run_hL.sh` does that itself, and it skips finished outputs. Q2 and Q4 started while I wrote this file, so their commands only fill what is missing. The "seen" RAM is what `mem_watch.sh` logged on runs of the same size. The "true" value is my estimate from the 3.6 GB measured at 14 levels.

| ID | Command | Runs | Time | Peak RAM | Strengthens | Breaks |
|---|---|---|---|---|---|---|
| Q1 | `KAPPA="0.25 0.5 0.75 1" SUF=_k4 DENSE=17 ./run_hL.sh 4 0 1 2` | 3 | 3 min | 0.2 GB | Peaks at 0.81, 0.75, 0.70 and 0.64 half-gaps, each within 0.08 | The κ = 0.25 peak over the κ = 0.5 peak falls outside 1.00 to 1.20 |
| Q2 | `for r in 1 1.25 1.5 2; do DENSE=17 RATIO=$r ./run_hL.sh 6 0 1 2; done` | 12 | 15 min | 0.2 GB | L at the peak within 0.01 of the 4-level value at each ratio | L at the peak rises by more than 0.02 from 4 to 6 levels |
| Q3 | `for m in 8 32 512; do for r in 1 1.5; do M=$m DENSE=17 RATIO=$r ./run_hL.sh 4 0 1 2; done; done` | 18 | 15 min | 0.2 GB | Peak at 0.65 to 0.80 half-gaps at every M with crowded windows | Peak in half-gaps moves by more than 0.15 between M = 8 and 512 |
| Q4 | `for r in 1 1.5; do DENSE=17 RATIO=$r ./run_hL.sh 8 0 1 2; done` | 6 | 45 min | 0.4 GB seen, 1 GB true | Same as Q2 at 8 levels, 16,384 points | L at the peak rises by more than 0.02 from 4 to 8 levels. This is stop rule S1 |
| Q5 | The FashionMNIST loop below, 11 sets, `--dense 17 --save_out` | 11 | 2 to 3.5 h | 2 GB | Peak at 0.55 to 0.85 half-gaps in 9 of 11 sets | 3 sets or more outside that range |
| Q6 | `./mem_watch.sh 9.5 out/r1_conf.log .venv/bin/python r1_conf.py` | 1 | 20 min | 1 GB | The limit binds before the peak in 6 sets or more under every rule | Under flips alone it binds first in 3 sets or fewer. This is stop rule S2 |
| Q7 | The seed loop below: 7 full sets, seeds 1 to 3, and κ = 0.25 and 0.75 on the base set | 22 | 2.5 to 3 h | 2 GB | Per-set peak placed to 0.05 half-gaps with 2,048 trajectories | The 4 seeds of one set disagree by more than 0.15 half-gaps |
| Q8 | `N=4096 SUF=_n4096 PRED=none ./run_hL.sh 6 0 1 2 3 4 5` | 6 | 40 min | 2 GB | Changes fall by 2 to 3 per level over levels 1 to 4, with 24,576 trajectories | The factor between two neighbouring levels leaves 1.5 to 4 |
| Q9 | `M=32 DENSE=17 RATIO=1.5 ./run_hL.sh 10 0 1 2; M=32 DENSE=17 RATIO=1 ./run_hL.sh 10 0 1 2` | 6 | 45 min | 0.4 GB seen, 1 GB true | L at the peak within 0.01 of Q3's 4-level runs at M = 32 | L at the peak rises by more than 0.02 from 4 to 10 levels |
| Q10 | `DENSE=17 RATIO=1 ./run_hL.sh 10 0` | 1 | 1 to 2 h | 2.3 GB seen, 3.6 GB true | 65,536 points at ratio 1 give the 4-level L at the peak | Same as Q9 |
| Q11 | The MNIST loop below, 4 digit sets through `fmnist_cond.py` | 4 | 1 to 1.5 h | 2 GB | Peak at 0.55 to 0.85 half-gaps in 3 of 4 sets | 2 sets or more outside that range |

Q1 to Q4 come first because they cost 80 minutes and decide stop rule S1. Q5 is the most valuable single batch. It feeds Q6, the half-gap rule test and the T-A test. Q10 costs the most per number. Q11 adds a dataset and fills no empty cell, so it is last. The rest of the 24 hours is reserve for the branch a stop rule opens.

The loops for Q5, Q7 and Q11 share two functions:

```zsh
export OMP_NUM_THREADS=2 ONSET_DEVICE=cpu
fm() { t=$1; shift; [ -f out/fmnist_cond_$t.json ] || ./mem_watch.sh 9.5 out/fmnist_cond_$t.log .venv/bin/python fmnist_cond.py --tag $t --dense 17 "$@" || exit 1; }
all7() { suf=$1; shift
  fm s2c2_full_d17$suf "$@"
  fm tops3_d17$suf --classes "Shirt,Coat,Pullover" --groups none "$@"
  fm boots_tops_d17$suf --classes "Sneaker,Ankle boot,T-shirt/top,Pullover" --groups "Sneaker,Ankle boot|T-shirt/top,Pullover" "$@"
  fm knit_shoes_d17$suf --classes "Pullover,Coat,Sneaker,Ankle boot" --groups "Pullover,Coat|Sneaker,Ankle boot" "$@"
  fm tops_legs_d17$suf --classes "T-shirt/top,Shirt,Trouser,Dress" --groups "T-shirt/top,Shirt|Trouser,Dress" "$@"
  fm bag_dress_d17$suf --classes "Sandal,Bag,Trouser,Dress" --groups "Sandal,Bag|Trouser,Dress" "$@"
  fm shoes3_d17$suf --classes "Sneaker,Sandal,Ankle boot" --groups none "$@"; }

# Q5: 11 sets, all predictors, outputs saved
all7 "" --save_out
for N in 100 300 1000 3000; do fm s2c2_n${N}_d17 --n_ref $N --save_out; done

# Q7: 3 more seeds on the 7 full sets, then 2 more kappa on the base set
for s in 1 2 3; do all7 _s$s --seed $s --predictors none; done
fm s2c2_full_d17_k --kappa 0.25 0.75 --predictors none

# Q11: MNIST. data.py reads the same file names from FMNIST_ROOT, so class name j stands for digit j.
export FMNIST_ROOT=$PWD/data/mnist CLF_PREFIX=mnist_clf_
fm mnist_4935_d17 --classes "Coat,Ankle boot,Dress,Sandal" --groups "Coat,Ankle boot|Dress,Sandal"
fm mnist_0617_d17 --classes "T-shirt/top,Shirt,Trouser,Sneaker" --groups "T-shirt/top,Shirt|Trouser,Sneaker"
fm mnist_2749_d17 --classes "Pullover,Sneaker,Coat,Ankle boot" --groups "Pullover,Sneaker|Coat,Ankle boot"
fm mnist_358_d17 --classes "Dress,Sandal,Bag" --groups none
```

A new seed on a full set draws new starts and noise on the same training images. The MNIST sets are digits 4, 9, 3, 5, then 0, 6, 1, 7, then 2, 7, 4, 9, then 3, 5, 8. The names are FashionMNIST's label order: 0 T-shirt/top, 1 Trouser, 2 Pullover, 3 Dress, 4 Coat, 5 Sandal, 6 Shirt, 7 Sneaker, 8 Bag, 9 Ankle boot.

Time the first Q5 run. I estimate 15 to 20 minutes with all predictors and 7 minutes with none. If the first run passes 30 minutes, switch the rest of Q5 to `--predictors events`.

## 4 code changes, 21 lines in all, and 1 new desk script

### Change 1. `fmnist_cond.py` takes the classifier cache prefix from the environment (1 line, Q11 only)

Without it the MNIST runs would load the FashionMNIST classifiers, because the cache name holds only class names.

```diff
-clf_path = os.path.join(HERE, "out", "fmnist_clf_" + "-".join(n.lower().replace("/", "").replace(" ", "_") for n in names) + ".pt")
+clf_path = os.path.join(HERE, "out", os.environ.get("CLF_PREFIX", "fmnist_clf_") + "-".join(n.lower().replace("/", "").replace(" ", "_") for n in names) + ".pt")
```

### Change 2. `run_hL.sh` takes KAPPA, N, PRED and SUF (3 lines)

```diff
-PY=.venv/bin/python; L=$1; shift; M=${M:-128}; R=${RATIO:-3}
+PY=.venv/bin/python; L=$1; shift; M=${M:-128}; R=${RATIO:-3}; KP=(${=KAPPA:-0.5 1})
-  tag=hierL${L}_b2M${M}_ratio${R}_d32_s$s
+  tag=hierL${L}_b2M${M}_ratio${R}_d32_s$s${SUF:-}
-  ./mem_watch.sh 9.5 out/$tag.log $PY hierL_cond.py --levels $L --M $M --ratio $R --seed $s --fp64 --predictors events --dense ${DENSE:-0}; rc=$?
+  ./mem_watch.sh 9.5 out/$tag.log $PY hierL_cond.py --levels $L --M $M --ratio $R --seed $s --fp64 --predictors ${PRED:-events} --dense ${DENSE:-0} --n ${N:-512} --kappa $KP --tag $tag; rc=$?
```

With no new variable set, the command and the tag are the old ones. Also add `|fmnist_cond.py` to the `pgrep` pattern on the guard line.

### Change 3. `fmnist_cond.py` passes `dense` and `predictors` through (4 lines)

```diff
 p.add_argument("--save_out", action="store_true")
+p.add_argument("--dense", type=int, default=0, help="extra onsets from 0.6 to 2.0 fine windows")
+p.add_argument("--predictors", default="all", choices=["all", "events", "none"])
-              sigma_max=SIGMA_MAX, save_out=args.save_out, extra=dict(groups=args.groups, clf_acc=clf_acc, n_ref=args.n_ref))
+              sigma_max=SIGMA_MAX, save_out=args.save_out, dense=args.dense, predictors=args.predictors,
+              extra=dict(groups=args.groups, clf_acc=clf_acc, n_ref=args.n_ref, dense=args.dense, seed=args.seed))
```

### Change 4. `onset_lib.run_condition` saves the predicted class and the exact finish (8 lines)

R1 needs the class of each output and of its reference. The saved files hold only confidence and category.

```diff
-    ref = {r0: classify(ode_from(esf.denoise, states[lev[r0]], r0)) for r0 in cell_r0s}
+    ref, saved = {}, {}
+    for r0 in cell_r0s:
+        xr = ode_from(esf.denoise, states[lev[r0]], r0); ref[r0] = classify(xr)
+        if save_out:
+            saved[f"ref_r{r0:.3f}"] = xr.reshape(n, -1).numpy().astype(np.float16)
+            saved[f"ref_r{r0:.3f}_conf"] = ref[r0][0].numpy().astype(np.float32)
+            saved[f"ref_r{r0:.3f}_pred"] = ref[r0][1].numpy().astype(np.int16)
-    rows, saved = [], {}
+    rows = []
                 saved[key + "_idx"] = m["idx"].numpy().astype(np.int32); saved[key + "_conf"] = m["conf"].numpy().astype(np.float32)
+                saved[key + "_pred"] = m["pred"].numpy().astype(np.int16)
```

Runs without `save_out` are unchanged. A saved FashionMNIST file grows from 16 MB to about 150 MB with the dense band and the references.

### New desk script `r1_conf.py` (Q6)

It reads the 11 `out/fmnist_cond_*_d17_outputs.npz` files and their JSON. It runs no sampler.

1. For each set, κ and onset it recomputes L and I from `_pred`, `_conf`, `_rho` and the `ref_*` arrays. The damage rule is `pred != ref_pred or (conf < c and ref_conf >= c)`. It uses c = none, 0.5, 0.7, 0.8 and 0.9.
2. It trains 2 more `SmallCNN` classifiers per class set, with the loop of `fmnist_cond.py` under `torch.manual_seed(1)` and `(2)`. It reclassifies the saved outputs and references and repeats step 1.
3. It reports, per set and rule: the peak onset, L at the peak, the onset where L = 0.1, and whether the limit binds before the peak. It also reports the share of held-out real images below each c.
4. It writes `out/r1_conf.json`.

The same script prints two desk tests that need no new run. First, the regret of the onset 0.77 h against the dense peak, per set. Second, the peak of `I_event_fwd` in the dense band against the measured peak.

## T-A predicts a peak at 0.74 to 0.77 half-gaps at every X2 ratio from 1 to 3

I computed these with `theory/ta_tb_hier.py`. It builds the same training sets as `hierL_cond.py`. It noises a training point to the onset, which is the exact marginal of the exact-score sampler. It then runs the S-PL finish and the exact finish with the 24-step Heun solver. It uses 2,048 states and 20 onsets from 0.4 to 1.5 half-gaps, a step of 1.07. No sampler prefix runs. The peak is K1's parabola through 5 points.

### The model reproduces K1 within 0.06 half-gaps, so I trust it for X2

| Points per class, ratio 3 | T-A peak, κ = 0.5 (half-gaps) | Measured in K1 | T-A peak, κ = 1 | Measured in K1 | T-A I at the peak | Measured |
|---|---|---|---|---|---|---|
| 8 | 0.68 to 0.74 | 0.65 to 0.80 | 0.57 to 0.59 | 0.54 to 0.76 | 0.55 | 0.53 to 0.56 |
| 32 | 0.72 to 0.74 | 0.69 to 0.82 | 0.61 to 0.62 | 0.59 to 0.65 | 0.71 to 0.73 | 0.73 to 0.74 |
| 128 | 0.75 to 0.76 | 0.77 to 0.82 | 0.64 to 0.65 | 0.62 to 0.64 | 0.82 to 0.83 | 0.82 to 0.86 |
| 512 | 0.73 (1 seed) | 0.75 to 0.77 | 0.65 | 0.64 to 0.66 | 0.90 | 0.86 to 0.91 |

T-A sits 0.02 to 0.06 half-gaps below the measured peak at 128 and 512 points. Theorem 9 gave 0.54 from equal neighbour distances and one map. T-A uses the real distances and the full S-PL finish.

### X2 at 4 levels and 128 points per class: predictions for κ = 0.5

| Ratio | Class window / fine window | Peak (half-gaps) | Peak (fine windows) | I at the peak | L at the peak (T-B) | Cross-class pairs at the onset | L / cross share |
|---|---|---|---|---|---|---|---|
| 3 | 11.8 to 13.8 | 0.75 to 0.76 | 1.20 to 1.21 | 0.82 to 0.83 | 0.000 | 0.000 | |
| 2 | 6.5 to 7.6 | 0.74 to 0.76 | 1.20 to 1.21 | 0.82 to 0.83 | 0.000 to 0.001 | 0.000 to 0.001 | |
| 1.5 | 4.1 to 4.7 | 0.75 to 0.76 | 1.20 to 1.21 | 0.81 to 0.83 | 0.002 to 0.004 | 0.005 to 0.011 | 0.44 |
| 1.25 | 3.1 to 3.4 | 0.74 to 0.77 | 1.18 to 1.23 | 0.82 to 0.83 | 0.007 to 0.009 | 0.023 to 0.031 | 0.30 |
| 1 | 2.2 to 2.4 | 0.75 to 0.77 | 1.21 to 1.26 | 0.80 to 0.82 | 0.024 to 0.037 | 0.074 to 0.101 | 0.34 |
| 0.75 | 1.5 to 1.6 | 0.68 to 0.74 | 1.15 to 1.24 | 0.76 to 0.80 | 0.068 to 0.115 | 0.21 to 0.29 | 0.36 |
| 0.5 | 1.15 to 1.19 | 0.48 to 0.61 | 0.87 to 1.10 | 0.61 to 0.66 | 0.20 to 0.24 | 0.47 to 0.52 | 0.44 |

Ranges are over seeds 0 to 2. All numbers are computed.

Three statements follow.

1. **The peak does not move from ratio 3 down to ratio 1.** It stays at 0.74 to 0.77 half-gaps. It falls only when classes overlap, to 0.68 to 0.74 at ratio 0.75 and near 0.55 at ratio 0.5. At ratio 0.5 the class window is 1.15 fine windows and the peak is not well defined.
2. **L at the peak stays under 0.04 down to ratio 1.** The 0.1 limit is crossed between ratio 1 and ratio 0.75, where the class window is 1.5 to 1.6 fine windows. T5 put the threshold at 1.6 with 3 levels.
3. **L at the peak is 0.30 to 0.44 of the cross-class pair share at the onset.** T5 measured 0.37. Flips carry 70% to 85% of L here, and low confidence the rest.

Add 0.02 to 0.06 half-gaps to each predicted peak to correct for the bias seen at ratio 3. I count a peak as predicted when it lands within 0.08 half-gaps. I count L as predicted when it lands within 0.015, or within a factor 1.5 above 0.03.

At κ = 1 T-A gives 0.63 to 0.65 half-gaps, 1.03 fine windows, at every ratio from 1 to 3. L at the peak is 0.015 at ratio 1, 0.004 at 1.25 and 0.001 at 1.5. The κ = 1 peak is 0.84 to 0.86 of the κ = 0.5 peak. T1 says 0.84.

### X2 at 6, 8 and 10 levels: depth adds less than 0.005 to L at the peak

I ran the same Monte Carlo at depth, with 12 onsets from 0.5 to 1.1 half-gaps. The 8- and 10-level rows use 1,024 states and 1 seed.

| Levels | Points per class | Ratio | Seeds | Peak, κ = 0.5 (half-gaps) | Peak (fine windows) | I at the peak | L at the peak | Cross-class pairs at the onset | L at 4 levels, same ratio and M |
|---|---|---|---|---|---|---|---|---|---|
| 6 | 128 | 1 | 3 | 0.71 to 0.75 | 1.14 to 1.22 | 0.81 to 0.82 | 0.021 to 0.026 | 0.07 to 0.10 | 0.024 to 0.037 |
| 6 | 128 | 1.25 | 1 | 0.74 | 1.19 | 0.82 | 0.007 | 0.03 | 0.007 to 0.009 |
| 6 | 128 | 1.5 | 2 | 0.74 to 0.76 | 1.20 to 1.21 | 0.82 | 0.002 to 0.003 | 0.01 | 0.002 to 0.004 |
| 8 | 128 | 1 | 1 | 0.69 | 1.12 | 0.81 | 0.025 | 0.07 | 0.024 to 0.037 |
| 8 | 128 | 1.5 | 1 | 0.72 | 1.16 | 0.83 | 0.002 | 0.01 | 0.002 to 0.004 |
| 10 | 32 | 1 | 1 | 0.74 | 1.08 | 0.72 | 0.027 | 0.11 | 0.021 to 0.033 |

All rows are computed. For ratio 2 at 6 levels I estimate L = 0.000 and a peak at 0.75. For ratio 1.5 at 10 levels and 32 points I estimate L under 0.005.

The reason is the shell count. At ratio 1 a level-j shell holds 2^(j−1) · M images at squared distance 2 + 2j. At the peak onset, r = 0.38, each extra level multiplies the shell's window-law weight by 2 exp(−2 / 4r²) = 0.06. So the sibling class carries the damage and each deeper level adds a sixteenth of the one below.

My prediction for Q2, Q4, Q9 and Q10: L at the κ = 0.5 peak is 0.02 to 0.04 at ratio 1 at every depth from 4 to 10, and under 0.005 at ratio 1.5. The peak stays at 0.70 to 0.80 half-gaps. Stop rule S1 does not fire.

### Q3: at ratio 1 the peak stays at 0.72 to 0.77 half-gaps from 8 to 128 points per class

| Points per class, ratio 1, 4 levels | Class window / fine window | Peak, κ = 0.5 (half-gaps) | Peak (fine windows) | I at the peak | L at the peak | Cross-class pairs at the onset |
|---|---|---|---|---|---|---|
| 8 | 1.5 to 1.6 | 0.73 to 0.76 | 0.88 to 0.91 | 0.57 to 0.58 | 0.024 to 0.039 | 0.16 to 0.21 |
| 32 | 1.8 to 2.0 | 0.72 to 0.74 | 1.03 to 1.06 | 0.72 to 0.74 | 0.021 to 0.033 | 0.09 to 0.13 |
| 128 | 2.2 to 2.4 | 0.75 to 0.77 | 1.21 to 1.26 | 0.80 to 0.82 | 0.024 to 0.037 | 0.07 to 0.10 |
| 512 (1 seed, 1,024 states) | 2.9 | 0.73 | 1.29 | 0.89 | 0.010 | 0.04 |

All computed, 3 seeds each except 512. From 128 down to 8 points per class the cross-class pair share doubles and L at the peak does not move. So L is not a fixed 0.37 of the cross share. The factor falls from 0.34 at 128 points to 0.18 at 8. At 512 points both fall, to 0.04 and 0.010. At ratio 1.5 I estimate the ratio-3 peaks of the K1 table and L under 0.01 at every M.

### Q1: T-A puts the 4 peaks at 0.81, 0.75, 0.70 and 0.64 half-gaps

I computed κ = 0.25 and 0.75 with the same script on the 3 ratio-3 training sets.

| κ | T-A peak (half-gaps) | T-A peak (fine windows) | T-A I at the peak | Peak over the κ = 0.5 peak | T1 factor |
|---|---|---|---|---|---|
| 0.25 | 0.80 to 0.84 | 1.26 to 1.36 | 0.88 to 0.89 | 1.08 | 1.09 |
| 0.5 | 0.75 to 0.76 | 1.20 to 1.21 | 0.82 to 0.83 | 1 | 1 |
| 0.75 | 0.68 to 0.72 | 1.09 to 1.15 | 0.72 to 0.75 | 0.92 | 0.92 |
| 1 | 0.64 to 0.65 | 1.03 | 0.62 to 0.64 | 0.85 | 0.84 |

The T1 factor is r*(κ) / r*(0.5) with r* = 2a / (κ + √(κ² + 2Λ)) and Λ = 3.89. The Monte Carlo follows it within 0.01. The X2 check below shows no steady bias, so I compare Q1 directly, within 0.08.

## First check: 26 X2 runs at 4, 6 and 8 levels landed inside every prediction

This is the one section that reads X2 outputs. I wrote the tables above first. `theory/x2_check.py` reads the 18 files `out/hierL4_b2M128_ratio{2,1.5,1.25,1,0.75,0.5}_d32_s{0,1,2}.json`.

| Ratio | Peak predicted (half-gaps) | Peak measured | L at the peak predicted | L measured | Mean L predicted and measured | Cross pairs predicted | Cross pairs measured |
|---|---|---|---|---|---|---|---|
| 2 | 0.74 to 0.76 | 0.69 to 0.80 | 0.000 to 0.001 | 0.000 | 0.000, 0.000 | 0.000 to 0.001 | 0.000 to 0.003 |
| 1.5 | 0.75 to 0.76 | 0.78 to 0.80 | 0.002 to 0.004 | 0.000 to 0.004 | 0.003, 0.002 | 0.005 to 0.011 | 0.007 to 0.012 |
| 1.25 | 0.74 to 0.77 | 0.74 to 0.79 | 0.007 to 0.009 | 0.000 to 0.012 | 0.008, 0.005 | 0.023 to 0.031 | 0.018 to 0.033 |
| 1 | 0.75 to 0.77 | 0.72 to 0.75 | 0.024 to 0.037 | 0.014 to 0.032 | 0.029, 0.022 | 0.074 to 0.101 | 0.057 to 0.105 |
| 0.75 | 0.68 to 0.74 | 0.65 to 0.77 | 0.068 to 0.115 | 0.061 to 0.111 | 0.088, 0.085 | 0.21 to 0.29 | 0.21 to 0.31 |
| 0.5 | 0.48 to 0.61 | 0.45 to 0.57 | 0.20 to 0.24 | 0.17 to 0.25 | 0.22, 0.21 | 0.47 to 0.52 | 0.44 to 0.53 |

Every measured seed mean sits within 0.04 half-gaps and 0.007 in L of its prediction. The measured κ = 1 peaks are 0.61 to 0.67 half-gaps at every ratio from 0.75 to 2, against 0.63 to 0.65 predicted. L = 0.1 comes before the peak in 0 of 12 runs at ratios 1 to 2, in 1 of 3 at ratio 0.75 and in 3 of 3 at ratio 0.5.

The 6-level batch and 2 seeds of 8 levels at ratio 1 landed after I fixed the depth table. I read them at 14:29.

| Levels | Ratio | Seeds | Peak predicted (half-gaps) | Peak measured | L at the peak predicted | L measured | Mean L measured |
|---|---|---|---|---|---|---|---|
| 6 | 1 | 3 | 0.71 to 0.75 | 0.72 to 0.73 | 0.021 to 0.026 | 0.007 to 0.027 | 0.020 |
| 6 | 1.25 | 3 | 0.74 | 0.71 to 0.75 | 0.007 | 0.003 to 0.012 | 0.007 |
| 6 | 1.5 | 3 | 0.74 to 0.76 | 0.72 to 0.76 | 0.002 to 0.003 | 0.002 to 0.004 | 0.003 |
| 6 | 2 | 3 | 0.75 (estimate) | 0.73 to 0.76 | 0.000 (estimate) | 0.000 to 0.002 | 0.001 |
| 8 | 1 | 2 | 0.69 | 0.67 to 0.71 | 0.025 | 0.014 to 0.025 | 0.019 |

Mean L at the peak at ratio 1 is 0.022 at 4 levels, 0.020 at 6 and 0.019 at 8. Stop rule S1 has not fired. What is left of the depth test is seed 2 at 8 levels, ratio 1.5 at 8 levels, Q9 and Q10.

So at 4 levels the best onset and the damage at it are both predicted from forward noising alone. The hierarchy row's "best onset predicted" cell now has a source. Depth is the open question. Q2 has answered it at 6 levels, and Q4, Q9 and Q10 finish it.

## On FashionMNIST T-A predicts 0.49 to 0.72 half-gaps, lower where classes mix

I computed these with `theory/ta_fmnist.py`: 768 noised training images, 13 onsets from 0.45 to 1.2 half-gaps, the cached classifier, and the source image's class as the reference. That reference overstates damage. On the base set it gives L = 0.21 at the peak against a measured 0.125. Damage pulls the peak down, so these peaks are biased low. One binomial standard error is 0.017.

| Set | Fine window / h | Cross-class pairs at the onset | T-A peak, κ = 0.5 (half-gaps) | T-A peak (fine windows) | Stored peak, 1.25 grid (half-gaps) | T-A peak, κ = 1 (half-gaps) |
|---|---|---|---|---|---|---|
| Sneaker, Ankle boot, T-shirt, Pullover | 0.59 | 0.10 | 0.72 | 1.23 | 0.80 | 0.67 |
| Base set, 3,000 per class | 0.59 | 0.22 | 0.67 | 1.13 | 0.70 | 0.60 |
| Pullover, Coat, Sneaker, Ankle boot | 0.58 | 0.16 | 0.65 | 1.11 | 0.89 | 0.64 |
| Base set, 6,000 per class | 0.59 | 0.20 | 0.64 | 1.07 | 0.65 | 0.61 |
| Sandal, Bag, Trouser, Dress | 0.58 | 0.07 | 0.62 | 1.08 | 0.74 | 0.62 |
| Base set, 300 per class | 0.66 | 0.25 | 0.58 | 0.88 | 0.80 | 0.56 |
| Base set, 100 per class | 0.67 | 0.26 | 0.56 | 0.83 | 0.69 | 0.55 |
| T-shirt, Shirt, Trouser, Dress | 0.60 | 0.17 | 0.53 | 0.89 | 0.72 | 0.57 |
| Sneaker, Sandal, Ankle boot | 0.58 | 0.15 | 0.53 | 0.92 | 0.69 | 0.52 |
| Base set, 1,000 per class | 0.62 | 0.19 | 0.52 | 0.84 | 0.62 | 0.59 |
| Shirt, Coat, Pullover | 0.58 | 0.32 | 0.49 | 0.84 | 0.64 | 0.47 |

The T-A column is computed. The stored column is a 3-point parabola on the old grid.

My predictions for Q5, in order of confidence.

1. **The dense peak sits at 0.55 to 0.85 half-gaps in 9 of 11 sets, with a median of 0.68.** This is an estimate. It takes the T-A median of 0.58 and the stored median of 0.69, and the low bias of T-A.
2. **The peak in half-gaps falls as cross-class pairs rise.** The set with 10% cross pairs peaks highest and the set with 32% lowest. The rank correlation over 11 sets is below −0.5.
3. **The onset 0.77 h loses at most 0.02 of I against the dense peak in 8 of 11 sets.** It loses most on Shirt, Coat, Pullover. This is an estimate from O1.
4. **T-A as computed lands within 0.10 half-gaps in 6 of 11 sets and is low in the rest.** If the in-run `I_event_fwd` peak does the same, the bias belongs to forward noising with a source reference and not to my 768 states.

For Q6: in the T-A runs, flips of any confidence carry 0.53 to 0.71 of L at the peak. I estimate that under flips alone L at the peak is 0.6 times its stored value under the 0.8 rule. That leaves L above 0.1 at the peak in 3 sets: Shirt, Coat, Pullover and the base set at 100 and 300 per class. So I predict stop rule S2 fires, by one set.

## 2 outcomes stop the queue

**S1. Depth adds damage when windows are crowded.** The seed-mean L at the κ = 0.5 peak at 8 levels exceeds the 4-level value by more than 0.02, at ratio 1 or at ratio 1.5. One standard error on 1,536 trajectories is 0.004 at L = 0.03. If S1 fires, I stop after Q4. "No level changes at the peak" becomes a statement about ratio and depth together. Q9 and Q10 then run next, to map the growth, and Q5 waits.

**S2. The damage limit on FashionMNIST is a confidence effect.** In Q6, under flips alone, L = 0.1 falls before the peak in 3 sets or fewer of 11, with all 3 classifiers. If S2 fires, I stop before Q7. The FashionMNIST best onset becomes the peak, near 0.7 half-gaps. "8 of 11" becomes a statement about the 0.8 rule, and it moves to a footnote. Q7 then runs with the new claim as its target.

Three outcomes reword the claim and do not stop the queue.

- Q5 puts 3 sets or more outside 0.55 to 0.85 half-gaps. Then 0.77 h is a hierarchy constant, and the FashionMNIST predicted cell keeps the forward-noise search of O1.
- Q1 puts the κ = 0.25 peak outside 1.00 to 1.20 times the κ = 0.5 peak. Then the T1 factor holds only from 0.5 to 1.
- Q3 moves the peak by more than 0.15 half-gaps between 8 and 512 points at ratio 1. Then the half-gap rule needs the class window as a second input.

## The guard in `run_hL.sh` stopped 1 run because of my own shell

`run_hL.sh` refuses to start while `pgrep -f` finds `hierL_cond.py` in any command line. A shell command that only searches for that name counts. At 13:54:20 one of my status commands held that string for 100 seconds, and `queue_x2b.sh` exited before ratio 0.75, seed 2. That run exists now, so nothing is missing. While a queue runs, keep guarded script names out of long shell commands, mine included.

## Desk files behind the numbers

| File | Holds |
|---|---|
| `theory/ta_tb_hier.py`, `theory/ta_tb_hier.jsonl` | T-A and T-B Monte Carlo on the hierarchies, 44 configurations with full curves |
| `theory/ta_kappa.jsonl` | The same at κ = 0.25 and 0.75 |
| `theory/ta_fmnist.py`, `theory/ta_fmnist.jsonl` | T-A on the 11 FashionMNIST sets |
| `theory/summarize.py` | Prints the prediction tables from the two files above |
| `theory/x2_check.py` | Prints K1's peak, I, L and cross pairs from the X2 outputs. Arguments are the levels to read |

Each desk run stayed under 0.6 GB and 15 minutes under `mem_watch.sh 1`.

# Part 2, written 13 December after Q1 to Q6: S2 fired, and the limit is a class window of 1 half-gap

Q1 to Q6 landed and S2 fired in the 3 sets I named. This part keeps everything above. It changes nothing in the running queue, adds 7 batches after Q11, and drafts the new claim. I read `RESULTS_plan.md` sections X2, X1κ, X1 on FashionMNIST and R1 first.

## The rewritten claim, 5 sentences

> Start smoothing at 0.75 nearest-neighbour half-gaps. Under S-PL at κ = 0.5 the share of new images peaks at 0.63 to 0.79 half-gaps in 27 Gaussian hierarchies and at 0.64 to 0.88 in 11 FashionMNIST sets, and a fixed onset of 0.77 loses at most 0.022 of it. The critical window is the limit and not the target: class changes at that onset stay under 3% while the class window sits above 1.2 half-gaps, and pass 10% only once it falls to about 1. Depth from 4 to 14 levels, 8 to 512 points per class and 100 to 6,000 images per class move neither number. Counting class flips, the limit binds before the peak in 1 to 3 of 11 FashionMNIST sets; the earlier "8 of 11" came from the 0.8 confidence clause, which also flags 4% to 43% of real test images.

Three parts of this draft are not yet measured. Part 2's queue exists to test them.

1. **"About 1" has 2 hierarchy points below 1.2 half-gaps and 1 FashionMNIST set below 1.06.** The hierarchy points are 0.96 and 0.65. The FashionMNIST set is Shirt, Coat, Pullover at 0.74. Q12 and Q13 fill both gaps.
2. **"Depth moves neither number" holds at ratio 1 and above.** At ratio 0.9 depth pulls the class window from 1.24 half-gaps at 4 levels to 0.97 at 8. Q14 tests whether damage follows.
3. **The flips-alone numbers rest on 512 trajectories per set.** Q7 already adds 3 seeds on 7 sets. Q15 adds them on the new sets.

If the user keeps the 0.8 rule in the deck, sentence 5 turns around: "Under the 0.8 confidence rule the limit binds first in 8 of 11 sets; counting flips alone, in 1 to 3." The first 4 sentences stand under both rules, except that sentence 3 then holds for the hierarchies only.

## Q7 and Q11 stay as they are

**Q7 needs no change.** Every run since 16:19 stores `L_flip` and `I_flip`, so the 21 seed runs give both rules without saved outputs. The 3 classifiers of R1 differ by 0.01 to 0.02 in L, which is less than the 0.013 binomial error of one 512-trajectory run. More seeds buy more than saved outputs. Do not edit `queue_partB.sh` while it waits. The one addition is in Q15 below: seeds on the 100- and 300-per-class sets, which are the 2 sets where the classifiers disagree.

**Q11 needs no change.** It keeps `--save_out`, because a new dataset needs the 3-classifier check once. Its 4 sets span class windows I have not computed. Read them under flips alone first.

## 7 new batches, 6 to 8 hours, ranked by headline value per hour

All go in a new `queue_partC.sh` that waits for part B. It reuses `fm()` from `queue_partB.sh` unchanged. No code change is needed for any of them.

| ID | Command | Runs | Time | Peak RAM | Strengthens | Breaks |
|---|---|---|---|---|---|---|
| Q12 | `for m in 128 8 512; do for r in 0.9 0.8 0.7 0.6; do M=$m DENSE=17 RATIO=$r ./run_hL.sh 4 0 1 2; done; done` | 36 | 30 min | 0.2 GB | L at the peak is one curve of the class window in half-gaps for all 3 M, and crosses 0.1 at 0.85 to 1.05 | At equal class window, L at the peak differs by more than 0.05 between M = 8 and 512 |
| Q13 | The 8 FashionMNIST sets below, `--predictors none` | 8 | 1 h | 4 GB on the 10-class set, 2 GB else | Under flips alone the limit binds first in the 5 sets below 0.9 half-gaps and in neither set above 1.0 | A set below 0.85 with flips under 0.08 at the peak, or the 10-class set above 0.12 |
| Q14 | `for r in 0.9 0.8; do DENSE=17 RATIO=$r ./run_hL.sh 6 0 1 2; DENSE=17 RATIO=$r ./run_hL.sh 8 0 1 2; done; M=32 DENSE=17 RATIO=0.9 ./run_hL.sh 10 0 1 2` | 15 | 1.5 h | 0.4 GB seen, 1 GB true | L at the peak rises with depth at ratio 0.9 and 0.8, along Q12's curve | L at the peak at 8 levels within 0.01 of 4 levels at both ratios. Then depth does not act through the class window |
| Q15 | `for s in 1 2 3; do` the 8 sets of Q13 with `--seed $s`, plus `fm s2c2_n100_d17_s$s --n_ref 100 --seed $s --predictors none` and the same for 300 | 30 | 2 h | 4 GB | Seed-mean flips at the peak place the 0.1 crossing to 0.1 half-gaps | The 4 seeds of a set straddle 0.1 by more than 0.04 on both sides |
| Q16 | `for l in 6 8 10 12; do M=8 DENSE=17 RATIO=1 ./run_hL.sh $l 0 1 2; done; for l in 6 8; do M=32 DENSE=17 RATIO=1 ./run_hL.sh $l 0 1 2; done` | 18 | 50 min | 0.4 GB seen, 1 GB true | At ratio 1 the L = 0.1 onset stops falling at 1.0 to 1.2 half-gaps, 1.3 times the peak or more | The L = 0.1 onset reaches the peak at 10 or 12 levels |
| Q17 | `M=8 DENSE=17 RATIO=1 ./run_hL.sh 14 0` | 1 | 1 h | 2.5 GB seen, 3.6 GB true | Same as Q16 at 14 levels | Same as Q16 |
| Q18 | `for n in 100 300 1000 3000; do fm all10_n${n}_d17 --classes "$ALL10" --groups none --n_ref $n --predictors none; done` | 4 | 30 min | 2 GB | The 10-class peak stays at 0.64 to 0.88 half-gaps from 100 to 6,000 per class | Peak outside 0.55 to 0.90 at 2 sizes or more |

The FashionMNIST sets of Q13, with the class window I computed from distances (`theory/cw_fmnist.py`):

```zsh
ALL10="T-shirt/top,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
c13() { suf=$1; shift
  fm tops4_d17$suf --classes "T-shirt/top,Pullover,Coat,Shirt" --groups none --predictors none "$@"      # 0.78 h
  fm shirt_pull_d17$suf --classes "Shirt,Pullover" --groups none --predictors none "$@"                  # 0.81 h
  fm pull_coat_d17$suf --classes "Pullover,Coat" --groups none --predictors none "$@"                    # 0.82 h
  fm shirt_coat_d17$suf --classes "Shirt,Coat" --groups none --predictors none "$@"                      # 0.86 h
  fm tops5_d17$suf --classes "T-shirt/top,Pullover,Dress,Coat,Shirt" --groups none --predictors none "$@" # 0.88 h
  fm shirt_tshirt_d17$suf --classes "Shirt,T-shirt/top" --groups none --predictors none "$@"             # 0.95 h
  fm sandal_sneaker_d17$suf --classes "Sandal,Sneaker" --groups none --predictors none "$@"              # 1.03 h
  fm all10_d17$suf --classes "$ALL10" --groups none --predictors none "$@"; }                            # 1.10 h
c13 ""                                          # Q13
for s in 1 2 3; do c13 _s$s --seed $s           # Q15
  for n in 100 300; do fm s2c2_n${n}_d17_s$s --n_ref $n --seed $s --predictors none; done; done
```

Each set trains its classifier on first use, about a minute. The 10-class set has 60,000 images and takes about 18 minutes a run. Start it alone, and check its log's `mem_watch: peak` before its 3 seeds run.

Q12 is first because it costs 30 minutes and fixes the curve every later batch is read against. Q13 is second because it is the only batch that moves the FashionMNIST row. Q14 tests sentence 4 of the claim. Q16 and Q17 answer the depth question at ratio 1. I predict they show saturation, so they rank below Q14. Q18 puts all of FashionMNIST in the table.

I leave R2 out. Q8 is running it at ratio 3. A second R2 at ratio 1 moves no cell.

## The class window in half-gaps predicts each new batch

### Q12: at 4 levels L at the peak crosses 0.1 at a class window of 0.95 half-gaps, at every M

Computed with `theory/ta_tb_hier.py` and `theory/cw_depth.py`. The 512-point rows use 1 seed and 1,024 states.

| Points per class | Ratio | Class window (half-gaps) | Peak (half-gaps) | L at the peak | Cross-class pairs at the onset |
|---|---|---|---|---|---|
| 128 | 0.9 | 1.24 | 0.69 to 0.75 | 0.032 to 0.046 | 0.11 to 0.15 |
| 128 | 0.8 | 1.05 | 0.69 to 0.75 | 0.054 to 0.090 | 0.18 to 0.24 |
| 512 | 0.75 | 1.02 | 0.73 | 0.075 | 0.20 |
| 8 | 0.75 | 0.98 | 0.65 to 0.77 | 0.090 to 0.109 | 0.39 to 0.43 |
| 128 | 0.75 | 0.96 | 0.68 to 0.74 | 0.068 to 0.115 | 0.21 to 0.29 |
| 512 | 0.6 | 0.78 | 0.65 | 0.127 | 0.32 |
| 128 | 0.6 | 0.75 | 0.58 to 0.67 | 0.129 to 0.206 | 0.34 to 0.45 |
| 8 | 0.5 | about 0.7 | 0.47 to 0.61 | 0.19 to 0.20 | 0.65 to 0.69 |

For the cells I did not compute I estimate from the class window: L = 0.03 to 0.05 at 1.2 to 1.3 half-gaps (M = 8 and 512 at ratio 0.9), 0.05 to 0.09 at 1.05, and 0.13 to 0.20 at 0.75 to 0.8 (M = 8 at ratio 0.6). The cross-pair share does not collapse: at a class window near 1.0 it is 0.20 at 512 points and 0.41 at 8, for the same L.

### Q13: flips at the peak are 0.11 to 0.16 in the 5 sets below 0.9 half-gaps

These are estimates. I read them off R1's 11 sets, where flips at the peak run 0.145 at a class window of 0.74 half-gaps, 0.06 to 0.11 at 1.06 to 1.21 and 0.03 to 0.06 at 1.6 to 2.0.

| Set | Classes | Class window (half-gaps), computed | Cross-class nearest neighbours, computed | Flips at the peak, estimated | Limit first under flips |
|---|---|---|---|---|---|
| tops4 | 4 | 0.78 | 0.25 | 0.12 to 0.16 | Yes |
| shirt_pull | 2 | 0.81 | 0.14 | 0.11 to 0.15 | Yes |
| pull_coat | 2 | 0.82 | 0.14 | 0.11 to 0.15 | Yes |
| shirt_coat | 2 | 0.86 | 0.12 | 0.10 to 0.14 | Yes |
| tops5 | 5 | 0.88 | 0.25 | 0.10 to 0.14 | Yes |
| shirt_tshirt | 2 | 0.95 | 0.17 | 0.08 to 0.12 | Open |
| sandal_sneaker | 2 | 1.03 | 0.05 | 0.05 to 0.09 | No |
| all10 | 10 | 1.10 | 0.15 | 0.06 to 0.10 | No |

The peak stays at 0.62 to 0.88 half-gaps in all 8. The 2-class sets carry the sharpest test. They have the class window of tops4 and half its cross-class neighbours. If their flips come out near 0.07, cross pairs govern images and the class window does not. Sandal with Sneaker is the opposite case: a low class window with 5% cross neighbours.

### Q14: at ratio 0.9 depth pulls the class window from 1.24 to 0.97 half-gaps, and my two predictors disagree at 8 levels

| Levels | Points per class | Ratio | Class window (half-gaps), computed | L at the peak, forward-noise model | L at the peak, read off Q12's curve |
|---|---|---|---|---|---|
| 4 | 128 | 0.9 | 1.24 | 0.032 to 0.046 | 0.04 |
| 6 | 128 | 0.9 | 1.09 | 0.056 | 0.06 |
| 8 | 128 | 0.9 | 0.97 | 0.039 | 0.09 |
| 10 | 32 | 0.9 | 0.85 | not computed | 0.12 |
| 4 | 128 | 0.8 | 1.05 | 0.054 to 0.090 | 0.07 |
| 8 | 128 | 0.8 | 0.74 | 0.171 | 0.18 |

The model rows at 6 and 8 levels use 1 seed and 1,024 states, so one standard error is 0.006. At 8 levels and ratio 0.9 the model says 0.04 and the curve says 0.09. I predict 0.04 to 0.09 and I do not know which end. A value near 0.09 means the class window in half-gaps carries depth too, and sentence 3 of the claim needs no depth clause. A value near 0.04 means depth shrinks the class window without adding damage. Then the threshold needs the cross-pair share at depth, and sentence 3 holds for 4 to 6 levels below ratio 1.

### Q16 and Q17: at ratio 1 the class window stops falling near 1.1 half-gaps

In X2 the L = 0.1 onset at ratio 1 is the class window within 10%: 1.38 to 1.83 half-gaps at 4 levels against a window of 1.41 to 1.50, and 1.11 to 1.30 at 8 levels against 1.25 to 1.32. So the fall with depth is the class window's fall. I computed that window at depth from distances.

| Points per class | 4 levels | 8 levels | 10 levels | 12 levels | 14 levels |
|---|---|---|---|---|---|
| 8 | 1.31 to 1.39 | 1.15 | 1.10 to 1.11 | 1.04 | 1.08 |
| 32 | 1.42 | 1.18 | 1.15 | 1.18 | |
| 128 | 1.46 | 1.29 | 1.22 | | |

The window falls by 0.2 half-gaps from 4 to 8 levels and by 0.1 or less after. I predict the L = 0.1 onset at 10 to 14 levels sits at 1.0 to 1.2 half-gaps, 1.3 to 1.6 times the peak, and L at the peak stays at 0.02 to 0.05. This also predicts Q9 and Q10, which are still running: L = 0.1 at 1.05 to 1.25 half-gaps at 10 levels.

## 2 outcomes stop part C

**S3. Images do not follow the class window.** In Q13, under flips alone, 3 or more of the 5 sets below 0.9 half-gaps have flips under 0.08 at the peak. Then I stop before Q15. Sentence 3 of the claim keeps the hierarchies and loses FashionMNIST, and the image rule goes back to the cross-pair share of T5. Q15 then runs only on the sets that sit within 0.03 of the limit.

**S4. Depth alone reaches the limit.** In Q16 or Q17 at ratio 1, the seed-mean L at the peak passes 0.08, or the L = 0.1 onset falls to within 1.1 times the peak. Then I stop and rewrite sentence 4: depth past 8 levels lowers the limit even when every gap is equal.

Q14 does not stop the queue. Either outcome is in the table above, and each has its wording.

## Desk work that needs no machine time

1. **The limit from distances alone.** Every stored JSON holds `windows_pred`, the class window from the window law. Divide it by `scales.h_fine` and test the rule "the limit binds first when the predicted class window is under 1 half-gap" on the 27 hierarchies, the 11 FashionMNIST sets, Q11, Q12 and Q13. If it sorts them, the "limit predicted" cell is filled with no sampler run.
2. **The FashionMNIST predicted cell.** `theory/ta_fmnist.py` stays low under flips alone as well: 0.52 to 0.73 half-gaps against a measured 0.66 to 0.89. I drop it for images. The predicted cell is the fixed 0.77 half-gaps, with the in-run forward-noise peak of 0.59 to 0.87 as its check.
3. **The κ factor.** Q1 put κ = 0.25 at 0.99 of the κ = 0.5 peak, outside my 1.00 to 1.20. T1's factor holds from 0.5 to 1 only. The forward-noise model also missed the ratio, with 1.08, while its absolute peaks were within 0.05. The claim above stays at κ = 0.5.

## Desk files added for part 2

| File | Holds |
|---|---|
| `theory/cw_fmnist.py`, `theory/cw_fmnist.jsonl` | Class window in half-gaps for 10 candidate FashionMNIST sets, from distances |
| `theory/cw_depth.py`, `theory/cw_depth.jsonl` | Class window in half-gaps against depth, ratio and points per class |
| `theory/ta_tb_hier3.log`, `theory/ta_tb_hier4.log` | Forward-noise runs at ratios 0.5 to 0.9, appended to `theory/ta_tb_hier.jsonl` |

Each run stayed under 0.6 GB and 10 minutes.

# Part 3, written 14 December after Q7, Q11 and Q14: one curve, and a FashionMNIST offset of 0.04 with 2 named causes

I read `RESULTS_plan.md` sections X2b, R1, Q7, Q11 and Q14 first. Part 3 keeps everything above and starts after Q18. It has 7 batches, Q19 to Q25, and about 6 hours of runs. No code change is needed. Every command uses `run_hL.sh` or the `fm()` helper of `queue_partB.sh`.

## 2 desk checks on stored files already split the 0.04 offset

I ran both before writing the queue. Neither used the sampler.

**Check 1. One curve fits 30 hierarchy configurations to 0.017.** `theory/p3_curve.py` fits flips at the flips-only peak against the class window c in half-gaps, on every dense-band hierarchy below 2.2 half-gaps:

flips(c) = exp(−1.00 − 1.98 c) − 0.003

It gives 0.089, 0.072, 0.059, 0.048, 0.039, 0.031 and 0.016 at c = 0.7, 0.8, 0.9, 1.0, 1.1, 1.2 and 1.5. The residual standard deviation is 0.017 and the largest miss is 0.072. I fitted it on hierarchies only.

| Family | Sets | Excess over the curve |
|---|---|---|
| MNIST, 3 or 4 digits | 4 | −0.002 to +0.014 |
| FashionMNIST, 2 classes | 5 | +0.009 to +0.020 |
| FashionMNIST, 3 to 10 classes | 10 | +0.013 to +0.074, mean 0.048 |

Within the 10 larger FashionMNIST sets the excess rises with classifier error: +0.013 at accuracy 0.989, +0.03 to +0.05 at 0.90 to 0.97, +0.06 to +0.07 at 0.81 to 0.88. So the offset belongs to sets with 3 or more classes and a weak classifier. The pairs have it at a third of the size.

**Check 2. Half of the offset is the classifier misreading one of two same-class images.** `theory/p3_split.py` reads the 15 saved-output files of Q5 and Q11 at the flips-only peak, seed 0. It splits flips by the true labels of the output's two nearest training images.

| Family | Flips in cross-class pairs | Flips in same-class pairs | Of those, the exact finish misread |
|---|---|---|---|
| MNIST, 4 sets | 0.012 to 0.084 | 0.004 to 0.010 | all |
| FashionMNIST, 11 sets | 0.018 to 0.086 | 0.008 to 0.037, median 0.027 | 0.006 to 0.023 |

A flip in a same-class pair is no class change. The classifier reads the exact finish, which is a training image, as another class. On FashionMNIST that is 0.027 of the 0.04. The rest sits in cross-class pairs that the class window does not see: FashionMNIST keeps 9% to 15% cross-class nearest pairs at class windows of 1.6 to 1.9 half-gaps. From distances alone its cross-class nearest-neighbour share is 0.12 to 0.25 at windows of 0.8 to 1.1, against 0.01 to 0.02 on MNIST.

So I state the gap as two causes, and Part 3 tests each: classifier misreads, about 0.025, and a minority of images that sit inside another class, about 0.015 to 0.03.

## The queue is 7 batches and 6 hours

All run from `rerun/` in a new `queue_partD.sh` that waits for the running queue. It copies `fm()` unchanged. `fm()` adds `--dense 17` and the `fmnist_cond_` tag prefix itself. Times come from `out/queue_hL.log`: 2 to 3 minutes for a 2-class set, 5 for 4 classes, 16 for 60,000 images. The largest `mem_watch` peak so far is 1.65 GB.

| ID | Command | Runs | Time | Peak RAM | Strengthens | Breaks |
|---|---|---|---|---|---|---|
| Q19 | The MNIST block below: 11 new digit sets, seed 0, `--predictors none` | 11 | 55 min | 1.2 GB | Flips at the peak within 0.03 of the curve in 9 of 11 sets, with no offset, and the limit first in none | 4 sets or more off by over 0.03. This is stop rule S5 |
| Q20 | The FashionMNIST block below: 7 new sets, seed 0, `--predictors none --save_out` | 7 | 50 min | 1.7 GB | Flips within 0.03 of curve + offset in 6 of 7, and the limit first in none of the 4 sets above 1.0 half-gaps | The 7- or 8-class set passes 0.1 before the peak |
| Q21 | Seeds 1 and 2 on the 4 large sets of Q20, `--predictors none` | 8 | 80 min | 1.7 GB | With 1,536 trajectories the limit binds first in 0 or 1 of 3 seeds at 1.07 and 1.15 half-gaps | It binds first in 2 of 3 seeds at a class window of 1.1 half-gaps or more. This is stop rule S6 |
| Q22 | Seeds 1 to 3 on the 4 MNIST sets of Q11, `--predictors none` | 12 | 55 min | 1.2 GB | Seed-mean flips within 0.02 of the curve in 4 of 4 sets | A set off by over 0.03 with 2,048 trajectories |
| Q23 | Seed 4 with `--save_out` on the 8 sets of Q13 | 8 | 45 min | 1.7 GB | Same-class flips are 0.02 to 0.04 in the sets of 4, 5 and 10 classes and under 0.015 in the pairs | Same-class flips equal in pairs and larger sets. Then misreads do not explain why pairs sit low |
| Q24 | `for r in 0.9 0.8 0.7 0.6; do DENSE=17 RATIO=$r ./run_hL.sh 4 3 4 5; done; for r in 0.95 0.85 0.65; do DENSE=17 RATIO=$r ./run_hL.sh 4 0 1 2; done` | 21 | 20 min | 0.2 GB | The refit curve moves by under 0.01 anywhere from 0.7 to 1.3 half-gaps | The refit moves the 0.1 crossing by more than 0.1 half-gaps |
| Q25 | `for r in 0.8 0.7; do KAPPA="0.25 0.75" SUF=_k DENSE=17 RATIO=$r ./run_hL.sh 4 0 1 2; done`, then `fm tops3_d17_k --classes "Shirt,Coat,Pullover" --groups none --kappa 0.25 0.75 --predictors none` and `fm all10_d17_k --classes "$ALL10" --groups none --kappa 0.25 0.75 --predictors none` | 8 | 45 min | 1.2 GB | Flips at the peak move by under 0.03 across κ = 0.25 to 1 at a fixed class window | Flips at κ = 0.25 exceed κ = 0.5 by over 0.04. Then the curve is a κ = 0.5 curve |

```zsh
# Q19 and Q22: MNIST. Class name j stands for digit j.
export FMNIST_ROOT=$PWD/data/mnist CLF_PREFIX=mnist_clf_
m() { t=$1; c=$2; shift 2; fm mnist_${t}_d17 --classes "$c" --groups none --predictors none "$@"; }
m 49 "Coat,Ankle boot";  m 35 "Dress,Sandal";  m 38 "Dress,Bag";  m 23 "Pullover,Dress";  m 58 "Sandal,Bag"
m 79 "Sneaker,Ankle boot";  m 17 "Trouser,Sneaker";  m 479 "Coat,Sneaker,Ankle boot"
m 3589 "Dress,Sandal,Bag,Ankle boot";  m 13579 "Trouser,Dress,Sandal,Sneaker,Ankle boot"
m all10 "T-shirt/top,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
for s in 1 2 3; do                                                                         # Q22
  fm mnist_4935_d17_s$s --classes "Coat,Ankle boot,Dress,Sandal" --groups "Coat,Ankle boot|Dress,Sandal" --seed $s --predictors none
  fm mnist_0617_d17_s$s --classes "T-shirt/top,Shirt,Trouser,Sneaker" --groups "T-shirt/top,Shirt|Trouser,Sneaker" --seed $s --predictors none
  fm mnist_2749_d17_s$s --classes "Pullover,Sneaker,Coat,Ankle boot" --groups "Pullover,Sneaker|Coat,Ankle boot" --seed $s --predictors none
  fm mnist_358_d17_s$s --classes "Dress,Sandal,Bag" --groups none --seed $s --predictors none
done
unset FMNIST_ROOT CLF_PREFIX

# Q20, Q21: FashionMNIST sets not run before. Q23: saved outputs for the sets of Q13.
T="T-shirt/top"; ALL10="$T,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
big4() { suf=$1; shift
  fm tops_shoes7_d17$suf --classes "$T,Pullover,Dress,Coat,Shirt,Sneaker,Ankle boot" --groups none --predictors none "$@"
  fm no_trouser_bag8_d17$suf --classes "$T,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Ankle boot" --groups none --predictors none "$@"
  fm shoes_tops6_d17$suf --classes "Sandal,Sneaker,Ankle boot,Pullover,Coat,Shirt" --groups none --predictors none "$@"
  fm tops5_bag_d17$suf --classes "$T,Pullover,Dress,Coat,Shirt,Bag" --groups none --predictors none "$@"; }
big4 "" --save_out                                                                         # Q20
fm tshirt_dress_d17 --classes "$T,Dress" --groups none --predictors none --save_out
fm trouser_dress_d17 --classes "Trouser,Dress" --groups none --predictors none --save_out
fm dress_coat_d17 --classes "Dress,Coat" --groups none --predictors none --save_out
for s in 1 2; do big4 _s$s --seed $s; done                                                 # Q21
c13 _s4 --seed 4 --save_out                                                                # Q23, c13() as in Part 2
```

The script runs Q19, Q22, Q20, Q21, Q23, Q24, Q25, as the block is written. Q22 runs early only because it shares the two MNIST exports. `fm()` skips finished outputs, so the script can be restarted.

Q19 is first because it is the blind test on the family with no offset. Q20 and Q21 are the search for a limit above 1.1 half-gaps, where FashionMNIST's 10 classes already sit at 0.100. Q23 costs 45 minutes and explains the pairs. Q24 and Q25 are cheap and guard the curve itself.

I leave out more depth. Q14 put 14 deeper configurations within −0.034 to +0.023 of the curve, and Q16 and Q17 are still to land. I leave out FashionMNIST seeds on old sets. Q7 and Q15 have them.

## Predictions for 18 new image sets, from the hierarchy curve

I computed each class window from distances with `theory/cw_fmnist.py`. It reads 0.03 to 0.05 above the in-run value on the sets I can compare. The flips column is the curve, plus +0.015 for a FashionMNIST pair and +0.05 for a FashionMNIST set of 3 or more classes. MNIST gets no offset. The two offsets are fitted on the 15 FashionMNIST sets already run. The curve is fitted on hierarchies only.

| Set (Q19, MNIST digits) | Classes | Class window (half-gaps) | Cross-class nearest neighbours | Flips at the peak, predicted | Limit first |
|---|---|---|---|---|---|
| 3, 5, 8, 9 | 4 | 0.83 | 0.024 | 0.068 | No |
| 3, 5 | 2 | 0.84 | 0.014 | 0.067 | No |
| 3, 8 | 2 | 0.85 | 0.010 | 0.065 | No |
| 4, 9 | 2 | 0.86 | 0.017 | 0.064 | No |
| All 10 digits | 10 | 0.88 | 0.023 | 0.061 | No |
| 4, 7, 9 | 3 | 0.92 | 0.017 | 0.056 | No |
| 2, 3 | 2 | 0.92 | 0.004 | 0.056 | No |
| 5, 8 | 2 | 0.95 | 0.006 | 0.053 | No |
| 1, 3, 5, 7, 9 | 5 | 1.00 | 0.022 | 0.048 | No |
| 7, 9 | 2 | 1.04 | 0.016 | 0.044 | No |
| 1, 7 | 2 | 2.15 | 0.004 | 0.002 | No |

| Set (Q20, FashionMNIST) | Classes | Class window (half-gaps) | Cross-class nearest neighbours | Flips at the peak, predicted | Limit first |
|---|---|---|---|---|---|
| 5 tops and Bag | 6 | 0.94 | 0.21 | 0.104 | Open |
| 3 shoes and 3 tops | 6 | 1.03 | 0.18 | 0.095 | Open |
| All but Trouser and Bag | 8 | 1.07 | 0.19 | 0.091 | No |
| 5 tops, Sneaker, Ankle boot | 7 | 1.15 | 0.17 | 0.085 | No |
| T-shirt, Dress | 2 | 1.25 | 0.04 | 0.043 | No |
| Trouser, Dress | 2 | 1.53 | 0.02 | 0.030 | No |
| Dress, Coat | 2 | 1.64 | 0.03 | 0.026 | No |

The predictions are computed from the fitted curve. "Limit first" is my estimate: it needs flips above 0.1 at the peak itself.

Three predictions carry the most weight.

1. **All 10 MNIST digits flip 0.06 at the peak, and all 10 FashionMNIST classes flip 0.10.** The class windows are 0.88 and 1.12 half-gaps. If MNIST's 10 digits land near 0.10, the excess belongs to the number of classes and not to FashionMNIST.
2. **No MNIST set binds the limit first.** The lowest class window I found is 0.83 half-gaps, where the curve gives 0.068. MNIST pairs do not get below 0.8.
3. **The 7- and 8-class FashionMNIST sets stay under 0.1 at the peak, by 0.01 to 0.015.** One 512-trajectory run has a standard error of 0.012, so Q21's 2 extra seeds decide it.

For Q23 I predict same-class flips of 0.005 to 0.015 in the 5 pairs and 0.025 to 0.04 in the sets of 4, 5 and 10 classes. A pair's classifier has one boundary to misread, and accuracy 0.84 to 0.98.

For Q25 I estimate flips at the peak within 0.03 of the κ = 0.5 value at κ = 0.25, 0.75 and 1. The peak moves down with κ in the hierarchies, and L falls with the onset, so flips fall slightly as κ rises.

## 2 outcomes stop Part 3

**S5. The curve does not transfer to new image sets.** In Q19, flips at the peak miss the curve by more than 0.03 in 4 or more of the 11 MNIST sets. Then I stop before Q20. "One curve" becomes a hierarchy statement, and the 4 MNIST sets of Q11 were a lucky draw. Q22 then runs first, to put 2,048 trajectories on those 4.

**S6. The limit binds above 1.1 half-gaps.** In Q20 and Q21, a set with a class window of 1.1 half-gaps or more has flips above 0.1 before the peak in 2 of 3 seeds. Q15's seeds on the 10 classes count as well. Then I stop and reword the limit: on images with 7 or more classes it sits near 1.2 half-gaps, 0.4 above the hierarchies.

Q23, Q24 and Q25 do not stop the queue. Each rewords one clause.

## The claim, with 2 sentences added

> Start smoothing at 0.75 nearest-neighbour half-gaps. Under S-PL at κ = 0.5 the share of new images peaks at 0.58 to 0.83 half-gaps in 44 Gaussian hierarchies, 15 FashionMNIST sets and 4 MNIST sets, and a fixed onset of 0.77 loses at most 0.022 of it. The critical window is the limit and not the target: class flips at the peak follow one curve of the class window in half-gaps, exp(−1.0 − 2.0 c), which gives 3% at 1.2, 6% at 0.9 and 10% only at 0.65 to 0.75. Depth from 4 to 14 levels and 8 to 512 points per class move a set along that curve and not off it. MNIST sits on the curve. FashionMNIST sits 0.04 above it, of which 0.027 is the classifier misreading one of two same-class images, so its limit binds first only in class sets at or below 0.85 half-gaps.

Four numbers in this draft need a check against `RESULTS_plan.md` before use: the 44, the 0.58 to 0.83 range, the 0.022 and the 0.85. I took them from the section headings and my fit. The 0.027 is one seed on 11 sets. Q20 and Q23 add 15 sets to it.

## Desk work beside the runs

1. Rerun `theory/p3_curve.py` after each batch. It reads every `out/hierL*_d32_s?.json` and `out/fmnist_cond_*_d17*.json` and prints each set's excess over the curve.
2. Rerun `theory/p3_split.py` after Q20 and Q23. It reads every `*_d17_outputs.npz`. Give Q23's files the seed-4 JSON: the script takes the JSON beside each npz.
3. Subtract same-class flips from flips on every saved set and refit the excess. If FashionMNIST's corrected excess is under 0.02, the deck can state flips as "class changes between images of different classes" and the offset goes away.
4. The κ = 1 rows are in every stored run. Count limit-first sets at κ = 1 under flips before Q25 lands.

## Desk files added for Part 3

| File | Holds |
|---|---|
| `theory/p3_curve.py`, `theory/p3_curve.log` | The curve fit on hierarchies and each image set's excess |
| `theory/p3_split.py`, `theory/p3_split.log` | Flips split by same-class and cross-class nearest pairs, 15 saved sets |
| `theory/cw_p3_fm.log`, `theory/cw_p3_mn.log` | Class windows from distances for the 7 FashionMNIST and 13 MNIST candidates |

Each desk run stayed under 0.31 GB and 3 minutes.

# Part 4, written 14 December after Part 3: class doubt at 0.75 half-gaps replaces the class window as the predictor

I read `RESULTS_plan.md` sections Q15 to Q24, `theory/p3_split_q23.log` and `theory/p3_curve_q24.log` first. Three of my Part 3 predictions failed: all 10 MNIST digits, no MNIST set binding first, and low misreads in pairs. Part 4 keeps everything above. It starts after `queue_partE.sh`, has 6 batches, Q26 to Q31, and about 6 hours of runs. It needs no edit to existing code. It uses 1 new desk script that I wrote and tested, `theory/train_clf.py`.

## One number from distances puts 35 of 36 image sets within 0.03, against 27 for the class window

The class window is the onset where the source class holds half of the posterior above chance. It says nothing about how the other half is spread. I replaced it by the posterior itself, read at the onset the claim recommends.

**Class doubt q.** Noise 512 training images to r = 0.75 half-gaps. Take the exact posterior over training images. q is the mean share that falls outside the source image's class. It needs distances and labels only. There is no sampler and no classifier in it.

`theory/p4_doubt.py` computes q for the 83 dense-band sets already run. `theory/p4_fit.py` fits flips at the peak, with the measured same-class misreads taken out (0 for hierarchies, 0.005 for MNIST, 0.027 for FashionMNIST), on 39 hierarchies and the 7 MNIST pairs only:

flips at the peak = 0.244 q + misreads

| Family | Sets | Mean residual, class-window curve | Mean residual, 0.244 q | rms, class window | rms, q |
|---|---|---|---|---|---|
| Hierarchies (fitted) | 39 | +0.006 | −0.001 | 0.017 | 0.012 |
| MNIST pairs (fitted) | 7 | −0.009 | +0.004 | 0.014 | 0.011 |
| MNIST, 3 to 5 digits | 7 | +0.005 | −0.001 | 0.013 | 0.014 |
| MNIST, 10 digits | 1 | +0.042 | +0.025 | | |
| FashionMNIST pairs | 8 | −0.011 | −0.006 | 0.012 | 0.013 |
| FashionMNIST, 3 to 5 classes | 11 | +0.021 | +0.005 | 0.028 | 0.019 |
| FashionMNIST, 6 to 10 classes | 9 | +0.029 | +0.004 | 0.032 | 0.013 |

The class-count excess of Q23 is gone: +0.029 becomes +0.004 for 6 to 10 classes. Over the 36 image sets outside the fit, q lands within 0.03 in 35 and within 0.02 in 27. The class window lands within 0.03 in 27 and within 0.02 in 20. The rank correlation with flips over the 43 image sets is 0.87 for q and −0.58 for the class window. The two-nearest cross-pair share does worse than q, at 0.82.

This is not yet a blind test. I chose q after seeing the many-class sets, though I did not fit on them. Four sets still miss by 0.02 or more: Shirt, Coat, Pullover (+0.046), all 10 MNIST digits (+0.025), 4 tops (+0.022) and 3 shoes with 3 tops (+0.022). And 0.244 q overshoots the two hierarchies with q above 0.5 by 0.04, where the peak itself drops to 0.58 half-gaps. Part 4 tests q on sets chosen so that the three rival predictors disagree.

In this form the limit reads: flips pass 10% at the peak when q exceeds 0.41 with an exact classifier, 0.39 on MNIST and 0.30 on FashionMNIST.

## The queue is 6 batches and 6 hours

All run from `rerun/` in a new `queue_partF.sh` that waits for part E. It copies `fm()` unchanged. Times come from `out/queue_hL.log`: 3 minutes for a pair, 5 for 4 classes, 8 to 11 for 6 to 8 classes, 14 to 16 for 60,000 images. The largest `mem_watch` peak so far is 1.65 GB, and all 10 digits took 1.55 GB.

| ID | Command | Runs | Time | Peak RAM | Strengthens | Breaks |
|---|---|---|---|---|---|---|
| Q26 | The FashionMNIST block below: 9 new sets, seed 0, `--predictors none --save_out` | 9 | 60 min | 1.7 GB | Flips within 0.03 of 0.244 q + 0.027 in 8 of 9 sets, and the 4 easy many-class sets at 0.04 to 0.08 | The 4 easy many-class sets all land 0.02 or more above the q line. This is stop rule S7 |
| Q27 | Seeds 1 and 2 on the 4 easy many-class sets of Q26, `--predictors none` | 8 | 80 min | 1.7 GB | Seed means within 0.02 of the q line in 3 of 4 | Seed means nearer to the class-count line than to the q line in 3 of 4 |
| Q28 | The MNIST block below: 10 new digit sets, seed 0, `--predictors none --save_out` | 10 | 75 min | 1.6 GB | Flips within 0.03 of 0.244 q + 0.005 in 9 of 10, and the limit first only where q is above 0.37 | 3 sets or more off by over 0.03 |
| Q29 | Seeds 1 and 2 on the 6-, 7- and 8-digit sets and on digits 1, 3, 5, 7, 9, `--predictors none` | 8 | 70 min | 1.6 GB | Seed means of the 6- to 8-digit sets at 0.08 to 0.10, above the class-window value of 0.071 to 0.074 | Seed means at or below 0.075 in all 3 |
| Q30 | `for r in 1 0.9 0.8 0.7 0.6; do DENSE=17 RATIO=$r ./run_hL.sh 3 0 1 2; done; M=32 DENSE=17 RATIO=0.7 ./run_hL.sh 6 0 1 2; M=32 DENSE=17 RATIO=0.8 ./run_hL.sh 8 0 1 2; M=8 DENSE=17 RATIO=0.9 ./run_hL.sh 8 0 1 2; M=512 DENSE=17 RATIO=0.9 ./run_hL.sh 6 0 1 2` | 27 | 25 min | 0.4 GB | With 4 classes flips stay on the 8-class curve within 0.02, with no classifier in the loop | Flips with 4 classes 0.03 below 8 classes at equal class window. Then class count acts in hierarchies too |
| Q31 | The classifier block below: 4 longer-trained classifiers, then 4 reruns of seed 0 with `CLF_PREFIX=fmnist_clfL_ --save_out` | 4 + 4 | 35 + 30 min | 0.3 GB, then 1.6 GB | Same-class flips fall from 0.027 to under 0.015, and cross-pair flips move by under 0.01 | Same-class flips stay above 0.02. This is stop rule S8 |

```zsh
T="T-shirt/top"; ALL10="$T,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
f() { t=$1; c=$2; shift 2; fm ${t}_d17 --classes "$c" --groups none --predictors none "$@"; }
easy4() { suf=$1; shift                                                       # many classes, few confusable ones
  f no_shirt9$suf "$T,Trouser,Pullover,Dress,Coat,Sandal,Sneaker,Bag,Ankle boot" "$@"
  f no_shirt_pull8$suf "$T,Trouser,Dress,Coat,Sandal,Sneaker,Bag,Ankle boot" "$@"
  f easy6$suf "$T,Trouser,Coat,Sandal,Bag,Ankle boot" "$@"
  f easy5$suf "Trouser,Pullover,Sandal,Bag,Ankle boot" "$@"; }
```

`f` puts the tag before `_d17`, so a seed suffix must go after it. Write the seed runs with `fm` directly:

```zsh
# Q26
f no_shirt9 "$T,Trouser,Pullover,Dress,Coat,Sandal,Sneaker,Bag,Ankle boot" --save_out
f no_shirt_pull8 "$T,Trouser,Dress,Coat,Sandal,Sneaker,Bag,Ankle boot" --save_out
f easy6 "$T,Trouser,Coat,Sandal,Bag,Ankle boot" --save_out
f easy5 "Trouser,Pullover,Sandal,Bag,Ankle boot" --save_out
f knit_dress4 "Pullover,Coat,Shirt,Dress" --save_out
f tshirt_shirt_dress "$T,Shirt,Dress" --save_out
f shoes_bag4 "Sandal,Sneaker,Bag,Ankle boot" --save_out
f legs_tops4 "Dress,Coat,$T,Trouser" --save_out
f trouser_bag "Trouser,Bag" --save_out
# Q27
for s in 1 2; do
  fm no_shirt9_d17_s$s --classes "$T,Trouser,Pullover,Dress,Coat,Sandal,Sneaker,Bag,Ankle boot" --groups none --predictors none --seed $s
  fm no_shirt_pull8_d17_s$s --classes "$T,Trouser,Dress,Coat,Sandal,Sneaker,Bag,Ankle boot" --groups none --predictors none --seed $s
  fm easy6_d17_s$s --classes "$T,Trouser,Coat,Sandal,Bag,Ankle boot" --groups none --predictors none --seed $s
  fm easy5_d17_s$s --classes "Trouser,Pullover,Sandal,Bag,Ankle boot" --groups none --predictors none --seed $s
done
# Q28 and Q29: MNIST. Class name j stands for digit j.
export FMNIST_ROOT=$PWD/data/mnist CLF_PREFIX=mnist_clf_
D6="Dress,Coat,Sandal,Sneaker,Bag,Ankle boot"; D7="Pullover,$D6"; D8="Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
f mnist_345789 "$D6" --save_out;  f mnist_2345789 "$D7" --save_out;  f mnist_23456789 "$D8" --save_out
f mnist_35789 "Dress,Sandal,Sneaker,Bag,Ankle boot" --save_out
f mnist_02468 "$T,Pullover,Coat,Shirt,Bag" --save_out
f mnist_0123456 "$T,Trouser,Pullover,Dress,Coat,Sandal,Shirt" --save_out
f mnist_012367 "$T,Trouser,Pullover,Dress,Shirt,Sneaker" --save_out
f mnist_01267 "$T,Trouser,Pullover,Shirt,Sneaker" --save_out
f mnist_016 "$T,Trouser,Shirt" --save_out
f mnist_all10_n1000 "$ALL10" --n_ref 1000 --save_out
for s in 1 2; do
  fm mnist_345789_d17_s$s --classes "$D6" --groups none --predictors none --seed $s
  fm mnist_2345789_d17_s$s --classes "$D7" --groups none --predictors none --seed $s
  fm mnist_23456789_d17_s$s --classes "$D8" --groups none --predictors none --seed $s
  fm mnist_13579_d17_s$s --classes "Trouser,Dress,Sandal,Sneaker,Ankle boot" --groups none --predictors none --seed $s
done
unset FMNIST_ROOT CLF_PREFIX
# Q30: the run_hL.sh line of the table.
# Q31: longer-trained classifiers, then the same seed-0 samples scored by them.
EPOCHS=15 CLF_PREFIX=fmnist_clfL_ ./mem_watch.sh 9.5 out/train_clfL.log .venv/bin/python theory/train_clf.py \
  "Sneaker,Sandal,Shirt,Coat" "Shirt,Coat,Pullover" "$T,Pullover,Coat,Shirt" "$ALL10" || exit 1
export CLF_PREFIX=fmnist_clfL_
fm s2c2_full_d17_cL --predictors none --save_out
fm tops3_d17_cL --classes "Shirt,Coat,Pullover" --groups none --predictors none --save_out
fm tops4_d17_cL --classes "$T,Pullover,Coat,Shirt" --groups none --predictors none --save_out
fm all10_d17_cL --classes "$ALL10" --groups none --predictors none --save_out
unset CLF_PREFIX
```

Drop the unused `easy4()` when you copy the block. The `mnist_all10_n1000` tag carries `--n_ref 1000`, so its seed-0 subset is 1,000 images per digit.

**Q31 needs no edit to existing code.** `fmnist_cond.py` reads its classifier from `out/$CLF_PREFIX<class names>.pt` and trains one only when that file is missing. `theory/train_clf.py` writes that file under the new prefix `fmnist_clfL_`. It uses the same split, optimiser and batch size, with 15 epochs instead of 3. It refuses the two existing prefixes. I tested it for 1 epoch on Shirt and Coat: 13 seconds an epoch on 10,800 images, 0.27 GB. The 4 sets take about 35 minutes together. It is a CPU job under 1 GB, but put it in the queue so it does not share the 2 threads with a run. The sampler does not see the classifier, so each `_cL` run draws the same 512 outputs as its seed-0 run and only the scoring changes. Check `out/train_clfL.log` first: if training accuracy is under 0.97 on Shirt, Coat, Pullover, 15 epochs did not fit the training images and Q31 cannot test misreads.

Q26 and Q27 come first because they are the only batch where the three predictors disagree by more than one seed's noise. Q28 and Q29 answer the MNIST many-digit question and carry the MNIST failures of Part 3. Q30 costs 25 minutes and has no classifier. Q31 is last: it explains the 0.027 and moves no prediction.

I leave out seeds on all 10 MNIST digits, since `queue_partE.sh` runs them. I leave out a second cross-pair split script. `theory/p3_split.py` reads every new `--save_out` file as it is.

## Predictions for 19 new image sets, with the 3 rivals side by side

All class windows and q values are computed from distances with `theory/p4_cand.py`. "Class window" is the Q24 curve plus misreads. "Class count" adds Q23's cross-pair excess for the set's class count: −0.006, +0.012, +0.020 or +0.030. "Class doubt" is 0.244 q plus misreads. My prediction is the last column.

| Set (Q26, FashionMNIST) | Classes | Class window (half-gaps) | q | Flips: class window | Flips: class count | Flips: class doubt | Limit first |
|---|---|---|---|---|---|---|---|
| All but Shirt | 9 | 1.20 | 0.207 | 0.057 | 0.087 | 0.078 | No |
| All but Shirt and Pullover | 8 | 1.40 | 0.154 | 0.046 | 0.076 | 0.065 | No |
| T-shirt, Trouser, Coat, Sandal, Bag, Ankle boot | 6 | 1.52 | 0.091 | 0.041 | 0.071 | 0.049 | No |
| Trouser, Pullover, Sandal, Bag, Ankle boot | 5 | 1.71 | 0.062 | 0.036 | 0.056 | 0.042 | No |
| Pullover, Coat, Shirt, Dress | 4 | 0.79 | 0.346 | 0.099 | 0.119 | 0.111 | Yes |
| T-shirt, Shirt, Dress | 3 | 1.01 | 0.219 | 0.072 | 0.084 | 0.080 | No |
| Sandal, Sneaker, Bag, Ankle boot | 4 | 1.28 | 0.174 | 0.052 | 0.072 | 0.069 | No |
| Dress, Coat, T-shirt, Trouser | 4 | 1.41 | 0.111 | 0.046 | 0.066 | 0.054 | No |
| Trouser, Bag | 2 | 2.91 | 0.005 | 0.025 | 0.019 | 0.028 | No |

| Set (Q28, MNIST digits) | Digits | Class window (half-gaps) | q | Flips: class window | Flips: class doubt | Limit first |
|---|---|---|---|---|---|---|
| All 10, 1,000 per digit | 10 | 0.79 | 0.406 | 0.077 | 0.104 | Yes |
| 2 to 9 | 8 | 0.81 | 0.371 | 0.074 | 0.096 | Open |
| 2, 3, 4, 5, 7, 8, 9 | 7 | 0.82 | 0.357 | 0.073 | 0.092 | Open |
| 3, 4, 5, 7, 8, 9 | 6 | 0.83 | 0.342 | 0.071 | 0.088 | No |
| 3, 5, 7, 8, 9 | 5 | 0.84 | 0.318 | 0.070 | 0.083 | No |
| 0 to 6 | 7 | 0.94 | 0.250 | 0.058 | 0.066 | No |
| 0, 2, 4, 6, 8 | 5 | 0.92 | 0.245 | 0.060 | 0.065 | No |
| 0, 1, 2, 3, 6, 7 | 6 | 1.08 | 0.174 | 0.044 | 0.047 | No |
| 0, 1, 2, 6, 7 | 5 | 1.18 | 0.109 | 0.036 | 0.032 | No |
| 0, 1, 6 | 3 | 1.66 | 0.029 | 0.015 | 0.012 | No |

Four predictions carry the weight.

1. **Nine FashionMNIST classes without Shirt flip 0.078, and 6 easy classes flip 0.049.** The class-count line says 0.087 and 0.071. The class window says 0.057 and 0.041. One run has a standard error of 0.010 to 0.012, so Q27's seeds decide between lines 0.02 apart.
2. **Dropping Shirt takes the 10-class set from 0.090 to 0.078, and dropping Pullover too takes it to 0.065.** Class count falls by 2 and flips by a quarter. If flips stay at 0.09, class count governs and q does not.
3. **Six to 8 MNIST digits flip 0.088 to 0.096.** All 10 digits measured 0.111 against 0.091 from q, so I expect these to land 0.00 to 0.02 above the q line as well. The class window says 0.071 to 0.074 for all three. Q23's class-count excess of +0.030 would put them at 0.10, so on MNIST class doubt and class count agree and only the class window stands apart.
4. **Pullover, Coat, Shirt, Dress binds the limit first, and no other new FashionMNIST set does.** Its q is 0.346, above the 0.30 line.

For Q30 the predictors nearly agree, so I predict the outcome and not a winner. `theory/p4_hier_q.py` gives these, as 3-seed means.

| Levels | Classes | Points per class | Ratio | Class window (half-gaps) | q | Flips: class window | Flips: class doubt |
|---|---|---|---|---|---|---|---|
| 3 | 4 | 128 | 1 | 1.40 | 0.087 | 0.019 | 0.021 |
| 3 | 4 | 128 | 0.9 | 1.23 | 0.129 | 0.028 | 0.031 |
| 3 | 4 | 128 | 0.8 | 1.07 | 0.186 | 0.040 | 0.045 |
| 3 | 4 | 128 | 0.7 | 0.93 | 0.254 | 0.054 | 0.062 |
| 3 | 4 | 128 | 0.6 | 0.81 | 0.332 | 0.069 | 0.081 |
| 6 | 32 | 512 | 0.9 | 1.17 | 0.147 | 0.032 | 0.036 |
| 8 | 128 | 8 | 0.9 | 0.89 | 0.294 | 0.059 | 0.072 |
| 8 | 128 | 32 | 0.8 | 0.74 | 0.512 | 0.080 | 0.125 |
| 6 | 32 | 32 | 0.7 | 0.71 | 0.536 | 0.085 | 0.131 |

Four classes sit on the 8-class curve within 0.02. In the last two rows the predictors differ by 0.045. There I predict the class window wins, at 0.08 to 0.10, because Q14's 8-level run at ratio 0.8 already sat at 0.081 with q = 0.50. So the class-doubt line is linear only up to q of about 0.4, and it bends above. Q30 measures the bend with no classifier.

For Q31 I estimate training accuracy above 0.98 after 15 epochs and held-out accuracy 0.01 to 0.02 above the 3-epoch value. Same-class flips fall to 0.008 to 0.015, because 60% to 85% of them are a misread training image. Cross-pair flips move by under 0.01. Flips at the peak fall by 0.012 to 0.02 in all 4 sets, and all 10 classes go from 0.100 to about 0.085.

## 2 outcomes stop Part 4

**S7. Class doubt fails where it differs from class count.** In Q26, the 4 easy many-class sets all land 0.02 or more above the class-doubt column. Then I stop before Q27 and drop q as the predictor. The claim keeps the class window with a class-count correction, stated as measured and not explained. Q28 and Q29 then run next, as they test the same thing on MNIST.

**S8. The misreads are not misreads.** In Q31 the longer-trained classifiers reach training accuracy above 0.97 and same-class flips stay above 0.02. Then those flips are images that sit on a class boundary, and no classifier removes them. The 0.027 goes back into the damage count, and the FashionMNIST limit stays at q = 0.30.

Q28, Q29 and Q30 do not stop the queue. Q29 breaks the MNIST half of the claim if all three many-digit sets sit at or below 0.075.

## The claim, with sentence 3 rewritten around class doubt

> Start smoothing at 0.75 nearest-neighbour half-gaps. Under S-PL at κ = 0.5 the share of new images peaks at 0.57 to 0.86 half-gaps in 40 Gaussian hierarchies, 28 FashionMNIST sets and 15 MNIST sets, and a fixed onset of 0.77 loses at most 0.03 of it. The critical window is the limit and not the target: class flips at that onset are a quarter of the class doubt there, the posterior share outside the source's class, which needs distances and labels only. That puts 35 of 36 image sets within 0.03, where the class window puts 27, and it accounts for the extra flips of sets with 6 to 10 classes. Flips pass 10% once class doubt passes 0.4, or 0.3 on FashionMNIST, where the classifier adds 0.027 by misreading one of two same-class images.

Check five numbers against `RESULTS_plan.md` before use: the three set counts, the peak range and the 0.03. I took the counts from `theory/p4_doubt.jsonl`. The sentence on 35 of 36 is not blind until Q26 to Q29 land. If S7 fires, sentence 3 goes back to Part 3's curve, with "plus 0.01 to 0.03 for 3 to 10 classes" added.

## Desk work beside the runs

1. Rerun `theory/p4_doubt.py`, then `theory/p4_fit.py`, after each batch. The first takes 3 minutes and 0.5 GB and recomputes q for every stored set. `ROWS=1` on the second prints each image set's residual under every predictor.
2. Rerun `theory/p3_split.py` after Q26, Q28 and Q31. For Q31 compare each `_cL` line with its seed-0 line: the cross-pair share must be identical, since the samples are.
3. Refit 0.244 with the measured misreads of each set in place of the family means, once Q26 and Q28 have saved outputs for 49 sets.
4. Read q at the measured peak onset in place of 0.75 half-gaps, with `R0H`. If the fit improves for the hierarchies with q above 0.5, the bend in Q30 is the peak moving down and not a failure of q.

## Desk files added for Part 4

| File | Holds |
|---|---|
| `theory/p4_doubt.py`, `theory/p4_doubt.jsonl`, `theory/p4_doubt.log` | Class doubt, class collision and cross-pair share at 0.75 half-gaps for 83 stored sets |
| `theory/p4_fit.py` | The fits and residuals by family |
| `theory/p4_cand.py`, `theory/p4_cand.jsonl` | Half-gap, class window and q for the 22 candidate image sets |
| `theory/p4_hier_q.py`, `theory/p4_hier_q.log` | Class window and q for 13 hierarchy configurations, 3 seeds each |
| `theory/train_clf.py` | The longer-trained classifier for Q31, tested for 1 epoch |

Each desk run stayed under 0.52 GB and 4 minutes.

# Part 5, written 14 December after Q30: the target moves to flips at a fixed onset, and the 10% onset is read from the q curve

I read `RESULTS_plan.md` sections Q25 to Q30 and the coordinator's Q30 note first. Two more of my predictions failed. Trouser, Bag flipped 0.002 against 0.028. In Q30 the class window did not win the two crowded rows: they flipped 0.101 and 0.116, nearer the class-doubt line. Q31 had not landed when I wrote this. Part 5 keeps everything above. It has 5 batches, Q32 to Q36, and 4.4 hours of runs. It needs no edit to existing code. It uses 2 new desk scripts, `theory/p5_qcurve.py` and `theory/p5_fit.py`, both run and tested.

## My three answers, each from the desk

`theory/p5_qcurve.py` computes the class-doubt curve q(r) at 24 onsets from 0.3 to 2 half-gaps for all 111 stored sets: 49 hierarchies, 37 FashionMNIST sets, 25 MNIST sets. It stores the measured flips on the same grid. `theory/p5_fit.py` does the fits. Its log is `theory/p5_fit.log`.

**(a) The target is flips at a fixed onset. One slope fits all three families at 0.6 half-gaps, and not at 0.77.**

Flips at onset r are s(r) × q(r) plus misreads. I fit s(r) on the 49 hierarchies only, through zero, and test it blind on images with misreads of 0.027 and 0.005.

| Onset (half-gaps) | Hierarchy slope s | Hierarchy residual sd | FashionMNIST: mean residual, within 0.03 of 37 | MNIST: mean residual, within 0.03 of 25 |
|---|---|---|---|---|
| 0.50 | 0.575 | 0.006 | −0.014, 35 | −0.001, 24 |
| 0.60 | 0.390 | 0.006 | −0.009, 37 | +0.005, 24 |
| 0.65 | 0.345 | 0.007 | −0.006, 36 | +0.009, 22 |
| 0.70 | 0.311 | 0.008 | −0.003, 36 | +0.014, 22 |
| 0.77 | 0.278 | 0.010 | +0.002, 35 | +0.023, 17 |
| 0.92 | 0.242 | 0.015 | +0.017, 26 | +0.042, 10 |
| 1.00 | 0.230 | 0.018 | +0.026, 24 | +0.052, 6 |

Four facts follow.

1. The fixed-onset fit is tighter than the peak fit. The hierarchy sd is 0.006 to 0.010 at a fixed onset and 0.012 at the peak.
2. The slope falls with the onset, from 0.575 at 0.5 half-gaps to 0.230 at 1. So flips are not one function of q. A pooled line over onsets has sd 0.020. A shifted onset, a power law, the local steepness of q and the class collision do no better. I tried all four.
3. At 0.6 half-gaps one slope, 0.390, fits 37 of 37 FashionMNIST sets and 24 of 25 MNIST sets within 0.03.
4. The family gap opens above 0.65 half-gaps. At 0.77 MNIST sits 0.023 above the hierarchy line, with its own slope of 0.373 against 0.278. FashionMNIST has 0.311.

The coordinator's 0.319 pairs flips at 0.77 with q at 0.75. My 0.278 pairs both at 0.77. They are the same line.

κ = 1 lowers flips at 0.77 half-gaps by 0.010 to 0.013 in all three families. The slope goes from 0.278 to 0.224 on hierarchies.

q carries draw noise. With 512 noised points its sd is 0.012 at q = 0.08. The q of `theory/p4_cand.py` and of `theory/p4_doubt.py` differ by up to 0.023 on the same set for that reason. That is 0.007 in flips.

**(b) The q curve predicts the side of the 10% onset in 37 of 37 FashionMNIST sets, and in 18 of 25 MNIST sets.**

The predicted 10% onset is the first r where s(r) × q(r) + misreads reaches 0.1. I call this line H.

| Family | Sets | Measured 10% onset below 0.77 | Side predicted right | Predicted minus measured, where measured is 0.9 or less | Within 0.1 half-gaps |
|---|---|---|---|---|---|
| Hierarchies (fitted) | 49 | 12 | 47 | +0.003 | 16 of 16 |
| FashionMNIST (blind) | 37 | 13 | 37 | +0.064 | 13 of 19 |
| MNIST (blind) | 25 | 12 | 18 | +0.147 | 5 of 15 |

The 7 MNIST misses are sets that reach 10% at 0.65 to 0.77 half-gaps. Their flips at 0.77 are 0.101 to 0.118. So the misses are mild.

The start rule is: start at 0.77 half-gaps, or at the predicted 10% onset if that comes first. I compare 4 versions on the stored sets. Rule C uses MNIST's own slope for every family.

| Rule | Hierarchies: flips over 0.12, max flips, max loss of I | FashionMNIST | MNIST |
|---|---|---|---|
| Fixed 0.77 | 7 of 49, 0.192, 0.022 | 10 of 37, 0.168, 0.026 | 5 of 25, 0.198, 0.043 |
| Fixed 0.60 | 1, 0.173, 0.035 | 2, 0.129, 0.065 | 1, 0.137, 0.063 |
| H, hierarchy slope | 1, 0.124, 0.032 | 2, 0.124, 0.042 | 4, 0.156, 0.043 |
| C, MNIST slope | 1, 0.128, 0.028 | 0, 0.109, 0.039 | 2, 0.135, 0.043 |

Rule H needs distances and labels only. It takes the sets over 12% from 22 of 111 to 7. Its median loss of I is 0.002 to 0.010. Rule C is safer and costs the same, but its slope was fitted on MNIST, so only new sets can test it.

**(c) Yes. MNIST's shallow slope at the peak is the peak moving down.**

| Family | Peak onset against q(0.77) | Correlation | Slope of flips at the peak on q(0.75) | Slope on q at the measured peak |
|---|---|---|---|---|
| Hierarchies | 0.77 − 0.28 q | −0.71 | 0.223 | 0.301 |
| FashionMNIST | 0.82 − 0.37 q | −0.56 | 0.261 | 0.285 |
| MNIST | 0.81 − 0.61 q | −0.87 | 0.219 | 0.373 |

On MNIST the peak falls twice as fast with q. All 10 digits at 1,000 per digit peak at 0.47 half-gaps. Read at the measured peak, MNIST has the steepest slope of the three, as it has at every fixed onset above 0.65. So the peak hides the MNIST gap and the fixed onset shows it.

## The queue is 5 batches and 4.4 hours

All run from `rerun/` in a new `queue_partG.sh` that waits for part F. It copies `fm()` and `f()` unchanged. Each batch is independent and skips finished outputs, so a sleep costs one run. The largest run is 9 classes with 54,000 images, at 13 minutes and 1.6 GB.

| ID | Command | Runs | Time | Peak RAM | Strengthens | Breaks |
|---|---|---|---|---|---|---|
| Q32 | The FashionMNIST block: 9 new sets, seed 0, `--predictors none --save_out` | 9 | 57 min | 1.6 GB | Line H within 0.03 at 0.6 half-gaps in 8 of 9 and at 0.77 in 7 of 9. Side of the 10% onset right in 8 of 9 | Within 0.03 at 0.6 half-gaps in 5 or fewer. This is stop rule S9 |
| Q33 | The MNIST block: 9 new digit sets, seed 0, `--predictors none --save_out` | 9 | 54 min | 1.6 GB | At 0.6 half-gaps line H within 0.03 in 8 of 9. At 0.77 MNIST's own line O within 0.03 in 7 of 9, mean residual inside ±0.015 | Line O within 0.03 at 0.77 in 5 or fewer, or mean residual beyond ±0.02. This is stop rule S10 |
| Q34 | The dimension block: 4 levels, 128 points per class, ratios 0.7, 0.8, 1 in 8, 16 and 64 dimensions, seeds 0 and 1 | 18 | 25 min | 0.4 GB | Flips at 0.77 within 0.02 of 0.278 q in 8 of 9 configurations. The slope does not depend on dimension | In 8 dimensions the 3 configurations sit 0.02 or more off the line on the same side. Then the family gap is geometry |
| Q35 | Seeds 1 and 2 on the 3 most crowded sets of Q32 and of Q33, `--predictors none` | 12 | 80 min | 1.3 GB | Seed means within 0.02 of the line at 0.6 half-gaps in 5 of 6. Measured 10% onset within 0.1 half-gaps of line H on FashionMNIST and of line O on MNIST in 5 of 6 | Seed means off by over 0.03 at 0.6 half-gaps in 3 of 6 |
| Q36 | Optional, a third image family: 6 KMNIST sets, seed 0. Needs the user's yes for a 21 MB download | 6 | 45 min | 1.6 GB | Line H within 0.03 at 0.6 half-gaps in 5 of 6. Side of the 10% onset right in 5 of 6 | Within 0.03 at 0.6 half-gaps in 3 or fewer. Then one slope at 0.6 is a two-family accident |

```zsh
T="T-shirt/top"; ALL10="$T,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
f() { t=$1; c=$2; shift 2; fm ${t}_d17 --classes "$c" --groups none --predictors none "$@"; }
# Q32
f pull_shirt_tshirt "Pullover,Shirt,$T" --save_out
f tops4_bag_boot6 "$T,Pullover,Coat,Shirt,Bag,Ankle boot" --save_out
f no_trouser_sandal8 "$T,Pullover,Dress,Coat,Shirt,Sneaker,Bag,Ankle boot" --save_out
f no_tshirt9 "Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot" --save_out
f coat_shirt_dress "Coat,Shirt,Dress" --save_out
f shoes_knits5 "Sandal,Sneaker,Ankle boot,Pullover,Coat" --save_out
f tshirt_dress_coat "$T,Dress,Coat" --save_out
f sneaker_boot "Sneaker,Ankle boot" --save_out
f tops3_n1000 "Shirt,Coat,Pullover" --n_ref 1000 --save_out
# Q33: MNIST. Class name j stands for digit j.
( export FMNIST_ROOT=$PWD/data/mnist CLF_PREFIX=mnist_clf_
  f mnist_2358 "Pullover,Dress,Sandal,Bag" --save_out
  f mnist_34589 "Dress,Coat,Sandal,Bag,Ankle boot" --save_out
  f mnist_012345678 "$T,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag" --save_out
  f mnist_238 "Pullover,Dress,Bag" --save_out
  f mnist_1234567 "Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker" --save_out
  f mnist_4569 "Coat,Sandal,Shirt,Ankle boot" --save_out
  f mnist_1479 "Trouser,Coat,Sneaker,Ankle boot" --save_out
  f mnist_45 "Coat,Sandal" --save_out
  f mnist_all10_n300 "$ALL10" --n_ref 300 --save_out )
# Q34: hierarchies in other dimensions. run_hL.sh has no dimension switch, so this helper calls the same script with --d.
hd() { local d=$1 r=$2 s=$3; local tag=hierL4_b2M128_ratio${r}_d${d}_s$s; [ -f out/$tag.json ] && return 0
  echo "=== $tag start $(date)" >> out/queue_hL.log
  ./mem_watch.sh 9.5 out/$tag.log .venv/bin/python hierL_cond.py --levels 4 --M 128 --ratio $r --d $d --seed $s --fp64 \
    --predictors events --dense 17 --n 512 --kappa 0.5 1 --tag $tag
  echo "=== $tag exit $? $(date)" >> out/queue_hL.log; }
for d in 8 16 64; do for r in 0.7 0.8 1; do for s in 0 1; do hd $d $r $s; done; done; done
# Q35
for s in 1 2; do
  fm pull_shirt_tshirt_d17_s$s --classes "Pullover,Shirt,$T" --groups none --predictors none --seed $s
  fm tops4_bag_boot6_d17_s$s --classes "$T,Pullover,Coat,Shirt,Bag,Ankle boot" --groups none --predictors none --seed $s
  fm no_trouser_sandal8_d17_s$s --classes "$T,Pullover,Dress,Coat,Shirt,Sneaker,Bag,Ankle boot" --groups none --predictors none --seed $s
done
( export FMNIST_ROOT=$PWD/data/mnist CLF_PREFIX=mnist_clf_
  for s in 1 2; do
    fm mnist_2358_d17_s$s --classes "Pullover,Dress,Sandal,Bag" --groups none --predictors none --seed $s
    fm mnist_34589_d17_s$s --classes "Dress,Coat,Sandal,Bag,Ankle boot" --groups none --predictors none --seed $s
    fm mnist_238_d17_s$s --classes "Pullover,Dress,Bag" --groups none --predictors none --seed $s
  done )
# Q36, only after the user's yes and with the 4 files in data/kmnist
if [ -f data/kmnist/train-images-idx3-ubyte.gz ]; then ( export FMNIST_ROOT=$PWD/data/kmnist CLF_PREFIX=kmnist_clf_
  f kmnist_01 "$T,Trouser" --save_out;  f kmnist_234 "Pullover,Dress,Coat" --save_out
  f kmnist_56789 "Sandal,Shirt,Sneaker,Bag,Ankle boot" --save_out
  f kmnist_012345 "$T,Trouser,Pullover,Dress,Coat,Sandal" --save_out
  f kmnist_all10_n1000 "$ALL10" --n_ref 1000 --save_out;  f kmnist_all10 "$ALL10" --save_out ); fi
```

Four notes on the block.

- **Q34 is untested in other dimensions.** `hierL_cond.py` has had `--d` from the start, and every stored run used 32. The first `hd` run is the test. It takes under a minute. The guard of `run_hL.sh` is not in `hd`, so the queue must stay the only heavy job.
- **Q36 needs the user's yes.** KMNIST ships the same 4 file names as MNIST. Put them in `data/kmnist` by hand. If the folder is empty, `data.py` downloads FashionMNIST into it and the runs repeat FashionMNIST under a wrong name. The `if` line guards against that. `fmnist_cond.py` trains each KMNIST classifier itself under the new prefix.
- **Q36 predictions must exist before its runs.** Run `CAND="kmnist_01=T-shirt/top,Trouser;..." FMNIST_ROOT=$PWD/data/kmnist ./mem_watch.sh 1 theory/p5_cand_km.log .venv/bin/python theory/p5_qcurve.py`, then `MIS_NEW=0.01 .venv/bin/python theory/p5_fit.py`. Section F of the output is the prediction. Copy it into `RESULTS_plan.md` before the first run.
- **The KMNIST check needs 3 small additions to my desk scripts.** `p5_qcurve.py` sorts image sets into `mnist` and `fmnist` by tag. A `kmnist` branch there, a `kmnist` entry in `MIS` of `p5_fit.py`, and a data root are 3 lines. I left them out because the files are not on disk.

Q32 and Q33 come first. They are the blind test of both the line and the rule. Q34 costs 25 minutes and has no classifier. Q35 firms the 6 sets where lines H and O differ most. Q36 is last and optional.

## Predictions for 18 new image sets and 9 hierarchies, frozen in `theory/p5_frozen.json`

All q values are computed from distances. The slopes are frozen from the 111 stored sets. H is the hierarchy slope plus misreads. O is MNIST's own slope plus 0.005.

| Set (Q32, FashionMNIST) | Classes | q at 0.6 | q at 0.77 | Flips at 0.6 | Flips at 0.77 | 10% onset (half-gaps) | Start of rule H |
|---|---|---|---|---|---|---|---|
| Shirt, Coat, Pullover, 1,000 per class | 3 | 0.213 | 0.370 | 0.110 | 0.130 | 0.55 | 0.55 |
| T-shirt, Pullover, Coat, Shirt, Bag, Ankle boot | 6 | 0.181 | 0.285 | 0.098 | 0.106 | 0.63 | 0.63 |
| Pullover, Shirt, T-shirt | 3 | 0.168 | 0.290 | 0.092 | 0.108 | 0.66 | 0.66 |
| All but Trouser and Sandal | 8 | 0.144 | 0.259 | 0.083 | 0.099 | 0.78 | 0.77 |
| All but T-shirt | 9 | 0.133 | 0.252 | 0.079 | 0.097 | 0.81 | 0.77 |
| Coat, Shirt, Dress | 3 | 0.124 | 0.233 | 0.075 | 0.092 | 0.92 | 0.77 |
| Sandal, Sneaker, Ankle boot, Pullover, Coat | 5 | 0.123 | 0.229 | 0.075 | 0.091 | 0.93 | 0.77 |
| T-shirt, Dress, Coat | 3 | 0.060 | 0.145 | 0.050 | 0.067 | 1.30 | 0.77 |
| Sneaker, Ankle boot | 2 | 0.044 | 0.080 | 0.044 | 0.049 | none below 2 | 0.77 |

| Set (Q33, MNIST digits) | q at 0.6 | q at 0.77 | Flips at 0.6: H, O | Flips at 0.77: H, O | 10% onset: H, O |
|---|---|---|---|---|---|
| All 10, 300 per digit | 0.260 | 0.498 | 0.106, 0.123 | 0.144, 0.191 | 0.58, 0.55 |
| 2, 3, 5, 8 | 0.186 | 0.360 | 0.077, 0.089 | 0.105, 0.139 | 0.72, 0.63 |
| 3, 4, 5, 8, 9 | 0.169 | 0.356 | 0.071, 0.081 | 0.104, 0.138 | 0.74, 0.66 |
| 2, 3, 8 | 0.139 | 0.288 | 0.059, 0.068 | 0.085, 0.112 | 0.94, 0.72 |
| 0 to 8 | 0.132 | 0.317 | 0.056, 0.064 | 0.093, 0.123 | 0.81, 0.70 |
| 4, 5, 6, 9 | 0.110 | 0.255 | 0.048, 0.055 | 0.076, 0.100 | 0.99, 0.77 |
| 1 to 7 | 0.097 | 0.267 | 0.043, 0.049 | 0.079, 0.104 | 0.90, 0.76 |
| 1, 4, 7, 9 | 0.070 | 0.180 | 0.032, 0.036 | 0.055, 0.072 | 1.26, 0.90 |
| 4, 5 | 0.034 | 0.105 | 0.018, 0.020 | 0.034, 0.044 | none, 1.16 |

| Hierarchy (Q34), 4 levels, 128 per class | q at 0.6 | q at 0.77 | Flips at 0.6 | Flips at 0.77 | 10% onset |
|---|---|---|---|---|---|
| 8 dimensions, ratio 0.7 | 0.251 | 0.410 | 0.098 | 0.114 | 0.61 |
| 8 dimensions, ratio 0.8 | 0.182 | 0.320 | 0.071 | 0.089 | 0.91 |
| 8 dimensions, ratio 1 | 0.074 | 0.157 | 0.029 | 0.044 | 1.55 |
| 16 dimensions, ratio 0.7 | 0.183 | 0.357 | 0.071 | 0.099 | 0.77 |
| 16 dimensions, ratio 0.8 | 0.110 | 0.258 | 0.043 | 0.072 | 1.03 |
| 16 dimensions, ratio 1 | 0.027 | 0.101 | 0.010 | 0.028 | 1.49 |
| 64 dimensions, ratio 0.7 | 0.185 | 0.371 | 0.072 | 0.103 | 0.75 |
| 64 dimensions, ratio 0.8 | 0.105 | 0.255 | 0.041 | 0.071 | 1.00 |
| 64 dimensions, ratio 1 | 0.033 | 0.102 | 0.013 | 0.028 | 1.44 |

Five predictions carry the weight.

1. **On FashionMNIST line H holds at both onsets.** I predict 8 of 9 within 0.03 at 0.6 half-gaps and 7 of 9 at 0.77. One run has a standard error of 0.013 at flips of 0.1, and the line has rms 0.015.
2. **Three FashionMNIST sets reach 10% before 0.77 half-gaps and six do not.** The three are the first three rows. On the stored sets line H ran 0.064 half-gaps late, so I expect their measured 10% onsets at 0.50 to 0.62.
3. **On MNIST the two lines split at 0.77 and I predict O.** The 5 most crowded sets differ by 0.027 to 0.047 between the lines. At 0.6 half-gaps the lines differ by 0.017 or less and H holds.
4. **Six of the 9 MNIST sets reach 10% before 0.77 half-gaps under line O, and three under line H.** The sets 2, 3, 8, then 4, 5, 6, 9 and 1 to 7 decide: O says 0.72 to 0.77, H says 0.90 to 0.99.
5. **The hierarchy slope does not move with dimension.** This one is estimated, not computed. The q curve is flatter in 8 dimensions, and the frozen line already takes that in through q. If the 8-dimension flips sit 0.02 above the line, low dimension raises the slope, and MNIST's gap has a geometric reading.

## 2 outcomes stop Part 5

Both are read from one command, run after each batch:

```zsh
./mem_watch.sh 1 theory/p5_qcurve.log .venv/bin/python theory/p5_qcurve.py && .venv/bin/python theory/p5_fit.py | grep -A40 "^G\."
```

Section G lists every set run after the freeze against the frozen lines. Its `SUM` lines give, per family and line, the count within 0.03 at 0.6 and at 0.77 half-gaps, the mean residual at 0.77, the count with the side of the 10% onset right, and the count with the 10% onset within 0.1 half-gaps. Do not set `FREEZE=1` again. That would refit the slopes on the new sets. The first command takes 5 minutes alone and 25 beside a heavy job.

**S9. The line fails blind on FashionMNIST.** After Q32, the line `SUM fmnist line H` shows 5 or fewer of 9 within 0.03 at 0.6 half-gaps. Then I stop the FashionMNIST half of Q35. The claim keeps the Part 4 wording at the peak, and rule H is dropped.

**S10. MNIST has no stable line of its own.** After Q33, the line `SUM mnist line O` shows 5 or fewer of 9 within 0.03 at 0.77 half-gaps, or a mean residual beyond ±0.02. Then I stop the MNIST half of Q35. The claim states MNIST's flips as measured, and rule C is dropped.

Q34 and Q36 do not stop the queue.

## The claim, with the target at a fixed onset

> Start smoothing at 0.77 nearest-neighbour half-gaps, or earlier where classes crowd. Under S-PL at κ = 0.5 the share of new images peaks at 0.47 to 0.86 half-gaps in 49 Gaussian hierarchies, 37 FashionMNIST sets and 25 MNIST sets. The critical window is the limit and not the target. Class flips at a fixed onset follow the class doubt there, the posterior share outside the source's class, which needs distances and labels only: at 0.6 half-gaps flips are 0.39 times the doubt in all three families, within 0.03 in 110 of 111 sets. At 0.77 half-gaps the factor is 0.28 in hierarchies and 0.37 on MNIST. Reading the onset where the predicted flips reach 10% off the doubt curve, and starting there when it comes before 0.77, cuts the sets with over 12% flips from 22 of 111 to 7 and costs a median 0.002 to 0.010 of new images

Check four numbers against `RESULTS_plan.md` before use: the peak range, the three set counts, the 110 of 111, and the 22 to 7. I took them from `theory/p5_fit.log`. The 110 counts 49 hierarchies that were fitted. The 22 to 7 is on stored sets, so it is not blind until Q32 and Q33 land. If S9 fires, the last two sentences go and Part 4's sentence 3 returns.

## Desk work beside the runs

1. Run the stop-rule command after each batch. Add `ROWS=1` to see every set.
2. Rerun `theory/p3_split.py` after Q32 and Q33. Line H assumes misreads of 0.027 at every onset. At 0.5 half-gaps FashionMNIST sits 0.014 under the line, so misreads grow with the onset. Fit them per onset from the splits.
3. When Q31 lands, compare each `_cL` set with its seed-0 set in section A of `p5_fit.py`. Section G leaves `_cL` sets out of the `SUM` lines, since they share samples with stored sets.
4. If Q34 breaks, compute a local dimension from nearest-neighbour distance ratios for the 62 image sets, and regress the slope gap on it.

## Desk files added for Part 5

| File | Holds |
|---|---|
| `theory/p5_qcurve.py`, `theory/p5_qcurve.jsonl`, `theory/p5_qcurve.log` | q(r) at 24 onsets, and measured flips and I at κ = 0.5 and 1, for 111 stored sets. `CAND=` and `HCAND=` compute q(r) for sets not yet run |
| `theory/p5_fit.py`, `theory/p5_fit.log` | Sections A to G: fixed-onset fits, the 10% onset, the peak, the start rules, κ = 1, candidate predictions, the blind check |
| `theory/p5_frozen.json` | The frozen slopes by onset and the 111 tags they were fitted on |
| `theory/p5_cand.jsonl`, `theory/p5_cand_fm.log`, `theory/p5_cand_mn.log`, `theory/p5_cand_hier.log` | q(r) for 15 FashionMNIST, 18 MNIST and 11 hierarchy candidates |

Each desk run stayed under 0.8 GB. The full `p5_qcurve.py` run took 28 minutes beside the classifier training of Q31.

# Part 6, written 15 December after Q36: KMNIST's extra flips are the classifier reading blends, and one line with no free slope covers 3 image families

I read `RESULTS_plan.md` sections Q31 to Q36 first. Q36 broke line H: it fits 2 of 6 KMNIST sets. My Q31 prediction also failed: same-class flips did not fall under 0.015. Part 6 keeps everything above. I did the desk work first, from saved outputs, as the coordinator asked. It answers most of the question. Part 6 then has 4 batches, Q37 to Q40, and 3.1 hours. Only 105 minutes of that are sampler runs. It needs no edit to existing code.

## Three desk results, from the 116 saved output files

**1. With the classifier taken out, one slope of q fits every image set, KMNIST included.**

`theory/p6_decomp.py` recounts flips with no classifier. It gives each S-PL output the true label of its nearest training image, and each exact output the same. A flip is a change of that label. Log `theory/p6_fit.log`, section N.

| Onset (half-gaps) | Nearest-image flips over q, all 73 seed-0 image sets | Residual sd | Within 0.03 | Slope in FashionMNIST, MNIST, KMNIST |
|---|---|---|---|---|
| 0.6 | 0.162 | 0.008 | 73 of 73 | 0.166, 0.163, 0.154 |
| 0.77 | 0.238 | 0.015 | 72 of 73 | 0.236, 0.231, 0.253 |

So q does predict the geometry in all three image families. The family gap is not in the geometry. This rules out candidate (a) of the coordinator: no second distance quantity is needed.

**2. The family gap is the classifier reading an output differently from its nearest image.**

The classifier count minus the nearest-image count is 0.043 on FashionMNIST, 0.039 on MNIST and 0.110 on KMNIST at 0.6 half-gaps. At 0.77 it is 0.037, 0.046 and 0.109. On KMNIST the classifier disagrees with the nearest image's label on 0.19 to 0.30 of the outputs of the 4 crowded sets, and on 0.02 to 0.06 of the exact outputs. These are not the same-class misreads of `theory/p3_split.py`. Most sit in cross-class pairs: the output is nearer image A, and the classifier already reads class B.

**3. The classifier's reading of blends can be measured before any sampling, and it closes the gap.**

`theory/p6_blend.py` takes 512 training images. For each it blends 40% of the nearest image of another class into it and asks the cached classifier. B is the share misread, minus the share of plain training images misread. B needs the data and the classifier only.

| Family | Sets | B, mean and range |
|---|---|---|
| FashionMNIST | 34 | 0.086, 0.006 to 0.193 |
| MNIST | 23 | 0.089, 0.047 to 0.131 |
| KMNIST | 6 | 0.164, 0.018 to 0.244 |

Line HB is: flips(r) = q(r) × (s(r) + B). s(r) is the hierarchy slope frozen in `theory/p5_frozen.json`. There is no misread term and no family term.

| Onset | Family | Line HB: mean residual, rms, within 0.03 | Line H plus misreads: mean residual, rms, within 0.03 |
|---|---|---|---|
| 0.6 | FashionMNIST | +0.007, 0.013, 33 of 34 | −0.010, 0.016, 34 |
| 0.6 | MNIST | −0.001, 0.014, 21 of 23 | +0.006, 0.017, 22 |
| 0.6 | KMNIST | +0.004, 0.016, 5 of 6 | +0.042, 0.054, 2 |
| 0.77 | FashionMNIST | +0.008, 0.013, 33 of 34 | +0.001, 0.017, 32 |
| 0.77 | MNIST | +0.007, 0.018, 20 of 23 | +0.028, 0.035, 11 |
| 0.77 | KMNIST | +0.017, 0.020, 5 of 6 | +0.088, 0.103, 2 |

Over all 63 sets line HB is within 0.03 in 59 at 0.6 half-gaps and in 58 at 0.77. Line H is within 0.03 in 58 and 45. Line HB also removes MNIST's 0.028 at 0.77 half-gaps, which Q34 left unexplained.

The 10% onset follows. On seed means, line HB puts it within 0.1 half-gaps in 17 of 19 MNIST sets, where line H puts 7. On KMNIST it puts 5 of 5, and the side of 0.77 in 6 of 6. On FashionMNIST it does no better than line H: 10 of 19, still 0.05 late.

This is not blind. I chose the 40% after trying 30%, 40% and 50%. At 30% KMNIST sits 0.059 high at 0.77 half-gaps, and at 50% it sits 0.053 low. So the blend share acts as one fitted number, and 6 KMNIST sets helped choose it. Part 6 tests the line on sets it has not seen.

Hierarchies fit the same form with B = 0. Their class label is exact, so no reading differs from the nearest centre.

## What this says about the coordinator's three candidates

| Candidate | Verdict | Evidence |
|---|---|---|
| (a) A per-family quantity that q misses, in the distances | No | Nearest-image flips have one slope in 3 families, sd 0.008 to 0.015 |
| (b) Classifier effects larger than assumed | Yes, but not misreads of same-class pairs | The classifier reads cross-class blends early. B is 0.164 on KMNIST against 0.086 and 0.089 |
| (c) A calibration run per family | Works as the fallback | Desk resampling: a slope fitted on 3 crowded sets puts 100% of the other FashionMNIST sets within 0.03 at 0.77 half-gaps, and 87% of MNIST sets. KMNIST has 6 sets, too few to say |

One question stays open and Q38 takes it. Is B damage or a weak classifier? If a longer-trained classifier still reads 40% blends as the other class, the blends do cross the class boundary early on stroke images, and the flips are damage. If B falls and flips fall with it, the 3-epoch classifier inflated the count.

## The queue is 4 batches and 3.1 hours

All run from `rerun/` in a new `queue_partI.sh` that waits for the earlier queues. It copies `fm()` and `f()` unchanged. Each batch is independent and skips finished work.

| ID | Command | Runs | Time | Peak RAM | Strengthens | Breaks |
|---|---|---|---|---|---|---|
| Q37 | The KMNIST block: 9 new sets, seed 0, `--predictors none --save_out` | 9 | 45 min | 1.3 GB | Line HB within 0.03 at 0.6 half-gaps in 7 of 9 and at 0.77 in 6 of 9. 10% onset within 0.1 half-gaps in 6 of the 8 that cross | Line HB within 0.03 at 0.6 half-gaps in 4 or fewer. This is stop rule S11 |
| Q38 | The classifier block: 5 KMNIST classifiers at 15 epochs and at 1 epoch, 3 MNIST classifiers at 15 epochs. No sampler. Then the rescoring commands below | 13 trainings | 80 min | 0.8 GB | Over the 16 rescored set-and-classifier pairs, line HB within 0.03 at 0.77 half-gaps in 12. Change in flips within 0.03 of change in HB in 12 | Line HB within 0.03 at 0.77 in 7 or fewer of 16. This is stop rule S12 |
| Q39 | Seeds 1 and 2 on KMNIST 5 to 9 and 0 to 5, `--predictors none --save_out` | 4 | 32 min | 1.1 GB | Three-seed means within 0.02 of line HB at 0.6 half-gaps in both sets | Both seed means 0.03 or more above line HB at 0.77. Then the two worst stored misses are real |
| Q40 | The MNIST block: 4 new digit sets, seed 0, `--predictors none --save_out` | 4 | 25 min | 1.1 GB | Line HB within 0.03 at 0.77 half-gaps in 3 of 4, with mean residual inside ±0.015 | Mean residual at 0.77 beyond +0.02. Then line HB does not remove MNIST's gap on new sets |

```zsh
T="T-shirt/top"; ALL10="$T,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
f() { t=$1; c=$2; shift 2; fm ${t}_d17 --classes "$c" --groups none --predictors none "$@"; }
# Q37: KMNIST. Class name j stands for character j.
( export FMNIST_ROOT=$PWD/data/kmnist CLF_PREFIX=kmnist_clf_
  f kmnist_23 "Pullover,Dress" --save_out;  f kmnist_67 "Shirt,Sneaker" --save_out
  f kmnist_789 "Sneaker,Bag,Ankle boot" --save_out
  f kmnist_0369 "$T,Dress,Shirt,Ankle boot" --save_out;  f kmnist_1458 "Trouser,Coat,Sandal,Bag" --save_out
  f kmnist_02468 "$T,Pullover,Coat,Shirt,Bag" --save_out
  f kmnist_13579 "Trouser,Dress,Sandal,Sneaker,Ankle boot" --save_out
  f kmnist_234567 "Pullover,Dress,Coat,Sandal,Shirt,Sneaker" --save_out
  f kmnist_all10_n300 "$ALL10" --n_ref 300 --save_out )
# Q38: classifiers only. train_clf.py overwrites, so a marker file makes each line run once.
tc() { local mark=out/train_$1.done; [ -f $mark ] && return 0; local pre=$1 ep=$2 root=$3; shift 3
  EPOCHS=$ep CLF_PREFIX=$pre FMNIST_ROOT=$PWD/data/$root ./mem_watch.sh 9.5 out/train_$pre.log .venv/bin/python theory/train_clf.py "$@" && touch $mark; }
K5=("$T,Trouser" "Pullover,Dress,Coat" "Sandal,Shirt,Sneaker,Bag,Ankle boot" "$T,Trouser,Pullover,Dress,Coat,Sandal" "$ALL10")
tc kmnist_clfL_ 15 kmnist $K5
tc kmnist_clf1_ 1 kmnist $K5
tc mnist_clfL_ 15 mnist "Pullover,Dress,Sandal,Bag" "Dress,Coat,Sandal,Bag,Ankle boot" "$ALL10"
# Q39
( export FMNIST_ROOT=$PWD/data/kmnist CLF_PREFIX=kmnist_clf_
  for s in 1 2; do
    fm kmnist_56789_d17_s$s --classes "Sandal,Shirt,Sneaker,Bag,Ankle boot" --groups none --predictors none --seed $s --save_out
    fm kmnist_012345_d17_s$s --classes "$T,Trouser,Pullover,Dress,Coat,Sandal" --groups none --predictors none --seed $s --save_out
  done )
# Q40: MNIST. Class name j stands for digit j.
( export FMNIST_ROOT=$PWD/data/mnist CLF_PREFIX=mnist_clf_
  f mnist_03568 "$T,Dress,Sandal,Shirt,Bag" --save_out;  f mnist_56789 "Sandal,Shirt,Sneaker,Bag,Ankle boot" --save_out
  f mnist_568 "Sandal,Shirt,Bag" --save_out;  f mnist_01234 "$T,Trouser,Pullover,Dress,Coat" --save_out )
```

After any batch, this is the whole check. It takes about 12 minutes and stays under 0.7 GB:

```zsh
./mem_watch.sh 1 theory/p5_qcurve.log .venv/bin/python theory/p5_qcurve.py     # q for the new sets
./mem_watch.sh 1 theory/p6_decomp.log .venv/bin/python theory/p6_decomp.py     # flips with and without the classifier
./mem_watch.sh 1 theory/p6_blend.log  .venv/bin/python theory/p6_blend.py      # B for every stored set
.venv/bin/python theory/p6_fit.py | grep -A20 "^G\."
```

After Q38 add the rescoring, once per new prefix, before the last line. It appends, so run each line once:

```zsh
for p in kmnist_clfL_ kmnist_clf1_; do
  ALT=$p ONLY='^kmnist' ./mem_watch.sh 1 theory/p6_alt_$p.log .venv/bin/python theory/p6_decomp.py
  ALT=$p ONLY='^kmnist' .venv/bin/python theory/p6_blend.py >> theory/p6_alt_$p.log; done
ALT=mnist_clfL_ ONLY='^mnist_(2358|34589|all10)' ./mem_watch.sh 1 theory/p6_alt_mnist.log .venv/bin/python theory/p6_decomp.py
ALT=mnist_clfL_ ONLY='^mnist_(2358|34589|all10)' .venv/bin/python theory/p6_blend.py >> theory/p6_alt_mnist.log
```

Run `p6_blend.py` without `ALT` before the `ALT` lines. The plain run rewrites `theory/p6_blend.jsonl`, and the `ALT` runs append to it.

Five notes on the block.

- **I trained the 8 KMNIST classifiers of Q37 myself.** B needs the classifier, and I wanted the predictions written before the runs. I ran `EPOCHS=3 CLF_PREFIX=kmnist_clf_ theory/train_clf.py` on the 8 class sets. It took 11 minutes and 0.47 GB, with no heavy job running. The files are in `out/` under the names `fmnist_cond.py` looks for, so the runs load them. The recipe is the one in `fmnist_cond.py`, but the initial weights differ, since that script builds the network before it sets the seed. Held-out accuracy is 0.955 to 0.988. Delete the 8 files if you want the runs to train their own, and then B must be recomputed after the runs.
- **Q38 rescores 16 pairs.** They are the 6 KMNIST sets under 2 new classifiers, and MNIST 2, 3, 5, 8, then 3, 4, 5, 8, 9, and all 10 digits at 300 and at 1,000 per digit under 1. All 10 digits at full size has saved outputs for seeds 1 and 2 only, and the rescoring skips seed files.
- **Q38 runs no sampler.** `p6_decomp.py` with `ALT=` reads each saved output file again with the new classifier. I tested it on the 2 FashionMNIST sets of Q31: it returns the flips of the `_cL` reruns to 3 decimals, 0.062 and 0.092, 0.111 and 0.125.
- **Q39 saves outputs for seeds.** `p6_decomp.py` reads the half-gap and the image subset by seed. Each file is about 40 MB.
- **`theory/p3_split.py` still mislabels KMNIST.** Part 6 does not need it. `p6_decomp.py` has the KMNIST branch and gives the split by another route.

Q37 comes first. It is the blind test of line HB in the family that broke line H. Q38 answers whether B is damage. Q39 and Q40 are cheap and firm two weak spots.

## Predictions for 9 KMNIST sets, written before the runs

q is computed from distances (`theory/p6_cand.jsonl`). B is computed from the classifiers now in `out/` (`theory/p6_blend_cand.jsonl`). Line K is KMNIST's own slope from the 6 stored sets, 0.613 at 0.6 half-gaps and 0.516 at 0.77. All three lines are frozen in `theory/p6_frozen.json` and `theory/p5_frozen.json`.

| Characters | q at 0.6 | q at 0.77 | B | Flips at 0.6: HB, H, K | Flips at 0.77: HB, H, K | 10% onset: HB, H |
|---|---|---|---|---|---|---|
| 2, 3 | 0.053 | 0.136 | 0.039 | 0.023, 0.031, 0.032 | 0.043, 0.048, 0.070 | none, none |
| 6, 7 | 0.090 | 0.206 | 0.125 | 0.046, 0.045, 0.055 | 0.083, 0.067, 0.106 | 0.89, 1.52 |
| 7, 8, 9 | 0.141 | 0.295 | 0.084 | 0.067, 0.065, 0.086 | 0.107, 0.092, 0.152 | 0.73, 0.85 |
| 0, 3, 6, 9 | 0.141 | 0.315 | 0.166 | 0.078, 0.065, 0.086 | 0.140, 0.097, 0.163 | 0.65, 0.79 |
| 1, 4, 5, 8 | 0.208 | 0.396 | 0.273 | 0.138, 0.091, 0.128 | 0.218, 0.120, 0.204 | 0.54, 0.64 |
| 1, 3, 5, 7, 9 | 0.204 | 0.387 | 0.180 | 0.116, 0.090, 0.125 | 0.177, 0.118, 0.200 | 0.57, 0.65 |
| 0, 2, 4, 6, 8 | 0.265 | 0.471 | 0.137 | 0.139, 0.113, 0.162 | 0.196, 0.141, 0.243 | 0.53, 0.56 |
| 2 to 7 | 0.261 | 0.481 | 0.133 | 0.136, 0.112, 0.160 | 0.198, 0.144, 0.248 | 0.53, 0.56 |
| All 10, 300 per class | 0.386 | 0.627 | 0.182 | 0.221, 0.161, 0.237 | 0.288, 0.185, 0.324 | 0.42, 0.44 |

Five predictions carry the weight.

1. **Line HB holds on new KMNIST sets.** I predict 7 of 9 within 0.03 at 0.6 half-gaps and 6 of 9 at 0.77. One run has a standard error of 0.015 to 0.02 at these flip rates, and the line has rms 0.016 to 0.020.
2. **Line H fails again, in 5 or 6 of 9 at 0.77 half-gaps.** Six sets are those where the lines differ by 0.04 or more. If line H holds there, the stored KMNIST excess was a property of those 6 sets.
3. **1, 4, 5, 8 flips more than 0, 2, 4, 6, 8 at 0.77 half-gaps, though its q is lower.** Its B is 0.273 against 0.137. Line HB says 0.218 and 0.196. Lines H and K both put it lower, at 0.120 against 0.141 and 0.204 against 0.243. This pair separates B from any slope of q.
4. **Line HB and line K part on the even characters and on 2 to 7.** HB says 0.196 and 0.198 at 0.77 half-gaps, K says 0.243 and 0.248. Whichever is nearer in both tells me whether B varies within a family or only between families.
5. **Eight of the 9 sets reach 10% under line HB, 7 of them before 0.77 half-gaps.** The measured onset lands within 0.1 half-gaps in 6 of the 8.

For Q38 I cannot compute B before the classifiers exist. I estimate. At 15 epochs KMNIST held-out accuracy rises by 0.02 to 0.04, B moves by under 0.05, and flips at 0.77 half-gaps move by under 0.03 in 4 of 6 sets. So the KMNIST excess is damage on stroke images and not a weak classifier. On FashionMNIST the 15-epoch classifiers raised B by 0.014 and 0.031 and moved flips by −0.027 to +0.002. At 1 epoch accuracy falls, B rises by 0.05 or more, and flips rise with it. The test does not need my guess: line HB must follow whatever B comes out.

For Q40 q is computed and B is estimated at the MNIST mean of 0.089, so these are estimates.

| Digits | q at 0.6 | q at 0.77 | Flips at 0.77: HB with B = 0.089, H | 10% onset: HB, H |
|---|---|---|---|---|
| 0, 3, 5, 6, 8 | 0.114 | 0.270 | 0.099, 0.080 | 0.78, 0.92 |
| 5 to 9 | 0.117 | 0.269 | 0.099, 0.080 | 0.78, 0.92 |
| 5, 6, 8 | 0.086 | 0.213 | 0.078, 0.064 | 0.90, 1.19 |
| 0 to 4 | 0.058 | 0.173 | 0.064, 0.053 | 1.00, 1.17 |

The check uses each set's own B, read from its classifier after the run. The line itself is frozen.

## 2 outcomes stop Part 6

Both are read from the `SUM` lines of section G of `theory/p6_fit.py`. Do not set `FREEZE=1`. That would move the new sets into the frozen list and empty section G.

**S11. Line HB fails blind on KMNIST.** After Q37, the line `SUM new sets kmnist onset 0.6` shows 4 or fewer of 9 within 0.03 for HB. Then the 40% was fitted to 6 sets. I drop line HB and skip Q39. Q38 still runs, since it tests B by another route. The same `SUM` line gives line K. If K holds in 7 of 9, the claim takes the calibration form below.

**S12. Flips do not follow the classifier's B.** After Q38, the line `SUM new classifiers onset 0.77` shows 7 or fewer of 16 within 0.03 for HB. Then B is a correlate and not the mechanism. The claim keeps the nearest-image result and states classifier flips per family.

## The claim, in the form each outcome supports

If S11 and S12 both hold:

> Start smoothing at 0.77 nearest-neighbour half-gaps, or earlier where classes crowd. The critical window is the limit and not the target. Class flips at a fixed onset follow the class doubt q there, the posterior share outside the source's class, which needs distances and labels only. Counted by the nearest training image, flips are 0.16 q at 0.6 half-gaps and 0.24 q at 0.77 in FashionMNIST, MNIST and KMNIST alike, within 0.03 in 72 of 73 sets. Counted by a classifier, they are q times the hierarchy slope plus B, the share of 40% cross-class blends the classifier misreads. B is 0.09 on FashionMNIST and MNIST and 0.16 on KMNIST, and it is measured before any sampling. The onset where this line reaches 10% is the limit

If S11 fires and line K holds:

> ... Counted by a classifier, flips are a family-specific multiple of q: 0.41 on FashionMNIST, 0.39 on MNIST and 0.52 on KMNIST at 0.77 half-gaps. Three sampler runs on crowded sets fix the multiple for a new family. q alone gives the side of the 10% onset in 67 of 73 blind image and hierarchy sets

Check the 67 of 73 before use. I summed the side counts for line H from the coordinator's Part 6 note: 49 hierarchies at 47, 18 image sets at 13, 6 KMNIST sets at 5, plus none of the stored FashionMNIST and MNIST sets. The 49 hierarchies are fitted and not blind, so the sentence needs that said or the count cut to 18 of 24.

## Desk work beside the runs

1. Run the 4-line check after each batch, and the rescoring after Q38. `ROWS=1` lists every set.
2. After Q37, compare line HB at blend shares of 30% and 50% on the 9 new sets. `theory/p6_blend.jsonl` stores all five shares. If 40% is no longer best, report the best share and its spread, and do not refit the claim.
3. After Q38, list B and held-out accuracy for the 3 KMNIST classifiers of each class set. If B falls as accuracy rises, extrapolate B to accuracy 1.
4. For FashionMNIST, line HB runs 0.05 half-gaps late on the 10% onset, as line H does. Check whether B measured at each set's own onset share, from the stored blend positions `_rho` in the saved outputs, removes that.

## Desk files added for Part 6

| File | Holds |
|---|---|
| `theory/p6_decomp.py`, `theory/p6_decomp.jsonl`, `theory/p6_decomp.log` | Flips with and without the classifier at 0.6 and 0.77 half-gaps for 116 saved output files. `ALT=` rescores with another classifier into `p6_decomp_alt.jsonl` |
| `theory/p6_blend.py`, `theory/p6_blend.jsonl`, `theory/p6_blend.log` | The classifier's reading of cross-class blends at 5 shares, of same-class midpoints and of training images, for 69 stored sets |
| `theory/p6_fit.py`, `theory/p6_fit.log` | Sections N, HB, T, A, F, G |
| `theory/p6_frozen.json` | The 40% share, each family's own slope, and the list of sets seen before Q37 |
| `theory/p6_cand.jsonl`, `theory/p6_blend_cand.jsonl`, `theory/p6_cand_km.log`, `theory/p6_blend_cand.log`, `theory/p6_train_km.log` | q(r), B and the training log for the 9 KMNIST candidates |
| `out/kmnist_clf_*.pt`, 8 new files | The 3-epoch classifiers of the 8 new KMNIST class sets |

Each desk run stayed under 0.5 GB. The longest was the classifier training, at 11 minutes.

# Part 7, written 15 December after Q38: the claim is ready to freeze, and 2 batches of 1.8 hours close what is left

I read `RESULTS_plan.md` sections Part 6 desk to Q38 and the logs `theory/p6_fit_q37.log` and `theory/p6_fit_q38.log` first. S11 and S12 both held. One of my Part 6 predictions fell short: line HB fits 5 of 9 new KMNIST sets at 0.77 half-gaps, and I predicted 6. Q40 was still running when I wrote this, so its 4 MNIST sets are blind to everything below. Part 7 proposes no new direction. It has 2 batches, Q41 and Q42, and needs no edit to existing code.

## Where the headline table stands

`PLAN.md` wants the last two columns of its table to agree: best onset measured, best onset predicted. Its gap 3 asks for the damage curve L on images, predicted and not only measured. Gap 4 asks that the best onset move with the data.

| Headline cell or gap | State after Part 6 | What still moves it |
|---|---|---|
| Gaussian hierarchy, best onset predicted | Done. Start at 0.77 half-gaps, or where 0.39 q to 0.28 q reaches the limit. 49 configurations | Nothing in Part 7 |
| FashionMNIST, best onset predicted | The line is done: q × (hierarchy slope + B). The start rule built on it is not yet blind | Q40 and Q41 |
| Gap 3, L on images from distances | Done at 0.6 half-gaps, blind on 9 KMNIST sets and 18 rescored classifiers. At 0.77 it runs 0.02 low on KMNIST | Q42 |
| Gap 4, more than one data family | Done: 3 image families, 72 sets with a classifier | Q41 adds 9 sets |

So the claim is done in substance. Two things are open, and each has one batch. The rule is unblind. The 0.02 on KMNIST rests on single seeds.

## Four desk results that need no run

Logs `theory/p7_rule.log` and `theory/p7_same.log`.

**1. The start rule works on all 72 image sets, with a trigger at 8%.**

The rule: start at 0.77 half-gaps, or at the onset where line HB reaches 8% if that comes first. The 8% sits under the 10% limit because line HB runs 0.01 to 0.02 low near the limit.

| Family | Sets | Fixed 0.77: flips over 12%, max | Rule: flips over 12%, max | Rule: loss of I, median and max | Rule starts below 0.77 |
|---|---|---|---|---|---|
| Hierarchies, B = 0 | 49 | 7, 0.192 | 0, 0.101 | 0.003, 0.051 | 16 |
| FashionMNIST | 34 | 8, 0.165 | 0, 0.106 | 0.006, 0.034 | 16 |
| MNIST | 23 | 7, 0.198 | 0, 0.112 | 0.004, 0.043 | 17 |
| KMNIST | 15 | 11, 0.336 | 2, 0.132 | 0.011, 0.033 | 13 |

Over the 72 image sets the rule leaves 2 above 12% flips, where a fixed 0.77 leaves 26. Its median loss of I is 0.006. With the trigger at 10% it leaves 10 above 12%. I chose 8% on these sets, so it is a fitted number. Q40 and Q41 test it blind. I wrote the rule and froze the set list in `theory/p7_frozen.json` before Q40 landed.

**2. The line holds at κ = 1 with the same B.**

Every stored run has κ = 1 rows. I refit only the hierarchy slope, which is 0.323 at 0.6 half-gaps and 0.225 at 0.77 for κ = 1. With each set's unchanged B, line HB is within 0.03 in 70 of 72 image sets at 0.6 half-gaps and 66 of 72 at 0.77. KMNIST again sits 0.018 high at 0.77.

**3. The classifier's reading of same-class blends adds nothing.**

5 to 9 at 15 epochs lost 0.100 of flips at 0.6 half-gaps where line HB lost 0.035. I tested the obvious missing term: S, the share of same-class midpoints misread, minus training misreads. Its coefficient is 0.05 at 0.6 half-gaps and 0.03 at 0.77, and no group's fit improves by more than 1 set. So line HB follows the direction of a large classifier change and under-reads its size, and I have no desk fix. The claim should say "follows", not "equals".

**4. The blend share is 40% to 43%, and that is the whole KMNIST shortfall.**

At 42.5% the KMNIST residual at 0.77 half-gaps goes from +0.017 to 0.000 on the 6 old sets and from +0.019 to +0.006 on the 9 new ones. But at 0.6 half-gaps 40% stays best, and at 45% MNIST falls to 18 of 23. I keep 40% and state the error: line HB runs 0.02 low on KMNIST at 0.77 half-gaps.

The 0.05 half-gaps by which FashionMNIST's 10% onset comes late is the same bias. FashionMNIST sits 0.007 above the line at 0.6 half-gaps, and flips rise by 0.1 to 0.15 per unit of log onset there. The 8% trigger absorbs it: no FashionMNIST set ends above 0.106.

## The queue is 2 batches and 1.8 hours

All run from `rerun/` in a new `queue_partJ.sh` that waits for part I. It copies `fm()` and `f()` unchanged.

| ID | Moves | Command | Runs | Time | Peak RAM | Strengthens | Breaks |
|---|---|---|---|---|---|---|---|
| Q41 | FashionMNIST row, best onset predicted. Gap 4 | Stage A trains 8 classifiers at 3 epochs. Then the desk prediction. Stage B runs 5 FashionMNIST and 4 KMNIST sets at seed 0, `--predictors none --save_out` | 8 trainings, 9 runs | 12 + 47 min | 0.5 GB, then 1.3 GB | With Q40: the rule leaves at most 2 of 13 sets above 12% flips, and its loss of I is at most 0.05. Line HB within 0.03 at 0.6 half-gaps in 7 of the 9 | The rule leaves 4 or more of 13 above 12%. This is stop rule S13 |
| Q42 | Gap 3, the error of L at 0.77 half-gaps | Seeds 1 and 2 on the 4 KMNIST sets that line HB missed at 0.77, `--predictors none` | 8 | 50 min | 1.1 GB | With Q39: 3-seed means within 0.03 of line HB at 0.77 half-gaps in 4 of 6, mean residual +0.02 | 0.03 or more above the line in 4 or more of 6. This is stop rule S14 |

```zsh
T="T-shirt/top"; ALL10="$T,Trouser,Pullover,Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
f() { t=$1; c=$2; shift 2; fm ${t}_d17 --classes "$c" --groups none --predictors none "$@"; }
# Q41 stage A: classifiers, so that B exists before any sampler run. train_clf.py refuses the prefix fmnist_clf_,
# so FashionMNIST trains under fmnist_clfB_ and is copied to the name fmnist_cond.py looks for. cp -n never overwrites.
if [ ! -f out/train_q41.done ]; then
  EPOCHS=3 CLF_PREFIX=fmnist_clfB_ ./mem_watch.sh 9.5 out/train_q41_fm.log .venv/bin/python theory/train_clf.py \
    "Coat,Dress,Pullover" "Coat,Shirt,$T" "Pullover,Coat,Shirt,Dress,Bag" "$T,Pullover,Coat,Shirt,Sandal" || exit 1
  for p in out/fmnist_clfB_*.pt; do cp -n $p out/fmnist_clf_${p#out/fmnist_clfB_}; done
  EPOCHS=3 CLF_PREFIX=kmnist_clf_ FMNIST_ROOT=$PWD/data/kmnist ./mem_watch.sh 9.5 out/train_q41_km.log .venv/bin/python theory/train_clf.py \
    "Coat,Bag" "Trouser,Sandal,Ankle boot" "$T,Pullover,Sandal,Sneaker" "Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot" || exit 1
  touch out/train_q41.done
fi
# Q41 desk prediction, by hand, then: touch out/q41_pred.done
while [ ! -f out/q41_pred.done ]; do sleep 60; done
# Q41 stage B
f coat_dress_pull "Coat,Dress,Pullover" --save_out;  f coat_shirt_tshirt "Coat,Shirt,$T" --save_out
f knit4_bag "Pullover,Coat,Shirt,Dress,Bag" --save_out;  f tops4_sandal "$T,Pullover,Coat,Shirt,Sandal" --save_out
f all10_n600 "$ALL10" --n_ref 600 --save_out
( export FMNIST_ROOT=$PWD/data/kmnist CLF_PREFIX=kmnist_clf_
  f kmnist_48 "Coat,Bag" --save_out;  f kmnist_159 "Trouser,Sandal,Ankle boot" --save_out
  f kmnist_0257 "$T,Pullover,Sandal,Sneaker" --save_out
  f kmnist_3456789 "Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot" --save_out )
# Q42
( export FMNIST_ROOT=$PWD/data/kmnist CLF_PREFIX=kmnist_clf_
  for s in 1 2; do
    fm kmnist_1458_d17_s$s --classes "Trouser,Coat,Sandal,Bag" --groups none --predictors none --seed $s
    fm kmnist_13579_d17_s$s --classes "Trouser,Dress,Sandal,Sneaker,Ankle boot" --groups none --predictors none --seed $s
    fm kmnist_234567_d17_s$s --classes "Pullover,Dress,Coat,Sandal,Shirt,Sneaker" --groups none --predictors none --seed $s
    fm kmnist_789_d17_s$s --classes "Sneaker,Bag,Ankle boot" --groups none --predictors none --seed $s
  done )
```

The desk prediction between the stages takes 2 minutes. `theory/p7_cand.jsonl` already holds q(r) for the 9 sets and for Q40's 4.

```zsh
C1="coat_dress_pull=Coat,Dress,Pullover;coat_shirt_tshirt=Coat,Shirt,T-shirt/top;knit4_bag=Pullover,Coat,Shirt,Dress,Bag;tops4_sandal=T-shirt/top,Pullover,Coat,Shirt,Sandal;all10_n600@600=$ALL10"
C2="kmnist_48=Coat,Bag;kmnist_159=Trouser,Sandal,Ankle boot;kmnist_0257=T-shirt/top,Pullover,Sandal,Sneaker;kmnist_3456789=Dress,Coat,Sandal,Shirt,Sneaker,Bag,Ankle boot"
OUT=p7_blend_cand.jsonl CAND="$C1" FMNIST_ROOT=$PWD/data/fashion_mnist CLF_PREFIX=fmnist_clf_ .venv/bin/python theory/p6_blend.py
OUT=p7_blend_cand.jsonl CAND="$C2" FMNIST_ROOT=$PWD/data/kmnist CLF_PREFIX=kmnist_clf_ .venv/bin/python theory/p6_blend.py
.venv/bin/python theory/p7_rule.py | sed -n '/^candidates/,$p'      # copy these 9 lines into RESULTS_plan.md, then touch out/q41_pred.done
```

The check after each batch is Part 6's 3 commands and then `p7_rule.py`:

```zsh
./mem_watch.sh 1 theory/p5_qcurve.log .venv/bin/python theory/p5_qcurve.py
./mem_watch.sh 1 theory/p6_decomp.log .venv/bin/python theory/p6_decomp.py
./mem_watch.sh 1 theory/p6_blend.log  .venv/bin/python theory/p6_blend.py     # rewrites p6_blend.jsonl: rerun the ALT lines of Part 6 after it
.venv/bin/python theory/p6_fit.py | grep "SUM new sets"
.venv/bin/python theory/p7_rule.py | grep -A14 "^SUM blind rule\|SUM seed means kmnist"
```

Three notes on the block.

- **Stage A trains classifiers that the runs then load**, as in Q37. The initial weights differ from those `fmnist_cond.py` would draw. All 10 classes at 600 per class uses the stored 10-class classifier.
- **The `while` line holds the queue until the predictions are written.** If the Mac sleeps there, nothing is lost. Q42 does not depend on Q41. To run it first, move its block above the `while` line.
- **`p7_rule.py` counts a set as blind if its tag is not in `theory/p7_frozen.json`.** That file lists the 157 tags stored before Q40. Do not delete it. Q42 adds seeds to tags already in it, so Q42 does not enter the blind rule count. It enters the seed-mean lines.

## Predictions, written before the runs

q is computed. B is not: the classifiers do not exist yet, and I may not train while part I runs. So the table uses each family's mean B and is an estimate. Stage A's desk step replaces it by the computed B before any sampler run. The rule and the line are frozen now.

| Set | Classes | q at 0.6 | q at 0.77 | B assumed | Line HB at 0.6, at 0.77 | Rule starts at |
|---|---|---|---|---|---|---|
| FashionMNIST Coat, Dress, Pullover | 3 | 0.113 | 0.210 | 0.086 | 0.054, 0.076 | 0.77 |
| FashionMNIST Coat, Shirt, T-shirt | 3 | 0.149 | 0.271 | 0.086 | 0.071, 0.099 | 0.65 |
| FashionMNIST Pullover, Coat, Shirt, Dress, Bag | 5 | 0.195 | 0.312 | 0.086 | 0.093, 0.114 | 0.55 |
| FashionMNIST T-shirt, Pullover, Coat, Shirt, Sandal | 5 | 0.189 | 0.316 | 0.086 | 0.090, 0.115 | 0.56 |
| FashionMNIST all 10, 600 per class | 10 | 0.142 | 0.293 | 0.086 | 0.067, 0.107 | 0.65 |
| KMNIST 4, 8 | 2 | 0.109 | 0.215 | 0.150 | 0.059, 0.092 | 0.70 |
| KMNIST 1, 5, 9 | 3 | 0.113 | 0.241 | 0.150 | 0.061, 0.103 | 0.67 |
| KMNIST 0, 2, 5, 7 | 4 | 0.186 | 0.345 | 0.150 | 0.101, 0.148 | 0.55 |
| KMNIST 3 to 9 | 7 | 0.242 | 0.475 | 0.150 | 0.131, 0.203 | 0.51 |
| MNIST 0, 3, 5, 6, 8 (Q40) | 5 | 0.114 | 0.270 | 0.089 | 0.055, 0.099 | 0.69 |
| MNIST 5 to 9 (Q40) | 5 | 0.117 | 0.269 | 0.089 | 0.056, 0.099 | 0.69 |
| MNIST 5, 6, 8 (Q40) | 3 | 0.086 | 0.213 | 0.089 | 0.041, 0.078 | 0.77 |
| MNIST 0 to 4 (Q40) | 5 | 0.058 | 0.173 | 0.089 | 0.027, 0.063 | 0.77 |

Four predictions carry the weight.

1. **At the rule's start, flips are 0.06 to 0.12 in every one of the 13 sets.** At most 2 exceed 12%. The trigger is 8% and the line runs 0.01 to 0.02 low.
2. **At a fixed 0.77 half-gaps, 6 of the 13 sets exceed 12%.** They are the 2 crowded FashionMNIST sets of 5 classes, KMNIST 0, 2, 5, 7 and 3 to 9, and 2 of the other sets with line HB near 0.10. If fewer than 4 do, the batch was too easy to test the rule.
3. **The rule costs at most 0.05 of I against its maximum, with a median under 0.01.**
4. **For Q42, the 3-seed means of the 4 KMNIST sets sit 0.01 to 0.04 above line HB at 0.77 half-gaps.** Their single seeds sat 0.034 to 0.049 above. One seed has a standard error of 0.02, so I expect half of that excess to go. At 0.6 half-gaps all 4 land within 0.03.

## 2 outcomes stop Part 7

**S13. The rule fails blind.** After Q41, the line starting `SUM blind rule HB:` reports "flips over 0.12 in" 4 or more, with n = 13. Then the 8% was fitted to the 72 sets. The claim keeps the line and drops the rule sentence. It says instead that the 10% onset lies within 0.1 half-gaps of the line in the counts of `theory/p6_fit.log`, section T.

**S14. The KMNIST shortfall is bias.** After Q42, the line starting `SUM seed means kmnist onset 0.77 HB:` reports "0.03 or more above the line" as 4 or more, with n = 6. Then the claim states line HB at 0.6 half-gaps only, and gives 0.77 as "within 0.05, low on KMNIST".

Neither rule stops the other batch.

## The claim, ready to freeze

> Start smoothing at 0.77 nearest-neighbour half-gaps, or earlier where classes crowd. The critical window is the limit and not the target. Class flips at a fixed onset follow the class doubt q there, the posterior share outside the source's class, which needs distances and labels only. Counted by the nearest training image, flips are 0.17 q at 0.6 half-gaps and 0.24 q at 0.77 in FashionMNIST, MNIST and KMNIST alike, within 0.03 in 80 of 82 runs. Counted by a classifier, they are q times the sum of the hierarchy slope and B, the share of 40% cross-class blends that the classifier misreads. That line fits 66 of 72 image sets within 0.03 at 0.6 half-gaps, and it follows the classifier when only the classifier changes. B is 0.09 on FashionMNIST and MNIST and 0.15 on KMNIST, and it is measured before any sampling. Starting where the line reaches 8%, when that comes before 0.77, leaves 2 of 72 image sets above 12% flips, where a fixed onset leaves 26, and costs a median 0.006 of new images

Three corrections to the Part 6 drafts.

- **Drop "67 of 73".** I summed it from a note, and 49 of the 73 were fitted hierarchies. The computed count is in `theory/p6_fit_q38.log`, section T: line HB puts the 10% onset on the right side of 0.77 half-gaps in 63 of 72 image sets, 30 of 34 on FashionMNIST, 18 of 23 on MNIST and 15 of 15 on KMNIST. The claim above does not need it.
- **"Follows", not "predicts", for classifier changes.** Q38 gives +0.83 and +0.93 for the correlation of changes, and the largest change is under-read by a factor 3.
- **The last sentence is unblind until Q41.** If S13 fires it goes.

Check five numbers against `RESULTS_plan.md` before use: 80 of 82, 66 of 72, the two B values, and 2 against 26 of 72. The first two are in `theory/p6_fit_q38.log` and the last in `theory/p7_rule.log`.

## What would still break the claim

| Threat | Covered by | Not covered |
|---|---|---|
| Another image family | 3 families, the third blind | Colour or natural images. No such data is on disk, and I propose no download |
| Another classifier | 1, 3 and 15 epochs of one network on 11 sets | Another architecture. B is defined for any classifier, so this is a rescoring job with no sampler if it is ever wanted |
| Another κ | κ = 1, desk, 70 of 72 at 0.6 half-gaps | κ above 1 |
| The blend share | 30%, 40%, 50% on 9 blind sets; 40% best | It is one fitted number, 40% to 43% |
| The 8% trigger | 72 sets, in sample | Blind until Q40 and Q41 |
| Seeds | 3 seeds on 30 FashionMNIST and MNIST sets | KMNIST has 2 sets with 3 seeds until Q42 |
| Another smoother | None | The claim is for S-PL. A U-Net tail has its own onset, per D1 to D5 |

None of these needs a run beyond Q41 and Q42. After them I would stop the queue and write.

## Desk work beside the runs

1. Read Q39 and Q40 from the final check of part I. The lines to read are `SUM seed means kmnist` and `SUM blind rule HB:` of `theory/p7_rule.py`, which then cover Q39's 2 sets and Q40's 4.
2. After Q41, rerun `theory/p7_same.py`. It should still show no gain from S.
3. Put the κ = 1 result in `RESULTS_plan.md`. It is the bottom block of `theory/p7_rule.log`.

## Desk files added for Part 7

| File | Holds |
|---|---|
| `theory/p7_rule.py`, `theory/p7_rule.log` | The start rule on every image set and on hierarchies, the blind rule line, seed means against line HB, κ = 1, and the candidate predictions. `PRED_LIM` sets the trigger, 0.08 by default |
| `theory/p7_frozen.json` | The 157 tags stored before Q40 |
| `theory/p7_same.py`, `theory/p7_same.log` | The same-class blend term, with no gain |
| `theory/p7_cand.jsonl`, `theory/p7_cand_km.log`, `theory/p7_cand_fm.log` | q(r) for the 9 sets of Q41 and the 4 of Q40 |

Each desk run stayed under 0.63 GB and 2 minutes. I ran no sampler and trained nothing.

## Addendum after part I finished: Q39 and Q40 against the frozen line and rule

I read these after writing everything above. Logs `theory/p6_fit_q40.log` and `theory/p7_rule_q40.log`.

| Batch | Check | Result |
|---|---|---|
| Q39, KMNIST 5 to 9 and 0 to 5, 3 seeds | Seed mean minus line HB at 0.6 half-gaps | +0.013 and +0.012. I wanted both within 0.02. Pass |
| Q39 | Seed mean minus line HB at 0.77 half-gaps | +0.007 and +0.015. The break needed both at +0.03 or more. It did not fire |
| Q40, 4 new MNIST sets | Line HB within 0.03 at 0.77 half-gaps | 4 of 4, mean +0.017. I wanted 3 of 4 and a mean inside ±0.015, so the mean is 0.002 outside. The break at +0.02 did not fire. Line H fits 1 of 4, mean +0.032 |
| Q40 | The blind rule line | n 4, 0 sets above 12%, max 0.103, loss of I at most 0.021 |

Three things follow.

- **The single-seed miss of 5 to 9 was noise.** Its seed-0 run sat 0.035 above line HB at 0.77 half-gaps, and its 3-seed mean sits 0.007 above. That supports prediction 4 for Q42: about half of the 0.034 to 0.049 goes.
- **Q40 was too easy to test the rule.** A fixed 0.77 also leaves none of the 4 above 12%, with a maximum of 0.106. The rule moved 3 starts to 0.71 to 0.74 and cut flips by 0.003 to 0.014. So Q41 carries the blind test, and its 9 sets were chosen crowded for that reason. S13 still reads n = 13.
- **Line HB puts the side of 0.77 right in 1 of 4 Q40 sets.** All 4 reach 10% at 0.73 to 0.78 half-gaps, inside 0.05 of the cut, so the side is a coin flip there. The onset is within 0.1 half-gaps in 2 of 4 and 0.09 late on average. This is the 0.017 bias again, and it is why the trigger sits at 8%.

Line HB now sits above zero at 0.77 half-gaps in every blind group: +0.019 on 9 KMNIST sets, +0.017 on 4 MNIST sets, +0.015 on 18 rescored pairs. So the claim should give the line's error as "0.01 to 0.02 low at 0.77 half-gaps", for all families and not for KMNIST alone. Nothing else in Part 7 changes.
