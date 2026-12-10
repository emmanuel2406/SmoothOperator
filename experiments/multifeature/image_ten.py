"""Experiment A, fourth image run: all ten FashionMNIST classes in one list.

The three finished image runs (REFRAME_3_alignment.md, Section 10) each used TWO classes at a time. They found: an
output leaves its class to the extent its weight sits on other-class images (chi); that weight is predicted at the
onset (chi_hat, image_run.predict_t); close class pairs lose far more than far ones; at equal blending a longer list
has less other-class weight. With all ten classes every image has close neighbours in several classes, and nearest
pairs cross classes far more often (RESULTS_fmnist_neighbours.md). This run asks whether the four findings survive.

One class set, all ten classes. Lists of 100, 300 and 1000 images per class (1000, 3000, 10000 images), nested, made
by image_run.load_set with another seed. Onsets per list from that list's own spacing: r0 = c * h_n for c in REL
(image_sizes.REL), h_n = median half-distance to the nearest image of THAT list, any class. Starts: the first
N_STARTS images per class of the 100-per-class list, DRAWS noise draws each, the same starts and noise for every list
size and onset. Judge, sampler, weight tracking and the invalid rule are image_run.py's, called unchanged; the cell
loop is copied here only to also keep, per sample, the weight on each class and the judged class (the check stage
shows it returns image_run.run_cell's numbers).

Per cell and per start class: beta = mean weight off the largest image (the amount of blending), chi = mean weight on
other-class images (no judge), chi_hat = the same predicted at the onset, src = judged class changes, val = judged
confidence drops, and the 10 x 10 table of mean weight from start class to every class. "At blending L" = the onset
at which a list's mean beta first reaches L, by straight lines in log r0 between its own grid onsets; everything else
is read off at that onset the same way. Intervals: BOOT resamples of the starts within each class, the same resample
for every list size.

Stages:
  check      image_run's and image_sizes' checks, and this file's (chunked spacing, the cell loop against
             image_run.run_cell, tables and verdict logic on hand-built numbers)
  calibrate  what the pass marks were set from: the three finished runs' saved cells -> out/image10_calibration.txt
  predict    writes out/image10_predictions.txt; refuses once a result exists. Commit it before launching.
  smoke      one class PAIR OF THE FIRST RUN, tiny, end to end -> out/image10_smoke_*, and a timing probe on random
             lists of the full sizes (the ten-class lists are not touched)
  all        sampler (checkpoint after every cell), report -> out/image10_*; refuses without the predictions file
  report     the report again from the saved cells

  .venv/bin/python experiments/multifeature/image_ten.py --stage check
  caffeinate -i .venv/bin/python experiments/multifeature/image_ten.py --stage all --resume
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import image_run as ir  # noqa: E402
import image_sizes as isz  # noqa: E402

SET = "ten"
CLASSES10 = tuple(ir.data.CLASSES)
UPPER = ("T-shirt/top", "Pullover", "Coat", "Shirt")
SIZES10 = (100, 300, 1000)
SEED10 = ir.SEED + 20
REL = isz.REL
N_STARTS, DRAWS = 25, 8                 # per class; 2000 samples per cell (set from the smoke timing probe)
LEVELS = (0.15, 0.20, 0.25)
KEY = "b0.20"                           # the blending level of the predictions
ACTIVE, MIN_ACTIVE = 0.05, 6            # T1, T2: cells with chi at least ACTIVE; undecided under MIN_ACTIVE such cells
T1_LO, T1_HI = 0.8, 1.3
T2_LO, T2_HI = 0.7, 1.3
T3_LO, T3_HI = 0.04, 0.15
T4_RATIO = 0.75
T5_FROM, T5_WITHIN = 0.55, 0.65
BOOT = 1000
NAN = float("nan")
PREFIX = "image10_"
OLD_RUNS = isz.OLD_RUNS + (("image3_", dict(isz.SETS), isz.SEED3),)

PREDICTIONS = f"""\
PREDICTIONS for the ten-class image run (fixed before any result of this run existed). One list holds all ten
FashionMNIST classes; list sizes 100, 300, 1000 per class. beta = mean weight off the largest image; chi = mean weight
on other-class images (no judge); chi_hat = chi predicted at the onset; src = share of outputs judged to have changed
class. "At blending L" = the onset at which a list's beta first reaches L, interpolated on its own onsets.

Where the marks come from. The only calibration is the three finished runs, each on TWO classes (ten class pairs in
all; out/image10_calibration.txt), and the count of nearest pairs that cross class (RESULTS_fmnist_neighbours.md). No
ten-class sampler run exists. So every mark below is indirect: it assumes the pairs add up, which is the thing tested.

 (T1) The onset predictor carries over. In every cell with chi at least {ACTIVE}, chi_hat is between {T1_LO} and {T1_HI} of chi.
      Mark from: the two-class cells with chi at least {ACTIVE} have chi_hat / chi from 0.94 to 1.23; widened, because
      with ten classes the nearest pair should change more often during a run.
      Against: outside {T1_LO} to {T1_HI} in any such cell. Undecided under {MIN_ACTIVE} such cells.
 (T2) Class changes follow the other-class weight. In every cell with chi at least {ACTIVE}, src is between {T2_LO} and
      {T2_HI} of chi.
      Mark from: the same two-class cells have src / chi from 0.72 to 1.28. The weak part is the judge: for
      T-shirt/Shirt and Coat/Shirt (judge accuracy 0.86 and 0.90) src was 0.72 to 0.98 of chi, and a ten-way judge
      should be no better on those classes.
      Against: outside {T2_LO} to {T2_HI} in any such cell. Undecided under {MIN_ACTIVE} such cells.
 (T3) The window narrows but does not close. At blending 0.20 and 1000 per class, chi is between {T3_LO} and {T3_HI}.
      Mark from: the ten two-class pairs give 0.001 to 0.073 there (median 0.024). If the weight a class loses to
      each other class adds up, the mean over ten classes is 0.2 times the sum over all 45 pairs; the ten measured
      pairs alone sum to 0.285, which gives 0.057, and the 35 unmeasured pairs (guessed at 0.2 in all) bring it to
      about 0.10. The lower mark allows for less than additive, the upper for half as much again.
      Against: below {T3_LO} (ten classes are no worse than a middling pair) or above {T3_HI}. Undecided if the list
      does not reach blending 0.20.
 (T4) A longer list still lowers chi at equal blending. At blending 0.20, chi falls from 100 to 300 to 1000 per
      class, and chi at 1000 per class is at most {T4_RATIO} of chi at 100 per class.
      Mark from: the two-class ratio is 0.10 to 0.25 for the four far pairs and 0.35 to 0.61 for the six closer ones;
      summed over the ten pairs it is 0.47. Set looser, because with ten classes the share of nearest pairs that
      cross class falls less with list size (0.34 to 0.26 at sigma = 2, from 100 to 6000 per class).
      Against: not falling at either step, or a ratio above {T4_RATIO}. Undecided if a list does not reach blending 0.20.
 (T5) The upper-body classes do the crossing. At blending 0.20 and 1000 per class, starts in T-shirt/top, Pullover,
      Coat and Shirt (0.4 of the starts) carry at least {T5_FROM} of all other-class weight, and at least {T5_WITHIN} of
      their other-class weight lands on those same four classes.
      Mark from: the pair values, added per class, give about 0.7 and 0.85. Three of the six pairs among the four
      were never run, so this is the least calibrated of the five.
      Against: either share below its mark.
Guesses, reported but not pass marks: chi at r0 = h_n is 0.30 to 0.45 at every list size (from the share of
crossing nearest pairs at sigma = 4); Trouser and Bag keep chi under 0.03 at blending 0.20 and 1000 per class.
"""


def configure():
    """The configuration under test. image_run reads all three at call time."""
    ir.CLASS_SETS, ir.SEED, ir.SIZES = {SET: CLASSES10}, SEED10, SIZES10


# ------------------------------------------------------------------ lists
def spacing_chunked(Y, lab, k, chunk=2000):
    """image_sizes.spacing without the full distance matrix, plus per class: median half-distance to the nearest
    same-class and other-class image, and which class the nearest other-class image is in (rows: the image's class)."""
    N = len(Y)
    d_any, d_same, d_other = torch.empty(N), torch.empty(N), torch.empty(N)
    c_other = torch.empty(N, dtype=torch.long)
    for i in range(0, N, chunk):
        d = torch.cdist(Y[i:i + chunk], Y)
        r = torch.arange(len(d))
        d[r, i + r] = float("inf")
        same = lab[i:i + chunk, None] == lab[None]
        inf = torch.full_like(d, float("inf"))
        d_any[i:i + chunk] = d.min(1).values
        d_same[i:i + chunk] = torch.where(same, d, inf).min(1).values
        v, j = torch.where(~same, d, inf).min(1)
        d_other[i:i + chunk], c_other[i:i + chunk] = v, lab[j]
    med = lambda a: a.median().item() / 2
    by = [dict(h_same=med(d_same[lab == c]), h_other=med(d_other[lab == c])) for c in range(k)]
    nn = [[float(((lab == a) & (c_other == b)).sum()) / max(1, int((lab == a).sum())) for b in range(k)] for a in range(k)]
    return dict(h=med(d_any), h_same=med(d_same), h_other=med(d_other), cross0=float((d_other < d_same).float().mean()),
                by_class=by, nn_other=nn)


def judge_holdout(S, clf):
    """The judge on its held-out images: per class, the share put in each class."""
    k, per = S["k"], ir.N_RES
    ho = torch.cat([torch.arange(c * per + per - ir.N_HOLD, (c + 1) * per) for c in range(k)])
    cls, _ = ir.judge(clf, S["res_x"][ho])
    y = S["res_y"][ho]
    return [[float(((y == a) & (cls == b)).sum()) / ir.N_HOLD for b in range(k)] for a in range(k)]


# ------------------------------------------------------------------ the sampler
def run_cell10(S, clf, n, r0, starts, z, kappa=ir.KAPPA):
    """image_run.run_cell, also keeping per sample the weight on each class (cw; the weight left on x0 counted on the
    start class), the judged class of the output and of the start image."""
    Y, lab = S["lists"][n]
    E = ir.esf.EmpiricalScore(Y, lab, S["k"])
    s_cls = starts[:, 0]
    s_pos = ir.list_pos(n, s_cls, starts[:, 1], None)
    y0 = Y[s_pos]
    x0 = y0 + r0 * z
    rec = {key: [] for key in ("i1", "i2", "lam_hat", "unres_hat", "chi_hat", "beta_hat", "cross_hat", "chi", "beta", "a0",
                               "nswitch", "fin_cross", "err_id", "cw")}
    xs = []
    steps = 0
    for i in range(0, len(x0), ir.BATCH):
        sl = slice(i, i + ir.BATCH)
        _, idx, lam, unres = ir.predict_t(E, x0[sl], r0, kappa)
        chi_h, beta_h, cross_h = ir.summarize_pred(idx, lam, lab, s_pos[sl], s_cls[sl])
        x, W, a0, nsw, steps = ir.integrate_track(E, x0[sl], r0, kappa)
        chi, beta = ir.summarize_exact(W, a0, lab, s_pos[sl], s_cls[sl])
        _, _, fidx = ir.spl_track(E, x, ir.RHO * ir.RHO, kappa)
        fin_cross = (lab[fidx[:, 0]] != s_cls[sl]) | (lab[fidx[:, 1]] != s_cls[sl])
        err = (a0[:, None] * x0[sl] + W @ Y - x).abs().max(1).values
        cw = W @ E.onehot
        cw[torch.arange(len(cw)), s_cls[sl]] += a0
        for key, v in (("i1", idx[:, 0]), ("i2", idx[:, 1]), ("lam_hat", lam), ("unres_hat", unres), ("chi_hat", chi_h),
                       ("beta_hat", beta_h), ("cross_hat", cross_h), ("chi", chi), ("beta", beta), ("a0", a0),
                       ("nswitch", nsw), ("fin_cross", fin_cross), ("err_id", err), ("cw", cw)):
            rec[key].append(v)
        xs.append(x)
    x = torch.cat(xs)
    sc, st = ir.judge(clf, y0)
    oc, ot = ir.judge(clf, x)
    src, val = ir.invalid_rule(sc, st, oc, ot)
    rec = {key: torch.cat(v).numpy() for key, v in rec.items()}
    rec.update(src=src.numpy(), val=val.numpy(), out_top=ot.numpy(), start_top=st.numpy(), start_cls=s_cls.numpy(),
               start_j=starts[:, 1].numpy(), examples=x[:ir.N_EXAMPLES].numpy().astype(np.float16),
               out_cls=oc.numpy(), start_pred=sc.numpy())
    return rec, steps


def class_summary(rec, k):
    """Per start class: means of the cell's measures, the weight on every class (flow), the judged class (judged)."""
    sc = rec["start_cls"]
    m = lambda a, c: float(np.mean(np.asarray(a, float)[sc == c]))
    by = {f: [m(rec[f], c) for c in range(k)] for f in ("beta", "chi", "chi_hat", "src", "val")}
    flow = [[float(rec["cw"][sc == a, b].mean()) for b in range(k)] for a in range(k)]
    judged = [[float((rec["out_cls"][sc == a] == b).mean()) for b in range(k)] for a in range(k)]
    return dict(by_class=by, flow=flow, judged=judged, maj=float((rec["cw"].argmax(1) != sc).mean()))


def stage_sample(name, prefix, judge_prefix, say, resume, sizes, rel=REL, n_starts=N_STARTS, draws=DRAWS):
    path = ir.out("runs.json", prefix)
    raw = ir.out("raw", prefix)
    os.makedirs(raw, exist_ok=True)
    cfg = dict(kappa=ir.KAPPA, rho=ir.RHO, spe=ir.SPE, draws=draws, n_starts=n_starts, sizes=list(sizes), thr=ir.THR,
               rel=list(rel), seed=ir.SEED, classes=list(ir.CLASS_SETS[name]))
    state = dict(config=cfg, sets={}, cells={})
    if os.path.exists(path):
        if not resume:
            raise SystemExit(f"{path} exists: pass --resume to continue it, or move it away")
        state = json.load(open(path))
        if state["config"] != cfg:
            raise SystemExit(f"{path} was made with another configuration: {state['config']}; move it away")
    t_all = time.time()
    S = ir.load_set(name)
    k = S["k"]
    clf, acc = ir.get_judge(name, S, judge_prefix, say)
    if name not in state["sets"]:
        t0 = time.time()
        sp = {n: spacing_chunked(*S["lists"][n], k) for n in sizes}
        state["sets"][name] = dict(names=list(S["names"]), judge_acc=acc, judge_holdout=judge_holdout(S, clf),
                                   spacing={str(n): sp[n] for n in sizes},
                                   onsets={str(n): [c * sp[n]["h"] for c in rel] for n in sizes})
        ir.atomic_json(state, path)
        say(f"   {name}: h_n " + ", ".join(f"{n}: {sp[n]['h']:.3f}" for n in sizes) + "; other-class over same-class "
            + ", ".join(f"{sp[n]['h_other'] / sp[n]['h_same']:.2f}" for n in sizes) + f" ({time.time() - t0:.0f} s)")
    starts, z = ir.starts_and_noise(n_starts, draws, k, ir.SEED + ir.CLASS_SETS_ORDER(name))
    for n in sizes:
        onsets = state["sets"][name]["onsets"][str(n)]
        for i, r0 in enumerate(onsets):
            key = ir.cell_key(name, n, i)
            if key in state["cells"] and os.path.exists(os.path.join(raw, key + ".npz")):
                continue
            t0 = time.time()
            rec, steps = run_cell10(S, clf, n, r0, starts, z)
            ir.atomic_npz(os.path.join(raw, key + ".npz"), **rec)
            summ = ir.cell_summary(rec, r0, steps, time.time() - t0)
            summ.update(set=name, size=n, onset_i=i, rel=rel[i], **class_summary(rec, k))
            state["cells"][key] = summ
            ir.atomic_json(state, path)
            say(f"   {key}: r0 {r0:.3f} = {rel[i]:.2f} h_n, beta {summ['beta']:.3f}, chi {summ['chi']:.3f}, chi_hat "
                f"{summ['chi_hat']:.3f}, src {summ['src']:.3f}, {summ['secs']:.0f} s (total {time.time() - t_all:.0f} s)")
    return state


# ------------------------------------------------------------------ reading the saved cells
FIELDS = ("beta", "chi", "chi_hat", "src", "val", "inv", "maj")


def per_start(rec, draws, k):
    """Means over the noise draws of each start (the samples of a cell are start-major)."""
    sj, sc = rec["start_j"].reshape(-1, draws), rec["start_cls"].reshape(-1, draws)
    if not ((sj == sj[:, :1]).all() and (sc == sc[:, :1]).all()):
        raise SystemExit("samples are not grouped by start")
    g = lambda a: np.asarray(a, float).reshape(-1, draws).mean(1)
    cw = rec["cw"].astype(float)
    src, chi = rec["src"].astype(bool), rec["chi"]
    hi, lo = chi >= 0.9, chi < 0.01
    return dict(beta=g(rec["beta"]), chi=g(chi), chi_hat=g(rec["chi_hat"]), src=g(src), val=g(rec["val"]),
                inv=g(src | rec["val"].astype(bool)), maj=g(cw.argmax(1) != rec["start_cls"]),
                cw=cw.reshape(-1, draws, k).mean(1), jc=np.eye(k)[rec["out_cls"]].reshape(-1, draws, k).mean(1),
                cls=sc[:, 0], jd=np.array([hi.sum(), (src & hi).sum(), lo.sum(), (src & lo).sum()], float))


def load_lists(prefix, runs, name):
    """{size: dict(r0 [K], cls [S], per field [K onsets, S starts], cw and jc [K, S, k], jd [K, 4])}."""
    D = {}
    draws, k = runs["config"]["draws"], len(runs["config"]["classes"])
    for n in runs["config"]["sizes"]:
        cs = sorted((c for c in runs["cells"].values() if c["set"] == name and c["size"] == n), key=lambda c: c["r0"])
        if not cs:
            continue
        ps = [per_start(dict(np.load(os.path.join(ir.out("raw", prefix), ir.cell_key(name, n, c["onset_i"]) + ".npz"))), draws, k)
              for c in cs]
        cls = ps[0]["cls"]
        if not (cls == np.repeat(np.arange(k), len(cls) // k)).all():
            raise SystemExit("starts are not in class blocks of equal size")
        D[n] = dict(r0=np.array([c["r0"] for c in cs]), cls=cls,
                    **{f: np.stack([p[f] for p in ps]) for f in FIELDS + ("cw", "jc", "jd")})
    return D


# ------------------------------------------------------------------ the measures
def interp_rows(x, lx, a):
    """a [K, ...] at increasing lx: the straight-line value at x (x inside the grid)."""
    j = int(np.clip(np.searchsorted(lx, x) - 1, 0, len(lx) - 2))
    w = float(np.clip((x - lx[j]) / (lx[j + 1] - lx[j]), 0.0, 1.0))
    return (1 - w) * a[j] + w * a[j + 1]


def reduce(d, k, idx=None):
    """Means over starts, per onset: each field over all starts [K] and per start class (name + '_c') [K, k]; flow and
    judged [K, k, k] (rows: start class). idx: a resample of the starts that keeps the class blocks."""
    K, S = d["beta"].shape
    per = S // k
    idx = np.arange(S) if idx is None else idx
    R = {}
    for f in FIELDS:
        a = d[f][:, idx].reshape(K, k, per)
        R[f], R[f + "_c"] = a.mean((1, 2)), a.mean(2)
    R["flow"] = d["cw"][:, idx].reshape(K, k, per, k).mean(2)
    R["judged"] = d["jc"][:, idx].reshape(K, k, per, k).mean(2)
    return R


def measures(D, h, k, idx=None):
    """Per list size: the largest beta, and everything of reduce() read off at blending LEVELS and at r0 = h_n."""
    M = {}
    for n, d in D.items():
        R, lx = reduce(d, k, idx), np.log(d["r0"])
        pts = {f"b{lv:.2f}": isz.first_reach(lx, R["beta"], lv) for lv in LEVELS}
        lh = math.log(h[n])
        pts["h"] = lh if lx[0] - 1e-9 <= lh <= lx[-1] + 1e-9 else NAN
        M[n] = dict(peak=float(R["beta"].max()),
                    at={tag: None if x != x else dict(r0=math.exp(x), **{f: interp_rows(x, lx, a) for f, a in R.items()})
                        for tag, x in pts.items()})
    return M


def group_shares(flow, names, group=UPPER):
    """(share of all other-class weight that comes from starts in `group`, share of that weight landing in `group`)."""
    U = [i for i, nm in enumerate(names) if nm in group]
    if len(U) < 2 or len(U) == len(names):
        return NAN, NAN
    off = np.array(flow, float)
    np.fill_diagonal(off, 0.0)
    tot, frm = off.sum(), off[U].sum()
    return (float(frm / tot) if tot > 0 else NAN), (float(off[np.ix_(U, U)].sum() / frm) if frm > 0 else NAN)


def at_key(M, n, f, key=KEY):
    a = M[n]["at"][key]
    return NAN if a is None else float(a[f])


def fin(*v):
    return all(x == x for x in v)


def verdicts(M, cells, names):
    """Each value: (holds, text); holds is True, False or None (undecided). The largest list is the headline list."""
    sizes = sorted(M)
    big = sizes[-1]
    V = {}
    act = [c for c in cells if c["chi"] >= ACTIVE]
    for tag, f, lo, hi in (("T1", "chi_hat", T1_LO, T1_HI), ("T2", "src", T2_LO, T2_HI)):
        r = [c[f] / c["chi"] for c in act]
        d = [abs(c[f] - c["chi"]) for c in act]
        V[tag] = (None if len(act) < MIN_ACTIVE else bool(lo <= min(r) and max(r) <= hi),
                  f"{f} over chi in the {len(act)} of {len(cells)} cells with chi >= {ACTIVE}: "
                  + (f"{min(r):.2f} to {max(r):.2f} (median {np.median(r):.2f}); |{f} - chi| median {np.median(d):.3f}, "
                     f"largest {max(d):.3f}" if act else "none") + f"; mark {lo} to {hi}")
    c = at_key(M, big, "chi")
    V["T3"] = (None if not fin(c) else bool(T3_LO <= c <= T3_HI),
               f"chi at blending {KEY[1:]}, {big} per class: " + (f"{c:.3f}" if fin(c) else "not reached") + f"; mark {T3_LO} to {T3_HI}")
    cs = [at_key(M, n, "chi") for n in sizes]
    ok = None if not fin(*cs) else bool(all(b < a for a, b in zip(cs, cs[1:])) and cs[-1] <= T4_RATIO * cs[0])
    V["T4"] = (ok, f"chi at blending {KEY[1:]}, " + " / ".join(str(n) for n in sizes) + " per class: "
               + " / ".join(f"{v:.3f}" if fin(v) else "not reached" for v in cs)
               + (f"; largest over smallest list {cs[-1] / cs[0]:.2f}" if fin(*cs) and cs[0] > 0 else "") + f"; mark {T4_RATIO}")
    a = M[big]["at"][KEY]
    f1, f2 = group_shares(a["flow"], names) if a is not None else (NAN, NAN)
    V["T5"] = (None if not fin(f1, f2) else bool(f1 >= T5_FROM and f2 >= T5_WITHIN),
               f"at blending {KEY[1:]}, {big} per class: upper-body starts carry "
               + (f"{f1:.2f} of the other-class weight (mark {T5_FROM}); {f2:.2f} of theirs lands on upper-body classes "
                  f"(mark {T5_WITHIN})" if fin(f1, f2) else "n/a (not reached, or the class set has no such group)"))
    return V


def bootstrap(D, h, k, names, seed=0, n_boot=BOOT):
    """95% intervals over starts resampled within each class (the same resample for every list size)."""
    sizes = sorted(D)
    S = D[sizes[0]]["beta"].shape[1]
    per = S // k
    rng = np.random.default_rng(seed)
    q = {f"chi at blending {KEY[1:]}, n={n}": [] for n in sizes}
    q.update({"T4 ratio, largest over smallest list": [], "T5 share from upper-body starts": [], "T5 share landing on upper-body": []})
    for _ in range(n_boot):
        idx = (np.arange(k)[:, None] * per + rng.integers(0, per, (k, per))).ravel()
        M = measures(D, h, k, idx)
        cs = [at_key(M, n, "chi") for n in sizes]
        for n, v in zip(sizes, cs):
            q[f"chi at blending {KEY[1:]}, n={n}"].append(v)
        q["T4 ratio, largest over smallest list"].append(cs[-1] / cs[0] if fin(cs[0], cs[-1]) and cs[0] > 0 else NAN)
        a = M[sizes[-1]]["at"][KEY]
        f1, f2 = group_shares(a["flow"], names) if a is not None else (NAN, NAN)
        q["T5 share from upper-body starts"].append(f1)
        q["T5 share landing on upper-body"].append(f2)
    res = {}
    for key, v in q.items():
        v = np.array(v, float)
        good = v[v == v]
        res[key] = ((float(np.percentile(good, 2.5)), float(np.percentile(good, 97.5)), len(good) / len(v))
                    if len(good) >= 0.5 * len(v) else (NAN, NAN, len(good) / len(v)))
    return res


def short(nm):
    return nm.replace("-", "").replace("/top", "").replace("Ankle ", "")[:6]


def table(out, T, names, title, digits=3):
    out(f"   {title}")
    out("      " + " " * 7 + " ".join(f"{short(b):>6}" for b in names))
    for a, row in zip(names, T):
        out("      " + f"{short(a):<7}" + " ".join(f"{v:6.{digits}f}" for v in row))


def report(D, info, cells, path, head, say):
    """D: load_lists(); info: runs['sets'][name]; cells: the cell summaries of runs.json."""
    names = info["names"]
    k = len(names)
    lines = [head, ""]
    out = lambda s="": lines.append(s)
    sp = {int(n): v for n, v in info["spacing"].items()}
    h = {n: v["h"] for n, v in sp.items()}
    sizes = sorted(D)
    big = sizes[-1]
    M = measures(D, h, k)
    B = bootstrap(D, h, k, names)
    f3 = lambda v: "  n/a" if v != v else f"{v:.3f}"

    out(f"== The list: {k} classes ({', '.join(names)}); judge held-out accuracy {info['judge_acc']:.4f}")
    out("   judge accuracy per class: " + ", ".join(f"{short(nm)} {info['judge_holdout'][c][c]:.2f}" for c, nm in enumerate(names)))
    out("   list spacing (median half-distance to the nearest image: any class / same / other; other over same; share of "
        "images whose nearest image is another class):")
    for n, v in sp.items():
        out(f"      n={n:5d}: {v['h']:.3f} / {v['h_same']:.3f} / {v['h_other']:.3f}; {v['h_other'] / v['h_same']:.2f}; {v['cross0']:.3f}")
    out(f"   per class at {big} per class, other-class over same-class nearest distance: "
        + ", ".join(f"{short(nm)} {sp[big]['by_class'][c]['h_other'] / sp[big]['by_class'][c]['h_same']:.2f}" for c, nm in enumerate(names)))
    table(out, sp[big]["nn_other"], names, f"class of the nearest other-class image, {big} per class (rows: the image's class; no sampler)", 2)
    out()
    out("== Per cell (all start classes together; maj = share of outputs whose largest class weight is another class)")
    out("   n/class  r0/h_n    r0    beta    chi  chi_hat    src    val  invalid    maj  switched")
    for n in sizes:
        for c in sorted((c for c in cells if c["size"] == n), key=lambda c: c["r0"]):
            out(f"   {n:6d}  {c['r0'] / h[n]:6.3f} {c['r0']:6.3f}  {c['beta']:.3f}  {c['chi']:.3f}   {c['chi_hat']:.3f}  {c['src']:.3f}  "
                f"{c['val']:.3f}   {c['inv']:.3f}  {c['maj']:.3f}    {c['switched']:.2f}")
    out()
    out("== Read off at equal blending and at r0 = h_n")
    for n in sizes:
        out(f"   n={n:5d}: largest beta {M[n]['peak']:.3f}")
        for tag, a in M[n]["at"].items():
            lab = f"blending {tag[1:]}" if tag != "h" else "r0 = h_n     "
            out(f"      {lab}: " + ("not reached" if a is None else
                                    f"r0 {a['r0']:.3f} ({a['r0'] / h[n]:.2f} h_n), chi {a['chi']:.3f}, chi_hat {a['chi_hat']:.3f}, "
                                    f"src {a['src']:.3f}, val {a['val']:.3f}, invalid {a['inv']:.3f}"))
    out("   two-class runs for comparison, chi at blending 0.20 and 1000 per class: 0.001 to 0.073 over ten pairs, "
        "median 0.024 (out/image10_calibration.txt)")
    out()
    out(f"== Per start class at blending {KEY[1:]} (the onset where the list's mean beta reaches it)")
    for n in sizes:
        a = M[n]["at"][KEY]
        if a is None:
            out(f"   n={n}: not reached")
            continue
        out(f"   n={n}:  class     beta    chi  chi_hat    src    val")
        for c, nm in enumerate(names):
            out(f"           {short(nm):<7} {a['beta_c'][c]:.3f}  {a['chi_c'][c]:.3f}   {a['chi_hat_c'][c]:.3f}  {a['src_c'][c]:.3f}  {a['val_c'][c]:.3f}")
    out()
    for tag in (KEY, "h"):
        a = M[big]["at"][tag]
        if a is None:
            continue
        where = f"blending {tag[1:]}" if tag != "h" else "r0 = h_n"
        table(out, a["flow"], names, f"mean weight from start class (rows) to class (columns), {big} per class, at {where}")
        off = np.array(a["flow"], float)
        np.fill_diagonal(off, 0.0)
        top = sorted(((off[i, j], i, j) for i in range(k) for j in range(k) if i != j), reverse=True)[:8]
        out("      largest: " + ", ".join(f"{short(names[i])}->{short(names[j])} {v:.3f}" for v, i, j in top))
        f1, f2 = group_shares(a["flow"], names)
        if fin(f1, f2):
            out(f"      upper-body starts carry {f1:.3f} of the other-class weight; {f2:.3f} of theirs lands on upper-body classes")
        table(out, a["judged"], names, f"judged class of the output by start class, {big} per class, at {where}")
        out()
    out("== The judge against the weights, samples pooled over onsets")
    for n in sizes:
        j = D[n]["jd"].sum(0)
        out(f"   n={n:5d}: outputs with chi >= 0.9 judged as changed class: " + (f"{j[1] / j[0]:.3f} of {int(j[0])}" if j[0] else "none")
            + "; outputs with chi < 0.01 judged as changed class: " + (f"{j[3] / j[2]:.3f} of {int(j[2])}" if j[2] else "none"))
    out()
    out(f"== 95% intervals over starts ({BOOT} resamples within each class)")
    for key, (a, b, share) in B.items():
        out(f"   {key}: " + (f"{a:.3f} to {b:.3f}" if fin(a, b) else "n/a") + f" (defined in {share:.2f} of resamples)")
    out()
    out("== Guesses (not pass marks)")
    out("   chi at r0 = h_n, guessed 0.30 to 0.45: " + ", ".join(f"n={n}: {f3(at_key(M, n, 'chi', 'h'))}" for n in sizes))
    a = M[big]["at"][KEY]
    if a is not None:
        out(f"   chi at blending {KEY[1:]}, {big} per class, guessed under 0.03: "
            + ", ".join(f"{nm} {a['chi_c'][c]:.3f}" for c, nm in enumerate(names) if nm in ("Trouser", "Bag")))
    out()
    V = verdicts(M, cells, names)
    word = {True: "HOLDS", False: "FAILS", None: "UNDECIDED"}
    out("== The predictions")
    for key, (ok, text) in V.items():
        out(f"   ({key}) {word[ok]}: {text}")
    out(f"   label-tracking identity on every run: largest |a0 x0 + W Y - x| = {max(c['err_id_max'] for c in cells):.2e}")
    text = "\n".join(lines) + "\n"
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)
    for s in lines[-(len(V) + 2):]:
        say(s)
    return V, M, B


def jsonable(o):
    if isinstance(o, dict):
        return {str(key): jsonable(v) for key, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def report_from(prefix, name, path, head, say):
    runs = json.load(open(ir.out("runs.json", prefix)))
    cells = [c for c in runs["cells"].values() if c["set"] == name]
    V, M, B = report(load_lists(prefix, runs, name), runs["sets"][name], cells, path, head, say)
    return V, M, B, runs


# ------------------------------------------------------------------ calibration (the finished two-class runs)
def calibrate(say):
    L = [f"Calibration for the ten-class image run ({ir.stamp()}): what its pass marks were set from. Every number is",
         "from the three finished runs, each on two classes; they are not evidence for the ten-class predictions.", ""]
    w = L.append
    w(f"== T1, T2: per cell with chi >= {ACTIVE}, chi_hat over chi and src (judged class changes) over chi")
    lo1 = hi1 = lo2 = hi2 = None
    for prefix, sets, seed in OLD_RUNS:
        runs = json.load(open(ir.out("runs.json", prefix)))
        for name in sets:
            A = [c for c in runs["cells"].values() if c["set"] == name and c["chi"] >= ACTIVE]
            if not A:
                w(f"   {prefix}{name}: no such cell")
                continue
            r1, r2 = [c["chi_hat"] / c["chi"] for c in A], [c["src"] / c["chi"] for c in A]
            w(f"   {prefix}{name:<15} judge {runs['sets'][name]['judge_acc']:.3f}, {len(A):2d} cells: chi_hat/chi {min(r1):.2f} to "
              f"{max(r1):.2f}; src/chi {min(r2):.2f} to {max(r2):.2f}")
            lo1, hi1 = min(r1 + [lo1 or 9]), max(r1 + [hi1 or 0])
            lo2, hi2 = min(r2 + [lo2 or 9]), max(r2 + [hi2 or 0])
    w(f"   all: chi_hat/chi {lo1:.2f} to {hi1:.2f}; src/chi {lo2:.2f} to {hi2:.2f}")
    w("")
    w("== T3, T4: chi at blending 0.20 per class pair (image_sizes.measures on each run's saved cells)")
    keep = ir.CLASS_SETS, ir.SEED
    tot = {100: 0.0, 1000: 0.0}
    vals, ratios = [], []
    for prefix, sets, seed in OLD_RUNS:
        ir.CLASS_SETS, ir.SEED = dict(sets), seed
        runs = json.load(open(ir.out("runs.json", prefix)))
        for name in sets:
            if "spacing" in runs["sets"][name]:
                h = {int(n): v["h"] for n, v in runs["sets"][name]["spacing"].items()}
            else:
                h = {n: v["h"] for n, v in isz.spacing(ir.load_set(name), runs["config"]["sizes"]).items()}
            Mo = isz.measures(isz.load_pair(prefix, runs, name), h)
            a, b = Mo[100]["chi_lo"], Mo[1000]["chi_lo"]
            w(f"   {prefix}{name:<15} 100 per class {a:.3f}, 1000 per class {b:.3f}, ratio {b / a:.2f}")
            tot[100] += a
            tot[1000] += b
            vals.append(b)
            ratios.append(b / a)
    ir.CLASS_SETS, ir.SEED = keep
    w(f"   1000 per class: {min(vals):.3f} to {max(vals):.3f}, median {np.median(vals):.3f}; ratios {min(ratios):.2f} to {max(ratios):.2f}")
    w(f"   sum over the ten pairs: 100 per class {tot[100]:.3f}, 1000 per class {tot[1000]:.3f}, ratio {tot[1000] / tot[100]:.2f}")
    w(f"   if pairs add up, the ten-class mean chi is 0.2 x the sum over all 45 pairs; the ten measured pairs alone give "
      f"{0.2 * tot[1000]:.3f} at 1000 per class")
    w("")
    w("== T5: no direct calibration. Of the six pairs among T-shirt/top, Pullover, Coat and Shirt, three were run")
    w("   (T-shirt/Shirt, Coat/Shirt, Pullover/Coat); they are the three largest values above.")
    text = "\n".join(L) + "\n"
    with open(ir.out("calibration.txt", PREFIX), "w") as f:
        f.write(text)
    for s in L:
        say(s)


# ------------------------------------------------------------------ checks
def check(say):
    ok = True

    def expect(name, got, want, tol=None):
        nonlocal ok
        if tol is None:
            good = got == want
        else:
            g, wv = np.asarray(got, float), np.asarray(want, float)
            good = bool(np.all((np.abs(g - wv) <= tol) | ((g != g) & (wv != wv))))
        ok &= good
        say(f"   {'ok  ' if good else 'FAIL'} {name}: got {got}, want {want}")

    say("== check (image_ten): spacing in chunks")
    Y = torch.zeros(5, 784)
    Y[0, 0], Y[1, 0], Y[2, 0], Y[3, 0], Y[4, 0] = 0.0, 1.0, 1.2, 1.5, -0.4
    lab = torch.tensor([0, 0, 0, 1, 2])
    sp = spacing_chunked(Y, lab, 3, chunk=2)
    expect("hand-built list of 5, chunk 2: h (nearest 0.4, 0.2, 0.2, 0.3, 0.4 halved), share with another class nearest",
           [sp["h"], sp["cross0"]], [0.15, 0.6], 1e-6)
    expect("nearest other-class image of the class-0 images (at 0, 1, 1.2): class 2, 1, 1", sp["nn_other"][0], [0.0, 2 / 3, 1 / 3], 1e-9)
    S = ir.load_set("sneaker_boot")
    ref = isz.spacing(S, (100, 1000))
    for n in (100, 1000):
        sp = spacing_chunked(*S["lists"][n], 2, chunk=300)
        expect(f"sneaker_boot, {n} per class, chunk 300, against image_sizes.spacing: h, h_same, h_other",
               [round(sp[f], 4) for f in ("h", "h_same", "h_other")], [round(ref[n][f], 4) for f in ("h", "h_same", "h_other")], 2e-3)

    say("== check (image_ten): the cell loop against image_run.run_cell (first-run pair, 100 per class)")
    clf = ir.classifier.SmallCNN(2).eval()
    starts, z = ir.starts_and_noise(5, 2, 2, 7)
    r0 = 0.8 * ref[100]["h"]
    a, _ = ir.run_cell(S, clf, 100, r0, starts, z)
    b, _ = run_cell10(S, clf, 100, r0, starts, z)
    expect("largest difference over every field image_run.run_cell returns",
           max(float(np.abs(a[f].astype(float) - b[f].astype(float)).max()) for f in a), 0.0, 1e-6)
    own = b["cw"][np.arange(len(starts)), b["start_cls"]]
    expect("class weights: largest |sum - 1|, largest |1 - own-class weight - chi|",
           [float(np.abs(b["cw"].sum(1) - 1).max()), float(np.abs(1 - own - b["chi"]).max())], [0, 0], 2e-3)

    say("== check (image_ten): tables on a hand-built cell (3 classes, 2 starts per class, 1 draw)")
    cw = np.array([[1, 0, 0], [0.6, 0.4, 0], [0, 1, 0], [0.2, 0.8, 0], [0, 0, 1], [0, 0.5, 0.5]], float)
    rec = dict(start_cls=np.array([0, 0, 1, 1, 2, 2]), start_j=np.array([0, 1, 0, 1, 0, 1]), cw=cw,
               chi=np.array([0, 0.4, 0, 0.2, 0, 0.5]), chi_hat=np.array([0, 0.5, 0, 0.2, 0, 0.5]), beta=np.array([0, 0.4, 0, 0.2, 0, 0.5]),
               src=np.array([0, 1, 0, 0, 0, 1], bool), val=np.zeros(6, bool), out_cls=np.array([0, 1, 1, 1, 2, 1]))
    cs = class_summary(rec, 3)
    expect("flow from class 0, from class 2; judged from class 0", [cs["flow"][0], cs["flow"][2], cs["judged"][0]],
           [[0.8, 0.2, 0.0], [0.0, 0.25, 0.75], [0.5, 0.5, 0.0]], 1e-12)
    expect("chi per start class", cs["by_class"]["chi"], [0.2, 0.1, 0.25], 1e-12)
    names3 = ["T-shirt/top", "Shirt", "Bag"]
    expect("group shares (T-shirt and Shirt are the group): from the group 0.3 of 0.55; of that, 0.3 lands in it",
           list(group_shares(cs["flow"], names3)), [0.3 / 0.55, 1.0], 1e-12)
    expect("no group in a two-class set: n/a", list(group_shares([[0.9, 0.1], [0.2, 0.8]], ["Sneaker", "Ankle boot"])), [NAN, NAN], 0)

    say("== check (image_ten): measures on hand-built lists (beta and chi straight in log r0)")
    def lists(chi_slope, k=3, per=2, K=5):
        D = {}
        for j, n in enumerate((100, 300, 1000)):
            r0 = np.exp(np.linspace(0.0, 2.0, K))
            beta = 0.05 + 0.1 * np.log(r0) * (1 + 0.5 * j)
            chi = chi_slope[j] * np.log(r0)
            cwk = np.zeros((K, k * per, k))
            for c in range(k):
                cwk[:, c * per:(c + 1) * per, c] = (1 - chi)[:, None]
                cwk[:, c * per:(c + 1) * per, (c + 1) % k] = chi[:, None]
            D[n] = dict(r0=r0, cls=np.repeat(np.arange(k), per), cw=cwk, jc=cwk, jd=np.zeros((K, 4)),
                        **{f: np.repeat((beta if f == "beta" else chi)[:, None], k * per, 1) for f in FIELDS})
        return D
    D = lists((0.04, 0.03, 0.02))
    h = {n: math.exp(1.0) for n in D}
    M = measures(D, h, 3)
    expect("blending 0.20 is reached at log r0 = 1.5, 1.0, 0.75; chi there; chi at r0 = h_n",
           [at_key(M, n, "chi") for n in D] + [at_key(M, n, "chi", "h") for n in D], [0.06, 0.03, 0.015, 0.04, 0.03, 0.02], 1e-9)
    expect("the flow at blending 0.20 in the largest list: own class 0.985, the next class 0.015",
           [M[1000]["at"][KEY]["flow"][0][0], M[1000]["at"][KEY]["flow"][0][1], M[1000]["at"][KEY]["flow"][2][0]], [0.985, 0.015, 0.015], 1e-9)
    expect("blending 0.25 is past the grid's reach in none of them; blending 0.15 at log r0 = 1 in the smallest",
           [M[100]["at"]["b0.15"]["r0"], M[1000]["at"]["b0.25"] is not None], [math.e, 1.0], 1e-9)
    expect("a resample that keeps the class blocks changes nothing", at_key(measures(D, h, 3, np.array([1, 1, 2, 3, 5, 4])), 1000, "chi"), 0.015, 1e-9)
    Bq = bootstrap(D, h, 3, names3, n_boot=5)
    expect("bootstrap of identical starts: the ratio's interval is the point 0.25", list(Bq["T4 ratio, largest over smallest list"]), [0.25, 0.25, 1.0], 1e-9)

    say("== check (image_ten): the verdict logic")
    names = list(CLASSES10)
    U = [names.index(u) for u in UPPER]

    def build(chis=(0.16, 0.12, 0.08), frm=0.7, within=0.8, reach=True):
        Mv = {}
        for n, c in zip(SIZES10, chis):
            F = np.zeros((10, 10))
            for a in range(10):
                ca = 10 * c * (frm / 4 if a in U else (1 - frm) / 6)        # the classes' chi average to c
                ins = [b for b in U if b != a]
                outs = [b for b in range(10) if b not in U and b != a]
                for b in ins:
                    F[a, b] = ca * (within if a in U else 0.5) / len(ins)
                for b in outs:
                    F[a, b] = ca * ((1 - within) if a in U else 0.5) / len(outs)
                F[a, a] = 1 - ca
            Mv[n] = dict(peak=0.3, at={KEY: dict(chi=c, flow=F) if reach or n != 100 else None})
        return Mv

    def cells(r1=1.1, r2=0.9, n=8):
        return [dict(chi=0.01, chi_hat=0.05, src=0.0)] + [dict(chi=0.1 + 0.01 * i, chi_hat=r1 * (0.1 + 0.01 * i), src=r2 * (0.1 + 0.01 * i))
                                                         for i in range(n)]
    hold = lambda Mv, cl: [verdicts(Mv, cl, names)[key][0] for key in ("T1", "T2", "T3", "T4", "T5")]
    expect("a well-behaved run: every prediction holds (the cell under the chi cut-off is ignored)", hold(build(), cells()), [True] * 5)
    expect("chi_hat 1.4 of chi fails T1 only", hold(build(), cells(r1=1.4)), [False, True, True, True, True])
    expect("src 0.6 of chi fails T2 only", hold(build(), cells(r2=0.6)), [True, False, True, True, True])
    expect("five active cells: T1 and T2 undecided", hold(build(), cells(n=5))[:2], [None, None])
    expect("chi 0.03 at the largest list fails T3 (T4 still holds)", hold(build(chis=(0.16, 0.12, 0.03)), cells())[2:4], [False, True])
    expect("chi 0.16 at the largest list fails T3 and T4", hold(build(chis=(0.17, 0.165, 0.16)), cells())[2:4], [False, False])
    expect("a rise from 100 to 300 per class fails T4 only", hold(build(chis=(0.16, 0.17, 0.08)), cells()), [True, True, True, False, True])
    expect("a ratio of 0.8 fails T4 only", hold(build(chis=(0.15, 0.13, 0.12)), cells()), [True, True, True, False, True])
    expect("the smallest list never reaches the blending: T4 undecided, the rest decided", hold(build(reach=False), cells()), [True, True, True, None, True])
    expect("upper-body starts carry half the weight: T5 fails", hold(build(frm=0.5), cells())[4], False)
    expect("half of their weight lands outside: T5 fails", hold(build(within=0.5), cells())[4], False)
    f1, f2 = group_shares(build()[1000]["at"][KEY]["flow"], names)
    expect("the built table has the shares it was built with", [f1, f2], [0.7, 0.8], 1e-9)

    say("== check (image_ten): per-start means")
    rec = dict(start_j=np.array([0, 0, 0, 0]), start_cls=np.array([0, 0, 1, 1]), chi=np.array([0.0, 1.0, 0.0, 0.0]),
               chi_hat=np.array([0.0, 0.8, 0.0, 0.0]), beta=np.array([0.2, 0.0, 0.0, 0.3]), src=np.array([False, True, True, False]),
               val=np.array([False, False, False, True]), cw=np.array([[1, 0], [0, 1], [0, 1], [0.4, 0.6]], np.float32),
               out_cls=np.array([0, 1, 0, 1]))
    ps = per_start(rec, 2, 2)
    expect("two starts, two draws each: chi, invalid, majority in another class, weight on class 0",
           [list(ps["chi"]), list(ps["inv"]), list(ps["maj"]), [round(float(v), 6) for v in ps["cw"][:, 0]]], [[0.5, 0.0], [0.5, 1.0], [0.5, 0.0], [0.5, 0.2]])
    expect("judge against weights: 1 output with chi >= 0.9, judged changed; 3 with chi < 0.01, 1 judged changed", list(ps["jd"]), [1.0, 1.0, 3.0, 1.0])
    say(f"   checks {'passed' if ok else 'FAILED'}")
    return ok


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="check", choices=("check", "calibrate", "predict", "smoke", "all", "report"))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    os.makedirs(ir.OUT, exist_ok=True)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say(f"Experiment A, ten-class image run, stage {args.stage} ({ir.stamp()}, {torch.get_num_threads()} threads)")
    t0 = time.time()
    heavy = args.stage in ("check", "smoke", "all")
    if not ((not heavy or (ir.check(say) and isz.check(say))) and check(say)):
        sys.exit("checks failed: nothing run")
    say(f"   checks passed, {time.time() - t0:.0f} s")
    pred_path = ir.out("predictions.txt", PREFIX)
    if args.stage == "check":
        return
    if args.stage == "calibrate":
        calibrate(say)
        return
    if args.stage == "predict":
        if os.path.exists(ir.out("runs.json", PREFIX)):
            sys.exit("results exist: the predictions cannot be written now")
        if os.path.exists(pred_path):
            sys.exit(f"{pred_path} exists")
        with open(pred_path, "w") as f:
            f.write(f"Written {ir.stamp()}, before any result of the ten-class image run existed.\n\n{PREDICTIONS}")
        say(f"   predictions written to {pred_path}; commit it before launching --stage all")
        return
    if args.stage == "smoke":                               # a first-run pair and random lists: the ten-class lists are not touched
        prefix = PREFIX + "smoke_"
        if os.path.exists(ir.out("runs.json", prefix)):
            os.remove(ir.out("runs.json", prefix))
        ir.SIZES = (100, 300)
        stage_sample("sneaker_boot", prefix, "image_", say, False, sizes=ir.SIZES, rel=(0.4, 0.7, 1.0), n_starts=6, draws=2)
        report_from(prefix, "sneaker_boot", ir.out("report.txt", prefix), f"Smoke test of image_ten.py ({ir.stamp()}).", say)
        batches = math.ceil(len(CLASSES10) * N_STARTS * DRAWS / ir.BATCH)
        est = 0.0
        g = torch.Generator().manual_seed(0)
        for n, hn in zip(SIZES10, (4.4, 4.0, 3.6)):         # h_n guessed from the two-class lists; it only sets the step count
            N = n * len(CLASSES10)
            Yr = torch.rand(N, 784, generator=g) * 2 - 1
            E = ir.esf.EmpiricalScore(Yr, torch.arange(N) % 10, 10)
            tb = time.time()
            _, _, _, _, steps = ir.integrate_track(E, Yr[:ir.BATCH] + hn * torch.randn(ir.BATCH, 784, generator=g), hn, rho=hn / math.e)
            per = (time.time() - tb) / steps
            total = sum(len(ir.sigma_grid(c * hn)) - 1 for c in REL)
            est += total * batches * per
            say(f"   timing probe: one tracked Heun step, batch {ir.BATCH}, random list of {N}: {per * 1000:.1f} ms; "
                f"{total} steps over the {len(REL)} onsets, {batches} batches")
        say(f"   estimate for the full run ({len(SIZES10)} list sizes x {len(REL)} onsets = {len(SIZES10) * len(REL)} cells, "
            f"{len(CLASSES10) * N_STARTS * DRAWS} samples each): {est / 60:.0f} min, plus the judge (ten classes) and the spacing")
        return
    if not os.path.exists(pred_path):
        sys.exit(f"{pred_path} is missing: run --stage predict and commit it first")
    if open(pred_path).read().split("\n\n", 1)[1] != PREDICTIONS:
        sys.exit(f"{pred_path} differs from the predictions in this file: they were fixed and must not change")
    configure()
    if args.stage == "all":
        stage_sample(SET, PREFIX, PREFIX, say, args.resume, sizes=SIZES10)
    head = f"Experiment A, ten-class image run. Report written {ir.stamp()}.\n\n" + open(pred_path).read()
    V, M, B, runs = report_from(PREFIX, SET, ir.out("report.txt", PREFIX), head, say)
    ir.atomic_json(jsonable(dict(verdicts={key: dict(holds=ok, text=t) for key, (ok, t) in V.items()}, measures=M, intervals=B,
                                 sets=runs["sets"], cells=runs["cells"])), ir.out("summary.json", PREFIX))
    with open(ir.out(f"log_{args.stage}.txt", PREFIX), "a") as f:
        f.write("\n".join(lines) + "\n")
    say(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
