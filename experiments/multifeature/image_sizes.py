"""Experiment A, third image run: does a longer list make a given amount of blending safer?

The audit of the first two image runs (REFRAME_3_alignment.md, Section 10; out/image_audit.txt) read three things off
their saved samples after the fact: (a) at equal blending the weight on other-class images is lower for a longer list,
(b) from 1000 to 3000 per class it does not rise again, (c) at an onset set from each list's own spacing it is about
the same for every list size. Both runs used one set of onsets per class pair, set from the 1000-per-class list, so
(a) to (c) were interpolated between 8 onsets a factor 1.9 apart. This run tests them directly, on four class pairs
neither run used, with every pass mark fixed in out/image3_predictions.txt before any result exists.

What changes from image_run.py: each list gets its own onsets, r0 = c * h_n for c in REL, where h_n is the median
half-distance to the nearest image of THAT list; the grid is finer where blending rises. Lists, judge, sampler, weight
tracking, starts (every image of the 100-per-class list, 8 noise draws, the same for every list size) and the invalid
rule are image_run.py's, called unchanged, with another seed. No blend curves.

Per cell: beta = mean weight off the largest image (the amount of blending), chi = mean weight on other-class images
(needs no judge), invalid = judged share. "At blending L" = the onset at which a list's beta first reaches L, by
straight lines in log r0 between its own grid onsets; chi and invalid are read off at that onset the same way.
Intervals: 1000 resamples of the 200 starts, the same resample for every list size.

Stages:
  check      image_run's checks and this file's (interpolation, verdict logic on hand-built numbers)
  smoke      one class pair OF THE FIRST RUN, tiny, end to end -> out/image3_smoke_*   (no pair of this run is touched)
  calibrate  this file's report on the two earlier runs' saved cells -> out/image3_calibration.txt
             (shows what the pass marks were set from; the earlier runs are not evidence for them)
  predict    writes out/image3_predictions.txt; refuses once a result exists. Commit it before launching.
  all        sampler (checkpoint after every cell), report -> out/image3_*; refuses without the predictions file
  report     the report again from the saved cells

  uv run --no-project --with torch --with numpy --with scipy python experiments/multifeature/image_sizes.py --stage check
  caffeinate -i uv run --no-project --with torch --with numpy --with scipy python experiments/multifeature/image_sizes.py --stage all --resume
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
import image_confirm as ic  # noqa: E402

OLD_RUNS = (("image_", dict(ir.CLASS_SETS), ir.SEED), ("image2_", dict(ic.CONFIRM_SETS), ic.CONFIRM_SEED))
SETS = {"bag_boot": ("Bag", "Ankle boot"), "trouser_dress": ("Trouser", "Dress"),
        "sandal_sneaker": ("Sandal", "Sneaker"), "coat_shirt": ("Coat", "Shirt")}
SEED3 = ir.SEED + 10
REL = (0.25, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 0.85, 1.0, 1.25)   # onsets in units of each list's own h_n
LEVEL, LEVEL_HI = 0.20, 0.25
E1_RATIO, E1_FLOOR = 0.7, 0.005
E2_SLACK = 0.01
E3_NEAR = 0.05
MIN_PAIRS = 3
BOOT = 1000
NAN = float("nan")

PREDICTIONS = f"""\
PREDICTIONS for the third image run (fixed before any result of this run existed; pass marks set from the two earlier
runs, out/image3_calibration.txt; class pairs Bag/Ankle boot, Trouser/Dress, Sandal/Sneaker, Coat/Shirt, none used
before). beta = mean weight off the largest image; chi = mean weight on other-class images (no judge involved).
"At blending L" = the onset at which a list's beta first reaches L, interpolated on its own onsets.
 (E1) Equal blending, 100 to 1000 per class. At blending {LEVEL:.2f}, chi at 1000 per class is at most {E1_RATIO} of chi at
      100 per class, in every counted pair. A pair is counted when both lists reach blending {LEVEL:.2f} and chi at 100
      per class is at least {E1_FLOOR}.
      Against: above {E1_RATIO} of it in any counted pair. Undecided under {MIN_PAIRS} counted pairs.
 (E1b) The same with the judge. At blending {LEVEL:.2f} the invalid share at 1000 per class is below the invalid share at
      100 per class, in every pair where both lists reach it.
      Against: not below in any such pair. Undecided under {MIN_PAIRS} such pairs.
 (E2) 1000 to 3000 per class: no step back. At blending {LEVEL:.2f} and at blending {LEVEL_HI:.2f}, chi at 3000 per class is
      not more than {E2_SLACK} above chi at 1000 per class, in every pair where both lists reach that blending; and at
      blending {LEVEL_HI:.2f} it is lower in more than half of those pairs.
      Against: higher by more than {E2_SLACK} in any pair at either level, or lower in half of the pairs or fewer at
      {LEVEL_HI:.2f}. Undecided under {MIN_PAIRS} pairs at either level.
 (E3) Onsets in each list's own spacing. At r0 = h_n (the median half-distance to the nearest image of that list),
      chi at 3000 per class is within {E3_NEAR} of chi at 100 per class, in every pair.
      Against: a difference above {E3_NEAR} in any pair.
Not a prediction: the 100-per-class list failing to reach blending {LEVEL:.2f} in a pair is reported, and that pair is
left out of E1 and E1b.
"""


# ------------------------------------------------------------------ lists
def spacing(S, sizes):
    """Per list size: median half-distance to the nearest list image of any class, of the same class, of another."""
    res = {}
    for n in sizes:
        Y, lab = S["lists"][n]
        d = torch.cdist(Y, Y)
        d.fill_diagonal_(float("inf"))
        same = lab[:, None] == lab[None]
        inf = torch.full_like(d, float("inf"))
        res[n] = dict(h=d.min(1).values.median().item() / 2,
                      h_same=torch.where(same, d, inf).min(1).values.median().item() / 2,
                      h_other=torch.where(~same, d, inf).min(1).values.median().item() / 2)
    return res


# ------------------------------------------------------------------ the sampler, one set of onsets per list
def stage_sample(sets, prefix, judge_prefix, say, resume, sizes=ir.SIZES, rel=REL, n_starts=ir.SIZES[0], draws=ir.DRAWS):
    path = ir.out("runs.json", prefix)
    raw = ir.out("raw", prefix)
    os.makedirs(raw, exist_ok=True)
    cfg = dict(kappa=ir.KAPPA, rho=ir.RHO, spe=ir.SPE, draws=draws, n_starts=n_starts, sizes=list(sizes), thr=ir.THR,
               rel=list(rel), seed=ir.SEED)
    state = dict(config=cfg, sets={}, cells={})
    if os.path.exists(path):
        if not resume:
            raise SystemExit(f"{path} exists: pass --resume to continue it, or move it away")
        state = json.load(open(path))
        if state["config"] != cfg:
            raise SystemExit(f"{path} was made with another configuration: {state['config']}; move it away")
    t_all = time.time()
    for name in sets:
        S = ir.load_set(name)
        clf, acc = ir.get_judge(name, S, judge_prefix, say)
        if name not in state["sets"]:
            sp = spacing(S, sizes)
            state["sets"][name] = dict(judge_acc=acc, spacing={str(n): sp[n] for n in sizes},
                                       onsets={str(n): [c * sp[n]["h"] for c in rel] for n in sizes})
            say(f"   {name}: h_n " + ", ".join(f"{n}: {sp[n]['h']:.3f}" for n in sizes) + "; other-class over same-class "
                + ", ".join(f"{sp[n]['h_other'] / sp[n]['h_same']:.2f}" for n in sizes))
        starts, z = ir.starts_and_noise(n_starts, draws, S["k"], ir.SEED + ir.CLASS_SETS_ORDER(name))
        for n in sizes:
            onsets = state["sets"][name]["onsets"][str(n)]
            for i, r0 in enumerate(onsets):
                key = ir.cell_key(name, n, i)
                if key in state["cells"] and os.path.exists(os.path.join(raw, key + ".npz")):
                    continue
                t0 = time.time()
                rec, steps = ir.run_cell(S, clf, n, r0, starts, z)
                ir.atomic_npz(os.path.join(raw, key + ".npz"), **rec)
                summ = ir.cell_summary(rec, r0, steps, time.time() - t0)
                summ.update(set=name, size=n, onset_i=i, rel=rel[i])
                state["cells"][key] = summ
                ir.atomic_json(state, path)
                say(f"   {key}: r0 {r0:.3f} = {rel[i]:.2f} h_n, beta {summ['beta']:.3f}, chi {summ['chi']:.3f}, invalid {summ['inv']:.3f}, "
                    f"{summ['secs']:.0f} s (total {time.time() - t_all:.0f} s)")
    return state


# ------------------------------------------------------------------ reading the saved cells
def per_start(rec, draws):
    """Means over the noise draws of each start (the samples of a cell are start-major)."""
    sj, sc = rec["start_j"].reshape(-1, draws), rec["start_cls"].reshape(-1, draws)
    if not ((sj == sj[:, :1]).all() and (sc == sc[:, :1]).all()):
        raise SystemExit("samples are not grouped by start")
    g = lambda a: np.asarray(a, float).reshape(-1, draws).mean(1)
    chi, beta = rec["chi"], rec["beta"]
    return dict(beta=g(beta), chi=g(chi), inv=g(rec["src"] | rec["val"]), src=g(rec["src"]), val=g(rec["val"]),
                inclass=g((chi < 0.01) & (beta >= 0.05)))


FIELDS = ("beta", "chi", "inv", "src", "val", "inclass")


def load_pair(prefix, runs, name):
    """{size: dict(r0 [K], and per field an array [K onsets, S starts])} from the saved cells of one class pair."""
    D = {}
    draws = runs["config"]["draws"]
    for n in runs["config"]["sizes"]:
        cs = sorted((c for c in runs["cells"].values() if c["set"] == name and c["size"] == n), key=lambda c: c["r0"])
        if not cs:
            continue
        ps = [per_start(dict(np.load(os.path.join(ir.out("raw", prefix), ir.cell_key(name, n, c["onset_i"]) + ".npz"))), draws) for c in cs]
        D[n] = dict(r0=np.array([c["r0"] for c in cs]), **{f: np.stack([p[f] for p in ps]) for f in FIELDS})
    return D


# ------------------------------------------------------------------ the measures
def first_reach(lx, y, level):
    """lx increasing. The smallest lx at which y, joined by straight lines, first reaches `level`. nan if y starts at
    or above it (the grid begins too late) or never reaches it."""
    if not y[0] < level:
        return NAN
    for i in range(1, len(y)):
        if y[i] >= level:
            return float(lx[i - 1] + (level - y[i - 1]) * (lx[i] - lx[i - 1]) / (y[i] - y[i - 1]))
    return NAN


def measures(D, h, idx=None):
    """Per list size: chi and invalid at blending LEVEL and LEVEL_HI, and at r0 = h_n. idx: a resample of the starts."""
    M = {}
    for n, d in D.items():
        mean = (lambda a: a.mean(1)) if idx is None else (lambda a: a[:, idx].mean(1))
        lx, beta, chi, inv = np.log(d["r0"]), mean(d["beta"]), mean(d["chi"]), mean(d["inv"])
        m = dict(peak=float(beta.max()))
        for tag, lv in (("lo", LEVEL), ("hi", LEVEL_HI)):
            x = first_reach(lx, beta, lv)
            ok = x == x
            m["r_" + tag] = math.exp(x) if ok else NAN
            m["chi_" + tag] = float(np.interp(x, lx, chi)) if ok else NAN
            m["inv_" + tag] = float(np.interp(x, lx, inv)) if ok else NAN
        lh = math.log(h[n])
        inside = lx[0] - 1e-9 <= lh <= lx[-1] + 1e-9
        m["chi_h"] = float(np.interp(lh, lx, chi)) if inside else NAN
        m["inv_h"] = float(np.interp(lh, lx, inv)) if inside else NAN
        M[n] = m
    return M


def fin(*v):
    return all(x == x for x in v)


def get(M, n, f):
    return M[n][f] if n in M else NAN


def verdicts(A):
    """A: {pair: measures}. Each value: (holds, text); holds is True, False or None (undecided)."""
    lo, mid, hi = ir.SIZES
    V = {}
    c = {p: (get(M, lo, "chi_lo"), get(M, mid, "chi_lo")) for p, M in A.items()}
    c = {p: v for p, v in c.items() if fin(*v) and v[0] >= E1_FLOOR}
    out = [p for p, M in A.items() if not fin(get(M, lo, "chi_lo"))]
    V["E1"] = (None if len(c) < MIN_PAIRS else all(b <= E1_RATIO * a for a, b in c.values()),
               f"chi at blending {LEVEL:.2f}, 1000 over 100 per class: " + ", ".join(f"{p} {b / a:.2f} ({a:.3f} -> {b:.3f})" for p, (a, b) in c.items())
               + f"; {len(c)} counted pairs" + (f"; 100 per class does not reach it in {', '.join(out)}" if out else ""))
    c = {p: (get(M, lo, "inv_lo"), get(M, mid, "inv_lo")) for p, M in A.items()}
    c = {p: v for p, v in c.items() if fin(*v)}
    V["E1b"] = (None if len(c) < MIN_PAIRS else all(b < a for a, b in c.values()),
                f"invalid at blending {LEVEL:.2f}, 100 -> 1000 per class: " + ", ".join(f"{p} {a:.3f} -> {b:.3f}" for p, (a, b) in c.items()))
    d = {}
    for tag in ("lo", "hi"):
        d[tag] = {p: get(M, hi, "chi_" + tag) - get(M, mid, "chi_" + tag) for p, M in A.items()}
        d[tag] = {p: v for p, v in d[tag].items() if fin(v)}
    if min(len(d["lo"]), len(d["hi"])) < MIN_PAIRS:
        ok = None
    else:
        ok = max(list(d["lo"].values()) + list(d["hi"].values())) <= E2_SLACK and sum(v < 0 for v in d["hi"].values()) > len(d["hi"]) / 2
    V["E2"] = (ok, "chi at 3000 minus at 1000 per class; " + "; ".join(
        f"blending {lv:.2f}: " + ", ".join(f"{p} {v:+.3f}" for p, v in d[tag].items()) for tag, lv in (("lo", LEVEL), ("hi", LEVEL_HI))))
    c = {p: get(M, hi, "chi_h") - get(M, lo, "chi_h") for p, M in A.items()}
    c = {p: v for p, v in c.items() if fin(v)}
    V["E3"] = (None if len(c) < MIN_PAIRS else max(abs(v) for v in c.values()) <= E3_NEAR,
               "chi at r0 = h_n, 3000 minus 100 per class: " + ", ".join(f"{p} {v:+.3f}" for p, v in c.items()))
    return V


def bootstrap(D, h, seed=0, n_boot=BOOT):
    """95% intervals over resampled starts (the same resample for every list size) for the three compared quantities."""
    lo, mid, hi = ir.SIZES
    if not all(n in D for n in (lo, mid, hi)):
        return {}
    rng = np.random.default_rng(seed)
    S = D[lo]["beta"].shape[1]
    q = {"E1 ratio": [], "E2 diff at %.2f" % LEVEL_HI: [], "E3 diff": []}
    for _ in range(n_boot):
        M = measures(D, h, rng.integers(0, S, S))
        a, b = M[lo]["chi_lo"], M[mid]["chi_lo"]
        q["E1 ratio"].append(b / a if fin(a, b) and a > 0 else NAN)
        q["E2 diff at %.2f" % LEVEL_HI].append(M[hi]["chi_hi"] - M[mid]["chi_hi"])
        q["E3 diff"].append(M[hi]["chi_h"] - M[lo]["chi_h"])
    res = {}
    for k, v in q.items():
        v = np.array(v, float)
        good = v[v == v]
        res[k] = (float(np.percentile(good, 2.5)), float(np.percentile(good, 97.5)), len(good) / len(v)) if len(good) >= 0.5 * len(v) else (NAN, NAN, len(good) / len(v))
    return res


def report(pairs, path, head, say):
    """pairs: {name: dict(D=..., info=dict(judge_acc, spacing={n: {h, h_same, h_other}}))}."""
    lines = [head, ""]
    out = lambda s="": lines.append(s)
    A, B = {}, {}
    for name, p in pairs.items():
        sp = {int(n): v for n, v in p["info"]["spacing"].items()}
        h = {n: v["h"] for n, v in sp.items()}
        A[name] = measures(p["D"], h)
        B[name] = bootstrap(p["D"], h)
        out(f"== {name}: judge held-out accuracy {p['info']['judge_acc']:.4f}")
        out("   list spacing (median half-distance to the nearest image: any class / same / other; other over same): "
            + "; ".join(f"n={n}: {v['h']:.3f} / {v['h_same']:.3f} / {v['h_other']:.3f}; {v['h_other'] / v['h_same']:.2f}" for n, v in sp.items()))
        out("   n/class  r0/h_n    r0    beta    chi   invalid   src    val   in-class blends")
        for n, d in p["D"].items():
            for k in range(len(d["r0"])):
                m = {f: d[f][k].mean() for f in FIELDS}
                out(f"   {n:6d}  {d['r0'][k] / h[n]:6.3f} {d['r0'][k]:6.3f}  {m['beta']:.3f}  {m['chi']:.3f}   {m['inv']:.3f}  {m['src']:.3f}  {m['val']:.3f}   {m['inclass']:.3f}")
        for n, m in A[name].items():
            f = lambda v: "  n/a" if v != v else f"{v:.3f}"
            out(f"   n={n:4d}: largest beta {m['peak']:.3f}; at blending {LEVEL:.2f}: r0 {f(m['r_lo'])}, chi {f(m['chi_lo'])}, invalid {f(m['inv_lo'])}; "
                f"at blending {LEVEL_HI:.2f}: r0 {f(m['r_hi'])}, chi {f(m['chi_hi'])}, invalid {f(m['inv_hi'])}; at r0 = h_n: chi {f(m['chi_h'])}, invalid {f(m['inv_h'])}")
        for k, (a, b, share) in B[name].items():
            out(f"   95% interval over starts, {k}: " + (f"{a:+.3f} to {b:+.3f}" if fin(a, b) else "n/a") + f" (defined in {share:.2f} of resamples)")
        out()
    V = verdicts(A)
    word = {True: "HOLDS", False: "FAILS", None: "UNDECIDED"}
    out("== The predictions")
    for k, (ok, text) in V.items():
        out(f"   ({k}) {word[ok]}: {text}")
    text = "\n".join(lines) + "\n"
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)
    for s in lines[-(len(V) + 1):]:
        say(s)
    return V, A, B


def pairs_from(prefix, names):
    runs = json.load(open(ir.out("runs.json", prefix)))
    return {name: dict(D=load_pair(prefix, runs, name), info=runs["sets"][name]) for name in names if name in runs["sets"]}


# ------------------------------------------------------------------ checks
def check(say):
    ok = True

    def expect(name, got, want, tol=None):
        nonlocal ok
        if tol is None:
            good = got == want
        else:
            g, w = np.asarray(got, float), np.asarray(want, float)
            good = bool(np.all((np.abs(g - w) <= tol) | ((g != g) & (w != w))))
        ok &= good
        say(f"   {'ok  ' if good else 'FAIL'} {name}: got {got}, want {want}")

    say("== check: first reach of a level, by straight lines")
    lx, y = np.arange(4.0), np.array([0.1, 0.3, 0.2, 0.4])
    expect("0.2 is first reached halfway between the first two points; 0.35 only on the last rise; 0.5 never; 0.05 before the grid",
           [first_reach(lx, y, v) for v in (0.2, 0.35, 0.5, 0.05)], [0.5, 2.75, NAN, NAN], 1e-12)

    say("== check: measures on hand-built cells (beta and chi straight in log r0)")
    def pair(slope_chi, peak=0.3, S=6):
        D = {}
        for j, n in enumerate(ir.SIZES):
            r0 = np.exp(np.linspace(0.0, 2.0, 5))
            beta = np.minimum(0.05 + 0.1 * np.log(r0) * (1 + 0.5 * j), peak if j else min(peak, 0.22))
            chi = slope_chi[j] * np.log(r0)
            D[n] = dict(r0=r0, **{f: np.repeat((beta if f == "beta" else chi)[:, None], S, 1) for f in FIELDS})
        return D
    D = pair((0.02, 0.02, 0.02))
    h = {n: math.exp(1.0) for n in ir.SIZES}
    M = measures(D, h)
    expect("blending 0.20 is reached at log r0 = 1.5, 1.0, 0.75; chi there = 0.02 log r0; at r0 = h_n chi = 0.02",
           [M[n]["chi_lo"] for n in ir.SIZES] + [M[n]["chi_h"] for n in ir.SIZES], [0.03, 0.02, 0.015, 0.02, 0.02, 0.02], 1e-9)
    expect("the 100 list is capped at 0.22 and never reaches blending 0.25; the others do at log r0 = 4/3 and 1",
           [M[n]["chi_hi"] for n in ir.SIZES], [NAN, 0.02 * 4 / 3, 0.02], 1e-9)
    expect("a resample of identical starts changes nothing", measures(D, h, np.array([0, 0, 3]))[1000]["chi_lo"], 0.02, 1e-9)

    say("== check: the verdict logic")
    names = ("a", "b", "c", "d")
    def build(e1=0.5, e2=-0.004, e3=0.01, reach=True, inv_drop=True):
        A = {}
        for p in names:
            A[p] = {100: dict(chi_lo=0.04 if reach else NAN, inv_lo=0.06 if reach else NAN, chi_hi=NAN, chi_h=0.10),
                    1000: dict(chi_lo=0.04 * e1, inv_lo=0.05 if inv_drop else 0.07, chi_hi=0.05, chi_h=0.10),
                    3000: dict(chi_lo=0.04 * e1, inv_lo=0.05, chi_hi=0.05 + e2, chi_h=0.10 + e3)}
        return A
    hold = lambda A: [verdicts(A)[k][0] for k in ("E1", "E1b", "E2", "E3")]
    expect("a well-behaved run: every prediction holds", hold(build()), [True] * 4)
    expect("chi at 1000 per class 0.8 of that at 100 fails E1 only", hold(build(e1=0.8)), [False, True, True, True])
    expect("invalid not lower at 1000 per class fails E1b only", hold(build(inv_drop=False)), [True, False, True, True])
    expect("3000 per class 0.02 above 1000 at blending 0.25 fails E2 only", hold(build(e2=0.02)), [True, True, False, True])
    expect("3000 per class level with 1000 (not lower) at blending 0.25 fails E2", verdicts(build(e2=0.0))["E2"][0], False)
    expect("0.08 apart at r0 = h_n fails E3 only", hold(build(e3=0.08)), [True, True, True, False])
    expect("100 per class never reaches the blending: E1 and E1b undecided", hold(build(reach=False))[:2], [None, None])
    A = build()
    A["a"][100]["chi_lo"] = 0.001
    expect("one pair under the floor is not counted; three remain, E1 still decided", verdicts(A)["E1"][0], True)
    A["b"][100]["chi_lo"] = 0.001
    expect("two pairs under the floor: E1 undecided", verdicts(A)["E1"][0], None)
    expect("two pairs only: everything undecided", hold({p: build()[p] for p in names[:2]}), [None] * 4)

    say("== check: per-start means")
    rec = dict(start_j=np.array([0, 0, 1, 1]), start_cls=np.zeros(4, int), chi=np.array([0.0, 1.0, 0.0, 0.0]),
               beta=np.array([0.2, 0.0, 0.0, 0.3]), src=np.array([False, True, False, False]), val=np.array([False, False, True, False]))
    ps = per_start(rec, 2)
    expect("two starts, two draws each: chi, invalid, in-class blend share", [list(ps["chi"]), list(ps["inv"]), list(ps["inclass"])],
           [[0.5, 0.0], [0.5, 0.5], [0.5, 0.5]])
    say(f"   checks {'passed' if ok else 'FAILED'}")
    return ok


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="check", choices=("check", "smoke", "calibrate", "predict", "all", "report"))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    os.makedirs(ir.OUT, exist_ok=True)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say(f"Experiment A, third image run, stage {args.stage} ({ir.stamp()}, {torch.get_num_threads()} threads)")
    t0 = time.time()
    heavy = args.stage in ("check", "smoke", "all")
    if not ((not heavy or ir.check(say)) and check(say)):
        sys.exit("checks failed: nothing run")
    say(f"   checks passed, {time.time() - t0:.0f} s")
    pred_path = ir.out("predictions.txt", "image3_")
    if args.stage == "check":
        return
    if args.stage == "calibrate":                           # the two earlier runs' cells through this file's report
        pairs = {}
        for prefix, sets, seed in OLD_RUNS:
            ir.CLASS_SETS, ir.SEED = dict(sets), seed
            runs = json.load(open(ir.out("runs.json", prefix)))
            for name in sets:
                sp = spacing(ir.load_set(name), runs["config"]["sizes"])
                pairs[name] = dict(D=load_pair(prefix, runs, name), info=dict(judge_acc=runs["sets"][name]["judge_acc"],
                                                                              spacing={str(n): v for n, v in sp.items()}))
        report(pairs, ir.out("calibration.txt", "image3_"),
               f"Calibration: image_sizes.py's report on the cells of the FIRST TWO image runs ({ir.stamp()}). Their onsets were "
               "set from the 1000-per-class list and are a factor 1.9 apart, so every figure here is coarsely interpolated. The pass "
               "marks of out/image3_predictions.txt were set from this; it is not evidence for them.", say)
        return
    if args.stage == "smoke":                               # a first-run pair, so no pair of this run is touched
        prefix = "image3_smoke_"
        if os.path.exists(ir.out("runs.json", prefix)):
            os.remove(ir.out("runs.json", prefix))
        sets = ["sneaker_boot"]
        stage_sample(sets, prefix, "image_", say, False, sizes=ir.SIZES[:2], rel=(0.4, 0.7, 1.0), n_starts=12, draws=2)
        report(pairs_from(prefix, sets), ir.out("report.txt", prefix), f"Smoke test of image_sizes.py ({ir.stamp()}).", say)
        rate = {}
        for old in ("image_", "image2_"):                   # seconds per sampler step per full cell, from the earlier runs
            for c in json.load(open(ir.out("runs.json", old)))["cells"].values():
                a, b = rate.get(c["size"], (0.0, 0))
                rate[c["size"]] = (a + c["secs"], b + c["steps"])
        est = 0.0
        for n, hn in zip(ir.SIZES, (4.6, 3.9, 3.6)):        # typical h_n of the earlier pairs
            est += sum(len(ir.sigma_grid(c * hn)) - 1 for c in REL) * rate[n][0] / rate[n][1]
        say(f"   estimate for the full run ({len(SETS)} pairs x {len(ir.SIZES)} list sizes x {len(REL)} onsets = "
            f"{len(SETS) * len(ir.SIZES) * len(REL)} cells): {len(SETS) * est / 60:.0f} min, plus the judges")
        return
    if args.stage == "predict":
        if os.path.exists(ir.out("runs.json", "image3_")):
            sys.exit("results exist: the predictions cannot be written now")
        if os.path.exists(pred_path):
            sys.exit(f"{pred_path} exists")
        with open(pred_path, "w") as f:
            f.write(f"Written {ir.stamp()}, before any result of the third image run existed.\n\n{PREDICTIONS}")
        say(f"   predictions written to {pred_path}; commit it before launching --stage all")
        return
    if not os.path.exists(pred_path):
        sys.exit(f"{pred_path} is missing: run --stage predict and commit it first")
    if open(pred_path).read().split("\n\n", 1)[1] != PREDICTIONS:
        sys.exit(f"{pred_path} differs from the predictions in this file: they were fixed and must not change")
    ir.CLASS_SETS, ir.SEED = dict(SETS), SEED3               # image_run reads both at call time
    sets, prefix = list(SETS), "image3_"
    if args.stage == "all":
        stage_sample(sets, prefix, prefix, say, args.resume)
    head = f"Experiment A, third image run (list size at equal blending). Report written {ir.stamp()}.\n\n" + open(pred_path).read()
    V, A, B = report(pairs_from(prefix, sets), ir.out("report.txt", prefix), head, say)
    runs = json.load(open(ir.out("runs.json", prefix)))
    ir.atomic_json(dict(verdicts={k: dict(holds=ok, text=t) for k, (ok, t) in V.items()}, measures=A, intervals=B,
                        sets=runs["sets"], cells=runs["cells"]), ir.out("summary.json", prefix))
    with open(ir.out(f"log_{args.stage}.txt", prefix), "a") as f:
        f.write("\n".join(lines) + "\n")
    say(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
