"""Experiment A, report stage for S1 (coverage), S1b (ball over the list) and R2a (nearest pair, full coverage).

Reads out/s1_runs.json, out/r2a_runs.json, out/s1b_runs.json if present, out/r1_runs.json, and the raw positions of
EVERY run in out/raw/. Each run is scored again from its raw file with the current simulator.score_raw, so runs made
under different versions of the metrics cannot mix; the metric values stored in the runs files are not used. Writes
out/s1_r2a_report.txt, out/s1_r2a_summary.json, out/figA7_coverage_k*_A*.png and out/figA4_window_vs_k.png.
Nothing is simulated here.

Definitions (PLAN.md, Metrics):
  source loss    some feature ends inside the other group (within 0.1a of its hull)
  validity loss  some feature ends off the data; a feature stopped between the groups is this and not source loss
  interpolation  counted on loss-free samples: E[f; neither loss] and P(f >= c and neither loss)
  nearest pair   a feature is in between only where the sample's final pair differs inside one group (simulator.
                 feature_states); new combinations still exclude samples whose final pair straddles groups, since a
                 blend across groups can land a feature exactly on a training value
Window at one setting: onsets where source loss <= 0.05, validity loss <= 0.05 and P(f >= c and neither loss) >= 1/2,
c = 0.1 the headline and "at least one feature" beside it. The three curves are interpolated linearly in log r0
between grid onsets; the window is the longest interval where all three hold. Edges are therefore known only to the
grid (steps of about x1.4; upper edges about 10% low). The grid onsets that pass are listed too.

R1 is rescored the same way from out/r1_runs.json. Its raw positions were not saved, so it uses its stored per-feature
rates and independence of the features, and it is resampled onto the onset grid of the new runs before any comparison.

  MPLCONFIGDIR=$TMPDIR/mpl uv run --no-project --with numpy --with scipy --with matplotlib \
      python experiments/multifeature/report_s1_r2a.py
"""
import argparse
import contextlib
import functools
import json
import math
import multiprocessing as mp
import os
import textwrap
from collections import defaultdict

import numpy as np
from scipy.special import ndtr
from scipy.stats import binom

import r1_product as r1
import simulator as sim
from r1_product import DELTA, EPS, OUT, RHO, a, e_theory, r_upper_theory

OUT = os.environ.get("MULTIFEATURE_OUT", OUT)   # another output folder, for dry runs
C_HEAD = 0.1
PF = ["exact", "box", "splw_k0.5"]
S1_SM = ["list_exact", "pair_k0.5", "exact", "box", "splw_k0.5"]
LABEL = {"list_exact": "exact over the list", "pair_k0.5": "nearest pair, $\\kappa = 0.5$", "exact": "per-feature exact",
         "box": "per-feature box", "splw_k0.5": "per-feature S-PL within groups"}


# ------------------------------------------------------------------ helpers
def p_ge(hist, k, c=None):
    """P(f >= c) from the histogram of interpolated counts; c = None means at least one feature."""
    j = 1 if c is None else max(1, int(math.ceil(c * k - 1e-9)))
    return float(sum(hist[j:]))


def window(rs, src, val, p, npts=800):
    """Longest interval of log r0 where src <= EPS, val <= EPS and p >= 1/2, curves interpolated in log r0.
    Returns dict(lo, hi, at_lo, at_hi, grid) with lo = None if empty; at_* flag an end on the grid boundary."""
    lr = np.log(rs)
    g = np.linspace(lr[0], lr[-1], npts)
    ok = (np.interp(g, lr, src) <= EPS) & (np.interp(g, lr, val) <= EPS) & (np.interp(g, lr, p) >= 0.5)
    grid = [float(r) for r, s, v, q in zip(rs, src, val, p) if s <= EPS and v <= EPS and q >= 0.5]
    if not ok.any():
        return dict(lo=None, hi=None, at_lo=False, at_hi=False, grid=grid)
    best, i = (0, 0, 0), 0
    while i < npts:
        if ok[i]:
            j = i
            while j + 1 < npts and ok[j + 1]:
                j += 1
            if j - i + 1 > best[0]:
                best = (j - i + 1, i, j)
            i = j + 1
        else:
            i += 1
    _, i0, i1 = best
    return dict(lo=float(math.exp(g[i0])), hi=float(math.exp(g[i1])), at_lo=i0 == 0, at_hi=i1 == npts - 1, grid=grid)


def wfmt(w):
    if w["lo"] is None:
        return "empty"
    return f"[{'<' if w['at_lo'] else ''}{w['lo']:.2f}, {'>' if w['at_hi'] else ''}{w['hi']:.2f}]"


def first_cross(rs, vals, thr):
    """Smallest r0 where vals reaches thr (log-interpolated); None if never, grid start if already there."""
    r, flag = r1.crossing(list(rs), list(vals), thr)
    return None if flag == "above" else float(r)


def cov_label(N, k):
    return "all" if N is None else f"{N} ({N / 4 ** k:.2g})"


def raw_paths(stage, r):
    name = sim.setting_name(r["k"], r["A"], r["N"], r["rep"])
    d = os.path.join(OUT, "raw", stage)
    return os.path.join(d, f"{name}_r{r['r0']:.4f}_{r['smoother']}.npz"), os.path.join(d, f"list_{name}.npz")


@functools.lru_cache(maxsize=64)
def load_list(path):
    return np.load(path)["L"]


def pair_stats(off, d, aon):
    """Straddle statistics of one nearest-pair run and the all-or-nothing counts (simulator.all_or_nothing, on the
    fine features' positions along the pair's line); counts, so runs can be pooled. off: per-sample validity loss."""
    ramp, ever, rsw = d["ramp_end"].astype(bool), d["ever_ramp"].astype(bool), d["ramp_switch"] > 0
    nstr = d["nstr_end"].astype(int)
    st, ns = ramp & (nstr > 0), ramp & (nstr == 0)
    c = lambda m: int(m.sum())
    return dict(n=len(off), ramp_str=c(st), ramp_str_off=c(st & off), ramp_nostr=c(ns), ramp_nostr_off=c(ns & off),
                noramp=c(~ramp), noramp_off=c(~ramp & off), off=c(off), off_ramp_str=c(off & st),
                ever=c(ever), lost=c(ever & ~ramp), lost_switch=c(ever & ~ramp & rsw), **aon)


class IdentityError(SystemExit):
    pass


def identities(out, k, fine=None, g=None, side=None):
    """Identities every rescored run must satisfy (PLAN.md, "Rules for metrics and checks"); raise loudly if not."""
    bad = []
    tot = out["validity_loss"] + out["copy_near"] + out["newcomb_settled"] + out["interp_only"] + out["remainder"]
    if abs(tot - 1) > 1e-9:
        bad.append(f"shares sum to {tot}")
    if out["Ef_lf"] > out["Ef_lf_central"] + 1e-12 or out["pooled"]["interp"] > out["pooled"]["central"] + 1e-12:
        bad.append("restricted in-between count exceeds the unrestricted one")
    if any(sum(out["hist_lf"][j:]) > sum(out["hist_lf_central"][j:]) + 1e-12 for j in range(1, k + 1)):
        bad.append("restricted histogram tail exceeds the unrestricted one")
    if abs(out["newcomb_coarse"] + out["newcomb_fine"] - out["newcomb_settled"]) > 1e-12:
        bad.append("new combination != coarse + fine level")
    if fine is not None:   # nearest pair: the headline is the count over the final pair's fine features
        F = sim.feature_states(g, side)
        lf = ~(F["off"].any(1) | (F["state"] == sim.OTHER).any(1))
        ef = float(np.mean((F["central"] & fine).sum(1) * lf)) / k
        if abs(ef - out["Ef_lf"]) > 1e-12:
            bad.append(f"pair headline {out['Ef_lf']} != count over the pair's fine features {ef}")
    if bad:
        raise IdentityError(f"identity failed for {out.get('stage')} k={out.get('k')} A={out.get('A')} N={out.get('N')} "
                            f"r0={out.get('r0')} {out.get('smoother')}: " + "; ".join(bad))


KEEP = ("stage", "k", "A", "N", "rep", "r0", "smoother", "n", "steps", "seconds", "pair")   # not sample-level metrics


def rescore(t):
    """One run scored again from its raw file with the current simulator.score_raw, so every number in the report
    comes from one version of the metrics. Keeps the run's settings and the pair-flow summary ('pair': switches
    during the flow, which the final positions do not hold). None if a file is missing."""
    stage, r = t
    p, pl = raw_paths(stage, r)
    if not os.path.exists(p) or (r["N"] is not None and not os.path.exists(pl)):
        return None
    d = np.load(p)
    g = d["g"].astype(np.float64)                            # saved as float16 (first R2a run) or float32
    side = np.unpackbits(d["side"], axis=1, count=r["k"]).astype(bool)
    pair = {f: d[f] for f in d.files if f not in ("g", "side", "src")} or None
    out = {f: r[f] for f in KEEP if f in r}
    L = None if r["N"] is None else load_list(pl)
    fine = None
    if pair:   # the final pair's fine features: saved in new runs, recomputed from the positions for S1 and R2a
        mu = sim.means(r["A"])
        fine, y1, y2, agree = sim.pair_record(g, side, d["src"], r["A"], pair, mu=mu, Y=None if L is None else mu[L])
    out.update(sim.score_raw(g, side, d["src"], L, pair, allowed=fine))
    out["raw_dtype"] = str(d["g"].dtype)
    identities(out, r["k"], fine, g, side)
    if pair:
        x = sim.x_from_raw(g, side, d["src"], r["A"])
        aon = sim.all_or_nothing(x, y1, y2, fine, pair["ramp_end"], pair["ramp_switch"])
        out["prs"] = pair_stats(sim.feature_states(g, side, fine)["off"].any(1), pair, aon)
        out["pair_agree"] = agree
    return out


class Runs:
    def __init__(self, path, stage, pool=None):
        d = json.load(open(path))
        self.config, self.lists, self.stage = d["config"], d.get("lists", {}), stage
        tasks = [(stage, r) for r in d["runs"]]
        res = list(pool.imap(rescore, tasks, chunksize=4) if pool else map(rescore, tasks))
        miss = [raw_paths(stage, r)[0] for r, x in zip(d["runs"], res) if x is None]
        if miss:
            raise SystemExit(f"{stage}: raw positions (or the saved list) missing for {len(miss)} of {len(res)} runs, "
                             f"first {miss[0]}. The report scores every run from out/raw; rerun the stage with --resume.")
        self.runs = res
        self.dtypes = sorted({r["raw_dtype"] for r in res})
        self.by = defaultdict(list)
        for r in self.runs:
            self.by[(r["k"], r["A"], r["N"], r["rep"], r["smoother"])].append(r)
        for v in self.by.values():
            v.sort(key=lambda r: r["r0"])

    def get(self, k, A, N, sm, rep=0):
        return self.by.get((k, A, N, rep, sm), [])


def hl(r):
    """Suffix of the headline interpolation fields. Empty for every smoother: since the scorer counts a nearest-pair
    feature as in between only where the final pair differs inside one group, the headline is the plain field. The
    earlier headline (unrestricted count on samples whose final pair does not straddle, *_nostr) is a cross-check."""
    return ""


def hn(r):
    """Suffix of the headline new-combination fields: for nearest pair, samples whose final pair does not straddle
    groups (a blend across groups can land a feature on a training value it never had, a settled lookalike)."""
    return "_nostr" if r["smoother"].startswith("pair") else ""


def curves(rr, k):
    """Per-onset curves of one setting. Ef, pc, p1, p2 are the headline versions: on loss-free samples (no source
    loss, no validity loss), in-between features as simulator.feature_states defines them. new_fine: for nearest pair
    on samples whose final pair does not straddle groups. *_lf: the unrestricted count (any feature within 0.5a of its
    centre) on loss-free samples, an extra column. *_all: every sample."""
    s = hl(rr[0]) if rr else ""
    sn = hn(rr[0]) if rr else ""
    col = lambda f: [f(r) for r in rr]
    return dict(rs=col(lambda r: r["r0"]), src=col(lambda r: r["source_loss"]), val=col(lambda r: r["validity_loss"]),
                src_sign=col(lambda r: r["source_loss_sign"]),
                Ef=col(lambda r: r["Ef_lf" + s]), Ef_lf=col(lambda r: r["Ef_lf_central"]), Ef_all=col(lambda r: r["pooled"]["interp"]),
                pc=col(lambda r: p_ge(r["hist_lf" + s], k, C_HEAD)), pc_lf=col(lambda r: p_ge(r["hist_lf_central"], k, C_HEAD)),
                pc_all=col(lambda r: p_ge(r["hist"], k, C_HEAD)),
                p1=col(lambda r: p_ge(r["hist_lf" + s], k)), p1_lf=col(lambda r: p_ge(r["hist_lf_central"], k)),
                p1_all=col(lambda r: p_ge(r["hist"], k)),
                p2=col(lambda r: float(sum(r["hist_lf" + s][2:]))), p2_all=col(lambda r: float(sum(r["hist"][2:]))),
                copy=col(lambda r: r["copy"]), copy_near=col(lambda r: r["copy_near"]), new=col(lambda r: r["newcomb_settled"]),
                new_valid=col(lambda r: r["newcomb_valid"]), new_round=col(lambda r: r["newcomb"]),
                new_fine=col(lambda r: r["newcomb_fine" + sn]), new_fine_all=col(lambda r: r["newcomb_fine"]),
                new_coarse=col(lambda r: r["newcomb_coarse"]), new_025=col(lambda r: r["newcomb_settled_025"]),
                interp_only=col(lambda r: r["interp_only"]), remainder=col(lambda r: r["remainder"]),
                straddle=col(lambda r: r.get("straddle", 0.0)),
                changed=col(lambda r: r["changed"]), flip=col(lambda r: r["pooled"]["flip"]),
                wrong=col(lambda r: r["pooled"]["wrong"]), i95=col(lambda r: r["pooled"]["levels"]["0.95"]))


def windows(rr, k):
    """c01 and any: the headline criterion, P(f >= c and neither loss) >= 1/2. c01_lf: the same with the unrestricted
    count (differs from c01 for nearest pair only). c01_all: P(f >= c) over every sample, the criterion before the
    review."""
    c = curves(rr, k)
    return dict(c01=window(c["rs"], c["src"], c["val"], c["pc"]), any=window(c["rs"], c["src"], c["val"], c["p1"]),
                c01_lf=window(c["rs"], c["src"], c["val"], c["pc_lf"]), c01_all=window(c["rs"], c["src"], c["val"], c["pc_all"]))


def pool(stats):
    out = defaultdict(int)
    for s in stats:
        if s:
            for k_, v in s.items():
                out[k_] += v
    return out


def ratio(x, y):
    return float("nan") if y == 0 else x / y


# ------------------------------------------------------------------ R1 rescored
def indep(k, wrong, hull, interp, c=None):
    """For independent features with per-feature rates wrong (other side), hull (own side, off the data) and interp:
    source loss, validity loss and P(f >= c and neither loss). A sample is loss-free with probability
    (1 - wrong - hull)^k, and its interpolated count is then binomial with rate interp / (1 - wrong - hull)."""
    j = 1 if c is None else max(1, int(math.ceil(c * k - 1e-9)))
    free = 1 - wrong - hull
    return 1 - (1 - wrong) ** k, 1 - (1 - hull) ** k, free ** k * binom.sf(j - 1, k, interp / free)


def r1_windows():
    """R1's windows under the same rule. R1's raw positions were not saved, so its curves come from its stored
    per-feature rates and independence (indep). Returns (grid, dense, P1): grid = R1's rates interpolated in
    log r0 onto the onset grid of the new runs (simulator.R0_GRID), which every comparison uses; dense = on R1's
    own onsets, to show what the coarser grid does to the edges; P1 = R1's per-feature interpolation curve.
    R1 stores the wrong-side rate only, so a wrong-side feature that is also off the data counts as source loss
    here."""
    d = json.load(open(os.path.join(OUT, "r1_runs.json")))
    grid, dense, P1 = {}, {}, {}
    for A in r1.AS:
        for sm in ("box", "splw_k0.5"):
            rr = sorted([r for r in d["runs"] if r["A"] == A and r["smoother"] == sm], key=lambda r: r["r0"])
            lr = np.log([r["r0"] for r in rr])
            rate = {f: np.array([r["pooled"][f] for r in rr]) for f in ("wrong", "hull_exit", "interp")}
            P1[(A, sm)] = (lr, rate["interp"].tolist())
            for out, rs in ((grid, np.array(sim.R0_GRID[A])), (dense, np.exp(lr))):
                w, h, i = (np.interp(np.log(rs), lr, rate[f]) for f in ("wrong", "hull_exit", "interp"))
                for k in r1.KS:
                    src, val, pc = indep(k, w, h, i, C_HEAD)
                    out[(A, sm, k)] = dict(c01=window(rs, src, val, pc), any=window(rs, src, val, indep(k, w, h, i)[2]))
    return grid, dense, P1



# ------------------------------------------------------------------ text report
def report(S, R, W1, W1d, P1, B=None):
    L = []
    say = L.append
    summ = dict(s1={}, r2a={}, checks={})
    ks, As = sorted({r["k"] for r in S.runs}), sorted({r["A"] for r in S.runs})
    Ns = sorted({r["N"] for r in S.runs if r["N"] is not None})
    covs = Ns + [None]
    nrep = {(k, N): max((r["rep"] for r in S.runs if r["k"] == k and r["N"] == N), default=-1) + 1 for k in ks for N in Ns}
    nrep.update({(k, None): 1 for k in ks})   # a (k, N) setting that was not run has 0 lists and is skipped below

    say("S1 (coverage) and R2a (nearest pair at full coverage): report")
    say(f"n = {S.config['n']} samples per run, {S.config['steps_per_efold']:g} steps per e-fold; S1 {len(S.runs)} runs, "
        f"R2a {len(R.runs)} runs. Onsets r0 in units of a. Budget eps = {EPS} for each loss; headline c = {C_HEAD}.")
    say(f"Every run is scored from its raw positions with the current metrics (raw precision: S1 {', '.join(S.dtypes)}; "
        f"R2a {', '.join(R.dtypes)}" + (f"; S1b {', '.join(B.dtypes)}" if B is not None else "") + ").")
    say("source loss: some feature ends inside the other group (within 0.1a of its hull). validity loss: some feature off "
        "the data. A feature stopped between the groups is a validity loss only. 'src(sign)' is the earlier count, any "
        "feature on the other side.")
    say("Interpolation is counted on loss-free samples (neither loss): E[f] = E[f; loss-free], lossy samples counting 0, "
        "and the window asks P(f >= c and neither loss) >= 1/2. 'overall' is the same over every sample.")
    say("Nearest pair: a feature counts as in between only where the sample's final pair differs inside one group; a "
        "blend with a point in another group can stop in a group's middle band and read as an in-between value. New "
        "combinations for nearest pair exclude samples whose final pair straddles groups ('not str.'). The ball has no "
        "pair record, so its figures cannot be split this way.")
    say("Window edges are interpolated between grid onsets about x1.4 apart: known to the grid only, upper edges about "
        "10% low.")
    say("'copy' asks every feature within 3 rho of a training value and the combination in the list; a sample that "
        f"is an exact copy passes with probability 0.9973^k ({0.9973 ** 6:.3f}, {0.9973 ** 8:.3f}, {0.9973 ** 16:.3f} at "
        "k = 6, 8, 16). 'copy5' uses 0.05a instead of 3 rho.")
    say("'new combination' (newcomb) is the headline, with no rounding: no feature off the data, and no training point agrees "
        "with the sample on the group of every feature and on the fine value of every settled feature (within 0.05a of a "
        "training value).")
    say("'(valid)' rounds every feature and asks no feature off the data; '(round)' is rounding alone. Both count blends: "
        "(round) those that stop between two groups, (valid) those inside a group whose rounding mixes the two parents.")
    say("newcomb = coarse + fine: coarse-level (no training point has the sample's pattern of groups; caused by the onset, "
        "the same for every smoother) and fine-level (the pattern is listed, the settled fine values match no point with it). "
        "The smoother comparison uses the fine-level share. '@0.25a' is newcomb with settled meaning within 0.25a.")
    say("Every sample is one of: invalid (validity loss), copy5, newcomb, 'interp.' (valid, neither, some feature within 0.5a "
        "of a group centre), 'remain.' (valid, neither, no such feature: features in the outer half of a gap).")
    say("The share criterion is coarse at small k: c = 0.1 means at least 1 feature at k = 6 and 8, 2 at k = 16, 7 at "
        "k = 64. Comparisons across k lead with E[f].")

    say("\n== Training lists (S1): nearest neighbour of each training point")
    say("  setting                 coverage   median NN distance   features differing   share whose NN straddles groups")
    for name, g in sorted(S.lists.items(), key=lambda kv: (kv[1]["A"], kv[1]["k"], kv[1]["N"], kv[1]["rep"])):
        say(f"  {name:<22s} {g['coverage']:9.2g}   {g['nn_dist_median']:8.2f}             {g['nn_ndiff_mean']:6.2f}"
            f"               {g['nn_share_straddle']:.3f}")

    # ---------------- S1 predictions
    say("\n== S1 prediction 1: exact over the list copies at every onset")
    le = [r for r in S.runs if r["smoother"] == "list_exact"]
    c1 = dict(runs=len(le), min_copy5=min(r["copy_near"] for r in le), min_copy_over_ceiling=min(r["copy"] / 0.9973 ** r["k"] for r in le),
              max_newcomb=max(r["newcomb_settled"] for r in le), max_newcomb_valid=max(r["newcomb_valid"] for r in le), max_newcomb_round=max(r["newcomb"] for r in le), max_interp095=max(r["pooled"]["levels"]["0.95"] for r in le),
              max_validity=max(r["validity_loss"] for r in le),
              min_copy_of_source=min(r["copy_src"] for r in le))
    summ["checks"]["s1_list_exact"] = c1
    say(f"  {c1['runs']} runs: copy5 >= {c1['min_copy5']:.4f}; copy / 0.9973^k >= {c1['min_copy_over_ceiling']:.3f}; "
        f"new combinations <= {c1['max_newcomb']:.4f}; features off a training value by > 0.05a <= "
        f"{c1['max_interp095']:.5f}; validity loss <= {c1['max_validity']:.4f}")
    say(f"  share that is a copy of its own source: min {c1['min_copy_of_source']:.3f} (the rest are copies of another "
        "training point; that share grows with the onset)")

    say("\n== S1 prediction 2: per-feature exact has no in-between values, flips a fine value at rate Phi(-a/r0), and "
        "a changed sample is a new combination at rate 1 - N/4^k")
    ex = [r for r in S.runs if r["smoother"] == "exact"]
    c2 = dict(max_interp05=max(r["pooled"]["interp"] for r in ex), max_interp095=max(r["pooled"]["levels"]["0.95"] for r in ex),
              max_validity=max(r["validity_loss"] for r in ex))
    say(f"  {len(ex)} runs: per-feature rate at |z| <= 0.5a at most {c2['max_interp05']:.5f}, at |z| <= 0.95a at most "
        f"{c2['max_interp095']:.5f}; validity loss at most {c2['max_validity']:.4f}")
    say("  flip rate per feature (right side, other fine value), pooled over k and coverage, against Phi(-a/r0):")
    say("    A     r0     measured   Phi(-a/r0)   ratio   e(r0)")
    c2["flip"] = []
    for A in As:
        for r0 in S.config["r0_grid"][str(A)]:
            rr = [r for r in ex if r["A"] == A and abs(r["r0"] - r0) < 1e-9]
            w = np.array([r["k"] * r["n"] for r in rr], float)
            m = float((np.array([r["pooled"]["flip"] for r in rr]) * w).sum() / w.sum())
            pr = float(ndtr(-a / r0))
            c2["flip"].append(dict(A=A, r0=r0, measured=m, predicted=pr, e=float(e_theory(r0, A))))
            say(f"    {A:<5g} {r0:<6.3f} {m:.5f}    {pr:.5f}      {ratio(m, pr):5.2f}   {e_theory(r0, A):.4f}")
    say("  new combinations among changed samples, pooled over onsets and A, against 1 - (N-1)/(4^k-1):")
    say("    k    N      per-feature exact   box      splw_k0.5   predicted")
    c2["new_given_changed"] = []
    for k in ks:
        for N in Ns:
            row = dict(k=k, N=N, predicted=1 - (N - 1) / (4 ** k - 1))
            for sm in PF:
                rr = [r for r in S.runs if r["smoother"] == sm and r["k"] == k and r["N"] == N]
                if not rr:
                    break
                row[sm] = ratio(sum(r["newcomb_settled"] for r in rr), sum(r["changed"] for r in rr))
                row[sm + "_valid"] = ratio(sum(r["newcomb_valid"] for r in rr), sum(r["changed"] for r in rr))
                row[sm + "_round"] = ratio(sum(r["newcomb"] for r in rr), sum(r["changed"] for r in rr))
            if "exact" not in row:
                continue
            c2["new_given_changed"].append(row)
            say(f"    {k:<4d} {N:<6d} {row['exact']:.4f}              {row['box']:.4f}   {row['splw_k0.5']:.4f}      {row['predicted']:.4f}")
    say("  the same on samples whose features are all settled and some feature changed (the rate is about these; the count above is")
    say("  a lower bound because in-between features remove evidence). z = (measured - predicted)/s.e., s.e. binomial on those samples:")
    say("    k    N      per-feature exact          box                        splw_k0.5                  predicted")
    c2["new_given_changed_settled"] = []
    for k in ks:
        for N in Ns:
            pred = 1 - (N - 1) / (4 ** k - 1)
            row = dict(k=k, N=N, predicted=pred)
            for sm in PF:
                rr = [r for r in S.runs if r["smoother"] == sm and r["k"] == k and r["N"] == N]
                if not rr:
                    break
                m = sum(r["changed_settled"] * r["n"] for r in rr)
                p_ = ratio(sum(r["changed_settled_new"] * r["n"] for r in rr), m)
                se = math.sqrt(max(pred * (1 - pred), 1e-12) / m) if m else float("nan")
                row[sm] = dict(rate=p_, n=int(round(m)), z=(p_ - pred) / se if m else float("nan"))
            if "exact" not in row:
                continue
            c2["new_given_changed_settled"].append(row)
            f = lambda d: f"{d['rate']:.4f} (n {d['n']:>6d}, z {d['z']:+5.1f})"
            say(f"    {k:<4d} {N:<6d} {f(row['exact'])}  {f(row['box'])}  {f(row['splw_k0.5'])}  {pred:.4f}")
    summ["checks"]["s1_pf_exact"] = c2

    say("\n== S1 prediction 3: per-feature box and splw follow the R1 curve at every coverage")
    c3 = {}
    for sm in ("box", "splw_k0.5"):
        dz, dR, dloss = [], [], []
        for A in As:
            for k in ks:
                full = {round(r["r0"], 9): r for r in S.get(k, A, None, sm)}
                for N in Ns:
                    for rep in range(nrep[(k, N)]):
                        for r in S.get(k, A, N, sm, rep):
                            f = full[round(r["r0"], 9)]
                            p, q = r["pooled"]["interp"], f["pooled"]["interp"]
                            se = math.sqrt(max((p + q) / 2 * (1 - (p + q) / 2), 1e-9) * 2 / (r["n"] * k))
                            dz.append((p - q) / se)
                            dloss.append(abs(r["pooled"]["wrong"] - e_theory(r["r0"], A)))
                            if (A, sm) in P1:
                                lr, v = P1[(A, sm)]
                                dR.append(abs(p - float(np.interp(math.log(r["r0"]), lr, v))))
        dz = np.array(dz)
        c3[sm] = dict(points=len(dz), z_rms=float(np.sqrt((dz ** 2).mean())), z_max=float(np.abs(dz).max()),
                      max_abs_vs_r1=float(max(dR)), mean_abs_vs_r1=float(np.mean(dR)), max_wrong_minus_e=float(max(dloss)))
        say(f"  {sm}: per-feature interpolation rate, sparse list against full coverage at the same onset, {len(dz)} "
            f"points: rms z {c3[sm]['z_rms']:.2f}, max |z| {c3[sm]['z_max']:.2f} (1 expected if identical)")
        say(f"      against R1's stored curve (log-interpolated in r0): mean |diff| {c3[sm]['mean_abs_vs_r1']:.4f}, "
            f"max {c3[sm]['max_abs_vs_r1']:.4f}; wrong-group rate against e(r0): max |diff| {c3[sm]['max_wrong_minus_e']:.4f}")
    worst, wao = 0.0, 0.0
    for r in S.runs:
        if r["N"] is None and r["smoother"] in ("box", "splw_k0.5"):
            q = r["pooled"]
            for c in (C_HEAD, None):
                worst = max(worst, abs(p_ge(r["hist_lf"], r["k"], c) - float(indep(r["k"], q["wrong"], q["hull_exit"], q["interp"], c)[2])))
            wao = max(wao, q["wrong_and_off"])
    c3["indep_formula_max_diff"], c3["max_wrong_and_off"] = worst, wao
    say(f"  R1's loss-free criterion uses independence of the features. Against the full-coverage box and splw runs here, "
        f"measured P(f >= c and neither loss) minus the formula from the same run's per-feature rates: max |diff| {worst:.4f}")
    say(f"  per-feature rate of 'other side and off the data' in those runs: at most {wao:.5f} (R1 counts it as source loss)")
    summ["checks"]["s1_pf_smooth"] = c3

    say("\n== S1 prediction 4: nearest pair")
    say("  Headline figures: loss-free samples, in between only where the final pair differs inside one group. In brackets:")
    say("  the unrestricted count (any feature within 0.5a of its centre) on loss-free samples / every sample.")
    say("  Onset where nearest pair starts to interpolate: smallest r0 with P(at least one feature interpolated) >= 1/2")
    say("  and smallest r0 with E[f] >= 0.02, against half the median nearest-neighbour distance of the list.")
    say("  'differ' and 'straddle' are the pair at the END of the flow: features in which it differs, share that straddles groups.")
    say("    A    k    N (coverage)      NN dist/2   r0: P(>=1)>=1/2 [overall]   r0: E[f]>=0.02   max E[f] (at r0) [loss-free / overall]   "
        "max P(f>=0.1) [loss-free / overall]   differ (lo/hi onset)   straddle (lo/hi onset)   "
        "max new comb., fine level: not str. / all;  settled / rounding, valid / rounding only / every feature within 0.05a")
    c4 = dict(rows=[])
    for A in As:
        for k in ks:
            for N in covs:
                for rep in range(nrep[(k, N)]):
                    rr = S.get(k, A, N, "pair_k0.5", rep)
                    c = curves(rr, k)
                    geo = S.lists.get(f"k{k}_A{A:g}_N{N}_rep{rep}") if N is not None else None
                    half = geo["nn_dist_median"] / 2 if geo else a
                    i = int(np.argmax(c["Ef"]))
                    row = dict(A=A, k=k, N=N, rep=rep, half_nn=half, r_any=first_cross(c["rs"], c["p1"], 0.5),
                               r_any_all=first_cross(c["rs"], c["p1_all"], 0.5),
                               r_ef=first_cross(c["rs"], c["Ef"], 0.02), max_Ef=c["Ef"][i], r_max_Ef=c["rs"][i],
                               max_Ef_lf=max(c["Ef_lf"]), max_Ef_all=max(c["Ef_all"]),
                               max_pc=max(c["pc"]), max_pc_lf=max(c["pc_lf"]), max_pc_all=max(c["pc_all"]),
                               max_new_fine=max(c["new_fine"]), max_new_fine_all=max(c["new_fine_all"]), max_new=max(c["new"]), max_new_valid=max(c["new_valid"]), max_new_round=max(c["new_round"]),
                               max_new_near=max(r["newcomb_near"] for r in rr),
                               ndiff=[rr[0]["pair"]["end"]["ndiff_mean"], rr[-1]["pair"]["end"]["ndiff_mean"]],
                               strad=[rr[0]["pair"]["end"]["share_straddle"], rr[-1]["pair"]["end"]["share_straddle"]],
                               windows=windows(rr, k))
                    c4["rows"].append(row)
                    f = lambda v: "  never" if v is None else f"{v:7.2f}"
                    say(f"    {A:<4g} {k:<4d} {cov_label(N, k) + ('' if rep == 0 else f' #{rep + 1}'):<16s}  {half:6.2f}      {f(row['r_any'])} [{f(row['r_any_all'])}]         "
                        f"{f(row['r_ef'])}          {row['max_Ef']:.3f} ({row['r_max_Ef']:.2f}) [{row['max_Ef_lf']:.3f} / {row['max_Ef_all']:.3f}]         "
                        f"{row['max_pc']:.3f} [{row['max_pc_lf']:.3f} / {row['max_pc_all']:.3f}]          "
                        f"{row['ndiff'][0]:.2f} / {row['ndiff'][1]:.2f}          {row['strad'][0]:.3f} / {row['strad'][1]:.3f}            "
                        f"{row['max_new_fine']:.3f} / {row['max_new_fine_all']:.3f};  {row['max_new']:.3f} / {row['max_new_valid']:.3f} / {row['max_new_round']:.3f} / {row['max_new_near']:.4f}")
    pr = [r for r in S.runs if r["smoother"] == "pair_k0.5"]
    c4["max_newcomb_all_runs"] = max(r["newcomb_settled"] for r in pr)
    c4["max_newcomb_fine_nostr_all_runs"] = max(r["newcomb_fine_nostr"] for r in pr)
    c4["max_newcomb_fine_all_runs"] = max(r["newcomb_fine"] for r in pr)
    c4["max_newcomb_valid_all_runs"] = max(r["newcomb_valid"] for r in pr)
    c4["max_newcomb_round_all_runs"] = max(r["newcomb"] for r in pr)
    c4["max_newcomb_near_all_runs"] = max(r["newcomb_near"] for r in pr)
    c4["max_newcomb_clean_all_runs"] = max(r["newcomb_clean"] for r in pr)
    say(f"  new combinations over all {len(pr)} nearest-pair runs: fine level at most {c4['max_newcomb_fine_nostr_all_runs']:.4f} when the "
        f"final pair does not straddle (headline), {c4['max_newcomb_fine_all_runs']:.4f} with straddling pairs; coarse and fine "
        f"together at most {c4['max_newcomb_all_runs']:.4f}; "
        f"{c4['max_newcomb_valid_all_runs']:.4f} by rounding with no feature off the data; {c4['max_newcomb_round_all_runs']:.4f} by rounding alone; {c4['max_newcomb_near_all_runs']:.4f} with every feature "
        f"within 0.05a of a training value, {c4['max_newcomb_clean_all_runs']:.4f} within 3 rho. Rounding alone also counts a blend "
        "that stops between two groups, which rounds to a value neither training point has.")

    say("  Near full coverage against full coverage (k = 6, N = 4000 against all, same onsets): largest difference")
    c4["near_full"] = {}
    for A in As:
        x, y = S.get(6, A, 4000, "pair_k0.5"), S.get(6, A, None, "pair_k0.5")
        if x and y:
            cx, cy = curves(x, 6), curves(y, 6)
            dd = {m: float(np.abs(np.array(cx[m]) - np.array(cy[m])).max()) for m in ("Ef", "Ef_all", "src", "val", "p1", "copy_near")}
            # margin in SE for the rates (two independent binomials at n = 4000; conservative if the starts are shared)
            zz = {}
            for m in ("src", "val", "p1", "copy_near"):
                px, py = np.array(cx[m]), np.array(cy[m])
                se = np.sqrt(px * (1 - px) / 4000 + py * (1 - py) / 4000)
                zz[m] = float(np.max(np.abs(px - py) / np.maximum(se, 1e-12)))
            dd["z"] = zz
            c4["near_full"][str(A)] = dd
            say(f"    A = {A:g}: E[f] {dd['Ef']:.4f} (overall {dd['Ef_all']:.4f}), source loss {dd['src']:.4f}, validity loss {dd['val']:.4f}, "
                f"P(>=1) {dd['p1']:.4f}, copy5 {dd['copy_near']:.4f}; largest |z| source {zz['src']:.1f}, validity {zz['val']:.1f}, "
                f"P(>=1) {zz['p1']:.1f}, copy5 {zz['copy_near']:.1f}")

    say("  Inside the per-feature window (grid onsets where box at the same setting passes both losses and c = 0.1):")
    say("    A    k    N (coverage)      onsets                nearest pair: copy5   copy     E[f] [overall]    validity   source   P(f>=0.1)   final pair straddles")
    c4["inside"] = []
    for A in As:
        for k in ks:
            for N in covs:
                rr, bb = S.get(k, A, N, "pair_k0.5"), S.get(k, A, N, "box")
                if not rr or not bb:
                    continue
                good = set(round(r, 9) for r in windows(bb, k)["c01"]["grid"])
                sel = [r for r in rr if round(r["r0"], 9) in good]
                if not sel:
                    say(f"    {A:<4g} {k:<4d} {cov_label(N, k):<16s}  box has no passing grid onset")
                    continue
                m = lambda f: float(np.mean([f(r) for r in sel]))
                row = dict(A=A, k=k, N=N, onsets=sorted(good), copy_near=m(lambda r: r["copy_near"]), copy=m(lambda r: r["copy"]),
                           Ef=m(lambda r: r["Ef_lf"]), Ef_all=m(lambda r: r["pooled"]["interp"]), val=m(lambda r: r["validity_loss"]),
                           val_max=max(r["validity_loss"] for r in sel), src=m(lambda r: r["source_loss"]),
                           pc=m(lambda r: p_ge(r["hist_lf"], k, C_HEAD)), straddle=m(lambda r: r["straddle"]))
                c4["inside"].append(row)
                say(f"    {A:<4g} {k:<4d} {cov_label(N, k):<16s}  {min(good):.2f}-{max(good):.2f} ({len(good)} onsets)      "
                    f"{row['copy_near']:.3f}        {row['copy']:.3f}    {row['Ef']:.3f} [{row['Ef_all']:.3f}]    {row['val']:.3f}      {row['src']:.3f}    {row['pc']:.3f}       {row['straddle']:.3f}")

    say("  All-or-nothing, tested on the quantity itself: samples on the ramp at the end whose final pair differs in >= 2 fine")
    say("  features; t = (x - y2)/(y1 - y2) per fine feature; a sample violates if its fine features' t differ by more than 0.05.")
    say("  Split by whether the pair changed while the sample was on the ramp. Then straddling, from the raw positions, pooled over onsets.")
    say("    A    k    N (coverage)      share   violate   violate | pair changed on ramp (share)   violate | not changed     "
        "validity loss if the pair straddles / does not / off ramp     share of validity loss from straddling ramp pairs")
    c4["raw"] = []
    for A in As:
        for k in ks:
            for N in covs:
                st = pool(r.get("prs") for r in S.get(k, A, N, "pair_k0.5"))
                if not st:
                    continue
                row = dict(A=A, k=k, N=N, multi=st["multi"] / st["n"], violate=ratio(st["wide"], st["multi"]),
                           violate_rsw=ratio(st["wide_rsw"], st["multi_rsw"]), rsw_share=ratio(st["multi_rsw"], st["multi"]),
                           violate_norsw=ratio(st["wide_norsw"], st["multi_norsw"]), n_multi=st["multi"],
                           off_str=ratio(st["ramp_str_off"], st["ramp_str"]), off_nostr=ratio(st["ramp_nostr_off"], st["ramp_nostr"]),
                           off_noramp=ratio(st["noramp_off"], st["noramp"]), off_from_str=ratio(st["off_ramp_str"], st["off"]),
                           ramp_str_share=st["ramp_str"] / st["n"])
                c4["raw"].append(row)
                say(f"    {A:<4g} {k:<4d} {cov_label(N, k):<16s}  {row['multi']:.3f}   {row['violate']:.4f}    {row['violate_rsw']:.4f} ({row['rsw_share']:.3f})"
                    f"                        {row['violate_norsw']:.4f}          {row['off_str']:.3f} / {row['off_nostr']:.3f} / "
                    f"{row['off_noramp']:.3f}                                   {row['off_from_str']:.3f}")
    pr_all = [r for r in S.runs + R.runs if r["smoother"].startswith("pair")]
    d_ef = max(abs(r["Ef_lf"] - r["Ef_lf_nostr"]) for r in pr_all)
    worst = max(pr_all, key=lambda r: abs(r["Ef_lf"] - r["Ef_lf_nostr"]))
    c4["crosscheck"] = dict(max_abs_Ef_lf_vs_nostr=d_ef, worst=dict(stage=worst["stage"], k=worst["k"], A=worst["A"], N=worst["N"],
                            r0=worst["r0"], smoother=worst["smoother"], Ef_lf=worst["Ef_lf"], Ef_lf_nostr=worst["Ef_lf_nostr"]),
                            min_pair_agree=min(r["pair_agree"] for r in pr_all))
    say(f"  Cross-check, all {len(pr_all)} nearest-pair runs: headline E[f] (in between only where the final pair differs inside one "
        f"group) against the earlier one (every feature, non-straddling samples): max |difference| {d_ef:.4f} "
        f"(at {worst['stage']} k={worst['k']} A={worst['A']:g} N={worst['N']} r0={worst['r0']:.2f}: {worst['Ef_lf']:.4f} / {worst['Ef_lf_nostr']:.4f}). "
        f"Recomputed final pair has the recorded numbers of differing and straddling features in at least "
        f"{100 * c4['crosscheck']['min_pair_agree']:.2f}% of samples per run.")
    summ["checks"]["s1_pair"] = c4

    # ---------------- what the samples are
    say("\n== S1: what the samples are, at the largest grid onset where per-feature box passes both losses at that setting")
    say("   shares: invalid / copy5 / new coarse-level / new fine-level / interpolated only / remainder (sum 1);  then new at 0.25a;")
    say("   nearest pair also {new fine-level, final pair not straddling}")
    say("    A    k    N (coverage)      r0     " + "".join(f"{sm:<58s}" for sm in S1_SM))
    summ["s1_shares"] = {}
    for A in As:
        for k in ks:
            for N in covs:
                if not nrep[(k, N)]:
                    continue
                ok = [r["r0"] for r in S.get(k, A, N, "box") if r["source_loss"] <= EPS and r["validity_loss"] <= EPS]
                if not ok:
                    continue
                r0, cells = max(ok), []
                for sm in S1_SM:
                    rr = [r for r in S.get(k, A, N, "exact" if (sm == "list_exact" and N is None) else sm) if abs(r["r0"] - r0) < 1e-9]
                    if not rr:
                        cells.append("-")
                        continue
                    r = rr[0]
                    row = dict(r0=r0, invalid=r["validity_loss"], copy=r["copy_near"], new_coarse=r["newcomb_coarse"], new_fine=r["newcomb_fine"],
                               interp_only=r["interp_only"], remainder=r["remainder"], new_025=r["newcomb_settled_025"], Ef=r["Ef_lf" + hl(r)], Ef_all=r["pooled"]["interp"])
                    summ["s1_shares"][f"k{k}_A{A:g}_N{'all' if N is None else N}_{sm}"] = row
                    cells.append(f"{row['invalid']:.3f}/{row['copy']:.3f}/{row['new_coarse']:.3f}/{row['new_fine']:.3f}/{row['interp_only']:.3f}/"
                                 f"{row['remainder']:.3f}; {row['new_025']:.3f}" + (f" {{{r['newcomb_fine_nostr']:.3f}}}" if "newcomb_fine_nostr" in r else ""))
                    if "newcomb_fine_nostr" in r:
                        row["new_fine_nostr"] = r["newcomb_fine_nostr"]
                say(f"    {A:<4g} {k:<4d} {cov_label(N, k):<16s}  {r0:<6.2f} " + "".join(f"{c:<58s}" for c in cells))

    # ---------------- list-to-list spread
    say("\n== S1: list-to-list spread at k = 8, N = 1000 (three random lists; each also has its own starting noise)")
    say("    A     smoother       largest SD over onsets of:  E[f]     validity   source    copy5    new comb.   (binomial SE of a 0.5 rate at n = 4000: 0.008)")
    sp = []
    for A in As:
        for sm in S1_SM:
            reps = [S.get(8, A, 1000, sm, rep) for rep in range(nrep.get((8, 1000), 1))]
            if len(reps) < 2 or not all(reps):
                continue
            sd = lambda f: float(max(np.std([[f(r) for r in rr] for rr in reps], axis=0, ddof=1)))
            row = dict(A=A, smoother=sm, Ef=sd(lambda r: r["Ef_lf" + hl(r)]), val=sd(lambda r: r["validity_loss"]),
                       src=sd(lambda r: r["source_loss"]), copy_near=sd(lambda r: r["copy_near"]), new=sd(lambda r: r["newcomb_settled"]))
            sp.append(row)
            say(f"    {A:<5g} {sm:<14s}                             {row['Ef']:.4f}   {row['val']:.4f}     {row['src']:.4f}    "
                f"{row['copy_near']:.4f}   {row['new']:.4f}")
    summ["checks"]["s1_spread"] = sp

    # ---------------- S1b: the ball over the list
    if B is not None and B.runs:
        b0 = B.runs[0]
        k, A, N = b0["k"], b0["A"], b0["N"]
        say(f"\n== S1b: ball average of the exact score over the list, k = {k}, N = {N}, A = {A:g} (S1's list, onsets and starts)")
        say("  The S1 smoothers at the same setting are repeated for comparison. per-feature columns: share of features")
        say("  within 3 rho of a training value (mem), within 0.05a (near), off the data (off).")
        say("  E[f] and P(>=1) are on loss-free samples; for nearest pair in between only where the final pair differs inside one group. The ball")
        say("  keeps no pair record, so its in-between values and new combinations cannot be split by straddling (a limit).")
        say("    smoother       r0      source  valid.  E[f]    overall P(>=1)  copy5   copy    newcomb  =coarse  +fine    @0.25a   remain.  (valid)  (round)  changed   mem     near    off")
        sb = dict(rows=[], windows={})
        names = sorted({r["smoother"] for r in B.runs})
        for sm in names + ["pair_k0.5", "list_exact", "box"]:
            rr = B.get(k, A, N, sm) if sm in names else S.get(k, A, N, sm)
            if not rr:
                continue
            sb["windows"][sm] = windows(rr, k)
            for r in rr:
                sb["rows"].append(dict(smoother=sm, r0=r["r0"], src=r["source_loss"], val=r["validity_loss"], Ef=r["Ef_lf" + hl(r)],
                                       Ef_all=r["pooled"]["interp"], p1=p_ge(r["hist_lf" + hl(r)], k), new_fine=r["newcomb_fine" + hn(r)], copy_near=r["copy_near"], copy=r["copy"], new=r["newcomb_settled"], new_valid=r["newcomb_valid"], new_round=r["newcomb"],
                                       mem=r["pooled"]["mem"], near=r["pooled"]["near"], off=r["pooled"]["off"]))
                say(f"    {sm:<14s} {r['r0']:<7.3f} {r['source_loss']:.3f}   {r['validity_loss']:.3f}   {r['Ef_lf' + hl(r)]:.4f}  {r['pooled']['interp']:.4f}  "
                    f"{p_ge(r['hist_lf' + hl(r)], k):.3f}   {r['copy_near']:.3f}   {r['copy']:.3f}   {r['newcomb_settled']:.3f}    {r['newcomb_coarse']:.3f}    {r["newcomb_fine" + hn(r)]:.3f}    {r['newcomb_settled_025']:.3f}    "
                    f"{r['remainder']:.3f}    {r['newcomb_valid']:.3f}    {r['newcomb']:.3f}    {r['changed']:.3f}     "
                    f"{r['pooled']['mem']:.3f}   {r['pooled']['near']:.3f}   {r['pooled']['off']:.4f}")
            say(f"    {sm}: window c = 0.1 / at least one: {wfmt(sb['windows'][sm]['c01'])} / {wfmt(sb['windows'][sm]['any'])}")
        summ["checks"]["s1b"] = sb

    # ---------------- S1 windows
    say("\n== S1 windows: c = 0.1 / at least one feature  (both losses <= 0.05 and P(f >= c and neither loss) >= 1/2;")
    say("   '<' or '>' = ends on the onset grid; after the bar, the c = 0.1 window with P(f >= c) over every sample, the rule")
    say("   before the review; nearest pair: after a second bar the c = 0.1 window with the unrestricted in-between count)")
    say("    A    k    N (coverage)      " + "".join(f"{sm:<62s}" for sm in S1_SM))
    for A in As:
        for k in ks:
            for N in covs:
                if not nrep[(k, N)]:
                    continue
                cells = []
                for sm in S1_SM:
                    rr = S.get(k, A, N, "exact" if (sm == "list_exact" and N is None) else sm)
                    w = windows(rr, k)
                    summ["s1"][f"k{k}_A{A:g}_N{'all' if N is None else N}_{sm}"] = w
                    cells.append(f"{wfmt(w['c01'])} / {wfmt(w['any'])} | {wfmt(w['c01_all'])}" + (f" | {wfmt(w['c01_lf'])}" if sm.startswith("pair") else ""))
                say(f"    {A:<4g} {k:<4d} {cov_label(N, k):<16s}  " + "".join(f"{c:<62s}" for c in cells))
    say("\n== S1 across k: E[f] first. Largest E[f] (loss-free samples; nearest pair: in between where the final pair differs inside a group) over the grid")
    say("   onsets where source loss and validity loss are each <= 0.05 (the onset in brackets, then E[f] over every sample")
    say("   at that onset; '-' = no grid onset passes both losses), then the c = 0.1 window. c = 0.1 asks for at")
    say("   least 1 interpolated feature at k = 6 and 8, 2 at k = 16 and 7 at k = 64, so the windows are not comparable across k.")
    say("    A    k    N (coverage)      " + "".join(f"{sm:<36s}" for sm in S1_SM))
    summ["s1_Ef"] = {}
    for A in As:
        for k in ks:
            for N in covs:
                if not nrep[(k, N)]:
                    continue
                cells = []
                for sm in S1_SM:
                    rr = S.get(k, A, N, "exact" if (sm == "list_exact" and N is None) else sm)
                    ok = [r for r in rr if r["source_loss"] <= EPS and r["validity_loss"] <= EPS]
                    best = max(ok, key=lambda r: r["Ef_lf" + hl(r)]) if ok else None
                    summ["s1_Ef"][f"k{k}_A{A:g}_N{'all' if N is None else N}_{sm}"] = None if best is None else dict(
                        Ef=best["Ef_lf" + hl(best)], Ef_overall=best["pooled"]["interp"], r0=best["r0"], onsets_within_budget=[r["r0"] for r in ok])
                    cells.append(("-" if best is None else f"{best['Ef_lf' + hl(best)]:.3f} ({best['r0']:.2f}; {best['pooled']['interp']:.3f})") + "  " + wfmt(windows(rr, k)["c01"]))
                say(f"    {A:<4g} {k:<4d} {cov_label(N, k):<16s}  " + "".join(f"{c:<36s}" for c in cells))
    say(f"    predicted source-loss edge r_upper_theory(k, A): " + ", ".join(f"k={k} A={A:g}: {r_upper_theory(k, A):.2f}" for A in As for k in ks))

    # ---------------- R2a
    say("\n\n== R2a: nearest pair with every combination present")
    rk, rA = sorted({r["k"] for r in R.runs}), sorted({r["A"] for r in R.runs})
    rsm = sorted({r["smoother"] for r in R.runs})
    say("  Windows, R2a against R1 under the same rule (c = 0.1 / at least one feature). R2a: loss-free samples, in between")
    say("  only where the final pair differs inside a group; after the bar, c = 0.1 with the unrestricted count. R1: from its stored per-feature")
    say("  rates and independence, resampled onto R2a's onset grid; after the bar, R1's c = 0.1 window on its own finer")
    say("  grid, which shows the grid effect on the edges and is not the comparison.")
    say("    A     k    " + "".join(f"{sm:<46s}" for sm in rsm + ["R1 box", "R1 splw_k0.5"]) + "source-loss edge (predicted)")
    c5 = dict(rows=[])
    for A in rA:
        for k in rk:
            cells = []
            for sm in rsm:
                w = windows(R.get(k, A, None, sm), k)
                summ["r2a"][f"k{k}_A{A:g}_{sm}"] = w
                cells.append(f"{wfmt(w['c01'])} / {wfmt(w['any'])} | {wfmt(w['c01_lf'])}")
            for sm in ("box", "splw_k0.5"):
                w = W1[(A, sm, k)]
                cells.append(f"{wfmt(w['c01'])} / {wfmt(w['any'])} | {wfmt(W1d[(A, sm, k)]['c01'])}")
            say(f"    {A:<5g} {k:<4d} " + "".join(f"{c:<46s}" for c in cells) + f"{r_upper_theory(k, A):.2f}")
    say("  Per setting, over the onset grid (loss-free samples, in between where the final pair differs in a group; [..] = every sample): largest")
    say("  P(two or more features interpolated), largest E[f] and k*E[f], largest P(at least one), largest")
    say("  P(f >= 0.1); the final pair: features differing (max over onsets), share on the ramp (min-max), share that")
    say("  switched pair while on the ramp (max), share that was on a ramp and is not at the end (max).")
    say("    A     k    smoother     max P(>=2)        max E[f]          max k*E[f]  max P(>=1)      max P(f>=0.1)    differ   on ramp at end   ramp switch   lost ramp")
    for A in rA:
        for k in rk:
            for sm in rsm:
                rr = R.get(k, A, None, sm)
                c = curves(rr, k)
                row = dict(A=A, k=k, smoother=sm, max_p2=max(c["p2"]), max_Ef=max(c["Ef"]), max_p1=max(c["p1"]), max_pc=max(c["pc"]),
                           max_p2_all=max(c["p2_all"]), max_Ef_all=max(c["Ef_all"]), max_p1_all=max(c["p1_all"]), max_pc_all=max(c["pc_all"]),
                           ndiff_max=max(r["pair"]["end"]["ndiff_mean"] for r in rr),
                           ramp=[min(r["pair"]["end"]["ramp"] for r in rr), max(r["pair"]["end"]["ramp"] for r in rr)],
                           ramp_switch=max(r["pair"]["ramp_switch"] for r in rr), lost=max(r["pair"]["lost_ramp"] for r in rr),
                           switched=max(r["pair"]["switched"] for r in rr))
                c5["rows"].append(row)
                say(f"    {A:<5g} {k:<4d} {sm:<12s} {row['max_p2']:.4f} [{row['max_p2_all']:.4f}]   {row['max_Ef']:.4f} [{row['max_Ef_all']:.4f}]   {k * row['max_Ef']:.3f}    "
                    f"{row['max_p1']:.3f} [{row['max_p1_all']:.3f}]   {row['max_pc']:.3f} [{row['max_pc_all']:.3f}]    {row['ndiff_max']:.2f}     {row['ramp'][0]:.3f}-{row['ramp'][1]:.3f}      "
                    f"{row['ramp_switch']:.4f}        {row['lost']:.4f}")
    say("  Pair switches and validity loss by onset (share of samples):")
    say("    A     k    smoother     r0      source   validity  E[f]    overall P(>=1)  resolved at start  switched  ramp switch  lost ramp  "
        "final pair straddles  validity loss if it straddles / if not")
    c5["by_onset"] = []
    for A in rA:
        for k in rk:
            for sm in rsm:
                for r in R.get(k, A, None, sm):
                    st = r.get("prs") or defaultdict(int)
                    p = r["pair"]
                    strad = (st["ramp_str"]) / st["n"] if st["n"] else float("nan")
                    row = dict(A=A, k=k, smoother=sm, r0=r["r0"], src=r["source_loss"], val=r["validity_loss"],
                               Ef=r["Ef_lf"], Ef_all=r["pooled"]["interp"], p1=p_ge(r["hist_lf"], k), resolved_start=p["start"]["resolved"],
                               switched=p["switched"], ramp_switch=p["ramp_switch"], lost=p["lost_ramp"], straddle=strad,
                               off_str=ratio(st["ramp_str_off"], st["ramp_str"]), off_nostr=ratio(st["ramp_nostr_off"], st["ramp_nostr"]),
                               off_from_str=ratio(st["off_ramp_str"], st["off"]), lost_switch=ratio(st["lost_switch"], st["lost"]))
                    c5["by_onset"].append(row)
                    say(f"    {A:<5g} {k:<4d} {sm:<12s} {r['r0']:<7.3f} {row['src']:.3f}    {row['val']:.3f}     {row['Ef']:.4f}  {row['Ef_all']:.4f}  {row['p1']:.3f}   "
                        f"{row['resolved_start']:.3f}              {row['switched']:.3f}     {row['ramp_switch']:.4f}       {row['lost']:.4f}     "
                        f"{row['straddle']:.4f}                {row['off_str']:.3f} / {row['off_nostr']:.4f}")
    tot = pool(r.get("prs") for r in R.runs)
    if tot:
        c5["pooled"] = dict(off_if_straddle=ratio(tot["ramp_str_off"], tot["ramp_str"]), off_if_not=ratio(tot["ramp_nostr_off"], tot["ramp_nostr"]),
                            off_noramp=ratio(tot["noramp_off"], tot["noramp"]), off_from_straddle=ratio(tot["off_ramp_str"], tot["off"]),
                            lost_of_ever=ratio(tot["lost"], tot["ever"]), lost_with_switch=ratio(tot["lost_switch"], tot["lost"]))
        q = c5["pooled"]
        say(f"  Pooled over all R2a runs: validity loss {q['off_if_straddle']:.3f} when the final pair straddles the coarse gap "
            f"(on the ramp), {q['off_if_not']:.4f} when it does not, {q['off_noramp']:.4f} off the ramp; {q['off_from_straddle']:.3f} of "
            f"all validity loss comes from straddling ramp pairs.")
        say(f"  Of samples ever on a ramp, {q['lost_of_ever']:.4f} are not on one at the end; {q['lost_with_switch']:.3f} of those "
            f"changed pair while on the ramp.")
    summ["checks"]["r2a"] = c5

    # ---------------- appendix
    say("\n\n== Appendix: every S1 run")
    for A in As:
        for k in ks:
            for N in covs:
                for rep in range(nrep[(k, N)]):
                    for sm in S1_SM:
                        rr = S.get(k, A, N, sm, rep)
                        if not rr:
                            continue
                        say(f"\n-- A={A:g} k={k} N={cov_label(N, k)} rep={rep} {sm}")
                        say("   r0      source  valid.  E[f]    P(>=1)  P(f>=.1) copy    copy5   newcomb =coarse +fine   @0.25a  interp. remain. (valid) (round) changed flip     p(.95a)  "
                            "src(sign)  overall: E[f]  P(>=1)  P(f>=.1)" +
                            ("   loss-free with straddling pairs: E[f]  P(f>=.1)  +fine   pair end: differ straddle ramp   switched" if sm.startswith("pair") else ""))
                        for r in rr:
                            h = hl(r)
                            s = (f"   {r['r0']:<7.3f} {r['source_loss']:.3f}   {r['validity_loss']:.3f}   {r['Ef_lf' + h]:.4f}  "
                                 f"{p_ge(r['hist_lf' + h], k):.3f}   {p_ge(r['hist_lf' + h], k, C_HEAD):.3f}    {r['copy']:.3f}   {r['copy_near']:.3f}   "
                                 f"{r['newcomb_settled']:.3f}   {r['newcomb_coarse']:.3f}   {r['newcomb_fine' + h]:.3f}   {r['newcomb_settled_025']:.3f}   "
                                 f"{r['interp_only']:.3f}   {r['remainder']:.3f}   {r['newcomb_valid']:.3f}   {r['newcomb']:.3f}   {r['changed']:.3f}   {r['pooled']['flip']:.4f}   {r['pooled']['levels']['0.95']:.4f}   "
                                 f"{r['source_loss_sign']:.3f}               {r['pooled']['interp']:.4f}  {p_ge(r['hist'], k):.3f}   {p_ge(r['hist'], k, C_HEAD):.3f}")
                            if "pair" in r:
                                e = r["pair"]["end"]
                                s += (f"                                      {r['Ef_lf']:.4f}  {p_ge(r['hist_lf'], k, C_HEAD):.3f}     {r['newcomb_fine']:.3f}"
                                      f"             {e['ndiff_mean']:5.2f}  {e['share_straddle']:.3f}    {e['ramp']:.3f}  {r['pair']['switched']:.3f}")
                            say(s)
    return "\n".join(L) + "\n", summ


# ------------------------------------------------------------------ figures
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = ["#84b9f3", "#338ced", "#1757ac", "#0e3d7e"]          # one hue, light to dark: coverage low to full
BALL = "#f47230"
CAT = {"R1 box": "#257de0", "pair_k0.5": "#f47230", "R1 splw_k0.5": "#00b894", "pair_k1.2": "#f2a600"}


def title(fig, text, width):
    """Left-aligned title wrapped to the figure width; returns the top of the area left for the panels."""
    lines = "\n".join(textwrap.fill(par, width) for par in text.split("\n"))
    fig.text(0.01, 0.995, lines, fontsize=10, color=INK, ha="left", va="top")   # not suptitle: tight_layout would pad it
    return 1 - (lines.count("\n") + 1) * 0.165 / fig.get_figheight() - 0.01


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)


def fig_a7(S, k, A, plt, B=None):
    Ns = sorted({r["N"] for r in S.runs if r["N"] is not None and r["k"] == k})
    covs = Ns + [None]
    rows = [("copy", "copies"), ("new_fine", "new comb., fine level"), ("Ef", "$E[f]$, loss-free"), ("val", "validity loss")]
    fig, ax = plt.subplots(len(rows), len(S1_SM), figsize=(15.5, 9.6), sharex=True, sharey="row")
    marks = ["o", "s", "^", "D"]
    for j, sm in enumerate(S1_SM):
        for ci, N in enumerate(covs):
            for rep in range(3):
                rr = S.get(k, A, N, "exact" if (sm == "list_exact" and N is None) else sm, rep)
                if not rr:
                    continue
                c = curves(rr, k)
                lab = ("every combination" if N is None else f"N = {N} ({N / 4 ** k:.1g} of all)") if rep == 0 else None
                for i, (m, _) in enumerate(rows):
                    ax[i, j].plot(c["rs"], c[m], marker=marks[ci], ms=4 if rep == 0 else 2.5, lw=2 if rep == 0 else 0.9,
                                  color=SEQ[{250: 0, 1000: 1, 4000: 2, None: 3}.get(N, 2)], label=lab, alpha=1 if rep == 0 else 0.7,
                                  ls="-" if N is not None else "--")
        ball = [] if (B is None or sm != "pair_k0.5") else sorted({r["smoother"] for r in B.runs if r["k"] == k and r["A"] == A})
        for bi, bs in enumerate(ball):  # S1b: the ball over the list, in the column of the other blind smoother
            rr = B.get(k, A, B.runs[0]["N"], bs)
            c = curves(rr, k)
            for i, (m, _) in enumerate(rows):
                ax[i, j].plot(c["rs"], c[m], marker="X", ms=5, lw=2, ls=(0, (4, 2)) if bi == 0 else ":", color=BALL,
                              label=f"ball over the list, rule ({'ii' if bs[4] == '2' else 'i'}), N = {rr[0]['N']}")
        for i, (m, name) in enumerate(rows):
            b = ax[i, j]
            style(b)
            b.set_xscale("log")
            xt = [t for t in (0.2, 0.5, 1, 2, 5, 10) if t <= 1.05 * max(S.config["r0_grid"][str(A)])]
            b.set_xticks(xt)
            b.set_xticklabels([f"{t:g}" for t in xt])
            b.minorticks_off()
            b.axvline(r_upper_theory(k, A), color=INK2, ls=":", lw=1)
            if m == "val":
                b.axhline(EPS, color=INK2, ls="-", lw=0.6)
                b.set_ylim(-0.03, 1.03)
            elif m == "Ef":
                b.set_ylim(-0.01, 0.3)
            else:
                b.set_ylim(-0.03, 1.03)
            if j == 0:
                b.set_ylabel(name, color=INK, fontsize=10)
            if i == 0:
                b.set_title(LABEL[sm] + ("; ball (orange)" if ball else ""), color=INK, fontsize=10)
            if i == len(rows) - 1:
                b.set_xlabel("onset $r_0$ (units of $a$)", color=INK2, fontsize=9)
    h, l = ax[0, 0].get_legend_handles_labels()
    h2, l2 = ax[0, 1].get_legend_handles_labels()
    h, l = h + [x for x, y in zip(h2, l2) if y not in l], l + [y for y in l2 if y not in l]
    fig.legend(h, l, loc="lower center", ncol=len(l), fontsize=9, frameon=False, title="training list", title_fontsize=9)
    top = title(fig, f"S1, $k = {k}$, $A = {A:g}$: what each smoother makes as coverage of the training list falls. Dotted line: "
                f"predicted source-loss edge. Thin lines at $N = 1000$, $k = 8$: two more random lists.\n"
                f"Copies: every feature within $3\\rho$ of a training value and the combination in the list (ceiling "
                f"$0.9973^k = {0.9973 ** k:.3f}$). New combination, fine level: no feature off the data, the pattern of groups "
                f"is in the list, and no training point with it matches every settled fine value.\n"
                f"$E[f]$ counts in-between features on samples with neither loss. Nearest pair: in between only where the final pair "
                f"differs inside one group, new combinations only where it does not straddle groups; the ball has no pair record.", 190)
    fig.tight_layout(rect=(0, 0.06, 1, top))
    p = os.path.join(OUT, f"figA7_coverage_k{k}_A{A:g}.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def fig_a4(R, W1, plt):
    As = sorted({r["A"] for r in R.runs})
    rk = sorted({r["k"] for r in R.runs})
    crit = [("c01", f"$P(f \\geq {C_HEAD:g}$, no loss$) \\geq 1/2$"), ("any", "at least one feature, $P(f \\geq 1/k$, no loss$) \\geq 1/2$")]
    fig, ax = plt.subplots(2, len(As), figsize=(14, 8.2), sharex=True, sharey=True)
    kk = np.geomspace(1, 64, 50)
    for i, (ck, cname) in enumerate(crit):
        for j, A in enumerate(As):
            b = ax[i, j]
            style(b)
            b.plot(kk, [r_upper_theory(k, A) for k in kk], color=INK, ls="--", lw=1.2, label="source-loss edge, predicted")
            for sm, hatch in (("box", None), ("splw_k0.5", "///")):
                name = f"R1 {sm}"
                ks_ = [k for k in r1.KS if W1[(A, sm, k)][ck]["lo"] is not None]
                lo = [W1[(A, sm, k)][ck]["lo"] for k in ks_]
                hi = [W1[(A, sm, k)][ck]["hi"] for k in ks_]
                b.fill_between(ks_, lo, hi, color=CAT[name], alpha=0.22 if hatch is None else 0.0, hatch=hatch,
                               edgecolor=CAT[name], lw=0)
                b.plot(ks_, lo, color=CAT[name], lw=2, marker="o", ms=4, label=f"R1 per-feature {sm}: window")
                b.plot(ks_, hi, color=CAT[name], lw=2, marker="o", ms=4)
            for sm, dx in (("pair_k0.5", 0.88), ("pair_k1.2", 1.14)):
                for k in rk:
                    w = windows(R.get(k, A, None, sm), k)[ck]
                    if w["lo"] is None:
                        b.plot([k * dx], [0.115], marker="x", ms=9, mew=2.2, color=CAT[sm], ls="none")
                    else:
                        b.plot([k * dx, k * dx], [w["lo"], w["hi"]], color=CAT[sm], lw=5, solid_capstyle="butt")
            b.set_xscale("log", base=2)
            b.set_yscale("log")
            b.set_ylim(0.1, 12)
            b.set_xticks(r1.KS)
            b.set_xticklabels([str(k) for k in r1.KS])
            b.set_title(f"$A = {A:g}$: {cname}", fontsize=10, color=INK)
            if i == 1:
                b.set_xlabel("number of features $k$", color=INK2, fontsize=9)
            if j == 0:
                b.set_ylabel("onset $r_0$ (units of $a$)", color=INK2, fontsize=9)
    from matplotlib.lines import Line2D
    h, l = ax[0, 0].get_legend_handles_labels()
    for sm in ("pair_k0.5", "pair_k1.2"):
        h.append(Line2D([0], [0], color=CAT[sm], lw=5, solid_capstyle="butt"))
        l.append(f"R2a nearest pair, $\\kappa = {sm.split('_k')[1]}$: window")
    h.append(Line2D([0], [0], color=INK2, marker="x", ms=9, mew=2.2, ls="none"))
    l.append("empty window (colour: which nearest pair)")
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9, frameon=False)
    top = title(fig, "Onset window against the number of features: per-feature smoothers (R1) and nearest pair with every "
                "combination present (R2a).\nWindow: source loss and validity loss each at most 0.05, and the interpolation "
                "criterion in the panel title, counted on samples with neither loss (nearest pair: in between only where the final "
                "pair differs inside one group). A cross on the bottom edge marks an empty window.\nR1 is resampled onto R2a's onset grid (steps of "
                "about $\\times 1.4$): edges are known to that resolution, upper edges about 10% low.", 170)
    fig.tight_layout(rect=(0, 0.08, 1, top))
    p = os.path.join(OUT, "figA4_window_vs_k.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=min(8, os.cpu_count() or 1), help="processes for rescoring the raw files")
    args = ap.parse_args()
    pb = os.path.join(OUT, "s1b_runs.json")
    with (mp.Pool(args.procs) if args.procs > 1 else contextlib.nullcontext()) as pool_:
        S = Runs(os.path.join(OUT, "s1_runs.json"), "s1", pool_)
        R = Runs(os.path.join(OUT, "r2a_runs.json"), "r2a", pool_)
        B = Runs(pb, "s1b", pool_) if os.path.exists(pb) else None
    if B is None:
        print("out/s1b_runs.json not found: S1b left out of the report and of figure A7")
    W1, W1d, P1 = r1_windows()
    txt, summ = report(S, R, W1, W1d, P1, B)
    summ["r1"] = {f"A{A:g}_{sm}_k{k}": w for (A, sm, k), w in W1.items()}
    summ["r1_own_grid"] = {f"A{A:g}_{sm}_k{k}": w for (A, sm, k), w in W1d.items()}
    open(os.path.join(OUT, "s1_r2a_report.txt"), "w").write(txt)
    json.dump(summ, open(os.path.join(OUT, "s1_r2a_summary.json"), "w"), indent=1)
    print(txt.split("== Appendix")[0])
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: figures skipped (use uv run --with matplotlib)")
        return
    for A in sorted({r["A"] for r in S.runs}):
        for k in sorted({r["k"] for r in S.runs}):
            print("wrote", fig_a7(S, k, A, plt, B))
    print("wrote", fig_a4(R, W1, plt))


if __name__ == "__main__":
    main()
