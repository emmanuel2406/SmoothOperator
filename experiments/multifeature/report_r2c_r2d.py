"""Experiment A, report stage for R2c (mixed scales) and R2d (tilt).

Reads out/r2c_runs.json, out/r2d_runs.json, out/r1_runs.json and the raw positions of EVERY run in out/raw/r2c and
out/raw/r2d. Each run is scored again from its raw file with the current simulator (score_mixed for R2c, score_raw for
R2d); the metric values stored in the runs files are not used. Writes out/r2c_r2d_report.txt,
out/r2c_r2d_summary.json, out/figA5_scales.png and out/figA6_tilt.png. Nothing is simulated here.

Definitions (PLAN.md, Metrics; the R2c and R2d paragraphs at its end):
  R2c  every tolerance is relative to the feature's own a_j. Losses are per sample over all 64 features. A half's
       f is the share of its 32 features in between, on samples with neither loss. Window of a half: source loss
       <= 0.05, validity loss <= 0.05 and P(f_half >= c and neither loss) >= 1/2. "Every scale": P(f_fine >= c and
       f_coarse >= c and neither loss) >= 1/2. Nearest pair's headline also asks that the final pair not straddle
       groups. r1_mixed_scale.py's criterion is computed beside it.
  R2d  scored in the data's own feature axes (positions rotated back). theta*A is in units of a.
Windows interpolate the curves linearly in log r0 between grid onsets (report_s1_r2a.window), so edges are known only
to the grid.

  MPLCONFIGDIR=$TMPDIR/mpl uv run --no-project --with numpy --with scipy --with matplotlib \
      python experiments/multifeature/report_r2c_r2d.py
"""
import argparse
import contextlib
import json
import math
import multiprocessing as mp
import os
from collections import defaultdict

import numpy as np

import r1_product as r1
import r1_mixed_scale as rms
import simulator as sim
from r1_product import EPS, a
from report_s1_r2a import AXIS, C_HEAD, GRID, INK, INK2, identities, p_ge, style, title, wfmt, window

OUT = os.environ.get("MULTIFEATURE_OUT", r1.OUT)
SM = ("pair_k0.5", "box")
LABEL = {"pair_k0.5": "nearest pair", "box": "per-feature box"}
COL = {"pair_k0.5": "#f47230", "box": "#257de0"}
KEEP = ("stage", "k", "A", "R", "s", "theta", "N", "rep", "r0", "smoother", "n", "steps", "seconds", "pair")


# ------------------------------------------------------------------ rescoring
def raw_r2c(r):
    return os.path.join(OUT, "raw", "r2c", f"k{r['k']}_R{r['R']:g}_s{r['s']:g}_r{r['r0']:.4f}_{r['smoother']}.npz")


def raw_r2d(r):
    return os.path.join(OUT, "raw", "r2d", f"k{r['k']}_A{r['A']:g}_th{r['theta']:.4f}_r{r['r0']:.4f}.npz")


def rescore(t):
    stage, r = t
    p = (raw_r2c if stage == "r2c" else raw_r2d)(r)
    if not os.path.exists(p):
        return None
    d = np.load(p)
    g = d["g"].astype(np.float64)
    side = np.unpackbits(d["side"], axis=1, count=r["k"]).astype(bool)
    out = {f: r[f] for f in KEEP if f in r}
    if stage == "r2c":
        pair = {f: d[f] for f in d.files if f not in ("g", "side", "src")} or None
        av, Av = sim.mixed_scales(r["k"], r["R"], r["s"])
        fine = None
        if pair:   # saved final-pair mask; also recomputed from the positions as a check
            fine, _, _, agree = sim.pair_record(g, side, d["src"], Av, pair, mu=sim.mixed_means(av, Av))
            out["pair_agree"] = agree
        out.update(sim.score_mixed(g, side, d["src"], av, pair, fine))
        identities(out, r["k"], fine, g / av, side)
    else:
        out.update(sim.score_raw(g, side, d["src"]))
        identities(out, r["k"])
        ax = sim.metrics(d["x_axes"].astype(np.float64), d["src"], r["A"])
        out["axes"] = dict(Ef_lf=ax["Ef_lf"], interp=ax["pooled"]["interp"], validity_loss=ax["validity_loss"])
        F = sim.feature_states(g, side)
        excess = F["dist"][F["off"]]               # how far off the data the off features are (beyond a from the centre)
        out["off_excess_median"] = float(np.median(excess)) if excess.size else None
    return out


def load(stage, pool):
    path = os.path.join(OUT, f"{stage}_runs.json")
    d = json.load(open(path))
    res = list(pool.imap(rescore, [(stage, r) for r in d["runs"]], chunksize=2) if pool else
               map(rescore, [(stage, r) for r in d["runs"]]))
    miss = [r for r, x in zip(d["runs"], res) if x is None]
    if miss:
        raise SystemExit(f"{stage}: raw positions missing for {len(miss)} of {len(res)} runs, first "
                         f"{(raw_r2c if stage == 'r2c' else raw_r2d)(miss[0])}. Rerun the stage with --resume.")
    return d["config"], res


# ------------------------------------------------------------------ R2c curves
def hs(sm):
    """Headline suffix: empty for every smoother, since the scorer counts a nearest-pair feature as in between only
    where the final pair differs inside one group (simulator.feature_states)."""
    return ""


def r2c_curves(rr):
    """Per-onset curves of one (R, s, smoother). Headline interpolation fields are loss-free, in between as
    simulator.feature_states defines it."""
    s = hs(rr[0]["smoother"])
    col = lambda f: [f(r) for r in rr]
    H = lambda r, h: r["halves"][h]
    c = dict(rs=col(lambda r: r["r0"]), src=col(lambda r: r["source_loss"]), val=col(lambda r: r["validity_loss"]),
             closs=col(lambda r: r["coarse_loss"]), Ef=col(lambda r: r["Ef_lf" + s]), Ef_all=col(lambda r: r["pooled"]["interp"]),
             pc=col(lambda r: p_ge(r["hist_lf" + s], 64, C_HEAD)), p1=col(lambda r: p_ge(r["hist_lf" + s], 64)),
             both=col(lambda r: H(r, "both")["lf_c01" + s]), both1=col(lambda r: H(r, "both")["lf_any" + s]))
    for h in ("fine", "coarse"):
        c[h] = dict(Ef=col(lambda r: H(r, h)["Ef_lf" + s]), Ef_all=col(lambda r: H(r, h)["Ef"]),
                    pc=col(lambda r: p_ge(H(r, h)["hist_lf" + s], 32, C_HEAD)), p1=col(lambda r: p_ge(H(r, h)["hist_lf" + s], 32)),
                    at1=col(lambda r: H(r, h)["atleast1"]), val=col(lambda r: H(r, h)["validity_loss"]),
                    src=col(lambda r: H(r, h)["source_loss"]), pair_in=col(lambda r: H(r, h).get("pair_in")),
                    off=col(lambda r: H(r, h)["pooled"]["off"]))
    return c


def best_within(c, key, half=None):
    """Largest loss-free E[f] (all features, or one half) over grid onsets where both losses are within budget."""
    ok = [i for i, (s_, v) in enumerate(zip(c["src"], c["val"])) if s_ <= EPS and v <= EPS]
    vals = c[key] if half is None else c[half][key]
    if not ok:
        return None, None
    i = max(ok, key=lambda j: vals[j])
    return vals[i], c["rs"][i]


def r2c_windows(c):
    w = lambda p: window(c["rs"], c["src"], c["val"], p)
    return dict(all=w(c["pc"]), fine=w(c["fine"]["pc"]), coarse=w(c["coarse"]["pc"]), both=w(c["both"]),
                all1=w(c["p1"]), fine1=w(c["fine"]["p1"]), coarse1=w(c["coarse"]["p1"]), both1=w(c["both1"]),
                # r1_mixed_scale.py's 'every': coarse loss (both kinds) <= eps and each half >= 1 feature w.p. >= 1/2
                rms_every=window(c["rs"], c["closs"], [0.0] * len(c["rs"]),
                                 [min(f, g) for f, g in zip(c["fine"]["at1"], c["coarse"]["at1"])]))


def rms_grid_windows(R, s, rs):
    """r1_mixed_scale.py's prediction (R1's per-feature box rates rescaled, combined by independence) evaluated on
    the same onsets and with the same window rule, so it compares with the simulated rms_every like for like."""
    runs = json.load(open(os.path.join(OUT, "r1_runs.json")))["runs"]
    cur = rms.curves(runs, R, "box", "0.5")
    rs = np.array(rs)
    lf, pf = cur(rs)
    lc, pc = cur(rs / s)
    closs = 1 - (1 - lf) ** 32 * (1 - lc) ** 32
    at = np.minimum(1 - (1 - pf) ** 32, 1 - (1 - pc) ** 32)
    return window(list(rs), list(closs), [0.0] * len(rs), list(at)), dict(closs=closs.tolist(), fine_at1=(1 - (1 - pf) ** 32).tolist(),
                                                                          coarse_at1=(1 - (1 - pc) ** 32).tolist())


# ------------------------------------------------------------------ R2d curves
def theta_half(ta, vals):
    """theta*A where vals first falls to half its theta = 0 value (linear in theta*A between grid points);
    None if it never does, 0 if the theta = 0 value is itself 0."""
    if vals[0] <= 0:
        return 0.0
    half = vals[0] / 2
    for j in range(1, len(vals)):
        if vals[j] <= half:
            return float(np.interp(half, [vals[j], vals[j - 1]], [ta[j], ta[j - 1]]))
    return None


def theta_cross_up(ta, vals, thr):
    """theta*A where vals first reaches thr from below; None if never."""
    if vals[0] >= thr:
        return 0.0
    for j in range(1, len(vals)):
        if vals[j] >= thr:
            return float(np.interp(thr, [vals[j - 1], vals[j]], [ta[j - 1], ta[j]]))
    return None


# ------------------------------------------------------------------ report
def report(C2, R2c, D2, R2d):
    L = []

    def say(s=""):
        for line in s.split("\n"):
            L.append(line)

    summ = dict(r2c={}, r2d={})
    by = defaultdict(list)
    for r in R2c:
        by[(r["R"], r["s"], r["smoother"])].append(r)
    for v in by.values():
        v.sort(key=lambda r: r["r0"])
    Rs, Ss = sorted({r["R"] for r in R2c}), sorted({r["s"] for r in R2c})
    say("Experiment A: R2c (mixed scales) and R2d (tilt). Every number is rescored from out/raw with simulator.py.")
    say(f"R2c: {len(R2c)} runs, R2d: {len(R2d)} runs, n = {C2['n']} samples, {C2['steps_per_efold']:g} steps per e-fold.")
    say("Window: source loss <= 0.05, validity loss <= 0.05, P(criterion and neither loss) >= 1/2; edges interpolated in "
        "log r0 between grid onsets; '<' / '>' = window reaches the end of the onset grid.")

    # ---------------- R2c lead: one level or two
    nS = C2["n"]
    say("\n== R2c: mixed scales. 32 fine features (a = 1, A = R) and 32 coarse (a = s, A = R s); r0 in units of the fine a")
    say("   Tolerances relative to each feature's own a. Nearest pair: in between only where its final pair differs inside a group.")
    say("\n-- One level or two. Shared window: both halves meet the criterion in the same sample, P(that and neither loss) >= 1/2,")
    say("   both losses <= 0.05. Single-level width = upper / lower edge of the s = 1 window (all 64 features, same criterion).")
    say("   'best' = the grid onset within both loss budgets with the largest P(shared and neither loss); z = its margin from 1/2")
    say(f"   in SE (n = {nS}; within 2 SE = borderline). At that onset: E[f] (loss-free), source and validity loss, fine / coarse half.")
    summ["r2c_levels"] = {}
    for crit, hkey, akey in (("c = 0.1", "both", "all"), ("at least one feature", "both1", "all1")):
        say(f"\n   criterion: {crit}")
        for R in Rs:
            for sm in SM:
                w1 = r2c_windows(r2c_curves(by[(R, 1.0, sm)]))[akey] if (R, 1.0, sm) in by else dict(lo=None)
                width = None if w1["lo"] is None else w1["hi"] / w1["lo"]
                say(f"   R = {R:g}, {LABEL[sm]}: single-level window {wfmt(w1) if w1['lo'] is not None else 'empty'}"
                    + ("" if width is None else f", width {width:.2f}"))
                say("     s      shared window      width   best r0  P(shared)  z       E[f] fine/coarse   src fine/coarse   val fine/coarse")
                closed, prev = None, None
                rows = {}
                for s in Ss:
                    c = r2c_curves(by[(R, s, sm)])
                    w = r2c_windows(c)[hkey]
                    ok = [i for i, (a_, b_) in enumerate(zip(c["src"], c["val"])) if a_ <= EPS and b_ <= EPS]
                    if ok:
                        i = max(ok, key=lambda j: c[hkey][j])
                        p = c[hkey][i]
                        z = (p - 0.5) / math.sqrt(0.25 / nS)
                        row = dict(window=w, best_r0=c["rs"][i], p=p, z=z,
                                   Ef=[c["fine"]["Ef"][i], c["coarse"]["Ef"][i]], src=[c["fine"]["src"][i], c["coarse"]["src"][i]],
                                   val=[c["fine"]["val"][i], c["coarse"]["val"][i]])
                        txt = (f"{c['rs'][i]:<8.3f} {p:<10.3f} {z:+6.1f}  {row['Ef'][0]:.3f} / {row['Ef'][1]:.3f}      "
                               f"{row['src'][0]:.3f} / {row['src'][1]:.3f}     {row['val'][0]:.3f} / {row['val'][1]:.3f}")
                    else:
                        row = dict(window=w, best_r0=None, p=None, z=None)
                        txt = "no grid onset within both loss budgets"
                    rows[f"{s:g}"] = row
                    wd = "" if w["lo"] is None else f"{w['hi'] / w['lo']:.2f}"
                    if s == 5.0:
                        say("     -- two levels --")
                    say(f"     {s:<5g}  {wfmt(w):<18s} {wd:<7s} {txt}")
                    if w["lo"] is None and closed is None and prev is not None:
                        closed = (prev, s)
                    if w["lo"] is not None:
                        prev = s
                summ["r2c_levels"][f"{hkey}_R{R:g}_{sm}"] = dict(single_width=width, single=w1, rows=rows, closes_between=closed)
                say("     shared window closes " + (f"between s = {closed[0]:g} and {closed[1]:g}" if closed else
                                                   ("never on this grid" if prev is not None else "- (empty at every s)"))
                    + ("" if width is None else f"; single-level width {width:.2f}"))

    # ---------------- R2c detail tables
    say("\n-- Detail tables")
    say("-- E[f] (loss-free) at the best grid onset within both loss budgets, all / fine half / coarse half (that onset)")
    for R in Rs:
        say(f"   R = {R:g}")
        say("     s     " + "".join(f"{LABEL[sm]:<58s}" for sm in SM))
        for s in Ss:
            cells = []
            for sm in SM:
                c = r2c_curves(by[(R, s, sm)])
                e, r0 = best_within(c, "Ef")
                ef, r0f = best_within(c, "Ef", "fine")
                ec, r0c = best_within(c, "Ef", "coarse")
                key = f"R{R:g}_s{s:g}_{sm}"
                summ["r2c"].setdefault(key, {}).update(Ef_best=dict(all=[e, r0], fine=[ef, r0f], coarse=[ec, r0c]))
                fm = lambda v, r: "  -  " if v is None else f"{v:.3f} ({r:.2f})"
                cells.append(f"{fm(e, r0)}  {fm(ef, r0f)}  {fm(ec, r0c)}")
            say(f"     {s:<4g}  " + "".join(f"{x:<58s}" for x in cells))
    say("\n-- Windows at c = 0.1: all 64 features / fine half (>= 4 of 32) / coarse half / every scale (both halves, one sample)")
    for R in Rs:
        say(f"   R = {R:g}")
        say("     s     " + "".join(f"{LABEL[sm]:<72s}" for sm in SM))
        for s in Ss:
            cells = []
            for sm in SM:
                w = r2c_windows(r2c_curves(by[(R, s, sm)]))
                summ["r2c"][f"R{R:g}_s{s:g}_{sm}"]["windows"] = w
                cells.append("  ".join(f"{wfmt(w[h]):<16s}" for h in ("all", "fine", "coarse", "both")))
            say(f"     {s:<4g}  " + "".join(f"{x:<72s}" for x in cells))
    say("\n-- Windows at 'at least one feature': all / fine half / coarse half / every scale (both halves, one sample)")
    for R in Rs:
        say(f"   R = {R:g}")
        for s in Ss:
            cells = []
            for sm in SM:
                w = summ["r2c"][f"R{R:g}_s{s:g}_{sm}"]["windows"]
                cells.append("  ".join(f"{wfmt(w[h]):<16s}" for h in ("all1", "fine1", "coarse1", "both1")))
            say(f"     {s:<4g}  " + "".join(f"{x:<72s}" for x in cells))

    # ---------------- comparison with r1_mixed_scale.py
    say("\n-- Box against r1_mixed_scale.py, its 'every' criterion (coarse loss <= 0.05, each scale >= 1 feature w.p. >= 1/2,")
    say("   over all samples), both on this onset grid with the same window rule. Text-file values (dense grid) for reference.")
    say("     R    s     simulated            predicted on grid    r1_mixed_scale.txt")
    txt = open(os.path.join(OUT, "r1_mixed_scale.txt")).read().split("== splw_k0.5")[0]
    rows_txt = {}
    for line in txt.splitlines():
        parts = line.split()
        if parts and parts[0].replace(".", "").isdigit() and "[" in line:
            rows_txt[float(parts[0])] = line
    summ["r2c_vs_rms"] = {}
    for R in Rs:
        for s in Ss:
            c = r2c_curves(by[(R, s, "box")])
            wsim = r2c_windows(c)["rms_every"]
            wpred, pc = rms_grid_windows(R, s, c["rs"])
            dmax = max(max(abs(x - y) for x, y in zip(c["closs"], pc["closs"])),
                       max(abs(x - y) for x, y in zip(c["fine"]["at1"], pc["fine_at1"])),
                       max(abs(x - y) for x, y in zip(c["coarse"]["at1"], pc["coarse_at1"])))
            summ["r2c_vs_rms"][f"R{R:g}_s{s:g}"] = dict(sim=wsim, pred=wpred, max_abs_diff_curves=dmax)
            say(f"     {R:<4g} {s:<4g}  {wfmt(wsim):<20s} {wfmt(wpred):<20s} (curves differ by at most {dmax:.3f})")
    say("   r1_mixed_scale.txt rows (box, any / every, R = 3 | 5 | 10):")
    for s in Ss:
        say("     " + rows_txt.get(s, f"{s:g}: not in the file").strip())

    # ---------------- nearest pair: which half
    say("\n-- Nearest pair: where the final pair differs and which half interpolates, at each R and s")
    say("   pair_in = share of samples whose final pair differs in a feature of that half (all onsets in the grid shown")
    say("   as min-max over onsets within both budgets); P(>=1) = P(at least one feature of the half in between, loss-free)")
    summ["r2c_pair_halves"] = {}
    for R in Rs:
        for s in Ss:
            c = r2c_curves(by[(R, s, "pair_k0.5")])
            ok = [i for i, (s_, v) in enumerate(zip(c["src"], c["val"])) if s_ <= EPS and v <= EPS]
            if not ok:
                say(f"     R = {R:<3g} s = {s:<3g}: no grid onset within both budgets")
                continue
            rng = lambda vals: (min(vals[i] for i in ok), max(vals[i] for i in ok))
            pf, pcz = rng(c["fine"]["pair_in"]), rng(c["coarse"]["pair_in"])
            p1f, p1c = rng(c["fine"]["p1"]), rng(c["coarse"]["p1"])
            ef, ec = rng(c["fine"]["Ef"]), rng(c["coarse"]["Ef"])
            summ["r2c_pair_halves"][f"R{R:g}_s{s:g}"] = dict(pair_in_fine=pf, pair_in_coarse=pcz, p1_fine=p1f, p1_coarse=p1c,
                                                             Ef_fine=ef, Ef_coarse=ec, onsets=[c["rs"][i] for i in ok])
            say(f"     R = {R:<3g} s = {s:<3g}: pair_in fine {pf[0]:.3f}-{pf[1]:.3f}, coarse {pcz[0]:.3f}-{pcz[1]:.3f};  "
                f"P(>=1) fine {p1f[0]:.3f}-{p1f[1]:.3f}, coarse {p1c[0]:.3f}-{p1c[1]:.3f};  E[f] fine {ef[1]:.4f}, coarse {ec[1]:.4f} (max)")

    # ---------------- box: what closes the every-scale window
    say("\n-- Box: what closes 'every scale'. Lowest onset where the coarse half reaches P(f >= 0.1, loss-free) >= 1/2 against the")
    say("   highest onset where both losses stay within budget (source-loss edge of the fine half), and validity loss by half there")
    summ["r2c_box_edges"] = {}
    for R in Rs:
        for s in Ss:
            c = r2c_curves(by[(R, s, "box")])
            rs = c["rs"]
            up = [rs[i] for i in range(len(rs)) if c["src"][i] <= EPS and c["val"][i] <= EPS]
            lo_c = next((rs[i] for i in range(len(rs)) if c["coarse"]["pc"][i] >= 0.5), None)
            lo_f = next((rs[i] for i in range(len(rs)) if c["fine"]["pc"][i] >= 0.5), None)
            top = max(up) if up else None
            j = rs.index(top) if top else None
            summ["r2c_box_edges"][f"R{R:g}_s{s:g}"] = dict(coarse_lo=lo_c, fine_lo=lo_f, budget_hi=top)
            say(f"     R = {R:<3g} s = {s:<3g}: fine half from {lo_f}, coarse half from {lo_c}; both losses within budget up to "
                f"{top if top is None else round(top, 3)}"
                + ("" if j is None else f" (there src {c['src'][j]:.3f}, val {c['val'][j]:.3f}: fine {c['fine']['val'][j]:.3f}, coarse {c['coarse']['val'][j]:.3f})"))

    # ---------------- R2d
    say("\n\n== R2d: tilt. R1 data at k = 64 rotated by theta in coordinate pairs; per-coordinate box on the original axes")
    say("   Scored in the data's own axes. Per feature: off = more than 0.1a outside its group's hull; in between = within 0.5a")
    say("   of its group centre. 'axes E[f]' = the same samples scored on the smoother's axes (reference only).")
    byd = defaultdict(list)
    for r in R2d:
        byd[(r["A"], r["r0"])].append(r)
    for v in byd.values():
        v.sort(key=lambda r: r["theta"])
    say("     A    r0      theta    theta*A   src     val     E[f] lf  P(f>=.1,lf)  per-feat off  per-feat in-between  axes in-between  off: median distance beyond a / (theta A)")
    for (A, r0), rr in sorted(byd.items()):
        for r in rr:
            ta = r["theta"] * A
            ex = r["off_excess_median"]
            say(f"     {A:<4g} {r0:<7.4f} {r['theta']:<8.4f} {ta:<9.3f} {r['source_loss']:.3f}   {r['validity_loss']:.3f}   "
                f"{r['Ef_lf']:.4f}   {p_ge(r['hist_lf'], 64, C_HEAD):.3f}        {r['pooled']['off']:.4f}        "
                f"{r['pooled']['interp']:.4f}               {r['axes']['interp']:.4f}     "
                + ("-" if ex is None or ta == 0 else f"{ex / ta:.2f}"))
        say("")
    say("-- theta*A at which each quantity crosses, per onset (linear in theta*A between grid points)")
    say("     A    r0      E[f] lf halves   val loss >= 0.05   per-feat off >= 0.05   per-feat in-between halves")
    for (A, r0), rr in sorted(byd.items()):
        ta = [r["theta"] * A for r in rr]
        q = dict(Ef_half=theta_half(ta, [r["Ef_lf"] for r in rr]), val05=theta_cross_up(ta, [r["validity_loss"] for r in rr], 0.05),
                 off05=theta_cross_up(ta, [r["pooled"]["off"] for r in rr], 0.05),
                 interp_half=theta_half(ta, [r["pooled"]["interp"] for r in rr]))
        summ["r2d"][f"A{A:g}_r{r0:.4f}"] = dict(theta_A=ta, **q, Ef_lf=[r["Ef_lf"] for r in rr], val=[r["validity_loss"] for r in rr],
                                                src=[r["source_loss"] for r in rr], off=[r["pooled"]["off"] for r in rr],
                                                interp=[r["pooled"]["interp"] for r in rr])
        f = lambda v: "never" if v is None else f"{v:.3f}"
        say(f"     {A:<4g} {r0:<7.4f} {f(q['Ef_half']):<16s} {f(q['val05']):<18s} {f(q['off05']):<22s} {f(q['interp_half'])}")
    return "\n".join(L) + "\n", summ


# ------------------------------------------------------------------ figures
def fig_a5(R2c, plt):
    by = defaultdict(list)
    for r in R2c:
        by[(r["R"], r["s"], r["smoother"])].append(r)
    for v in by.values():
        v.sort(key=lambda r: r["r0"])
    Rs, Ss = sorted({r["R"] for r in R2c}), sorted({r["s"] for r in R2c})
    fig, ax = plt.subplots(2, len(Rs), figsize=(13.5, 7.6), sharex=True)
    top = title(fig, "Figure A5. Mixed scales (R2c): 32 fine features (a = 1) and 32 coarse (a = s), A = R a. Top: largest "
                     "loss-free E[f] at a grid onset within both loss budgets, per half (solid fine, dashed coarse). Bottom: "
                     "windows at c = 0.1 per half and for every scale at once (r0 in units of the fine a; edges known to the "
                     "onset grid). Dotted line: width of the single-level box window (upper / lower edge at s = 1). Nearest pair: in "
                     "between only where its final pair differs inside a group.", 150)
    for j, R in enumerate(Rs):
        a0, a1 = ax[0, j], ax[1, j]
        for sm in SM:
            for h, ls in (("fine", "-"), ("coarse", "--")):
                ys = [best_within(r2c_curves(by[(R, s, sm)]), "Ef", h)[0] for s in Ss]
                a0.plot(Ss, [np.nan if y is None else y for y in ys], ls, color=COL[sm], marker="o", ms=3.5, lw=1.6,
                        label=f"{LABEL[sm]}, {h} half")
        a0.set_title(f"R = A/a = {R:g}", fontsize=9, color=INK)
        if (R, 1.0, "box") in by:   # single-level width: the s = 1 box window's upper / lower edge (dotted line)
            w1 = r2c_windows(r2c_curves(by[(R, 1.0, "box")]))["all"]
            if w1["lo"] is not None and Ss[0] <= w1["hi"] / w1["lo"] <= Ss[-1]:
                for a_ in (a0, a1):
                    a_.axvline(w1["hi"] / w1["lo"], color=INK, lw=0.8, ls=":", alpha=0.7)
        a0.set_ylabel("$E[f]$ of the half, loss-free" if j == 0 else "")
        off = {("box", "fine"): -0.09, ("box", "coarse"): -0.03, ("box", "both"): 0.03, ("pair_k0.5", "fine"): 0.09,
               ("pair_k0.5", "coarse"): 0.15}
        for (sm, h), dx in off.items():
            for s in Ss:
                w = r2c_windows(r2c_curves(by[(R, s, sm)]))[h]
                xs = s * math.exp(dx)
                if w["lo"] is None:
                    a1.plot([xs], [0.17], "x", color=COL[sm], ms=4, alpha=0.8)
                else:
                    a1.plot([xs, xs], [w["lo"], w["hi"]], color=COL[sm], lw=3 if h == "both" else 1.8,
                            ls="-" if h != "coarse" else (0, (2, 1)), alpha=1 if h == "both" else 0.75, solid_capstyle="butt")
        a1.set_yscale("log")
        a1.set_ylim(0.15, 14)
        a1.set_ylabel("window in $r_0$ (x = empty)" if j == 0 else "")
        a1.set_xlabel("scale spread $s$")
        for a_ in (a0, a1):
            a_.set_xscale("log")
            a_.set_xticks(Ss)
            a_.set_xticklabels([f"{s:g}" for s in Ss])
            style(a_)
    ax[0, -1].legend(fontsize=7, frameon=False, loc="center left")
    from matplotlib.lines import Line2D
    ax[1, 0].legend(handles=[Line2D([], [], color=COL["box"], lw=1.8, label="box: fine (left), coarse (dotted), every scale (thick)"),
                             Line2D([], [], color=COL["pair_k0.5"], lw=1.8, label="nearest pair: fine, coarse (right)")],
                    fontsize=7, frameon=False, loc="upper left")
    fig.tight_layout(rect=(0, 0, 1, top))
    p = os.path.join(OUT, "figA5_scales.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def fig_a6(R2d, plt):
    byd = defaultdict(list)
    for r in R2d:
        byd[(r["A"], r["r0"])].append(r)
    for v in byd.values():
        v.sort(key=lambda r: r["theta"])
    X0 = 0.005   # where theta = 0 is drawn on the log axis
    fig, ax = plt.subplots(1, 4, figsize=(15.5, 4.4))
    top = title(fig, "Figure A6. Tilt (R2d): k = 64, R1 data rotated by theta in coordinate pairs, per-coordinate box on the "
                     "original axes, scored in the data's own axes. Against theta A / a (theta = 0 drawn at the left edge). "
                     "Blue A = 3, orange A = 10; shade = onset.", 150)
    cols = {3.0: ["#84b9f3", "#338ced", "#0e3d7e"], 10.0: ["#f8b48a", "#f47230", "#a13f0c"]}
    panels = [("Ef_lf", "$E[f]$, loss-free"), ("source_loss", "source loss"), ("validity_loss", "validity loss"),
              ("perfeat", "per feature: in between (solid), off (dashed)")]
    for (A, r0), rr in sorted(byd.items()):
        i = sorted(sim.R2D_R0[A]).index(min(sim.R2D_R0[A], key=lambda t: abs(t - r0)))
        x = [max(r["theta"] * A, X0) for r in rr]
        c = cols[A][i]
        for j, (f, lab) in enumerate(panels):
            if f == "perfeat":
                ax[j].plot(x, [r["pooled"]["interp"] for r in rr], "-", color=c, marker="o", ms=3, lw=1.4)
                ax[j].plot(x, [r["pooled"]["off"] for r in rr], "--", color=c, marker="s", ms=2.5, lw=1.2)
            else:
                ax[j].plot(x, [r[f] for r in rr], color=c, marker="o", ms=3, lw=1.4, label=f"A = {A:g}, $r_0$ = {r0:.2f}")
    for j, (f, lab) in enumerate(panels):
        ax[j].set_xscale("log")
        ax[j].set_title(lab, fontsize=9, color=INK)
        ax[j].set_xlabel(r"$\theta A / a$")
        if f in ("source_loss", "validity_loss"):
            ax[j].axhline(EPS, color=AXIS, lw=1, ls=":")
        style(ax[j])
    ax[0].legend(fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, top))
    p = os.path.join(OUT, "figA6_tilt.png")
    fig.savefig(p, dpi=150)
    plt.close(fig)
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()
    with (mp.Pool(args.procs) if args.procs > 1 else contextlib.nullcontext()) as pool:
        C2, R2c = load("r2c", pool)
        D2, R2d = load("r2d", pool)
    txt, summ = report(C2, R2c, D2, R2d)
    open(os.path.join(OUT, "r2c_r2d_report.txt"), "w").write(txt)
    json.dump(summ, open(os.path.join(OUT, "r2c_r2d_summary.json"), "w"), indent=1)
    print(txt)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not available: figures skipped (use uv run --with matplotlib)")
        return
    print("wrote", fig_a5(R2c, plt))
    print("wrote", fig_a6(R2d, plt))


if __name__ == "__main__":
    main()
