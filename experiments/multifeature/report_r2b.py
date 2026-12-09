"""Experiment A, report stage for R2b (the ball at full coverage, radius rules (i) and (ii)) and L2.

Reads out/r2b_runs.json and the raw positions of every R2b run in out/raw/r2b/, out/r2a_runs.json and out/raw/r2a/
(nearest pair, for comparison), out/r1_runs.json (R1 resampled onto the onset grid, as in report_s1_r2a.py),
out/r2b_engine.json and out/l2_engine.json (the CDF engine; optional). Every Monte Carlo run is scored again from
its raw file with simulator.score_raw. Writes out/r2b_report.txt, out/r2b_summary.json and
out/figR2b_window_Ef_vs_k.png. Nothing is simulated here.

Definitions are report_s1_r2a.py's (PLAN.md, "Metrics"): window = onsets where source loss <= 0.05, validity loss
<= 0.05 and P(f >= c and neither loss) >= 1/2, c = 0.1 the headline; curves interpolated linearly in log r0
between grid onsets. Nearest pair: a feature is in between only where its final pair differs inside one group. The engine's
windows come from a dense onset scan with no sampling noise (engine.dense_edges).

  MPLCONFIGDIR=$TMPDIR/mpl uv run --no-project --with numpy --with scipy --with matplotlib \\
      python experiments/multifeature/report_r2b.py
"""
import json
import math
import multiprocessing as mp
import os
import textwrap
from collections import defaultdict

import numpy as np
from scipy.stats import binom

import r1_product as r1
import simulator as sim
from r1_product import EPS, a, r_upper_theory

OUT = sim.OUT
C_HEAD = 0.1
KS = (4, 16, 64)
AS = (3.0, 5.0, 10.0)
SM = ("box", "ball2", "ball1", "pair_k0.5", "pair_k1.2")
NAME = {"box": "per-feature box", "ball2": "ball, rule (ii)", "ball1": "ball, rule (i)",
        "pair_k0.5": "nearest pair k0.5", "pair_k1.2": "nearest pair k1.2", "R1box": "R1 box (resampled)"}


# ------------------------------------------------------------------ helpers (the rules of report_s1_r2a.py)
def p_ge(hist, k, c=None):
    j = 1 if c is None else max(1, int(math.ceil(c * k - 1e-9)))
    return float(sum(hist[j:]))


def window(rs, src, val, p, npts=800):
    """Longest interval of log r0 where src <= EPS, val <= EPS and p >= 1/2, curves interpolated in log r0."""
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
            best = max(best, (j - i + 1, i, j))
            i = j + 1
        else:
            i += 1
    _, i0, i1 = best
    return dict(lo=float(math.exp(g[i0])), hi=float(math.exp(g[i1])), at_lo=i0 == 0, at_hi=i1 == npts - 1, grid=grid)


def wfmt(w):
    if w is None:
        return "-"
    if w.get("lo") is None:
        return "empty"
    return f"[{'<' if w.get('at_lo') or w.get('open_at_lo') else ''}{w['lo']:.2f}, {'>' if w.get('at_hi') or w.get('open_at_hi') else ''}{w['hi']:.2f}]"


def raw_path(stage, r):
    return os.path.join(OUT, "raw", stage, f"{sim.setting_name(r['k'], r['A'], None, 0)}_r{r['r0']:.4f}_{r['smoother']}.npz")


def rescore(t):
    stage, r = t
    p = raw_path(stage, r)
    if not os.path.exists(p):
        return None
    d = np.load(p)
    side = np.unpackbits(d["side"], axis=1, count=r["k"]).astype(bool)
    pair = {f: d[f] for f in d.files if f not in ("g", "side", "src")} or None
    out = {f: r[f] for f in ("stage", "k", "A", "r0", "smoother", "n", "steps", "seconds") if f in r}
    g = d["g"].astype(np.float64)
    fine = None
    if pair:   # nearest pair: in between only where the final pair differs inside one group (simulator.pair_record)
        fine = sim.pair_record(g, side, d["src"], r["A"], pair, mu=sim.means(r["A"]))[0]
    out.update(sim.score_raw(g, side, d["src"], None, pair, allowed=fine))
    out["raw_dtype"] = str(d["g"].dtype)
    return out


def load(path, stage, pool, keep=None):
    d = json.load(open(path))
    runs = [r for r in d["runs"] if r["N"] is None and (keep is None or keep(r))]
    res = pool.map(rescore, [(stage, r) for r in runs], chunksize=4)
    miss = [raw_path(stage, r) for r, x in zip(runs, res) if x is None]
    if miss:
        raise SystemExit(f"{stage}: raw positions missing for {len(miss)} of {len(runs)} runs, first {miss[0]}")
    by = defaultdict(list)
    for r in res:
        by[(r["k"], r["A"], r["smoother"])].append(r)
    for v in by.values():
        v.sort(key=lambda r: r["r0"])
    return d["config"], by


def hl(sm):
    """Headline suffix: empty for every smoother. The scorer counts a nearest-pair feature as in between only where
    the final pair differs inside one group, so the plain field is the headline (as in report_s1_r2a.py)."""
    return ""


def curves(rr, k):
    s = hl(rr[0]["smoother"]) if rr else ""
    col = lambda f: [f(r) for r in rr]
    return dict(rs=col(lambda r: r["r0"]), src=col(lambda r: r["source_loss"]), val=col(lambda r: r["validity_loss"]),
                Ef=col(lambda r: r["Ef_lf" + s]), pc=col(lambda r: p_ge(r["hist_lf" + s], k, C_HEAD)),
                p1=col(lambda r: p_ge(r["hist_lf" + s], k)), interp=col(lambda r: r["pooled"]["interp"]),
                copy=col(lambda r: r["copy_near"]), wrong=col(lambda r: r["pooled"]["wrong"]),
                off=col(lambda r: r["pooled"]["off"]), other=col(lambda r: r["pooled"]["other"]),
                near=col(lambda r: r["pooled"]["near"]), i95=col(lambda r: r["pooled"]["levels"]["0.95"]),
                io=col(lambda r: r["interp_only"]), rem=col(lambda r: r["remainder"]))


def windows(rr, k):
    c = curves(rr, k)
    return dict(c01=window(c["rs"], c["src"], c["val"], c["pc"]), any=window(c["rs"], c["src"], c["val"], c["p1"]))


def max_ef(rr, k):
    """Largest headline E[f] over grid onsets within both loss budgets, and its onset; (None, None) if none."""
    c = curves(rr, k)
    cand = [(e, r) for e, r, s, v in zip(c["Ef"], c["rs"], c["src"], c["val"]) if s <= EPS and v <= EPS]
    return max(cand) if cand else (None, None)


def r1_box_windows():
    """R1 box resampled onto simulator.R0_GRID from its stored per-feature rates and independence (report_s1_r2a.py,
    r1_windows): source loss 1-(1-wrong)^k, validity 1-(1-hull)^k, P(f >= c, no loss) binomial."""
    d = json.load(open(os.path.join(OUT, "r1_runs.json")))
    out = {}
    for A in AS:
        rr = sorted([r for r in d["runs"] if r["A"] == A and r["smoother"] == "box"], key=lambda r: r["r0"])
        lr = np.log([r["r0"] for r in rr])
        rs = np.array(sim.R0_GRID[A])
        w, h, i = (np.interp(np.log(rs), lr, [r["pooled"][f] for r in rr]) for f in ("wrong", "hull_exit", "interp"))
        free = 1 - w - h
        for k in KS:
            res = {}
            for ck, c in (("c01", C_HEAD), ("any", None)):
                j = 1 if c is None else max(1, int(math.ceil(c * k - 1e-9)))
                res[ck] = window(rs, 1 - (1 - w) ** k, 1 - (1 - h) ** k, free ** k * binom.sf(j - 1, k, i / free))
            out[(A, k)] = res
    return out


def ef_se(r, k, s=""):
    """E[f; neither loss] and its standard error from the scorer's histogram of interpolated counts over loss-free
    samples (shares of all samples; samples with a loss contribute f = 0)."""
    h = np.array(r["hist_lf" + s])
    j = np.arange(len(h)) / k
    m = float((h * j).sum())
    return m, math.sqrt(max(float((h * j * j).sum()) - m * m, 0.0) / r["n"])


def bse(p, n):
    return math.sqrt(max(p * (1 - p), 0.0) / n)


def margin(rr, k, ck):
    """Margin of a window verdict in standard errors at the run's n: at each grid onset the smallest signed distance
    of the three criteria from their thresholds (source loss and validity loss below 0.05, P(f >= c, no loss) at
    least 1/2), each over its binomial SE at the threshold; the margin is the largest over onsets. Positive: some
    onset passes by that many SE (window open); negative: the best onset fails by that many SE (window empty)."""
    s = hl(rr[0]["smoother"])
    best = -float("inf")
    for r in rr:
        n = r["n"]
        p = p_ge(r["hist_lf" + s], k, C_HEAD if ck == "c01" else None)
        z = min((EPS - r["source_loss"]) / bse(EPS, n), (EPS - r["validity_loss"]) / bse(EPS, n), (p - 0.5) / bse(0.5, n))
        best = max(best, z)
    return best


def wm(w, m):
    """Window with its margin in SE; '?' marks a borderline verdict (within 2 SE)."""
    return f"{wfmt(w)} ({m:+.1f}{'?' if abs(m) < 2 else ''})"


def zrate(p_mc, p_ex, nn):
    return (p_mc - p_ex) / math.sqrt(max(p_ex * (1 - p_ex), 1 / nn) / nn)


# ------------------------------------------------------------------ text report
def report(B, P, W1, eng, l2, check_line):
    L = []
    say = L.append
    summ = dict(windows={}, max_ef={}, engine_windows={}, l2=[])
    by = {**B, **P}
    say("Experiment A, R2b: the ball at full coverage, radius rules (i) w = h(v) and (ii) w = h(v) sqrt((k+2)/3), "
        "with per-feature box and nearest pair (R2a) beside it.")
    say("Monte Carlo: n = 4000, 100 steps per e-fold, R2a's onset grid and starting points (common random numbers "
        "with R2a). Ball runs use the kernel engine (engine.py, conv mode); box is r1_product.score_box.")
    say(f"Engine checks (out/engine_check.txt): {check_line}")
    say("Window: source loss <= 0.05, validity loss <= 0.05, P(f >= c and neither loss) >= 1/2; '<' / '>' an end "
        "on the grid boundary. E[f] = E[f; neither loss]. Nearest pair: a feature counts as in between only where its final pair differs inside one group (simulator.feature_states).")
    say("")

    say("== 1. Windows, c = 0.1 (Monte Carlo on the grid; engine = CDF engine, dense onsets, no sampling noise). In "
        "brackets: the verdict's margin in SE at n = 4000 (see margin()); '?' = within 2 SE, borderline. R1 resampled "
        "has no margin (it comes from stored per-feature rates)")
    head = "  A    k    " + f"{NAME['R1box']:<22s}" + "".join(f"{NAME[s]:<30s}" for s in SM) + "| engine: box           ball (ii)             ball (i)"
    for ck, cname in (("c01", "c = 0.1"), ("any", "at least one feature")):
        if ck == "any":
            say("== 1b. Windows, at least one feature (Monte Carlo on the grid)")
        say(head if ck == "c01" else head.split("|")[0])
        for A in AS:
            for k in KS:
                row = f"  {A:<4g} {k:<4d} {wfmt(W1[(A, k)][ck]):<22s}"
                for s in SM:
                    w = windows(by[(k, A, s)], k)[ck]
                    m = margin(by[(k, A, s)], k, ck)
                    summ["windows"][f"{s}|{A:g}|{k}|{ck}"] = dict(w, margin_se=m)
                    row += f"{wm(w, m):<30s}"
                if ck == "c01" and eng:
                    row += "| " + "".join(f"{wfmt(eng['edges'].get((A, k, s))):<22s}" for s in ("box", "ball2", "ball1"))
                say(row)
        say("")

    say("== 2. Largest E[f] over grid onsets within both loss budgets (onset in brackets); 'none' = no grid onset "
        "within both. Engine: largest E[f] on its dense scan within both budgets")
    say("  A    k    " + "".join(f"{NAME[s]:<24s}" for s in SM) + "| engine: box     ball (ii)  ball (i)")
    for A in AS:
        for k in KS:
            row = f"  {A:<4g} {k:<4d} "
            for s in SM:
                e, r = max_ef(by[(k, A, s)], k)
                summ["max_ef"][f"{s}|{A:g}|{k}"] = [e, r]
                row += f"{'none' if e is None else f'{e:.4f} ({r:.2f})':<24s}"
            if eng:
                row += "| " + "".join(f"{eng['maxef'].get((A, k, s), float('nan')):<10.4f}" for s in ("box", "ball2", "ball1"))
            say(row)
    say("")

    say("== 3. Prediction: with rule (i) interpolation fades like 1/sqrt(k). Tested on E[f] (= E[f; neither loss]) "
        "itself: E[f] sqrt(k) at each grid onset for k = 4, 16, 64 (constant if the prediction holds), with its SE; "
        "and the log-log slope of E[f] against k between k = 4 and 64 (-0.5 predicted), with its SE by error "
        "propagation. Per-feature box at the same onset beside it. The engine gives E[f] with no sampling noise, so its "
        "slopes exist where the Monte Carlo count is 0")
    fade, fade_eng = {}, {}
    for A in AS:
        say(f"  A = {A:g}")
        say("  r0      E[f] sqrt(k), ball (i): k = 4           k = 16            k = 64           slope 4->64       | box E[f]: k = 4   k = 16   k = 64"
            + ("   | engine (no sampling): E[f] sqrt(k) k = 4, 16, 64; slope 4->16, 16->64" if eng else ""))
        for i, r0 in enumerate(sim.R0_GRID[A]):
            v = [ef_se(B[(k, A, "ball1")][i], k) for k in KS]
            vb = [ef_se(B[(k, A, "box")][i], k)[0] for k in KS]
            row = f"  {r0:<7.3f} "
            for (m, se), k in zip(v, KS):
                row += f"{m * math.sqrt(k):.4f} +- {se * math.sqrt(k):.4f}   "
            if v[0][0] > 0 and v[2][0] > 0:
                sl = math.log(v[2][0] / v[0][0]) / math.log(16)
                sse = math.sqrt((v[2][1] / v[2][0]) ** 2 + (v[0][1] / v[0][0]) ** 2) / math.log(16)
                row += f"{sl:+.2f} +- {sse:.2f}     "
                fade[(A, r0)] = (sl, sse, [x[0] for x in v])
            else:
                row += "n/a (E[f] = 0)   "
            row += f"| {vb[0]:.4f}           {vb[1]:.4f}   {vb[2]:.4f}"
            if eng:
                ee = [eng["grid"].get((A, k, "ball1", round(r0, 9)), {}).get("sample", {}).get(str(k), {}).get("Ef_lf") for k in KS]
                if None not in ee:
                    sl = lambda x, y: f"{math.log(y / x) / math.log(4):+.2f}" if x > 0 and y > 0 else "n/a"
                    row += "   | " + "  ".join(f"{e * math.sqrt(k):.2e}" for e, k in zip(ee, KS)) + f";  {sl(ee[0], ee[1])}, {sl(ee[1], ee[2])}"
                    fade_eng[(A, r0)] = ee
            say(row)
    say("")

    say("== 4. Prediction: with rule (ii) the ball tracks per-feature box. Per onset, ball (ii) - box (same starts) in "
        "E[f] and in each loss, +- its SE, and z = difference / SE. The SE treats the two runs as independent "
        "(sqrt(SE1^2 + SE2^2)); they share starting points, so the paired SE is smaller and these z are conservative")
    track = {}
    for A in AS:
        for k in KS:
            say(f"  A = {A:g}, k = {k}")
            say("  r0      dE[f]                   z      d source loss           z      d validity loss         z")
            zs = []
            for rb, r2 in zip(B[(k, A, "box")], B[(k, A, "ball2")]):
                n = rb["n"]
                (eb, sb), (e2, s2) = ef_se(rb, k), ef_se(r2, k)
                row = f"  {rb['r0']:<7.3f} "
                for d, se in ((e2 - eb, math.hypot(sb, s2)),
                              (r2["source_loss"] - rb["source_loss"], math.hypot(bse(rb["source_loss"], n), bse(r2["source_loss"], n))),
                              (r2["validity_loss"] - rb["validity_loss"], math.hypot(bse(rb["validity_loss"], n), bse(r2["validity_loss"], n)))):
                    z = d / se if se > 0 else (0.0 if d == 0 else float("inf"))
                    zs.append(z)
                    row += f"{d:+.4f} +- {se:.4f}       {z:+5.1f}  "
                say(row)
            track[(A, k)] = max(abs(z) for z in zs)
            say(f"  largest |z| {track[(A, k)]:.1f}")
    say("")

    if eng:
        say("== 5. CDF engine against Monte Carlo at every R2b grid onset (paired with nothing: the engine has no "
            "samples). z = (MC - engine) / binomial SE at the MC count; per-feature rates pooled over n k features")
        say("  smoother  quantity               runs  rms z   max |z|   largest |difference|")
        zs = defaultdict(list)
        for (k, A, s), rr in B.items():
            for r in rr:
                e = eng["grid"].get((A, 1 if s == "box" else k, s, round(r["r0"], 9)))
                if e is None:
                    continue
                f, smp = e["feature"], e["sample"][str(k)]
                for name, pm, pe, nn in (("per-feature interp", r["pooled"]["interp"], f["interp_0.5"], 4000 * k),
                                         ("per-feature off", r["pooled"]["off"], f["off"], 4000 * k),
                                         ("per-feature other", r["pooled"]["other"], f["other"], 4000 * k),
                                         ("per-feature near", r["pooled"]["near"], f["near"], 4000 * k),
                                         ("source loss", r["source_loss"], smp["source_loss"], 4000),
                                         ("validity loss", r["validity_loss"], smp["validity_loss"], 4000),
                                         ("P(f>=0.1, no loss)", p_ge(r["hist_lf"], k, C_HEAD), smp["pc"], 4000),
                                         ("copy (0.05a)", r["copy_near"], smp["copy_near"], 4000)):
                    zs[(s, name)].append((zrate(pm, pe, nn), abs(pm - pe)))
        for (s, name), v in sorted(zs.items()):
            z = np.array([x[0] for x in v])
            say(f"  {s:<9s} {name:<22s} {len(v):<5d} {math.sqrt(np.mean(z * z)):<7.2f} {np.abs(z).max():<9.2f} {max(x[1] for x in v):.5f}")
        say("  (per-feature z treats the n k features as independent; within a sample they are, by construction of the "
            "product data and the per-coordinate flow)")
        say("")

    say("== 6. What the samples are, at the largest grid onset where box passes both losses. Each row sums to 1 "
        "(asserted for every run when the report loads; no new combinations exist at full coverage)")
    say("  A    k    r0     smoother           invalid  copy(0.05a)  in between only  remainder   E[f]     per-feature: near   interp   off")
    for A in (3.0, 10.0):
        for k in (16, 64):
            cb = curves(B[(k, A, "box")], k)
            idx = [i for i in range(len(cb["rs"])) if cb["src"][i] <= EPS and cb["val"][i] <= EPS]
            if not idx:
                continue
            i = idx[-1]
            for s in SM[:4]:
                r = by[(k, A, s)][i]
                inv = r["validity_loss"]
                say(f"  {A:<4g} {k:<4d} {r['r0']:<6.3f} {NAME[s]:<18s} {inv:<8.3f} {r['copy_near']:<12.3f} {r['interp_only']:<16.3f} "
                    f"{r['remainder']:<11.3f} {r['Ef_lf' + hl(s)]:<8.4f} {r['pooled']['near']:<12.4f}       {r['pooled']['interp']:<8.4f} {r['pooled']['off']:.5f}")
    say("")

    if l2:
        say("== 7. L2: separation ratio toward 1, k = 64, CDF engine (dense onsets). interp edge = smallest r0 with "
            "P(f >= 0.1, no loss) >= 1/2; source / validity edge = where that loss first exceeds 0.05; predicted upper "
            "edge = r1_product.r_upper_theory(64, A) (PLAN.md: 0.17a at A/a = 1.5, 0.34a at 2)")
        say("  interp edge, any sample = the same criterion with the losses ignored, P(f >= 0.1) >= 1/2 over all samples "
            "(binomial in the scorer's per-feature in-between rate): the lower edge in the plan's sense. validity at "
            "smallest = validity loss at the smallest onset scanned (0.04a): 'none' for its edge means it never "
            "crosses 0.05 upward, either because it stays below or because it starts above")
        say("  A/a   smoother          window            interp edge  interp edge, any  source edge  validity edge  validity at smallest  predicted upper  max P(f>=0.1,no loss)  max E[f] in budget")
        for e in l2:
            fm = lambda x: "none" if x is None else f"{x:.3f}"
            cur = e["curve"]
            j = max(1, math.ceil(C_HEAD * 64 - 1e-9))
            pa = [float(binom.sf(j - 1, 64, c["interp"])) for c in cur]
            ia = next((math.exp(math.log(cur[i - 1]["r0"]) + (0.5 - pa[i - 1]) / (pa[i] - pa[i - 1]) * math.log(cur[i]["r0"] / cur[i - 1]["r0"]))
                       for i in range(1, len(cur)) if pa[i - 1] < 0.5 <= pa[i]), None)
            e["interp_edge_any"] = ia
            say(f"  {e['A']:<5g} {NAME[e['smoother']]:<17s} {wfmt(e):<17s} {fm(e['interp_edge']):<12s} {fm(ia):<17s} {fm(e['source_loss_edge']):<12s} "
                f"{fm(e['validity_loss_edge']):<14s} {cur[0]['validity_loss']:<21.4f} {e['r_upper_theory']:<16.3f} {e['pc_max']:<22.3f} {fm(e['Ef_max_in_budget'])}")
            summ["l2"].append({f: e[f] for f in ("A", "smoother", "lo", "hi", "interp_edge", "interp_edge_any", "source_loss_edge",
                                                 "validity_loss_edge", "r_upper_theory", "pc_max", "Ef_max_in_budget")})
        say("")

    say("== Appendix: every Monte Carlo run (R2b and R2a), scored from raw")
    say("  r0      src     val     E[f]     P(>=1)  P(f>=.1) copy5   per-feature: interp  wrong    other    off      near    i95     | in between only  remainder")
    for A in AS:
        for k in KS:
            for s in SM:
                say(f" -- A = {A:g}, k = {k}, {NAME[s]}")
                c = curves(by[(k, A, s)], k)
                for i in range(len(c["rs"])):
                    say(f"  {c['rs'][i]:<7.3f} {c['src'][i]:.3f}   {c['val'][i]:.3f}   {c['Ef'][i]:.4f}   {c['p1'][i]:.3f}   {c['pc'][i]:.3f}    "
                        f"{c['copy'][i]:.3f}                {c['interp'][i]:.4f}   {c['wrong'][i]:.5f}  {c['other'][i]:.5f}  {c['off'][i]:.5f}  "
                        f"{c['near'][i]:.4f}  {c['i95'][i]:.4f}  | {c['io'][i]:.3f}            {c['rem'][i]:.3f}")
    summ["fade"] = {f"{A:g}|{r0:.4f}": v for (A, r0), v in fade.items()}
    summ["fade_engine"] = {f"{A:g}|{r0:.4f}": v for (A, r0), v in fade_eng.items()}
    summ["track_max_abs_z"] = {f"{A:g}|{k}": v for (A, k), v in track.items()}
    return "\n".join(L) + "\n", summ


# ------------------------------------------------------------------ figure
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
COL = {"box": "#257de0", "pair_k0.5": "#f47230", "ball2": "#00b894", "ball1": "#f2a600"}   # validated (dataviz)
MARK = {"box": "o", "pair_k0.5": "s", "ball2": "D", "ball1": "^"}


def style(ax):
    ax.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=8)


def figure(B, P, eng, plt):
    by = {**B, **P}
    fig, ax = plt.subplots(2, 3, figsize=(14, 8.6), sharex=True)
    dx = {"box": 0.80, "ball2": 0.93, "ball1": 1.07, "pair_k0.5": 1.24}
    for j, A in enumerate(AS):
        b = ax[0, j]
        style(b)
        kk = np.geomspace(1, 64, 50)
        b.plot(kk, [r_upper_theory(k, A) for k in kk], color=INK, ls="--", lw=1.2, label="source-loss edge, predicted")
        if eng:
            ek = [k for k in range(1, 65) if eng["edges"].get((A, k, "box"), {}).get("lo") is not None]
            b.plot(ek, [eng["edges"][(A, k, "box")]["lo"] for k in ek], color=COL["box"], lw=1, ls=":",
                   label="per-feature box, CDF engine (no grid)")
            b.plot(ek, [eng["edges"][(A, k, "box")]["hi"] for k in ek], color=COL["box"], lw=1, ls=":")
        for s in ("box", "ball2", "ball1", "pair_k0.5"):
            for k in KS:
                w = windows(by[(k, A, s)], k)["c01"]
                if w["lo"] is None:
                    b.plot([k * dx[s]], [0.115], marker="x", ms=9, mew=2.2, color=COL[s], ls="none")
                else:
                    b.plot([k * dx[s]] * 2, [w["lo"], w["hi"]], color=COL[s], lw=5, solid_capstyle="butt")
        b.set_yscale("log")
        b.set_ylim(0.1, 12)
        b.set_title(f"$A = {A:g}$: window, $P(f \\geq {C_HEAD:g}$, no loss$) \\geq 1/2$", fontsize=10, color=INK)
        if j == 0:
            b.set_ylabel("onset $r_0$ (units of $a$)", color=INK2, fontsize=9)
        c = ax[1, j]
        style(c)
        for s in ("box", "ball2", "ball1", "pair_k0.5"):
            e = [max_ef(by[(k, A, s)], k)[0] for k in KS]
            ks_ = [k for k, v in zip(KS, e) if v is not None]
            c.plot(ks_, [v for v in e if v is not None], color=COL[s], lw=2, marker=MARK[s], ms=8, label=NAME[s])
        e0 = max_ef(B[(4, A, "box")], 4)[0]
        e1 = max_ef(B[(4, A, "ball1")], 4)[0]
        if e1:
            c.plot(KS, [e1 * math.sqrt(6 / (k + 2)) for k in KS], color=COL["ball1"], lw=1, ls="--",
                   label="ball (i) at $k = 4$, scaled by $\\sqrt{6/(k+2)}$")
        c.set_ylim(0, 0.3)
        c.set_xlabel("number of features $k$", color=INK2, fontsize=9)
        c.set_title(f"$A = {A:g}$: largest $E[f]$ within both loss budgets", fontsize=10, color=INK)
        if j == 0:
            c.set_ylabel("$E[f;$ no loss$]$", color=INK2, fontsize=9)
        for x in (b, c):
            x.set_xscale("log", base=2)
            x.set_xticks([1, 2, 4, 8, 16, 32, 64])
            x.set_xticklabels(["1", "2", "4", "8", "16", "32", "64"])
    from matplotlib.lines import Line2D
    h, l = ax[0, 0].get_legend_handles_labels()
    for s in ("box", "ball2", "ball1", "pair_k0.5"):
        h.append(Line2D([0], [0], color=COL[s], lw=5, solid_capstyle="butt", marker=MARK[s], ms=8))
        l.append(NAME[s] + (" (R2a)" if s.startswith("pair") else " (R2b grid)" if s != "box" else " (R2b starts, = R1)"))
    h2, l2 = ax[1, 0].get_legend_handles_labels()
    h += [x for x, y in zip(h2, l2) if "scaled" in y]
    l += [y for y in l2 if "scaled" in y]
    h.append(Line2D([0], [0], color=INK2, marker="x", ms=9, mew=2.2, ls="none"))
    l.append("empty window")
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=9, frameon=False)
    txt = ("Ball at full coverage (R2b) against per-feature box and nearest pair (R2a). Top: onset window (both losses at "
           "most 0.05 and the criterion in the panel title, on samples with neither loss); bars are Monte Carlo on the onset "
           "grid (steps of about x1.4, upper edges about 10% low), offset sideways for legibility, all at k = 4, 16, 64. "
           "Bottom: largest E[f] over grid onsets within both loss budgets; a missing point means no grid onset is within "
           "both. Rule (i): w = h(v); rule (ii): w = h(v) sqrt((k+2)/3).")
    fig.text(0.01, 0.995, textwrap.fill(txt, 190), fontsize=10, color=INK, ha="left", va="top")
    fig.tight_layout(rect=(0, 0.09, 1, 0.93))
    p = os.path.join(OUT, "figR2b_window_Ef_vs_k.png")
    fig.savefig(p, dpi=130)
    plt.close(fig)
    return p


# ------------------------------------------------------------------ main
def load_engine():
    p = os.path.join(OUT, "r2b_engine.json")
    if not os.path.exists(p):
        return None
    d = json.load(open(p))
    grid = {(e["A"], e["k"], e["smoother"], round(e["r0"], 9)): e for e in d["grid"]}
    edges = {(e["A"], e["k"], e["smoother"]): e for e in d["edges"]}
    maxef = {}
    for key, e in edges.items():
        v = [c["Ef_lf"] for c in e["curve"] if c["source_loss"] <= EPS and c["validity_loss"] <= EPS]
        maxef[key] = max(v) if v else float("nan")
    return dict(grid=grid, edges=edges, maxef=maxef)


def main():
    with mp.Pool() as pool:
        _, B = load(os.path.join(OUT, "r2b_runs.json"), "r2b", pool)
        _, P = load(os.path.join(OUT, "r2a_runs.json"), "r2a", pool)
    missing = [(k, A, s) for k in KS for A in AS for s in SM if not ({**B, **P}).get((k, A, s))]
    if missing:
        raise SystemExit(f"settings with no runs: {missing[:5]} ...")
    for rr in list(B.values()) + list(P.values()):
        for r in rr:   # every sample is exactly one of: invalid, copy, new, in between only, remainder
            tot = r["validity_loss"] + r["copy_near"] + r["newcomb_settled"] + r["interp_only"] + r["remainder"]
            assert abs(tot - 1) < 1e-9, (r["k"], r["A"], r["r0"], r["smoother"], tot)
    eng = load_engine()
    l2p = os.path.join(OUT, "l2_engine.json")
    l2 = json.load(open(l2p))["runs"] if os.path.exists(l2p) else None
    cp = os.path.join(OUT, "engine_check.txt")
    check_line = open(cp).read().strip().splitlines()[-1] if os.path.exists(cp) else "not run"
    txt, summ = report(B, P, r1_box_windows(), eng, l2, check_line)
    open(os.path.join(OUT, "r2b_report.txt"), "w").write(txt)
    json.dump(summ, open(os.path.join(OUT, "r2b_summary.json"), "w"), default=float)
    print("wrote", os.path.join(OUT, "r2b_report.txt"))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        print("wrote", figure(B, P, eng, plt))
    except ImportError:
        print("matplotlib not available: figure skipped (run with uv, see the docstring)")


if __name__ == "__main__":
    main()
