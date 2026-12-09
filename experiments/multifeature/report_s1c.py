"""Experiment A, report stage for S1c: a sparse list whose neighbours are siblings.

k = 16, N = 4000, A in {3, 10}. The list has G random group patterns and N / G distinct fine patterns under each,
G in {4, 64, 1000}; S1's random list at the same k and N is the G = N row (its runs are not repeated). Nearest pair
(kappa = 0.5) and per-feature box, S1's onset grid. Every run is scored again from its raw file with the current
simulator (report_s1_r2a.rescore, the same scorer and identities as the S1 report). Writes out/s1c_report.txt and
out/s1c_summary.json. Nothing is simulated here.

Predictions (stated before the run, PLAN.md / the review's brief), at onsets inside S1's per-feature box window:
  1. G = 4, 64: the share of final pairs that cross groups is near 0 (S1 random list: 0.94-1.00).
  2. validity loss is then within budget (S1 random list: 0.15-0.29).
  3. valid in-between values appear: E[f] well above S1's <= 0.002, several features in between at once; whether the
     c = 0.1 window opens.
  4. no new combinations under the settled definition.
  5. box is unchanged from S1.
Margins are in standard errors (n = 4000 per run; within 2 SE = borderline).

  MPLCONFIGDIR=$TMPDIR/mpl uv run --no-project --with numpy --with scipy --with matplotlib \
      python experiments/multifeature/report_s1c.py
"""
import json
import math
import multiprocessing as mp
import os

import numpy as np

import report_s1_r2a as rep
import simulator as sim

OUT = rep.OUT
K, N = sim.S1C_K, sim.S1C_N
GS = sim.S1C_GS
_raw_paths_s1 = rep.raw_paths


def raw_paths(stage, r):
    """S1c files carry G in their name; everything else as in the S1 report."""
    if stage != "s1c":
        return _raw_paths_s1(stage, r)
    name = sim.s1c_name(r["k"], r["A"], r["N"], r["G"])
    d = os.path.join(OUT, "raw", stage)
    return os.path.join(d, f"{name}_r{r['r0']:.4f}_{r['smoother']}.npz"), os.path.join(d, f"list_{name}.npz")


rep.raw_paths = raw_paths   # module level, so pool workers (spawned) patch it too


def rescore(t):
    stage, r = t
    out = rep.rescore(t)
    if out is not None:
        out["G"] = r.get("G", r["N"])
    return out


def load(pool):
    """Every S1c run, and S1's k = 16, N = 4000 runs of the same two smoothers as the G = N row."""
    tasks = []
    c = json.load(open(os.path.join(OUT, "s1c_runs.json")))
    tasks += [("s1c", r) for r in c["runs"]]
    s1 = json.load(open(os.path.join(OUT, "s1_runs.json")))
    tasks += [("s1", r) for r in s1["runs"] if r["k"] == K and r["N"] == N and r["rep"] == 0 and r["smoother"] in sim.S1C_SMOOTHERS]
    res = list(pool.imap(rescore, tasks, chunksize=2))
    miss = [raw_paths(*t)[0] for t, x in zip(tasks, res) if x is None]
    if miss:
        raise SystemExit(f"raw positions missing for {len(miss)} runs, first {miss[0]}; rerun the stage with --resume")
    by = {}
    for x in res:
        by.setdefault((x["A"], x["G"], x["smoother"]), []).append(x)
    for v in by.values():
        v.sort(key=lambda r: r["r0"])
    return by, c["lists"], s1["lists"]


def se_p(p, n):
    return math.sqrt(max(p * (1 - p), 0.25 / n) / n)   # floor at one count's worth so p = 0 gives a finite margin


def mean_se(hist, k, n):
    """E[f; neither loss] and its SE from the histogram of in-between counts on loss-free samples."""
    j = np.arange(len(hist)) / k
    h = np.asarray(hist, float)
    m, m2 = float((j * h).sum()), float((j * j * h).sum())
    return m, math.sqrt(max(m2 - m * m, 0.0) / n)


def z2(p1, p2, n):
    s = math.sqrt(se_p(p1, n) ** 2 + se_p(p2, n) ** 2)
    return (p1 - p2) / s


def main():
    L = []

    def say(s=""):
        L.extend(s.split("\n"))

    with mp.get_context("spawn").Pool() as pool:
        by, lists_c, lists_s1 = load(pool)
    As = sorted({a for a, _, _ in by})
    rows_G = list(GS) + [N]
    n = by[(As[0], GS[0], "box")][0]["n"]
    summ = dict(config=dict(k=K, N=N, Gs=list(GS), n=n), A={})

    say("Experiment A, S1c: a sparse list whose neighbours are siblings. k = 16, N = 4000; G random group patterns,")
    say("N / G distinct fine patterns under each. G = N is S1's random list (its runs). Every run rescored from out/raw.")
    say(f"n = {n} samples per run; margins in SE (within 2 SE = borderline).")

    say("\n== The lists: nearest neighbour of each training point")
    say("    A     G       NN distance (median)   features differing   NN crosses groups")
    for A in As:
        for G in rows_G:
            g = lists_c.get(sim.s1c_name(K, A, N, G)) if G != N else lists_s1.get(sim.setting_name(K, A, N, 0))
            if g:
                say(f"    {A:<5g} {G:<7d} {g['nn_dist_median']:<22.2f} {g['nn_ndiff_mean']:<20.2f} {g['nn_share_straddle']:.3f}")

    for A in As:
        sA = summ["A"][f"{A:g}"] = dict(rows={})
        bS1 = by[(A, N, "box")]
        good = sorted(set(round(r, 9) for r in rep.windows(bS1, K)["c01"]["grid"]))
        sA["box_window_onsets"] = good
        say(f"\n== A = {A:g}: inside S1's per-feature box window (grid onsets {', '.join(f'{r:.2f}' for r in good)})")
        say("   nearest pair, per onset. cross = final pair crosses groups; E[f] on loss-free samples, in between only where")
        say("   the final pair differs inside a group (SE); P(>=2) = two or more features in between; new = settled new")
        say("   combination, all samples / fine level")
        say("    G      r0     cross    validity (SE)     source   E[f] (SE)          P(f>=0.1)  P(>=2)   copy5    new / fine")
        for G in rows_G:
            rr = [r for r in by.get((A, G, "pair_k0.5"), []) if round(r["r0"], 9) in good]
            out = []
            for r in rr:
                ef, ef_se = mean_se(r["hist_lf"], K, n)
                row = dict(r0=r["r0"], cross=r["straddle"], val=r["validity_loss"], val_se=se_p(r["validity_loss"], n),
                           src=r["source_loss"], Ef=r["Ef_lf"], Ef_hist=ef, Ef_se=ef_se, pc=rep.p_ge(r["hist_lf"], K, rep.C_HEAD),
                           p2=float(sum(r["hist_lf"][2:])), copy=r["copy_near"], new=r["newcomb_settled"], new_fine=r["newcomb_fine"],
                           new_coarse=r["newcomb_coarse"])
                out.append(row)
                say(f"    {'S1' if G == N else G:<6} {r['r0']:<6.2f} {row['cross']:<8.3f} {row['val']:.3f} ({row['val_se']:.4f})   "
                    f"{row['src']:<8.3f} {row['Ef']:.4f} ({ef_se:.4f})    {row['pc']:<10.3f} {row['p2']:<8.3f} {row['copy']:<8.3f} "
                    f"{row['new']:.4f} / {row['new_fine']:.4f}")
            sA["rows"][str(G)] = dict(pair=out)
        say("\n   per-feature box against S1's random list at the same onsets: largest |z| over onsets (source loss, validity")
        say("   loss, P(f >= 0.1)) and largest |difference| in E[f]")
        for G in GS:
            bb = {round(r["r0"], 9): r for r in by.get((A, G, "box"), [])}
            zs, de = [], []
            for r in bS1:
                q = bb.get(round(r["r0"], 9))
                if q is None:
                    continue
                for f in (lambda x: x["source_loss"], lambda x: x["validity_loss"], lambda x: rep.p_ge(x["hist_lf"], K, rep.C_HEAD)):
                    zs.append(abs(z2(f(q), f(r), n)))
                m1, s1_ = mean_se(q["hist_lf"], K, n)
                m2, s2_ = mean_se(r["hist_lf"], K, n)
                de.append((abs(m1 - m2), abs(m1 - m2) / max(math.hypot(s1_, s2_), 1e-12)))
            wq = rep.windows(sorted(bb.values(), key=lambda x: x["r0"]), K)["c01"]
            j = max(range(len(de)), key=lambda i: de[i][0]) if de else None
            sA["rows"][str(G)]["box"] = dict(max_z=max(zs) if zs else None, max_dEf=de[j][0] if de else None,
                                             max_dEf_z=de[j][1] if de else None, window=wq)
            say(f"    G = {G:<5d} largest |z| {max(zs):.1f} over {len(zs)} comparisons; largest |E[f] difference| {de[j][0]:.4f} "
                f"({de[j][1]:.1f} SE); window {rep.wfmt(wq)}")
        say(f"    S1         window {rep.wfmt(rep.windows(bS1, K)['c01'])}")

        say("\n   nearest pair windows (both losses <= 0.05; P(criterion and neither loss) >= 1/2), c = 0.1 / at least one feature,")
        say("   and the largest P(f >= 0.1, neither loss) over grid onsets within both budgets with its margin from 1/2")
        for G in rows_G:
            rr = by.get((A, G, "pair_k0.5"), [])
            if not rr:
                continue
            w = rep.windows(rr, K)
            ok = [r for r in rr if r["source_loss"] <= rep.EPS and r["validity_loss"] <= rep.EPS]
            best = max(ok, key=lambda r: rep.p_ge(r["hist_lf"], K, rep.C_HEAD)) if ok else None
            pb = rep.p_ge(best["hist_lf"], K, rep.C_HEAD) if best else None
            zb = None if pb is None else (pb - 0.5) / math.sqrt(0.25 / n)
            sA["rows"][str(G)]["windows"] = dict(c01=w["c01"], any=w["any"], best_pc=pb, best_r0=best["r0"] if best else None, z=zb)
            say(f"    {'S1' if G == N else G:<6} {rep.wfmt(w['c01']):<16s} {rep.wfmt(w['any']):<16s} "
                + ("no grid onset within both budgets" if best is None else
                   f"largest P(f>=0.1) {pb:.3f} at r0 = {best['r0']:.2f} ({zb:+.1f} SE from 1/2)"))

        say("\n   all-or-nothing on the quantity itself, pooled over the onsets inside the box window: samples on the ramp at the")
        say("   end whose final pair differs in >= 2 fine features; violation = their t = (x - y2)/(y1 - y2) spread by > 0.05")
        say("    G      share    violate   | pair changed on ramp (share)   | not changed")
        for G in rows_G:
            st = rep.pool(r.get("prs") for r in by.get((A, G, "pair_k0.5"), []) if round(r["r0"], 9) in good)
            if not st:
                continue
            q = dict(multi=st["multi"] / st["n"], violate=rep.ratio(st["wide"], st["multi"]),
                     rsw_share=rep.ratio(st["multi_rsw"], st["multi"]), violate_rsw=rep.ratio(st["wide_rsw"], st["multi_rsw"]),
                     violate_norsw=rep.ratio(st["wide_norsw"], st["multi_norsw"]), n_multi=st["multi"])
            sA["rows"][str(G)]["all_or_nothing"] = q
            f = lambda v: "  -   " if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4f}"
            say(f"    {'S1' if G == N else G:<6} {q['multi']:.3f}    {f(q['violate'])}    {f(q['violate_rsw'])} ({f(q['rsw_share'])})"
                f"                {f(q['violate_norsw'])}")

    with open(os.path.join(OUT, "s1c_report.txt"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    with open(os.path.join(OUT, "s1c_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1, default=float)
    print("wrote", os.path.join(OUT, "s1c_report.txt"))


if __name__ == "__main__":
    main()
