"""Experiment A, re-scoring report for the reframed plan (REFRAME_3_alignment.md, Section 7, item 1).

Reads the saved samples of S1 (out/raw/s1) and S1c (out/raw/s1c) and their lists. Nothing is simulated, except in
--check, where a two-point list is integrated for a few seconds to test the predictor. Writes out/reframe_report.txt,
out/reframe_summary.json and out/reframe_movement.npz (points for the movement figure).

Terms (REFRAME_1_frame.md). A sample has k coordinates, each carrying a kept split (its group, size A) and a target
split (its fine value, size a). A cell is one pattern of groups. Two list points are siblings if they share a cell.
m is the number of list points in the start's cell, the start included; m = 1 means no sibling.

What is reported, for nearest pair (kappa = 0.5) and per-feature box:
  1. Lists: siblings per start, half-distance to the nearest sibling (h_s) and non-sibling (h_c), the fewest kept
     splits in which a non-sibling differs (dA_min), the premise of Corollary 1, the ratio rho.
  2. Rates per onset, split by m, at two bands:
       0.5a  the existing thresholds (simulator.feature_states): on a value within 0.05a, off the data beyond 0.1a,
             in between within 0.5a of the group's centre. Headline.
       0.8a  the ideal plan's one tolerance delta = 0.2a: on a value within 0.2a, off beyond 0.2a, in between
             within 0.8a of the centre. Sensitivity.
     V is the mean over samples of [no loss] x (target splits in between) / k, counted three ways:
       position      wherever the coordinate reads as in between
       pair rule     only where the sample's final pair differs inside one group (the existing headline, Ef_lf)
       sibling rule  pair rule, and the final pair are siblings of each other
  3. S1c at every onset, and the stop rule of Section 7.
  4. The predictor: the nearest pair at the noised start, held fixed, against the saved outcome.
  5. Formula (F) against the measured partner weight.
  6. Onset scale against the distance to the nearest sibling.
  7. Movement: largest kept movement against largest target movement, from the partner weight, where the start is in
     the final pair and the pair never changed; and how well those outputs lie on the pair's line (check C3).
  8. Agreement with the simulator's own scorer at the 0.5a band, on every run.

  python3 experiments/multifeature/report_reframe.py --check
  python3 experiments/multifeature/report_reframe.py --jobs 8
"""
import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time

import numpy as np

import simulator as sim
from simulator import a

try:
    from scipy.special import ndtr
except ImportError:  # numpy only
    ndtr = np.vectorize(lambda x: 0.5 * math.erfc(-x / math.sqrt(2.0)))

KAP = sim.S1_KAPPA
BANDS = (("0.5a", dict(near=sim.NEAR, off=sim.DELTA, inb=0.5)), ("0.8a", dict(near=0.2, off=0.2, inb=0.8)))
MBINS = (("1", 1, 1), ("2", 2, 2), ("3-4", 3, 4), ("5-63", 5, 63), ("64+", 64, 10 ** 9))
DBINS = ((1, 1), (2, 2), (3, 4), (5, 6), (7, 10), (11, 64))   # target splits in which the nearest sibling differs
MIN_N = 30                                                     # a group smaller than this is not reported
# the nine A = 10 lists pooled for the onset scale: those with enough starts that have a sibling
POOL = ((6, 250, 0), (6, 1000, 0), (8, 250, 0), (8, 1000, 0), (8, 1000, 1), (8, 1000, 2), (8, 4000, 0), (16, 1000, 0), (16, 4000, 0))
PICK = {3.0: (0.4068, 0.5675, 0.7917), 10.0: (0.3327, 1.0993, 2.4386)}   # low, middle, upper part of the box window


# ------------------------------------------------------------------ flags
def flags(g, side, band):
    """Per-feature flags from g = |x| - A and side = on the start's side. One sample is loss-free when no feature is
    off the data (validity loss) and none sits inside the other group (source loss)."""
    ag = np.abs(g)
    off = ag > a + band["off"] * a
    other = ~side & ~off
    inb = side & (ag <= band["inb"] * a)
    settled = np.abs(ag - a) <= band["near"] * a
    val, srcl = off.any(1), other.any(1)
    return dict(off=off, other=other, inb=inb, settled=settled, val=val, srcl=srcl, lf=~val & ~srcl)


def end_digits(g, side, src):
    """The nearest training value of every coordinate, as a digit 2 group + fine."""
    pos = side == (src >= 2)
    return (2 * pos + ((g > 0) == pos)).astype(np.uint8)


def cell_keys(L):
    return sim.row_keys((np.asarray(L) >= 2).astype(np.uint8))


def fine_sign(y, A):
    return (np.abs(y) - A) * np.sign(y) > 0


# ------------------------------------------------------------------ lists
def list_stats(L, A, chunk=500):
    """Per list point: m, half-distances to the nearest sibling / non-sibling / any point, the number of target
    splits in which the nearest sibling differs (da_s), the fewest kept splits in which a non-sibling differs
    (dA_min), the number of list points that differ in exactly one kept split (n_one), and rho = the largest
    (target share)/(kept share) over non-siblings."""
    N, k = L.shape
    Y = sim.means(A)[L]
    y2 = (Y ** 2).sum(1)
    S = np.where(L >= 2, 1.0, -1.0)
    F = np.where(L % 2 == 1, 1.0, -1.0)
    out = {n: np.empty(N) for n in ("m", "hs", "hc", "h1", "da_s", "dA_min", "n_one", "rho")}
    for i in range(0, N, chunk):
        sl = slice(i, min(N, i + chunk))
        rows = np.arange(sl.stop - sl.start)
        d2 = y2[sl, None] - 2 * Y[sl] @ Y.T + y2[None]
        dA = np.rint((k - S[sl] @ S.T) / 2).astype(int)
        dF = np.rint((k - F[sl] @ F.T) / 2).astype(int)
        same = dA == 0
        out["m"][sl] = same.sum(1)
        d2[rows, i + rows] = np.inf
        ds = np.where(same, d2, np.inf)
        dn = np.where(~same, d2, np.inf)
        js = ds.argmin(1)
        out["hs"][sl] = np.sqrt(ds[rows, js]) / 2
        out["hc"][sl] = np.sqrt(dn.min(1)) / 2
        out["da_s"][sl] = np.where(np.isfinite(ds[rows, js]), dF[rows, js], 0)
        out["dA_min"][sl] = np.where(~same, dA, 10 ** 6).min(1)
        out["n_one"][sl] = (dA == 1).sum(1)
        with np.errstate(divide="ignore", invalid="ignore"):
            out["rho"][sl] = np.where(~same, dF / np.maximum(dA, 1), 0).max(1)
    out["h1"] = np.minimum(out["hs"], out["hc"])
    out["m"] = out["m"].astype(int)
    return out


def list_summary(st, k, A):
    m, fin = st["m"], np.isfinite(st["hs"])
    med = lambda v: float(np.median(v)) if len(v) else None
    return dict(N=len(m), cells=int(round((1.0 / m).sum())), share_sibling=float((m > 1).mean()),
                m_hist={lab: float(((m >= lo) & (m <= hi)).mean()) for lab, lo, hi in MBINS},
                hs_median=med(st["hs"][fin]), hc_median=med(st["hc"][np.isfinite(st["hc"])]), h1_median=med(st["h1"]),
                da_s_mean=float(st["da_s"][fin].mean()) if fin.any() else None,
                dA_min_mean=float(st["dA_min"][st["dA_min"] < 10 ** 6].mean()), n_one_mean=float(st["n_one"].mean()),
                # Corollary 1 as the ideal plan states it: no sibling, and every other point differs in more than a share a/A
                premise_original=float(((m == 1) & (st["dA_min"] > k * a / A)).mean()),
                premise_original_of_nosib=float((st["dA_min"][m == 1] > k * a / A).mean()) if (m == 1).any() else None,
                rho_median=float(np.median(st["rho"])), rho_max=float(st["rho"].max()))


# ------------------------------------------------------------------ settings
def settings():
    out = []
    for A in sim.S1_AS:
        for k, N in [(k, N) for k in sim.S1_KS for N in sim.S1_NS] + list(sim.S1_EXTRA):
            for rep in range(sim.S1_REPEAT[2] if (k, N) == sim.S1_REPEAT[:2] else 1):
                out.append(dict(stage="s1", k=k, A=A, N=N, rep=rep, G=None, name=sim.setting_name(k, A, N, rep),
                                seed=[sim.TAG["s1"], k, int(round(10 * A)), N, rep]))
    for A in sim.S1_AS:
        for G in sim.S1C_GS:
            out.append(dict(stage="s1c", k=sim.S1C_K, A=A, N=sim.S1C_N, rep=0, G=G, name=sim.s1c_name(sim.S1C_K, A, sim.S1C_N, G),
                            seed=[sim.TAG["s1c"], sim.S1C_K, int(round(10 * A)), sim.S1C_N, G]))
    return out


def raw_dir(stage):
    return os.path.join(sim.OUT, "raw", stage)


def load_run(s, r0, smoother):
    p = os.path.join(raw_dir(s["stage"]), f"{s['name']}_r{r0:.4f}_{smoother}.npz")
    if not os.path.exists(p):
        return None
    d = np.load(p)
    g = d["g"].astype(np.float64)
    return g, np.unpackbits(d["side"], axis=1, count=g.shape[1]).astype(bool), d["src"], d


def groups_of(m):
    gr = {"all": np.ones(len(m), bool), "nosib": m == 1, "sib": m >= 2}
    gr.update({"m" + lab: (m >= lo) & (m <= hi) for lab, lo, hi in MBINS})
    return gr


def means_by(groups, fields):
    out = {}
    for name, sel in groups.items():
        n = int(sel.sum())
        if n >= MIN_N:
            out[name] = dict(n=n, **{f: float(np.mean(v[sel])) for f, v in fields.items()})
    return out


# ------------------------------------------------------------------ one sample set
def score_pair(g, side, src, d, L, Y, A, keys, ckeys):
    """Per-sample arrays of a nearest-pair run, for each band, and the partner weight."""
    k = g.shape[1]
    x = sim.x_from_raw(g, side, src, A)
    fine, y1, y2, agree = sim.pair_record(g, side, src, A, d, Y=Y)
    nostr = np.asarray(d["nstr_end"]) == 0
    rd = end_digits(g, side, src)
    inlist = np.isin(sim.row_keys(rd), keys)
    same_as_start = (rd == src).all(1)
    occupied = np.isin(cell_keys(rd), ckeys)
    per = {}
    for bname, band in BANDS:
        f = flags(g, side, band)
        lf, alls = f["lf"], f["settled"].all(1)
        ip, isb = f["inb"] & fine, f["inb"] & fine & nostr[:, None]
        per[bname] = dict(val=f["val"], srcl=f["srcl"], inv=~lf, Vpos=lf * f["inb"].sum(1) / k, Vpair=lf * ip.sum(1) / k,
                          Vsib=lf * isb.sum(1) / k, btw_pos=lf & f["inb"].any(1), btw_sib=lf & isb.any(1),
                          lookalike=lf & f["inb"].any(1) & ~isb.any(1), copy=lf & alls & inlist,
                          copy_start=lf & alls & same_as_start, new=lf & alls & ~inlist, empty=~f["val"] & ~occupied)
    y0 = sim.means(A)[src]
    s1, s2 = (np.abs(y1 - y0) < 1e-9).all(1), (np.abs(y2 - y0) < 1e-9).all(1)
    has = s1 | s2                                     # the start is one of the final pair
    yo = np.where(s1[:, None], y2, y1)
    den = ((yo - y0) ** 2).sum(1)
    beta = np.where(has, ((x - y0) * (yo - y0)).sum(1) / np.maximum(den, 1e-12), np.nan)   # weight on the partner
    sibp = has & ((yo > 0) == (y0 > 0)).all(1)        # the partner is a sibling of the start
    anyfine = (fine_sign(yo, A) != fine_sign(y0, A)).any(1)
    resid = np.abs(x - (y0 + np.nan_to_num(beta)[:, None] * (yo - y0))).max(1)             # distance from the pair's line
    return dict(per=per, x=x, y0=y0, has=has, beta=beta, sibp=sibp, anyfine=anyfine, hpair=np.sqrt(den) / 2, resid=resid,
                agree=agree, fine=fine, nostr=nostr, nsw=np.asarray(d["nswitch"]) > 0, ever=np.asarray(d["ever_ramp"]),
                ramp_end=np.asarray(d["ramp_end"]))


def score_box(g, side, src, keys, ckeys):
    k = g.shape[1]
    rd = end_digits(g, side, src)
    inlist = np.isin(sim.row_keys(rd), keys)
    occupied = np.isin(cell_keys(rd), ckeys)
    per = {}
    for bname, band in BANDS:
        f = flags(g, side, band)
        lf, alls = f["lf"], f["settled"].all(1)
        per[bname] = dict(val=f["val"], srcl=f["srcl"], inv=~lf, V=lf * f["inb"].sum(1) / k, btw=lf & f["inb"].any(1),
                          copy=lf & alls & inlist, new=lf & alls & ~inlist, empty=~f["val"] & ~occupied)
    return per


def predict(x0, r0, Y, kappa=KAP):
    """The outcome predicted from the nearest pair at the noised start, held fixed: on the ramp u / (1 - kappa r / h)
    does not change, so the final point is lam y1 + (1 - lam) y2 with lam set at the onset. Where the gap is not
    resolved at the onset the nearer point is predicted."""
    y1, y2, _ = sim.PairList(Y, kappa).pair(x0, r0 * r0)
    m, e = (y1 + y2) / 2, (y1 - y2) / 2
    h2 = (e ** 2).sum(1)
    u = ((x0 - m) * e).sum(1) / h2
    dl = kappa * r0 / np.sqrt(h2)
    lam = np.where(dl >= 1, 1.0, (1 + np.clip(u / np.maximum(1 - dl, 1e-6), -1, 1)) / 2)
    return lam[:, None] * y1 + (1 - lam[:, None]) * y2, y1, y2, lam


def F_tail(b0, h, r0, kappa=KAP):
    """Formula (F): P(partner weight >= b0) for one fixed partner at half-distance h."""
    with np.errstate(divide="ignore"):
        return np.where(r0 < h / kappa, ndtr(-kappa - 2 * b0 * (h / r0 - kappa)), ndtr(-kappa))


# ------------------------------------------------------------------ one list
def do_setting(s):
    k, A = s["k"], s["A"]
    L = np.load(os.path.join(raw_dir(s["stage"]), f"list_{s['name']}.npz"))["L"]
    ref = sim.get_list(k, s["N"], A, s["rep"]) if s["stage"] == "s1" else sim.get_clustered_list(k, s["N"], A, s["G"])
    assert (L == ref).all(), "saved list differs from the generator's"
    mu = sim.means(A)
    Y = mu[L]
    keys, ckeys = sim.row_keys(L), np.unique(cell_keys(L))
    order = np.argsort(keys)
    st = list_stats(L, A)
    res = dict(setting={n: s[n] for n in ("stage", "k", "A", "N", "rep", "G", "name")}, list=list_summary(st, k, A),
               pair=[], box=[], pred=[], F=[], scale=[], move=[], xcheck=[], missing=[])
    pts = {}
    for ir, r0 in enumerate(sim.R0_GRID[A]):
        run = load_run(s, r0, f"pair_k{KAP:g}")
        if run is None:
            res["missing"].append(f"{s['name']} r0={r0:.4f} pair")
            continue
        g, side, src, d = run
        idx = order[np.searchsorted(keys[order], sim.row_keys(src))]
        assert (L[idx] == src).all(), "a start is not in the list"
        m, hs, h1, da = st["m"][idx], st["hs"][idx], st["h1"][idx], st["da_s"][idx]
        gr = groups_of(m)
        P = score_pair(g, side, src, d, L, Y, A, keys, ckeys)
        res["pair"].append(dict(r0=r0, agree=P["agree"], bands={b: means_by(gr, P["per"][b]) for b, _ in BANDS}))

        # agreement with the simulator's scorer at the 0.5a band
        sc = sim.score_raw(g, side, src, L, pair=d, allowed=P["fine"])
        e = P["per"]["0.5a"]
        res["xcheck"].append(dict(r0=r0, Ef=abs(sc["Ef_lf"] - e["Vpair"].mean()), val=abs(sc["validity_loss"] - e["val"].mean()),
                                  src=abs(sc["source_loss"] - e["srcl"].mean())))
        for b, _ in BANDS:   # identities
            e = P["per"][b]
            assert (e["Vsib"] <= e["Vpair"] + 1e-12).all() and (e["Vpair"] <= e["Vpos"] + 1e-12).all()

        # predictor: regenerate the noised start from the run's seed
        x0, src2 = sim.start(L, k, A, r0, len(g), np.random.default_rng(s["seed"] + [ir]))
        assert (src2 == src).all(), "regenerated starts differ from the saved ones"
        xp, p1, p2, lam = predict(x0, r0, Y)
        pfine, pstr = sim.pair_fine(p1, p2)
        gp, sp = np.abs(xp) - A, np.sign(xp) == np.where(src >= 2, 1.0, -1.0)
        same = ~P["nsw"]
        h2 = ((p1 - p2) ** 2).sum(1)
        bp, bm = ((xp - p1) * (p2 - p1)).sum(1) / h2, ((P["x"] - p1) * (p2 - p1)).sum(1) / h2
        row = dict(r0=r0, cross=float(pstr.any(1).mean()), unchanged=float(same.mean()),
                   beta_corr=float(np.corrcoef(bp[same], bm[same])[0, 1]) if same.sum() > 10 and bp[same].std() > 0 else None, bands={})
        for b, band in BANDS:
            fp, e = flags(gp, sp, band), P["per"][b]
            inv_p, inv_m = fp["val"] | fp["srcl"], e["val"] | e["srcl"]
            Vp = fp["lf"] * (fp["inb"] & pfine & ~pstr.any(1)[:, None]).sum(1) / k
            fld = dict(inv_pred=inv_p, inv_meas=inv_m, agree=inv_p == inv_m, V_pred=Vp, V_meas=e["Vsib"])
            row["bands"][b] = means_by({n: gr[n] for n in ("all", "nosib", "sib")}, fld)
        res["pred"].append(row)

        # formula (F): starts without a sibling; a start that is not in its final pair has moved fully
        ns = gr["nosib"]
        if ns.sum() >= MIN_N:
            bb = np.where(P["has"], np.clip(np.nan_to_num(P["beta"]), 0, 1), 1.0)[ns]
            res["F"].append(dict(r0=r0, n=int(ns.sum()), h1_median=float(np.median(h1[ns])), ever=float(P["ever"][ns].mean()),
                                 ramp_end=float(P["ramp_end"][ns].mean()), switched=float(P["nsw"][ns].mean()),
                                 start_in_pair=float(P["has"][ns].mean()),
                                 meas01=float((bb >= 0.01).mean()), F01=float(F_tail(0.01, h1[ns], r0).mean()),
                                 meas10=float((bb >= 0.1).mean()), F10=float(F_tail(0.1, h1[ns], r0).mean())))

        # onset scale: starts with a sibling, by the number of target splits in which the nearest sibling differs
        acc = {}
        for lo, hi in DBINS:
            sel = gr["sib"] & (da >= lo) & (da <= hi)
            if not sel.any():
                continue
            h, bt = hs[sel], P["beta"][sel]
            win = P["sibp"][sel] & (bt >= 0.1) & (bt <= 0.9)
            Fw = np.where(r0 < h / KAP, F_tail(0.1, h, r0) - F_tail(0.9, h, r0), np.nan)
            acc[f"{lo}-{hi}"] = dict(n=int(sel.sum()), hs=float(h.sum()), win=float(win.sum()), F=float(np.nansum(Fw)),
                                     nF=int(np.isfinite(Fw).sum()),
                                     **{f"{f}_{b}": float(P["per"][b][f][sel].sum()) for b, _ in BANDS for f in ("Vsib", "btw_sib", "val")})
        res["scale"].append(dict(r0=r0, bins=acc))

        # movement, from the partner weight: exact where the start is in the final pair and the pair never changed
        cov = P["has"] & same
        beta = np.where(cov, np.clip(np.nan_to_num(P["beta"]), 0, 1), np.nan)
        kept = 2 * A * beta * (~P["sibp"])            # the largest distance a kept split has moved
        targ = 2 * a * beta * P["anyfine"]            # the largest distance a target split has moved
        dlt = 0.2 * a
        mv = dict(r0=r0, groups={})
        for name in ("nosib", "sib"):
            sel = gr[name] & cov
            if gr[name].sum() < MIN_N:
                continue
            mv["groups"][name] = dict(n=int(gr[name].sum()), covered=float(cov[gr[name]].mean()),
                                      corner=float(((targ[sel] >= dlt) & (kept[sel] <= dlt)).mean()) if sel.any() else None,
                                      moved_target=float((targ[sel] >= dlt).mean()) if sel.any() else None,
                                      resid_max=float(P["resid"][sel].max()) if sel.any() else None,
                                      resid_over_005=float((P["resid"][sel] > 0.05).mean()) if sel.any() else None)
        res["move"].append(mv)

        box = load_run(s, r0, "box")
        if box is not None:
            gb, sb, srcb, _ = box
            idb = order[np.searchsorted(keys[order], sim.row_keys(srcb))]
            Bx = score_box(gb, sb, srcb, keys, ckeys)
            res["box"].append(dict(r0=r0, bands={b: means_by(groups_of(st["m"][idb]), Bx[b]) for b, _ in BANDS}))
            if s["name"] in ("k16_A10_N4000_rep0", "k16_A3_N4000_rep0") and min(abs(r0 - q) for q in PICK[A]) < 1e-3:
                fb = flags(gb, sb, BANDS[1][1])
                tb = np.abs(sim.x_from_raw(gb, sb, srcb, A) - mu[srcb]).max(1)
                pts[f"{s['name']}_r{r0:.4f}"] = dict(pair_kept=kept[cov].astype(np.float32), pair_target=targ[cov].astype(np.float32),
                                                    pair_sib=gr["sib"][cov], box_target=tb[fb["lf"]].astype(np.float32))
    return res, pts


# ------------------------------------------------------------------ checks on hand-built cases
def check(say):
    ok = True

    def expect(name, got, want, tol=0.0):
        nonlocal ok
        good = bool(np.all(np.abs(np.asarray(got, float) - np.asarray(want, float)) <= tol))
        ok &= good
        say(f"   {'ok  ' if good else 'FAIL'} {name}: got {np.round(np.asarray(got, float), 4).tolist()}, want {np.asarray(want, float).tolist()}")

    A = 10.0
    mu = sim.means(A)
    dig = lambda v: np.array([[{-A - a: 0, -A + a: 1, A - a: 2, A + a: 3}[float(t)] for t in row] for row in v], np.uint8)

    def one(x, start, list_pts, pair=None):
        """Score one hand-built output x from a start, on a hand-built list, with a hand-set final pair."""
        x, src, L = np.array([x], float), dig([start]), dig(list_pts)
        g, side = np.abs(x) - A, np.sign(x) == np.where(src >= 2, 1.0, -1.0)
        if pair is None:
            return score_box(g, side, src, sim.row_keys(L), np.unique(cell_keys(L)))
        y1, y2 = np.array([pair[0]], float), np.array([pair[1]], float)
        fine, strad = sim.pair_fine(y1, y2)
        d = dict(ndiff_end=(fine | strad).sum(1), nstr_end=strad.sum(1), nswitch=np.zeros(1, int), ever_ramp=np.ones(1, bool),
                 ramp_end=np.ones(1, bool), pair_fine=np.packbits(fine, axis=1))
        return score_pair(g, side, src, d, L, mu[L], A, sim.row_keys(L), np.unique(cell_keys(L)))

    say("== check: flags on hand-built samples (A = 10, a = 1)")
    s0, lst = (11, 9, -11), [(11, 9, -11), (9, 9, -11), (-9, 9, -11), (11, 11, -9)]
    r = one((11, 9, -11), s0, lst)
    expect("copy of the start, both bands", [r[b]["copy"][0] for b, _ in BANDS], [1, 1])
    r = one((11, 9, -11), (9, 9, -11), lst)
    expect("a list point other than the start is a copy, not new", [r["0.5a"]["copy"][0], r["0.5a"]["new"][0]], [1, 0])
    r = one((11, 11, -11), s0, lst)
    expect("every value seen, combination not in the list: new", [r["0.5a"]["new"][0], r["0.5a"]["copy"][0]], [1, 0])
    r = one((10.3, 9, -11), s0, lst)
    expect("one of three in between", [r[b]["V"][0] for b, _ in BANDS], [1 / 3, 1 / 3], 1e-12)
    expect("  and neither copy nor new", [r["0.5a"]["copy"][0], r["0.5a"]["new"][0]], [0, 0])
    r = one((10.7, 9, -11), s0, lst)
    expect("0.7a from the centre: in between at 0.8a only", [r[b]["V"][0] for b, _ in BANDS], [0, 1 / 3], 1e-12)
    r = one((10.49, 9, -11), s0, lst)
    expect("0.49a: in between at 0.5a", r["0.5a"]["V"][0], 1 / 3, 1e-12)
    r = one((10.51, 9, -11), s0, lst)
    expect("0.51a: not at 0.5a", r["0.5a"]["V"][0], 0)
    r = one((7.5, 9, -11), s0, lst)
    expect("between the groups: validity loss, no V", [r[b]["val"][0] for b, _ in BANDS] + [r["0.8a"]["V"][0]], [1, 1, 0])
    r = one((8.85, 9, -11), s0, lst)
    expect("0.15a outside the group: a loss at 0.5a, inside at 0.8a", [r[b]["val"][0] for b, _ in BANDS], [1, 0])
    r = one((12.5, 9, -11), s0, lst)
    expect("overshoot is validity loss", [r[b]["val"][0] for b, _ in BANDS], [1, 1])
    r = one((-9, 9, -11), (9, 9, -11), lst)
    expect("fully in the other group: source loss, not a copy", [r["0.5a"]["srcl"][0], r["0.5a"]["val"][0], r["0.5a"]["copy"][0]], [1, 0, 0])
    r = one((11, 11, -11), (11, 9, -11), lst)
    expect("a changed fine value is never source loss", r["0.5a"]["srcl"][0], 0)
    r = one((-11, -11, 11), s0, lst)
    expect("ends in a cell with no list point", [r["0.5a"]["empty"][0]], [1])

    say("== check: the three counts of V for nearest pair")
    yo = (-9, 9, -11)                                   # a non-sibling of the start, and its nearest list point
    x = tuple(np.array(s0) * 0.95 + np.array(yo) * 0.05)
    r = one(x, s0, [s0, yo, (-11, -11, 11)], pair=(s0, yo))
    e = r["per"]["0.5a"]
    expect("lookalike (11, 9, -11) + 0.05 of a non-sibling = (10, 9, -11): by position, pair rule, sibling rule",
           [e["Vpos"][0], e["Vpair"][0], e["Vsib"][0], e["lookalike"][0]], [1 / 3, 0, 0, 1], 1e-12)
    expect("  partner weight and that the partner is not a sibling", [r["beta"][0], r["sibp"][0]], [0.05, 0], 1e-9)
    sib = (11, 11, -9)
    x = tuple(np.array(s0) * 0.6 + np.array(sib) * 0.4)
    r = one(x, s0, lst, pair=(s0, sib))
    e = r["per"]["0.5a"]
    expect("a sibling at weight 0.4: two of three in between under every count",
           [e["Vpos"][0], e["Vpair"][0], e["Vsib"][0], r["beta"][0], r["sibp"][0]], [2 / 3, 2 / 3, 2 / 3, 0.4, 1], 1e-9)
    y1, y2 = np.array([[4.0, 2.0, 4.0]]), np.array([[4.0, 4.0, -2.0]])     # A = 3: close groups
    fine, strad = sim.pair_fine(y1, y2)
    f = flags(np.abs(0.7 * y1 + 0.3 * y2) - 3.0, np.ones((1, 3), bool), BANDS[0][1])    # (4, 2.6, 2.2)
    expect("pair that also straddles a group (A = 3): position 1/3, pair rule 1/3, sibling rule 0",
           [(f["inb"]).sum() / 3, (f["inb"] & fine).sum() / 3, (f["inb"] & fine & ~strad.any(1)[:, None]).sum() / 3, f["lf"][0]],
           [1 / 3, 1 / 3, 0, 1], 1e-12)

    say("== check: list counts on a hand-built list")
    L = dig([(11, 9, -11), (11, 11, -9), (9, 11, -9), (-9, 9, -11), (-11, -11, 11)])
    st = list_stats(L, A)
    expect("m", st["m"], [3, 3, 3, 1, 1])
    expect("half-distance to the nearest sibling", st["hs"][:3], [math.sqrt(2), 1.0, 1.0], 1e-9)
    expect("target splits in which the nearest sibling differs", st["da_s"][:3], [2, 1, 1])
    expect("fewest kept splits in which a non-sibling differs", st["dA_min"], [1, 1, 1, 1, 2])
    expect("half-distance to the nearest non-sibling", st["hc"][[0, 3]], [10.0, math.sqrt(332) / 2], 1e-9)
    expect("rho (target share over kept share, non-siblings)", st["rho"][[0, 2]], [2 / 3, 3.0], 1e-9)

    say("== check: the predictor against the simulator's own integration (two-point list, the pair cannot change)")
    k = 8
    Lp = np.array([[3] * 8, [2, 2, 2, 2, 3, 3, 3, 3]], np.uint8)          # siblings that differ in four target splits
    Yp, r0 = mu[Lp], 1.0
    x0, src = sim.start(Lp, k, A, r0, 2000, np.random.default_rng(5))
    xp, _, _, lam = predict(x0, r0, Yp)
    xf, _ = sim.integrate(x0.copy(), r0, sim.PairList(Yp, KAP), 100)
    err = np.abs(xf - xp).max(1)
    expect("largest |integrated - predicted| over 2000 samples (tolerance 0.05a)", err.max(), 0.0, 0.05)
    say("== check: formula (F) against the predictor (same list, 200000 draws)")
    x0, src = sim.start(Lp, k, A, r0, 200000, np.random.default_rng(6))
    xp, p1, p2, lam = predict(x0, r0, Yp)
    y0 = mu[src]
    beta = np.where((p1 == y0).all(1), 1 - lam, lam)
    for b0 in (0.01, 0.1, 0.5):
        expect(f"P(partner weight >= {b0}) (tolerance 0.004)", (beta >= b0).mean(), float(F_tail(b0, np.array(2.0), r0)), 0.004)
    say(f"   checks {'passed' if ok else 'FAILED'}")
    return ok


# ------------------------------------------------------------------ report
def half_onset(r0s, V):
    """Peak of V, its onset, and the onset at which V first reaches half the peak (log-interpolated)."""
    V = np.asarray(V, float)
    i = int(np.argmax(V))
    if V[i] <= 0:
        return None, None, 0.0
    half = V[i] / 2
    j = next(j for j in range(i + 1) if V[j] >= half)
    rh = r0s[j] if j == 0 else float(np.exp(np.interp(half, [V[j - 1], V[j]], [math.log(r0s[j - 1]), math.log(r0s[j])])))
    return rh, r0s[i], float(V[i])


def write_report(results, say):
    by = {r["setting"]["name"]: r for r in results}
    g2 = lambda d, *ks: (lambda v: v)(None) if d is None else (d if not ks else g2(d.get(ks[0]), *ks[1:]))
    fmt = lambda v, w=6, p=3: (f"{v:{w}.{p}f}" if v is not None else " " * (w - 1) + "-")

    say("\n== 1. Lists. share = list points with a sibling; h_s, h_c = median half-distance to the nearest sibling,")
    say("   non-sibling; dA_min = fewest kept splits in which a non-sibling differs (mean); one = list points that differ")
    say("   in exactly one kept split (mean); premise = starts without a sibling for which Corollary 1's original premise")
    say("   (every other point differs in more than a share a/A of the kept splits) holds; rho median / max")
    say("   list                  cells  share   h_s    h_c    dA_min  one    premise  rho")
    for r in results:
        l = r["list"]
        say(f"   {r['setting']['name']:<21s} {l['cells']:5d}  {l['share_sibling']:.3f} {fmt(l['hs_median'], 6, 2)} {fmt(l['hc_median'], 6, 2)}  "
            f"{l['dA_min_mean']:5.2f}  {l['n_one_mean']:6.2f}  {fmt(l['premise_original_of_nosib'], 6, 3)}  {l['rho_median']:.1f} / {l['rho_max']:.1f}")

    say("\n== 2. Nearest pair on S1's random lists, starts without and with a sibling, every onset.")
    say("   Per band: validity loss; V by sibling rule / pair rule / position; share of samples with a valid in-between")
    say("   value (sibling rule); copies. Box V at the same onset beside it (all starts).")
    for r in results:
        if r["setting"]["stage"] != "s1" or not r["pair"]:
            continue
        say(f"\n   {r['setting']['name']}: {r['list']['share_sibling']:.3f} of list points have a sibling; "
            f"recomputed final pair agrees with the record in {min(p['agree'] for p in r['pair']):.3f} of samples or more")
        box = {round(b["r0"], 4): b for b in r["box"]}
        for b, _ in BANDS:
            say(f"     band {b}")
            say("       r0      group  n      validity  V_sib   V_pair  V_pos   in-btw  lookalike copy   | box V")
            for p in r["pair"]:
                for name in ("nosib", "sib"):
                    e = g2(p, "bands", b, name)
                    if e is None:
                        continue
                    bv = g2(box.get(round(p["r0"], 4)), "bands", b, "all", "V")
                    say(f"       {p['r0']:<7.3f} {name:<6s} {e['n']:5d}  {e['val']:.3f}     {e['Vsib']:.4f}  {e['Vpair']:.4f}  {e['Vpos']:.4f}  "
                        f"{e['btw_sib']:.3f}   {e['lookalike']:.3f}     {e['copy']:.3f}  | {fmt(bv, 5, 3)}")

    say("\n== 2b. Thin and well-populated groups: outcomes by m = list points in the start's cell, three onsets, band 0.5a")
    say("   (0.8a in the summary file). empty = ends in a cell with no list point.")
    for r in results:
        if r["setting"]["stage"] != "s1" or not r["pair"] or r["list"]["share_sibling"] < 0.02:
            continue
        say(f"\n   {r['setting']['name']}")
        say("       r0      m      n      copy   in-btw  V_sib   validity source  lookalike empty  | box: V      empty")
        box = {round(b["r0"], 4): b for b in r["box"]}
        for p in r["pair"]:
            if min(abs(p["r0"] - q) for q in PICK[r["setting"]["A"]]) > 1e-3:
                continue
            for lab, _, _ in MBINS:
                e = g2(p, "bands", "0.5a", "m" + lab)
                if e is None:
                    continue
                bx = g2(box.get(round(p["r0"], 4)), "bands", "0.5a", "m" + lab)
                say(f"       {p['r0']:<7.3f} {lab:<6s} {e['n']:5d}  {e['copy']:.3f}  {e['btw_sib']:.3f}   {e['Vsib']:.4f}  {e['val']:.3f}    {e['srcl']:.3f}   "
                    f"{e['lookalike']:.3f}     {e['empty']:.4f} | {fmt(g2(bx, 'V'), 9, 4)}  {fmt(g2(bx, 'empty'), 6, 4)}")

    say("\n== 3. S1c: lists whose points have siblings by design (k = 16, N = 4000). Every onset, both bands.")
    say("   pc = points per cell. V is by the sibling rule. S1's random list is the thin end (pc about 1).")
    stop = []
    for A in sim.S1_AS:
        for G in sim.S1C_GS + ("S1",):
            r = by.get(sim.s1c_name(sim.S1C_K, A, sim.S1C_N, G) if G != "S1" else sim.setting_name(sim.S1C_K, A, sim.S1C_N, 0))
            if r is None or not r["pair"]:
                continue
            pc = "about 1" if G == "S1" else f"{sim.S1C_N // G}"
            say(f"\n   A = {A:g}, {'S1 random list' if G == 'S1' else f'G = {G}'} (pc {pc}; nearest sibling at half-distance {fmt(r['list']['hs_median'], 4, 2)}, "
                f"nearest non-sibling {fmt(r['list']['hc_median'], 4, 2)})")
            say("       r0      | 0.5a: validity source  V       in-btw copy  | 0.8a: validity V       in-btw | box 0.5a: validity source V      | box 0.8a V")
            box = {round(b["r0"], 4): b for b in r["box"]}
            for p in r["pair"]:
                e5, e8 = p["bands"]["0.5a"]["all"], p["bands"]["0.8a"]["all"]
                b5, b8 = g2(box.get(round(p["r0"], 4)), "bands", "0.5a", "all"), g2(box.get(round(p["r0"], 4)), "bands", "0.8a", "all")
                say(f"       {p['r0']:<7.3f} |       {e5['val']:.3f}    {e5['srcl']:.3f}   {e5['Vsib']:.4f}  {e5['btw_sib']:.3f}  {e5['copy']:.3f} |       "
                    f"{e8['val']:.3f}    {e8['Vsib']:.4f}  {e8['btw_sib']:.3f}  |           {fmt(g2(b5, 'val'), 5)}    {fmt(g2(b5, 'srcl'), 5)}  {fmt(g2(b5, 'V'), 6, 4)} | {fmt(g2(b8, 'V'), 6, 4)}")
            r0s = [p["r0"] for p in r["pair"]]
            for b, _ in BANDS:
                V = [p["bands"][b]["all"]["Vsib"] for p in r["pair"]]
                rh, rp, vp = half_onset(r0s, V)
                i = int(np.argmax(V))
                last = lambda rows, key: max([q["r0"] for q in rows if q["bands"][b]["all"]["val"] <= 0.05 and q["bands"][b]["all"]["srcl"] <= 0.05] or [0.0])
                say(f"       band {b}: peak V {vp:.4f} at r0 = {fmt(rp, 5, 2)}, validity loss there {r['pair'][i]['bands'][b]['all']['val']:.3f}; half the peak at "
                    f"r0 = {fmt(rh, 5, 2)}; largest grid onset with both losses <= 0.05: nearest pair {last(r['pair'], 0):.2f}, box {last(r['box'], 0):.2f}")
                if A == 10.0 and G in (4, 64) and b == "0.8a":
                    stop.append((G, vp, r["pair"][i]["bands"][b]["all"]["val"]))
    say("\n   Stop rule (Section 7): at A = 10, with 62 or 1000 points per cell, validity loss <= 0.05 at the peak and peak V >= 0.05 (0.8a band)")
    for G, vp, vl in stop:
        say(f"       G = {G} (pc {sim.S1C_N // G}): peak V {vp:.3f}, validity loss {vl:.3f}: {'passes' if vp >= 0.05 and vl <= 0.05 else 'STOP'}")

    say("\n== 4. The predictor: the nearest pair at the noised start, held fixed. Invalid = validity or source loss.")
    say("   cross = share of onset pairs that cross groups; agree = per-sample agreement on invalid; V by the sibling rule.")
    for r in results:
        if not r["pred"]:
            continue
        say(f"\n   {r['setting']['name']}")
        say("       r0      cross   unchanged beta corr | 0.5a: invalid pred  meas   agree  V pred  meas   | 0.8a: invalid pred  meas   V pred  meas")
        for p in r["pred"]:
            e5, e8 = p["bands"]["0.5a"]["all"], p["bands"]["0.8a"]["all"]
            say(f"       {p['r0']:<7.3f} {p['cross']:.3f}   {p['unchanged']:.3f}     {fmt(p['beta_corr'], 6, 4)}   |               {e5['inv_pred']:.3f} {e5['inv_meas']:.3f}  {e5['agree']:.3f}  "
                f"{e5['V_pred']:.4f} {e5['V_meas']:.4f} |               {e8['inv_pred']:.3f} {e8['inv_meas']:.3f}  {e8['V_pred']:.4f} {e8['V_meas']:.4f}")
        d = [abs(p["bands"]["0.5a"]["all"]["inv_pred"] - p["bands"]["0.5a"]["all"]["inv_meas"]) for p in r["pred"]]
        say(f"       largest |predicted - measured| invalid share (0.5a): {max(d):.3f}; median {float(np.median(d)):.3f}")

    say("\n== 5. Formula (F) for starts without a sibling: P(partner weight >= b), measured against (F) with h = the start's")
    say(f"   nearest-neighbour half-distance. (F) cannot exceed Phi(-kappa) = {float(ndtr(-KAP)):.3f}.")
    for r in results:
        if not r["F"]:
            continue
        say(f"\n   {r['setting']['name']} (median h {r['F'][0]['h1_median']:.2f})")
        say("       r0      n      ever on ramp  start in final pair | b = 0.01: measured (F)    | b = 0.1: measured (F)")
        for f in r["F"]:
            say(f"       {f['r0']:<7.3f} {f['n']:5d}  {f['ever']:.3f}         {f['start_in_pair']:.3f}               |           {f['meas01']:.3f}    {f['F01']:.3f}  |          {f['meas10']:.3f}    {f['F10']:.3f}")

    say("\n== 6. Onset scale: starts with a sibling, grouped by d = target splits in which the nearest sibling differs")
    say("   (h_s = a sqrt(d)). r_half = onset at which V first reaches half its peak.")
    scale = {}
    for A in sim.S1_AS:
        pool = [by[sim.setting_name(k, A, N, rep)] for k, N, rep in POOL if sim.setting_name(k, A, N, rep) in by]
        r0s = sim.R0_GRID[A]
        say(f"\n   A = {A:g}, pooled over {len(pool)} S1 lists")
        for b, _ in BANDS:
            say(f"     band {b}")
            say("       d       h_s    n/onset  r_half  r_half/h_s  peak V  at r0   validity at peak  | share with sibling weight in [0.1, 0.9]: measured / (F), at the peak")
            for lo, hi in DBINS:
                key = f"{lo}-{hi}"
                tot = lambda f, ir: sum(g2(r["scale"][ir], "bins", key, f) or 0 for r in pool if ir < len(r["scale"]))
                n = [tot("n", ir) for ir in range(len(r0s))]
                if min(n) < MIN_N:
                    continue
                V = [tot(f"Vsib_{b}", ir) / n[ir] for ir in range(len(r0s))]
                rh, rp, vp = half_onset(r0s, V)
                i = int(np.argmax(V))
                hs = tot("hs", i) / n[i]
                nF = tot("nF", i)
                say(f"       {key:<6s}  {hs:.2f}   {int(np.mean(n)):6d}   {fmt(rh, 5, 2)}   {fmt(rh / hs if rh else None, 5, 2)}       {vp:.4f}  {fmt(rp, 5, 2)}   "
                    f"{tot(f'val_{b}', i) / n[i]:.3f}             | {tot('win', i) / n[i]:.3f} / {fmt(tot('F', i) / nF if nF > 0.5 * n[i] else None, 5, 3)}")
                scale[f"A{A:g}_{b}_{key}"] = dict(hs=hs, r_half=rh, peak=vp, r_peak=rp, V=V, n=n)
    say("\n   S1c lists (every start has a sibling), band 0.5a / 0.8a")
    say("       list                  h_s (median)  r_half        r_half/h_s    peak V          at r0")
    for r in results:
        if r["setting"]["stage"] != "s1c" or not r["pair"]:
            continue
        r0s, o = [p["r0"] for p in r["pair"]], []
        for b, _ in BANDS:
            o.append(half_onset(r0s, [p["bands"][b]["all"]["Vsib"] for p in r["pair"]]))
        hs = r["list"]["hs_median"]
        say(f"       {r['setting']['name']:<21s} {hs:.2f}          {o[0][0]:.2f} / {o[1][0]:.2f}   {o[0][0] / hs:.2f} / {o[1][0] / hs:.2f}   "
            f"{o[0][2]:.4f} / {o[1][2]:.4f} {o[0][1]:.2f} / {o[1][1]:.2f}")

    say("\n== 7. Movement, from the partner weight (exact where the start is in the final pair and the pair never changed).")
    say("   covered = share of samples where that holds; corner = of those, a target split moved by 0.2a or more while no")
    say("   kept split moved by more than 0.2a; line = largest distance of an output from its pair's line (check C3).")
    for r in results:
        if not r["move"] or r["setting"]["name"] not in ("k16_A10_N4000_rep0", "k16_A3_N4000_rep0", "k8_A10_N250_rep0", "k64_A10_N4000_rep0",
                                                         "k16_A10_N4000_G64", "k16_A10_N4000_G1000"):
            continue
        say(f"\n   {r['setting']['name']}")
        say("       r0      | no sibling: covered  corner  target moved  line   | sibling: covered  corner  target moved  line")
        for mv in r["move"]:
            o = []
            for name in ("nosib", "sib"):
                e = mv["groups"].get(name)
                o.append("        -       -       -             -    " if e is None else
                         f"        {e['covered']:.3f}    {fmt(e['corner'], 5)}   {fmt(e['moved_target'], 5)}         {fmt(e['resid_max'], 5)}")
            say(f"       {mv['r0']:<7.3f} | {o[0]} | {o[1]}")

    say("\n== 8. Agreement with the simulator's scorer (score_raw, 0.5a band, pair rule), every nearest-pair run")
    worst = {f: max((x[f] for r in results for x in r["xcheck"]), default=0.0) for f in ("Ef", "val", "src")}
    say(f"   largest |difference|: V (pair rule) against Ef_lf {worst['Ef']:.2e}; validity loss {worst['val']:.2e}; source loss {worst['src']:.2e}")
    miss = [m for r in results for m in r["missing"]]
    say(f"   runs missing from out/raw: {len(miss)}" + ("" if not miss else ": " + "; ".join(miss[:8])))
    return dict(scale=scale, xcheck=worst, missing=miss, stop=[dict(G=G, peak_V=vp, validity=vl) for G, vp, vl in stop])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only the hand-built checks")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--only", default="", help="comma-separated setting names (default: every S1 and S1c list)")
    args = ap.parse_args()
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say("Experiment A, re-scoring report (REFRAME_3_alignment.md, Section 7, item 1). Nothing is simulated.")
    if not check(say):
        sys.exit("checks failed: no report written")
    if args.check:
        return
    todo = [s for s in settings() if not args.only or s["name"] in args.only.split(",")]
    t0 = time.time()
    if args.jobs > 1:
        with mp.Pool(args.jobs) as pool:
            done = pool.map(do_setting, todo, chunksize=1)
    else:
        done = []
        for s in todo:
            done.append(do_setting(s))
            print(f"   scored {s['name']} ({time.time() - t0:.0f} s)", file=sys.stderr, flush=True)
    results, pts = [d[0] for d in done], {}
    for d in done:
        for name, v in d[1].items():
            pts.update({f"{name}_{f}": arr for f, arr in v.items()})
    extra = write_report(results, say)
    suffix = "" if not args.only else "_partial"
    with open(os.path.join(sim.OUT, f"reframe_report{suffix}.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(sim.OUT, f"reframe_summary{suffix}.json"), "w") as f:
        json.dump(dict(bands={b: v for b, v in BANDS}, kappa=KAP, results=results, **extra), f)
    if pts and not args.only:
        np.savez_compressed(os.path.join(sim.OUT, "reframe_movement.npz"), **pts)
    print(f"done in {time.time() - t0:.0f} s", file=sys.stderr)


if __name__ == "__main__":
    main()
