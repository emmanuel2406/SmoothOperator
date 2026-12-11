"""PLAN.md A1, A2, A3, A5: the proposal's four-point toy with the switched sampler, and the T1 closed forms.

Data D = {-A-a, -A+a, A-a, A+a}, a = 1, A/a in {3, 5, 10, 25, 50}. VE noise x_r = y + r z, PF-ODE dx/dr = -r s(x, r).
Switched sampler: exact empirical score above the onset r0, the smoother below. The exact prefix carries the prior to
the exact noised marginal, so the onset state is drawn directly as (uniform training point) + r0 z, as in the proposal.

Smoothers below the onset (kappa in {0.25, 0.5, 1, 2}):
  exact      no smoothing (baseline)
  spl_blind  Chen's S-PL on every gap between adjacent points, the central gap included; a gap is smoothed only once
             it is resolved (kappa r < half-gap), exact score before that
  spl_aware  the same on the two within-pair gaps only; exact score in the central gap
  spl_nn2    the team's rule (esf.spl_denoise) in 1D: the gap is the one between the two nearest training points
  box        the proposal's box smoother, width a - kappa r (exact score while that is <= 0)
Onsets: 40 log-spaced values from 0.05 a to 3 A, plus 10 A ('smoothing throughout').

Metrics (proposal 4.1), at copy tolerances 0.05, 0.1, 0.2:
  I  strictly inside the pair, farther than the tolerance from both points
  M  within the tolerance of a point of the pair
  L  past the pair's inner point by more than the tolerance (central gap or the other pair)
each against the starting pair ('start', the proposal's wording) and against the pair of the exact completion of the
same onset state ('pair', the team's FashionMNIST protocol; in 1D that pair is sign(x_r0)).
Also Lrel (past the inner point by more than 0.05 (A - a): same copy ratio 0.025 as the pair tolerance) and
Ideep (relative depth >= 0.25 of the pair gap).

T1 closed form ('fate at onset'): under S-PL a resolved gap maps z -> h clip(z / (h - kappa r0), -1, 1) and everything
else copies, so the output is a function of the onset state. Predictions apply that map to a quantile grid of the
onset marginal (no ODE) and are scored with the same metric code.
"""
import json, math, os, sys, time, warnings
import numpy as np
from multiprocessing import Pool
from scipy.special import ndtr, ndtri

a = 1.0
RATIOS = [3, 5, 10, 25, 50]
KAPPAS = [0.25, 0.5, 1.0, 2.0]
KINDS = ["exact", "spl_blind", "spl_aware", "spl_nn2", "box"]
N_ONSET, N, STEPS, SMIN, MQ = 40, 8000, 400, 1e-3, 4000
TOLS = [0.05, 0.1, 0.2]
HERE = os.path.dirname(os.path.abspath(__file__))


def exact_score(x, s, y):
    lw = -(x[..., None] - y) ** 2 / (2 * s[..., None] ** 2)
    lw -= lw.max(-1, keepdims=True); P = np.exp(lw); P /= P.sum(-1, keepdims=True)
    return (P @ y - x) / s ** 2


def make_score(kind, y, kappa, A):
    H = A - a
    if kind == "exact":
        return lambda x, s: exact_score(x, s, y)
    if kind in ("spl_blind", "spl_aware"):
        gaps = [(-A, a), (A, a)] + ([(0.0, H)] if kind == "spl_blind" else [])
        def score(x, s):
            out = exact_score(x, s, y); d = kappa * s
            for m, h in gaps:
                z = x - m; ing = (np.abs(z) < h) & (d < h)
                ramp = z * kappa / (np.maximum(h - d, 1e-12) * s)
                core = -(z - h * np.sign(z)) / s ** 2
                out = np.where(ing, np.where(np.abs(z) < h - d, ramp, core), out)
            return out
        return score
    if kind == "spl_nn2":
        def score(x, s):
            dist = np.abs(x[..., None] - y); i1 = dist.argmin(-1)
            np.put_along_axis(dist, i1[..., None], np.inf, -1); i2 = dist.argmin(-1)
            y1, y2 = y[i1], y[i2]; m, e = (y1 + y2) / 2, (y1 - y2) / 2; h = np.abs(e)
            delta = kappa * s / h
            lam = (1 + np.clip((x - m) * e / h ** 2 / np.maximum(1 - delta, 1e-6), -1, 1)) / 2
            return np.where(delta >= 1, exact_score(x, s, y), (lam * y1 + (1 - lam) * y2 - x) / s ** 2)
        return score
    if kind == "box":
        def lp(x, s):
            lw = -(x[..., None] - y) ** 2 / (2 * s[..., None] ** 2); mx = lw.max(-1)
            return mx + np.log(np.exp(lw - mx[..., None]).sum(-1))
        def score(x, s):
            h = a - kappa * s; ok = h > 1e-6; hh = np.where(ok, h, 1.0)
            return np.where(ok, (lp(x + hh, s) - lp(x - hh, s)) / (2 * hh), exact_score(x, s, y))
        return score
    raise ValueError(kind)


def integrate(score, x, r0s, steps=STEPS):
    sg = np.exp(np.linspace(np.log(r0s), math.log(SMIN), steps + 1))            # [steps + 1, R]
    f = lambda x, s: -s * score(x, s)
    for i in range(steps):
        s, s2 = sg[i][:, None], sg[i + 1][:, None]
        k1 = f(x, s); xe = x + (s2 - s) * k1; x = x + (s2 - s) * 0.5 * (k1 + f(xe, s2))
    return x


def fate(kind, x, r0, A, kappa):
    """T1: output as a function of the onset state x (r0 is [R, 1]). NaN where no closed form is claimed."""
    H = A - a; sg, ax = np.sign(x), np.abs(x); zf = ax - A
    copy_pair = A + a * np.sign(zf)                                               # nearer point of the pair on this side
    fine = np.where(kappa * r0 < a, A + a * np.clip(zf / np.maximum(a - kappa * r0, 1e-12), -1, 1), copy_pair)
    if kind == "exact":
        return sg * copy_pair
    inner = np.full_like(x, A - a)
    if kind == "spl_aware":
        cen = inner
    elif kind == "spl_blind":
        cen = np.where(kappa * r0 < H, H * np.clip(ax / np.maximum(H - kappa * r0, 1e-12), -1, 1), inner)
    elif kind == "spl_nn2":
        cen = np.where(ax < a * (1 - kappa * r0 / H), ax * H / np.maximum(H - kappa * r0, 1e-12), inner)
    else:
        raise ValueError(kind)
    out = np.where(ax < H, cen, np.where(ax <= A + a, fine, A + a))
    return sg * out


def metrics(xo, cs, cr, A):
    """xo [R, n] outputs, cs [n] centre of the starting pair, cr [R, n] centre of the exact completion's pair"""
    H = A - a; out = {}
    for nm, c in (("start", np.broadcast_to(cs, xo.shape)), ("pair", cr)):
        z = (xo - c) * np.sign(c)                                                  # > 0 away from the other pair
        for tol in TOLS:
            out[f"I_{nm}_{tol}"] = (np.abs(z) < a - tol).mean(1)
            out[f"M_{nm}_{tol}"] = (np.abs(np.abs(z) - a) <= tol).mean(1)
            out[f"L_{nm}_{tol}"] = (z < -(a + tol)).mean(1)
        out[f"Lrel_{nm}"] = (z < -(a + 0.05 * H)).mean(1)
        out[f"Ideep_{nm}"] = (np.abs(z) < 0.5 * a).mean(1)
    z = (xo - cr) * np.sign(cr)
    depth = np.where(np.abs(z) < a - TOLS[0], (a - np.abs(z)) / (2 * a), np.nan)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out["depth_med"] = np.nanmedian(depth, 1); out["depth_q10"] = np.nanquantile(depth, 0.1, 1)
        out["depth_q90"] = np.nanquantile(depth, 0.9, 1)
    return out


def onset_grid(A):
    return np.concatenate([np.geomspace(0.05 * a, 3 * A, N_ONSET), [10 * A]])


def quantile_states(y, r0s):
    q = ndtri((np.arange(MQ) + 0.5) / MQ); kq = np.repeat(np.arange(4), MQ)
    return y[kq][None] + r0s[:, None] * np.tile(q, 4)[None], kq


def run_combo(arg):
    ratio, kappa, kind = arg
    A = ratio * a; y = np.array([-A - a, -A + a, A - a, A + a]); r0s = onset_grid(A)
    rng = np.random.default_rng(1000 * ratio + int(100 * kappa))
    k = np.repeat(np.arange(4), N // 4); zz = rng.standard_normal(N)
    x = y[k][None] + r0s[:, None] * zz[None]
    t0 = time.time()
    xo = integrate(make_score(kind, y, kappa, A), x.copy(), r0s)
    m = metrics(xo, np.where(k < 2, -A, A), np.sign(x) * A, A)
    res = dict(ratio=ratio, kappa=kappa, kind=kind, r0=r0s.tolist(), meas={k_: v.tolist() for k_, v in m.items()}, sec=time.time() - t0)
    if kind != "box":
        xq, kq = quantile_states(y, r0s)
        p = metrics(fate(kind, xq, r0s[:, None], A, kappa), np.where(kq < 2, -A, A), np.sign(xq) * A, A)
        if kind == "spl_nn2":                                                      # no closed form claimed for L above a / kappa
            bad = kappa * r0s >= a
            for k_ in p:
                if k_.startswith("L"): p[k_] = np.where(bad, np.nan, p[k_])
        res["pred"] = {k_: v.tolist() for k_, v in p.items()}
    return res


def run_depth(arg):
    """A2: histogram of relative depth (0 = at a point, 0.5 = midpoint) over all outputs that end inside their pair"""
    ratio, kappa, kind, r0 = arg
    A = ratio * a; y = np.array([-A - a, -A + a, A - a, A + a]); n = 40000
    rng = np.random.default_rng(7); k = np.repeat(np.arange(4), n // 4)
    x = y[k][None] + r0 * rng.standard_normal(n)[None]; r0s = np.array([r0])
    xo = integrate(make_score(kind, y, kappa, A), x.copy(), r0s)
    edges = np.linspace(0, 0.5, 21)
    def summ(xo, x):
        z = np.abs(xo - np.sign(x) * A)[0]; inside = z < a; d = (a - z[inside]) / (2 * a)
        return dict(hist=(np.histogram(d, edges)[0] / z.size).tolist(), I=float((d > 0.025).mean() * inside.mean()),
                    ge10=float((d >= 0.1).mean() * inside.mean()), ge25=float((d >= 0.25).mean() * inside.mean()),
                    med_itp=float(np.median(d[d > 0.025])) if (d > 0.025).any() else float("nan"))
    out = dict(ratio=ratio, kappa=kappa, kind=kind, r0=r0, meas=summ(xo, x))
    if kind != "box":
        xq, _ = quantile_states(y, r0s); out["pred"] = summ(fate(kind, xq, r0s[:, None], A, kappa), xq)
    return out


def windows(A):
    """forward-posterior windows, the team's definitions: mean weight of the starting point = 3/4 (fine, halfway to the chance level 1/2 of a pair),
    mean weight of the starting pair = 3/4 (class)"""
    y = np.array([-A - a, -A + a, A - a, A + a]); q = ndtri((np.arange(4000) + 0.5) / 4000)
    def curves(r):
        x = y[:, None] + r * q[None]; lw = -(x[..., None] - y) ** 2 / (2 * r * r)
        lw -= lw.max(-1, keepdims=True); P = np.exp(lw); P /= P.sum(-1, keepdims=True)
        own = np.mean([P[k, :, k].mean() for k in range(4)])
        pair = np.mean([P[k, :, (k // 2) * 2:(k // 2) * 2 + 2].sum(-1).mean() for k in range(4)])
        return own, pair
    out = {}
    for nm, j, lvl in (("fine", 0, 0.75), ("class", 1, 0.75)):
        lo, hi = 1e-3, 1e4
        for _ in range(60):
            mid = math.sqrt(lo * hi); lo, hi = (mid, hi) if curves(mid)[j] > lvl else (lo, mid)
        out[nm] = math.sqrt(lo * hi)
    return out


if __name__ == "__main__":
    t0 = time.time()
    combos = [(r, kp, kd) for r in RATIOS for kp in KAPPAS for kd in KINDS if not (kd == "exact" and kp != KAPPAS[0])]
    depth_jobs = [(r, kp, kd, r0) for r in (50,) for kp in KAPPAS for kd in ("spl_aware", "box") for r0 in (0.125, 0.25, 0.5, 1.0, 2.0)]
    with Pool(int(os.environ.get("TOY_PROCS", "4"))) as pool:
        cells = []
        for i, res in enumerate(pool.imap_unordered(run_combo, combos)):
            cells.append(res)
            print(f"[{i + 1}/{len(combos)}] A/a {res['ratio']} kappa {res['kappa']} {res['kind']} ({res['sec']:.0f}s, total {time.time() - t0:.0f}s)", flush=True)
        depth = pool.map(run_depth, depth_jobs)
    cells.sort(key=lambda c: (c["ratio"], c["kappa"], KINDS.index(c["kind"])))
    win = {r: windows(r * a) for r in RATIOS}
    json.dump(dict(a=a, tols=TOLS, cells=cells, depth=depth, windows=win), open(os.path.join(HERE, "out", "plan_toy.json"), "w"))

    print("\nWindows of the exact score (forward posterior): " + "  ".join(f"A/a {r}: fine {w['fine']:.3f} class {w['class']:.2f}" for r, w in win.items()), flush=True)

    # ---- T1 check: closed form against the ODE
    print("\nT1 closed form against the ODE, largest absolute error over all onsets (I and L against the exact completion, tolerance 0.05)")
    for kd in ("exact", "spl_blind", "spl_aware", "spl_nn2"):
        eI, eL, eD = [], [], []
        for c in cells:
            if c["kind"] != kd: continue
            m, p = c["meas"], c["pred"]
            eI.append(np.nanmax(np.abs(np.array(m["I_pair_0.05"]) - np.array(p["I_pair_0.05"]))))
            eL.append(np.nanmax(np.abs(np.array(m["L_pair_0.05"]) - np.array(p["L_pair_0.05"], dtype=float))))
            eD.append(np.nanmax(np.abs(np.array(m["Ideep_pair"]) - np.array(p["Ideep_pair"]))))
        print(f"  {kd:10s}: I {max(eI):.3f}  L {max(eL):.3f}  deep I {max(eD):.3f}   (Monte Carlo noise about {2 / math.sqrt(N):.3f})", flush=True)

    # ---- best onset per cell
    def best(c, src, Ikey="I_pair_0.05", Lkey="L_pair_0.05", eps=0.1):
        r0 = np.array(c["r0"]); I = np.array(c[src][Ikey], dtype=float); L = np.nan_to_num(np.array(c[src][Lkey], dtype=float), nan=1.0)
        ok = L <= eps
        if not ok.any() or I[ok].max() <= 0: return None
        j = int(np.argmax(np.where(ok, I, -1))); good = ok & (I >= 0.5 * I[j])
        return dict(r0=float(r0[j]), I=float(I[j]), L=float(L[j]), lo=float(r0[good].min()), hi=float(r0[good].max()))
    fmt = lambda b: "none" if b is None else f"r0 {b['r0']:.2f} I {b['I']:.3f} L {b['L']:.3f} range [{b['lo']:.2f}, {b['hi']:.2f}]"
    for Ikey, title in (("I_pair_0.05", "interpolation at tolerance 0.05"), ("Ideep_pair", "deep interpolation (depth >= 0.25 of the gap)")):
        print(f"\nBest onset: largest {title} with L <= 0.1; range = onsets with L <= 0.1 and I at least half the best")
        for c in cells:
            if c["kind"] == "exact": continue
            line = f"  A/a {c['ratio']:2d} kappa {c['kappa']:4.2f} {c['kind']:10s} measured {fmt(best(c, 'meas', Ikey))}"
            if "pred" in c: line += f" | closed form {fmt(best(c, 'pred', Ikey))}"
            print(line, flush=True)

    # ---- A5: leakage of class-blind S-PL
    print("\nA5: coarse damage at onset r0 = 0.5 a, A/a = 50 (L against the exact completion, tolerance 0.05); formula (1 - Phi(kappa + tol / r0)) / 2")
    for kp in KAPPAS:
        row = [f"kappa {kp:4.2f}: formula {(1 - ndtr(kp + 0.05 / 0.5)) / 2:.3f}"]
        for kd in ("spl_blind", "spl_aware", "spl_nn2", "box"):
            c = next(c for c in cells if c["ratio"] == 50 and c["kappa"] == kp and c["kind"] == kd)
            j = int(np.argmin(np.abs(np.log(np.array(c["r0"]) / 0.5))))
            row.append(f"{kd} L {c['meas']['L_pair_0.05'][j]:.3f} Lrel {c['meas']['Lrel_pair'][j]:.3f} I {c['meas']['I_pair_0.05'][j]:.3f} (r0 {c['r0'][j]:.2f})")
        print("  " + " | ".join(row), flush=True)

    # ---- A3: baselines
    print("\nA3 baselines at A/a = 50: no smoothing, and smoothing throughout (onset 10 A)")
    for c in cells:
        if c["ratio"] != 50: continue
        if c["kind"] == "exact":
            print(f"  exact: max I over onsets {max(c['meas']['I_pair_0.05']):.4f}, max L (against exact completion) {max(c['meas']['L_pair_0.05']):.4f}", flush=True)
        else:
            m = c["meas"]; print(f"  throughout, kappa {c['kappa']:4.2f} {c['kind']:10s}: I {m['I_pair_0.05'][-1]:.3f} M {m['M_pair_0.05'][-1]:.3f} "
                                 f"L {m['L_pair_0.05'][-1]:.3f} | best single onset I {max(m['I_pair_0.05']):.3f}", flush=True)

    # ---- A2: depth
    print("\nA2 depth of interpolants at A/a = 50 (share of all samples): I = depth > 0.025, then depth >= 0.1, >= 0.25; median depth of interpolants")
    for d in depth:
        m = d["meas"]; line = f"  {d['kind']:10s} kappa {d['kappa']:4.2f} r0 {d['r0']:5.3f}: I {m['I']:.3f} ge0.1 {m['ge10']:.3f} ge0.25 {m['ge25']:.3f} median {m['med_itp']:.3f}"
        if "pred" in d: p = d["pred"]; line += f" | closed form I {p['I']:.3f} ge0.1 {p['ge10']:.3f} ge0.25 {p['ge25']:.3f} median {p['med_itp']:.3f}"
        print(line, flush=True)
    print(f"\ntotal {time.time() - t0:.0f}s\nDONE", flush=True)
