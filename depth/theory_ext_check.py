"""Numerical checks for THEORY_extension.md.

Part order.  Theorem 1 (smoothing order). The box average of an odd function that is concave on [0, inf) is at most its
             value there and falls with the width; the flows are then ordered pathwise. Checked on grids and on random
             width schedules for one split {-1, 1}; plus the one-parent bridge mass across onsets and widths.
Part limit.  Theorem 2 (binary shift). In the scale-separation limit the staged sampler of the report acts on node
             quantiles through one map S_c. Computes the limit path probability P_n(c), the fixed point w* of S_c and
             the per-level factor |S_c'(w*)|, next to the finite-m runs of team_theory_check.py.
Part sandwich. Theorem 3 (expansion sandwich). Bridge mass between two Gaussian masses set by the integrated slope of
             the field, for the one-split box sampler.

Usage: python theory_ext_check.py [order|limit|sandwich|all]
"""
import json, math, os, sys
import numpy as np
from scipy.special import ndtr
from team_theory_check import GMM, run, DU

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out", "theory_ext_check.json")
AL, BE, BG = 0.30, 0.95, 0.97          # anchors of the report, Section 8.1
RHO = 0.01                             # terminal sd over H_{K-1}, as in team_theory_check part 2


def box_avg_tanh(x, h):
    """(1/2h) int_{x-h}^{x+h} tanh = [log cosh(x+h) - log cosh(x-h)] / 2h, stable."""
    lc = lambda t: np.abs(t) + np.log1p(np.exp(-2 * np.abs(t))) - math.log(2)
    return (lc(x + h) - lc(x - h)) / (2 * h)


# ---------------------------------------------------------------- Theorem 1
def part_order(seed=0):
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 12, 2401); out = {}
    # Lemma 1: avg_[x-h,x+h] tanh <= tanh(x) on x >= 0, and nonincreasing in h
    hs = np.concatenate([[1e-4], np.geomspace(1e-3, 20, 300)])
    A = np.array([box_avg_tanh(x, h) for h in hs])
    out["lemma_max_excess"] = float((A - np.tanh(x)[None, :]).max())
    out["lemma_max_increase_in_h"] = float(np.diff(A, axis=0).max())
    # Theorem 1: pathwise order of |X| for random width schedules h1 <= h2 (piecewise constant in ln v)
    g = GMM([-1.0, 1.0]); worst = -np.inf; n_pairs = 0
    for trial in range(40):
        V0, V1 = 10 ** rng.uniform(0, 2.5), 10 ** rng.uniform(-4, -1)
        knots = np.sort(rng.uniform(math.log(V1), math.log(V0), 5))
        w1 = rng.uniform(0, 1.5, 6); w2 = w1 + rng.uniform(0, 1.5, 6)
        hf = lambda w: (lambda v: float(w[np.searchsorted(knots, math.log(v))]))
        x0 = rng.normal(0, math.sqrt(V0) + 1, 400)
        e1 = run(g, x0, [(V0, V1, hf(w1))])[0][-1]; e2 = run(g, x0, [(V0, V1, hf(w2))])[0][-1]
        worst = max(worst, float((np.abs(e2) - np.abs(e1)).max())); n_pairs += len(x0)
        assert np.all(np.sign(e1) == np.sign(e2)) or np.all(np.abs(x0[np.sign(e1) != np.sign(e2)]) < 1e-12)
    out["pathwise_pairs"] = n_pairs; out["pathwise_max_violation"] = worst
    # Corollary: one-parent bridge mass is nondecreasing in onset c and nonincreasing in lam (H = 1, rho = 1e-3)
    rows = []
    for lam in (0.0, 0.25, 0.5):
        for c in (0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 1.9):
            if lam * c >= 1:
                continue
            hfun = lambda v, lam=lam: max(1.0 - lam * math.sqrt(v), 0.0)
            # source-averaged onset law: 1/2 N(-1, c^2) + 1/2 N(1, c^2); terminal |X| <= beta is an interval (-q, q)
            res = {"lam": lam, "c": c}
            for beta in (0.5, 0.95):
                lo, hi = 0.0, 1.0 + 12 * c
                for _ in range(50):
                    mid = (lo + hi) / 2
                    e = run(g, np.array([mid]), [(c * c, 1e-6, hfun)])[0][-1][0]
                    lo, hi = (mid, hi) if e <= beta else (lo, mid)
                q = (lo + hi) / 2
                res[f"bridge_{beta}"] = float(ndtr((q - 1) / c) - ndtr((-q - 1) / c))
                res[f"q_{beta}"] = q
            rows.append(res)
    out["one_parent"] = rows
    viol = 0
    for lam in (0.0, 0.25, 0.5):
        for beta in (0.5, 0.95):
            v = [r[f"bridge_{beta}"] for r in rows if r["lam"] == lam]
            viol += int(np.any(np.diff(v) < -1e-9))
    out["one_parent_onset_violations"] = viol
    return out


# ---------------------------------------------------------------- Theorem 2
class Limit:
    """Node in units of its radius: children at -1, +1. Start law G = 1/2 N(+-1, c^2); checkpoint law F = 1/2 N(+-1, 1)."""
    def __init__(self, c, h=1.0, du=DU):
        self.c, self.h, self.du = c, h, du
        self.g = GMM([-1.0, 1.0])

    def B(self, x):
        return run(self.g, x, [(self.c ** 2, 1.0, lambda v: self.h)], self.du)[0][-1]

    def G(self, x):
        return self.g.cdf(x, self.c ** 2)

    def F(self, y):
        return self.g.cdf(y, 1.0)

    def Ginv(self, u):
        u = np.clip(u, 1e-300, 1 - 1e-16)
        lo = np.full_like(u, -1 - 40 * self.c); hi = np.full_like(u, 1 + 40 * self.c)
        for _ in range(120):
            mid = (lo + hi) / 2; left = self.G(mid) < u
            lo = np.where(left, mid, lo); hi = np.where(left, hi, mid)
        return (lo + hi) / 2

    def constraints(self, x0, n):
        """Increasing functions of the start point whose signs decide the alternating path of n levels (s_0 = +1),
        with the final continuation kept in [-BG, BG]. Each entry: value that must be >= 0."""
        vals = []; x = x0; s = 1
        for k in range(n):
            y = self.B(x)
            lo_, hi_ = (AL, BE) if s > 0 else (-BE, -AL)
            vals += [y - lo_, hi_ - y]                       # y - lo increasing; hi - y decreasing (sign handled below)
            if k < n - 1:
                u = 2 * self.F(y) - 1 if s > 0 else 2 * self.F(y)
                x = self.Ginv(u); s = -s
        ends, mins, maxs = run(self.g, y, [(1.0, RHO ** 2, lambda v: self.h)], self.du)
        vals += [mins[0] + BG, BG - maxs[0]]
        return vals

    def path(self, n, lo0=None, hi0=None, nbis=50):
        lo0 = -1 - 12 * self.c if lo0 is None else lo0; hi0 = 1 + 12 * self.c if hi0 is None else hi0
        k = 2 * n + 2
        inc = np.array([j % 2 == 0 for j in range(k)])       # even entries increase in x0, odd entries decrease
        lo = np.full(k, lo0); hi = np.full(k, hi0)
        vlo = np.array([v[j] for j, v in enumerate(self._vals_each(lo, n))])
        vhi = np.array([v[j] for j, v in enumerate(self._vals_each(hi, n))])
        for _ in range(nbis):
            mid = (lo + hi) / 2
            vm = np.array([v[j] for j, v in enumerate(self._vals_each(mid, n))])
            go_left = np.where(inc, vm >= 0, vm < 0)        # root left of mid
            hi = np.where(go_left, mid, hi); lo = np.where(go_left, lo, mid)
        root = (lo + hi) / 2
        L, R = lo0, hi0
        for j in range(k):
            if inc[j]:
                r = lo0 if vlo[j] >= 0 else (hi0 if vhi[j] < 0 else root[j]); L = max(L, r)
            else:
                r = hi0 if vhi[j] >= 0 else (lo0 if vlo[j] < 0 else root[j]); R = min(R, r)
        return (L, R, float(self.G(np.array([R]))[0] - self.G(np.array([L]))[0])) if R > L else (L, R, 0.0)

    def _vals_each(self, xs, n):
        """xs[j] is the trial start point for constraint j; returns per-j list of all constraint values."""
        vals = self.constraints(np.asarray(xs, float), n)
        return [np.array([vv[j] for vv in vals]) for j in range(len(xs))]

    def S(self, w):
        """Reflected one-level map on start quantiles of the alternating path."""
        return 2 * (1 - self.F(self.B(self.Ginv(w))))


def part_limit(cs=(1.5, 2, 3, 5, 10, 30, 100), nmax=8):
    out = []
    for c in cs:
        L = Limit(c)
        Pn = [L.path(n)[2] for n in range(1, nmax + 1)]
        # fixed point of S in the target J = G(B^-1([AL, BE])), by bisection on S(w) - w (S decreasing)
        lo, hi = 0.5, 1 - 1e-12
        for _ in range(60):
            mid = (lo + hi) / 2
            if L.S(np.array([mid]))[0] - mid > 0:
                lo = mid
            else:
                hi = mid
        w = (lo + hi) / 2; e = 1e-6
        slope = float((L.S(np.array([w + e]))[0] - L.S(np.array([w - e]))[0]) / (2 * e))
        x = L.Ginv(np.array([w]))[0]; y = L.B(np.array([x]))[0]
        dB = float((L.B(np.array([x + 1e-5]))[0] - L.B(np.array([x - 1e-5]))[0]) / 2e-5)
        f = lambda t, v: 0.5 * (np.exp(-(t - 1) ** 2 / (2 * v)) + np.exp(-(t + 1) ** 2 / (2 * v))) / math.sqrt(2 * math.pi * v)
        distortion = float(f(y, 1.0) * dB / f(x, c * c))
        row = {"c": c, "P": Pn, "ratios": [Pn[i] / Pn[i + 1] for i in range(nmax - 1)], "w_star": w,
               "x_star": float(x), "y_star": float(y), "Lambda_star": abs(slope), "distortion": distortion,
               "gain_B": dB}
        out.append(row)
        print(f"c {c:6.1f} | P_1..4 {np.round(Pn[:4], 5)} | ratio n=2/3 {row['ratios'][1]:.4f} n=7/8 {row['ratios'][-1]:.4f}"
              f" | w* {w:.4f} y* {y:.4f} |S'| {abs(slope):.4f} distortion {distortion:.4f}", flush=True)
    return out


# ---------------------------------------------------------------- Theorem 3
def part_sandwich(rho=1e-3):
    """One split {-1, 1}, box h(v) = 1 - lam sqrt(v). Slope bounds of the radial field on |z| <= b:
    L_v = sup slope = d/dz S^h at 0, ell_v = S^h(b) / b (the field over z is concave on z >= 0)."""
    g = GMM([-1.0, 1.0]); rows = []
    for lam in (0.0, 0.5):
        for c in (0.25, 0.5, 0.7, 1.0, 1.4, 1.9):
            if lam * c >= 1:
                continue
            for beta in (0.5, 0.95):
                hfun = lambda v, lam=lam: max(1.0 - lam * math.sqrt(v), 1e-12)
                us = np.linspace(math.log(c * c), math.log(rho * rho), 4001)
                vs = np.exp(us)
                Lv = np.array([(math.tanh(hfun(v) / v) / hfun(v) - 1) / v for v in vs])          # slope at 0
                # Gamma = int (slope) dv over [rho^2, c^2]; integrate in u = ln v: dv = v du
                GL = float(np.trapz(Lv * vs, -us))

                def gam(R):
                    ell = np.array([g.vscore(np.array([R]), v, hfun(v))[0] / v / R for v in vs])   # min slope on |z| <= R
                    return float(np.trapz(ell * vs, -us)), float(np.trapz(np.maximum(-ell, 0) * vs, -us)), float(ell.min())
                R = beta
                for _ in range(60):                    # smallest R with beta * exp(int (ell_R)_- / 2) <= R
                    Gl, Gneg, ellmin = gam(R); Rn = beta * math.exp(Gneg / 2)
                    if Rn <= R * (1 + 1e-9):
                        break
                    R = Rn
                Gl, Gneg, ellmin = gam(R)
                ok = beta * math.exp(Gneg / 2) <= R * (1 + 1e-9)
                lower_r = beta * math.exp(-GL / 2); upper_r = beta * math.exp(-Gl / 2) if ok else None
                mass = lambda q: float(ndtr((q - 1) / c) - ndtr((-q - 1) / c))
                lo_, hi_ = 0.0, 1 + 12 * c
                for _ in range(50):
                    mid = (lo_ + hi_) / 2
                    e = run(g, np.array([mid]), [(c * c, rho * rho, hfun)])[0][-1][0]
                    lo_, hi_ = (mid, hi_) if e <= beta else (lo_, mid)
                q = (lo_ + hi_) / 2
                rows.append({"lam": lam, "c": c, "beta": beta, "Gamma_L": GL, "Gamma_ell": Gl,
                             "lower": mass(lower_r), "exact": mass(q), "upper": (mass(upper_r) if upper_r else None), "R": R,
                             "ell_min": ellmin})
                r = rows[-1]
                print(f"lam {lam} c {c} beta {beta} | Gamma_L {GL:.3f} Gamma_ell {Gl:.3f} | lower {r['lower']:.4f} exact {r['exact']:.4f}"
                      f" upper {r['upper'] if r['upper'] is None else round(r['upper'], 4)}", flush=True)
    return rows


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    parts = {"order": part_order, "limit": part_limit, "sandwich": part_sandwich}
    for name, fn in parts.items():
        if which in (name, "all"):
            res = fn()
            cur = json.load(open(OUT)) if os.path.exists(OUT) else {}
            cur[name] = res
            json.dump(cur, open(OUT, "w"), indent=1)
            if name == "order":
                print({k: v for k, v in res.items() if k != "one_parent"})
