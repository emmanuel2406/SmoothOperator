"""Critical windows in a depth-L tree with n children per node (joins the friends' K-level note with our window law).

Leaves y = sum_l alpha_l e_{node_l(y)} with orthonormal e per node; alpha_l = M^(L-l) (alpha_L = 1).
Two leaves whose last common ancestor is at depth d are at distance^2 2 sum_{l>d} alpha_l^2.
Forward posterior from source leaf s at noise r, exactly:  x = y_s + r z,  z.e_node iid N(0,1), so
   log w(y) - log w(y_s) = -( |y - y_s|^2 - 2 r sum_l alpha_l (u_{node_l(y)} - u_{node_l(s)}) ) / (2 r^2).
For each depth d = 1..L: the r at which the median posterior mass on s's depth-d node crosses 1/4, 1/2, 3/4.

Law (our one-level random-energy law applied per level, finer levels averaged out):
   r_d(1/2) = sqrt(2) alpha_d * c(n),  c(n) = exact one-level constant (theory_rem.py)
so consecutive levels sit a factor M apart for every n, and the commitment interval [r(3/4), r(1/4)] has a width
that depends on n only. Windows between levels exist iff r_{d}(3/4) > r_{d+1}(1/4).
n = 2 is degenerate for the median-1/2 criterion (the source's median mass is >= 1/2 at every r), so n >= 3.
"""
import json
import numpy as np
from scipy.optimize import brentq

rng = np.random.default_rng(0)
L = 3


def one_level(N, q, M_=3000):
    """exact r(q) for D = 1 with N-1 competitors (theory_rem.py), median source mass = q."""
    g0 = rng.standard_normal(M_)[:, None]; e = rng.standard_normal((M_, N - 1))
    def f(r):
        lw = -1 / (2 * r * r) - (g0 + e) / (r * np.sqrt(2))
        mass = 1 / (1 + np.exp(lw).sum(1))
        return np.median(mass) - q
    return float('inf') if f(50) >= 0 else brentq(f, 0.01, 50, xtol=1e-5)


def tree_commit(n, M, m=None):
    alpha = np.array([M ** (L - l) for l in range(1, L + 1)], float)        # alpha_1 .. alpha_L
    nleaf = n ** L
    m = m or max(60, min(1500, int(1.5e7 // nleaf)))
    leaves = np.arange(nleaf)
    node = [leaves // n ** (L - l) for l in range(1, L + 1)]                  # node id at depth l for each leaf
    s = 0                                                                     # source leaf (all symmetric)
    # depth of last common ancestor with s, then squared distance
    lca = np.zeros(nleaf, int)
    for l in range(L):
        lca += (node[l] == node[l][s]).astype(int) * (lca == l)
    d2 = np.array([2 * (alpha[k:] ** 2).sum() for k in range(L + 1)])[lca]  # lca = number of shared levels
    U = [rng.standard_normal((m, n ** l)).astype(np.float32) for l in range(1, L + 1)]
    proj = sum(alpha[l] * (U[l][:, node[l]] - U[l][:, [node[l][s]]]) for l in range(L))   # m x nleaf
    def masses(r):
        lw = -(d2[None] - 2 * r * proj) / (2 * r * r)
        lw = lw - lw.max(1, keepdims=True); P = np.exp(lw); P /= P.sum(1, keepdims=True)
        return [np.median(P[:, node[l] == node[l][s]].sum(1)) for l in range(L)]
    out = {}
    for l in range(L):
        for q in (0.25, 0.5, 0.75):
            lo, hi = 1e-3, 50 * alpha[0]
            if masses(hi)[l] >= q: out[(l + 1, q)] = float("inf"); continue
            out[(l + 1, q)] = brentq(lambda r: masses(r)[l] - q, lo, hi, xtol=1e-4 * alpha[l])
    return alpha, out


res = []
cache = {}
for n in [3, 10, 50]:
    c = {q: one_level(n, q) for q in (0.25, 0.5, 0.75)}; cache[n] = c
    print(f"n={n}: one-level constants c(1/4) {c[0.25]:.4f} c(1/2) {c[0.5]:.4f} c(3/4) {c[0.75]:.4f}", flush=True)
    for M in [1.5, 2.0, 3.0, 5.0]:
        alpha, out = tree_commit(n, M)
        row = dict(n=n, M=M, levels=[])
        for d in range(1, L + 1):
            lv = dict(depth=d, r25=out[(d, .25)], r50=out[(d, .5)], r75=out[(d, .75)],
                      law50=float(np.sqrt(2) * alpha[d - 1] * c[0.5]), law25=float(np.sqrt(2) * alpha[d - 1] * c[0.25]),
                      law75=float(np.sqrt(2) * alpha[d - 1] * c[0.75]))
            row["levels"].append(lv)
        # window between depth d and d+1: interval where depth d is >= 3/4 committed and depth d+1 <= 1/4 committed
        row["windows"] = [dict(between=(d, d + 1), lo=row["levels"][d]["r25"], hi=row["levels"][d - 1]["r75"],
                               exists=bool(row["levels"][d - 1]["r75"] > row["levels"][d]["r25"]),
                               ratio=float(row["levels"][d - 1]["r75"] / row["levels"][d]["r25"])) for d in range(1, L)]
        res.append(row)
        print(f"  M={M}: " + " | ".join(f"d{lv['depth']}: r50 {lv['r50']:.3f} (law {lv['law50']:.3f}) [{lv['r75']:.3f},{lv['r25']:.3f}]"
                                         for lv in row["levels"]) +
              " || windows " + " ".join(f"{w['between']}: {'yes' if w['exists'] else 'no'} x{w['ratio']:.2f}" for w in row["windows"]), flush=True)
json.dump(dict(L=L, constants={str(k): v for k, v in cache.items()}, results=res), open("out/theory_tree.json", "w"), indent=1)
print("DONE", flush=True)
