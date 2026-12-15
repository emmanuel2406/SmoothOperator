"""Numerical test of the team theory report (theory/final_theory_report.pdf, 7 Dec 2026, on origin/main).

Sampler of the report, eq. (2): pooled box score S^h_v(x) = [log p_v(x+h) - log p_v(x-h)] / 2h, ODE dX/dv = -S/2,
v decreasing. h = 0 is the exact score. The flow is increasing in x (Lemma 3.1), so every event below is an interval
of onset points. I find its ends by bisection on the forward map and integrate the onset Gaussian over it
(Theorem 3.2). No Monte Carlo. Box legs use RK4 in ln v; exact legs use the closed form T(x) = F_b^-1(F_a(x)), eq. (8).

Part 1. Theorem 5.1, Corollary 5.2 and eq. (22) on the four-point family {+-A +- H}, H = 1, schedule h = H - lam sqrt(v),
        onset draw N(mu_i, r^2), terminal variance rho^2. This is my toy's box smoother with kappa = lam.
Part 2. Theorem 8.1 and Corollary 10.1 on the balanced sign hierarchy (29) with a_j = m^-(j-1), staged schedule of
        Section 6, anchors of Section 8.1. Certificate (33)-(38) and constants (39) are evaluated for every (c, m).

Usage: python team_theory_check.py [part1|part2|steps|all]
"""
import json, math, os, sys, time
import numpy as np
from scipy.special import ndtr, ndtri, logsumexp

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out", "team_theory_check.json")
DU = 0.04          # RK4 step in ln v (0.04, 0.02, 0.01 and 0.005 agree to 1e-9)
NBIS = 44          # bisection steps on the onset point
SQ2PI = math.sqrt(2 * math.pi)


# ---------------------------------------------------------------- the sampler
class GMM:
    def __init__(self, mu, w=None):
        self.mu = np.asarray(mu, float)
        self.lw = np.log(np.full(len(mu), 1 / len(mu)) if w is None else np.asarray(w, float))

    def logp(self, x, v):
        z = self.lw - (x[:, None] - self.mu) ** 2 / (2 * v); mx = z.max(1)
        return mx + np.log(np.exp(z - mx[:, None]).sum(1))

    def vscore(self, x, v, h):
        """v * S^h_v(x)."""
        if h <= 0:
            lp = self.lw - (x[:, None] - self.mu) ** 2 / (2 * v)
            p = np.exp(lp - lp.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
            return p @ self.mu - x
        return v * (self.logp(x + h, v) - self.logp(x - h, v)) / (2 * h)

    def cdf(self, x, v):
        return ndtr((x[:, None] - self.mu) / math.sqrt(v)) @ np.exp(self.lw)

    def exact_map(self, x, va, vb):
        """eq. (8): T_{a->b}(x) = F_b^-1(F_a(x)), by bisection."""
        F = self.cdf(x, va)
        lo = np.full_like(x, self.mu.min() - 60 * math.sqrt(max(va, vb)))
        hi = np.full_like(x, self.mu.max() + 60 * math.sqrt(max(va, vb)))
        for _ in range(200):
            mid = (lo + hi) / 2
            left = self.cdf(mid, vb) < F
            lo = np.where(left, mid, lo); hi = np.where(left, hi, mid)
        return (lo + hi) / 2


def run(g, x, stages, du=DU):
    """stages: list of (v_from, v_to, hfun or None for exact). Returns X at each stage end and the running min/max
    of X over each stage, start point included."""
    ends, mins, maxs = [], [], []
    for va, vb, hfun in stages:
        mn = x.copy(); mx = x.copy()
        if hfun is None:
            x = g.exact_map(x, va, vb)
        else:
            ua, ub = math.log(va), math.log(vb)
            n = max(1, int(math.ceil(abs(ua - ub) / du))); dt = (ub - ua) / n
            f = lambda x, u: -0.5 * g.vscore(x, math.exp(u), hfun(math.exp(u)))
            u = ua
            for _ in range(n):
                k1 = f(x, u); k2 = f(x + dt / 2 * k1, u + dt / 2); k3 = f(x + dt / 2 * k2, u + dt / 2)
                k4 = f(x + dt * k3, u + dt)
                x = x + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); u += dt
                mn = np.minimum(mn, x); mx = np.maximum(mx, x)
        mn = np.minimum(mn, x); mx = np.maximum(mx, x)
        ends.append(x.copy()); mins.append(mn); maxs.append(mx)
    return ends, mins, maxs


def event_interval(g, stages, cons, lo0, hi0, du=DU, groups=None):
    """cons: list of (kind, stage, side, y). kind 'end' uses X at the stage end, 'all' the stage's min (side 'lo')
    or max (side 'hi'). side 'lo' means X >= y, 'hi' means X <= y. Each constraint is monotone in the onset point;
    returns the interval [L, R] of onset points that satisfy all of them, clipped to [lo0, hi0]. With groups (lists of
    constraint indices) all constraints share one bisection and one interval is returned per group."""
    k = len(cons)
    lo = np.full(k, lo0); hi = np.full(k, hi0)

    def val(x):
        ends, mins, maxs = run(g, x, stages, du)
        out = np.empty(k)
        for j, (kind, st, side, y) in enumerate(cons):
            if kind == "end":
                out[j] = ends[st][j] - y
            else:
                out[j] = (mins[st][j] if side == "lo" else maxs[st][j]) - y
        return out

    vlo, vhi = val(lo), val(hi)
    for _ in range(NBIS):
        mid = (lo + hi) / 2; vm = val(mid)
        up = vm >= 0                       # g increasing: root is left of mid when g(mid) >= 0 ...
        hi = np.where(up, mid, hi); lo = np.where(up, lo, mid)
    root = (lo + hi) / 2
    lim = []
    for j, (kind, st, side, y) in enumerate(cons):
        r = root[j]
        if side == "lo":   # need g >= 0: x >= root
            r = lo0 if vlo[j] >= 0 else (hi0 if vhi[j] < 0 else r)
        else:              # need g <= 0: x <= root
            r = hi0 if vhi[j] <= 0 else (lo0 if vlo[j] > 0 else r)
        lim.append(r)
    out = []
    for grp in (groups or [range(k)]):
        L = max([lo0] + [lim[j] for j in grp if cons[j][2] == "lo"])
        R = min([hi0] + [lim[j] for j in grp if cons[j][2] == "hi"])
        out.append((L, R))
    return out if groups else out[0]


def leaf_prob(L, R, mus, r):
    if R <= L:
        return np.zeros(len(mus))
    return np.array([ndtr((R - m) / r) - ndtr((L - m) / r) for m in mus])


# ---------------------------------------------------------------- report constants
def C_of(M, c):
    """eq. (17): C = M (2 - q) / (1 - q)^2 + 1 / (1 - q). Matches the appendix's J < 1e-74 at c = 100, m = 1000."""
    q = math.exp(-4 * M * M / (c * c))
    return M * (2 - q) / (1 - q) ** 2 + 1 / (1 - q)


def J_gamma(M, c, R, kap, Gam=1.0):
    """eq. (17)."""
    D = 2 * M * (M - R - kap - 1)
    if D <= 0:
        return math.inf
    return 2 * Gam * C_of(M, c) * c * c / D * math.exp(-D / (c * c))


def pstar(M, c, beta, lam, single_parent=False):
    """Theorem 5.1 with the band collapsed to the onset c = r/H; theta in (0, 1) chosen to maximise p*."""
    if lam * c >= 1 or M <= 2 + beta:
        return 0.0, False
    E0 = 0.0 if single_parent else J_gamma(M, c, beta, 1)
    th = 1 - E0 / (beta * (1 - lam * c))
    if th <= 0:
        return 0.0, False
    th = min(th, 1 - 1e-9)
    s = min(th * beta * (1 - lam * c), (math.sqrt(1 + 4 * c * c) - 1) / 2)   # p* is largest at s(1 + s) = c^2
    return 2 * s / (c * SQ2PI) * math.exp(-(1 + s) ** 2 / (2 * c * c)), True


def eps_d(M, c, rho, delta):
    """Corollary 5.2: smallest eps_d its conditions (25) allow, Gamma = 1."""
    best = 1.0
    for td in np.linspace(0.05, 60, 4000):
        if M <= 3 + td * c:
            break
        qd = math.exp(-4 * M * M / (c * c)); Cd = C_of(M, c); Dd = 2 * M * (M - 3 - td * c)
        if 4 * Cd * math.exp(-Dd / (c * c)) >= td * c:
            continue
        Jd = 2 * Cd * c / Dd * math.exp(-Dd / (c * c))
        if rho * (td + Jd) <= delta:
            best = min(best, 2 * (1 - ndtr(td)))
    return best


def certificate(c, m, al=0.30, be=0.95, bg=0.97, T=1.20, B=1.00, N=0.15):
    """Section 8.1 conditions (33)-(38) and constants (39)."""
    Phi = ndtr; M = m - 1
    qL = lambda t: Phi(t + 1 - 2 / m) + Phi(t - 1) - 1
    qU = lambda t: Phi(t + 1) + Phi(t - 1 + 2 / m) - 1
    dF = lambda M_, c_, R: 2 * sum(Phi(-(2 * j * M_ - R - 1) / c_) for j in range(1, 200))
    DF = 2 * dF(M, 1, be) + dF(M, c, c * T)
    J = J_gamma(M, c, c * T + 1, 1); Jf = J_gamma(M, 1, bg, 1)
    checks = {
        "m>c": m > c, "bg<1-2/m": bg < 1 - 2 / m, "M>cT+3": M > c * T + 3,
        "(33)": qL(al) > Phi(-T + 1 / c) + DF, "(34)": qU(al) < Phi(-B - 1 / c) - DF,
        "(35)": qL(be) > Phi(-N + 1 / c) + DF, "(36)": qU(be) < 0.5 - DF,
        "(37)": J < min(1, B - be, al - math.exp(0.5) * N, T - be), "(38)": Jf < bg - be,
    }
    Dden = 1 + 2 * sum(math.exp(-(2 * j * M - be - 1) ** 2 / 2) for j in range(1, 50))
    Jc = min(J, 50.0)                      # only used when certified, where J < 1
    e = (T + 1 / c) ** 2 / 2 + (1 - c ** -2) / 2
    Lam = 2 * Dden * math.exp(e + Jc)
    p0 = (be - al) / SQ2PI * math.exp(-e - Jc)
    return all(checks.values()), checks, p0, Lam


# ---------------------------------------------------------------- Part 1
def part1(rho=1e-3, delta=0.05):
    H = 1.0
    out = []
    for M in (3, 5, 10, 50):
        A = M * H
        g = GMM([-A - H, -A + H, A - H, A + H])
        leaves = [A - H, A + H]
        for lam in (0.0, 0.25, 0.5):
            for c in (0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 1.9):
                if lam * c >= 1:
                    continue
                r = c * H
                stages = [(r * r, rho * rho, lambda v, lam=lam: H - lam * math.sqrt(v))]
                lo0, hi0 = A - H - 12 * r, A + H + 12 * r
                row = {"M": M, "lam": lam, "c": c}
                cons = []
                for beta in (0.5, 0.95):
                    Bl, Bh = A - beta * H, A + beta * H
                    cons += [("all", 0, "lo", Bl), ("all", 0, "hi", Bh), ("end", 0, "lo", Bl), ("end", 0, "hi", Bh)]
                cons += [("end", 0, "lo", A - H - delta), ("end", 0, "hi", A + H + delta)]
                iv = event_interval(g, stages, cons, lo0, hi0,
                                    groups=[[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]])
                for b, beta in enumerate((0.5, 0.95)):
                    ps, cert = pstar(M, c, beta, lam)
                    row[f"stay_{beta}"] = float(leaf_prob(*iv[2 * b], leaves, r).min())
                    row[f"end_{beta}"] = float(leaf_prob(*iv[2 * b + 1], leaves, r).min())
                    row[f"pstar_{beta}"] = ps; row[f"cert19_{beta}"] = cert
                    row[f"exact_bound_{beta}"] = float(2 * ndtr(-(H - beta * H) / rho))
                row["Lcoarse"] = float(1 - leaf_prob(*iv[4], leaves, r).min())
                row["eps_d"] = eps_d(M, c, rho, delta)
                out.append(row)
                print(json.dumps(row), flush=True)
    return out


# ---------------------------------------------------------------- Part 2
def hierarchy(K, m):
    a = np.array([m ** -(j) for j in range(K)], float)            # a_1 = 1, a_{j+1} = a_j / m
    signs = np.array(np.meshgrid(*[[-1, 1]] * K, indexing="ij")).reshape(K, -1).T
    mu = signs @ a
    Hd = [a[d:].sum() for d in range(K)] + [0.0]                     # H_d = sum_{j > d} a_j (0-based a)
    return a, signs, mu, Hd


def part2_one(K, m, c, d0=1, s0=1, al=0.30, be=0.95, bg=0.97, zeta=0.05, du=DU):
    a, signs, mu, Hd = hierarchy(K, m)
    g = GMM(mu)
    rho = 0.01 * Hd[K - 1]
    # source node u_{d0}: first d0 signs all +1
    node = [1] * d0
    centre = lambda nd: sum(sg * a[j] for j, sg in enumerate(nd))
    stages, cons = [], []
    s = s0; u = list(node)
    for d in range(d0, K):
        stages.append((c * c * Hd[d] ** 2, Hd[d] ** 2, lambda v, h=Hd[d]: h))
        mc = centre(u); i0, i1 = mc + s * al * Hd[d], mc + s * be * Hd[d]
        lo_, hi_ = min(i0, i1), max(i0, i1)
        st = len(stages) - 1
        cons += [("end", st, "lo", lo_), ("end", st, "hi", hi_)]
        if d < K - 1:
            stages.append((Hd[d] ** 2, c * c * Hd[d + 1] ** 2, None))
            u = u + [s]; s = -s
    stages.append((Hd[K - 1] ** 2, rho * rho, lambda v, h=Hd[K - 1]: h))
    mc = centre(u)
    cons += [("all", len(stages) - 1, "lo", mc - bg * Hd[K - 1]), ("all", len(stages) - 1, "hi", mc + bg * Hd[K - 1])]
    r = c * Hd[d0]
    m0 = centre(node)
    leaves = [mu[i] for i in range(len(mu)) if all(signs[i, j] == node[j] for j in range(d0))]
    lo0, hi0 = m0 - Hd[d0] - 12 * r, m0 + Hd[d0] + 12 * r
    L, R = event_interval(g, stages, cons, lo0, hi0, du)
    pp = leaf_prob(L, R, leaves, r)
    # coarse class loss (3) at the source depth, delta = zeta H_d0
    dl = zeta * Hd[d0]
    Lc, Rc = event_interval(g, stages, [("end", len(stages) - 1, "lo", m0 - Hd[d0] - dl),
                                        ("end", len(stages) - 1, "hi", m0 + Hd[d0] + dl)], lo0, hi0, du)
    lc = 1 - leaf_prob(Lc, Rc, leaves, r)
    # exact baseline: every leaf at least (1 - bg) H_{K-1} from the finest bridges (Section 10.1)
    ok, checks, p0, Lam = certificate(c, m, al, be, bg)
    n = K - d0
    return {"K": K, "m": m, "c": c, "d0": d0, "s0": s0, "n": n,
            "path_min": float(pp.min()), "path_mean": float(pp.mean()),
            "Lcoarse_max": float(lc.max()),
            "certified": ok, "failed": [k for k, v in checks.items() if not v],
            "bound": float(p0 * Lam ** -(n - 1)) if ok else None,
            "exact_bound": float(2 * ndtr(-(1 - bg) * Hd[K - 1] / rho))}


def part2():
    out = []
    for K in (3, 4):
        for m in (3, 5, 10, 30, 100, 1000):
            for c in (1.5, 2, 3, 5, 10, 30, 100):
                if c >= m:
                    continue
                for s0 in ((1, -1) if (m, c) == (1000, 100) else (1,)):
                    t = time.time()
                    row = part2_one(K, m, c, s0=s0)
                    row["sec"] = round(time.time() - t, 1)
                    out.append(row); print(json.dumps(row), flush=True)
    return out


def steps_check():
    """Same quantities at half the step."""
    res = []
    for du in (DU, DU / 2):
        g = GMM([-11, -9, 9, 11]); r = 1.0
        stages = [(r * r, 1e-6, lambda v: 1 - 0.5 * math.sqrt(v))]
        L, R = event_interval(g, stages, [("end", 0, "lo", 9.05), ("end", 0, "hi", 10.95)], 9 - 12, 11 + 12, du)
        p1 = leaf_prob(L, R, [9, 11], r).min()
        p2 = part2_one(3, 30, 10, du=du)["path_min"]
        res.append({"du": du, "part1_end": float(p1), "part2_path": p2})
        print(res[-1], flush=True)
    return res


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    fns = {"steps": steps_check, "part1": part1, "part2": part2}
    for key in (fns if what == "all" else [what]):
        val = fns[key]()
        res = json.load(open(OUT)) if os.path.exists(OUT) else {}       # re-read: parts may run in parallel
        res[key] = val
        json.dump(res, open(OUT, "w"), indent=1)
        print("wrote", key, OUT, flush=True)
