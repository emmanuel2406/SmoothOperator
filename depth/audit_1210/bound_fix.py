import os
import sys, math, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import team_theory_check as T
SQ2PI = math.sqrt(2 * math.pi)

def report_C(M, c):
    q = math.exp(-4 * M * M / (c * c))
    return M * (2 - q) / (1 - q) ** 2 + 1 / (1 - q)

coded_C = T.C_of

def pstar_best(M, c, beta, lam):
    """Theorem 5.1, band collapsed to c, theta chosen to maximise p*."""
    if lam * c >= 1 or M <= 2 + beta:
        return 0.0
    E0 = T.J_gamma(M, c, beta, 1)
    smax = beta * (1 - lam * c) - E0          # (19): s = theta*beta*(1-lam c) with E0 < (1-theta) beta (1-lam c)
    if smax <= 0:
        return 0.0
    sopt = (-1 + math.sqrt(1 + 4 * c * c)) / 2   # maximiser of s exp(-(1+s)^2/2c^2)
    s = min(smax, sopt)
    return 2 * s / (c * SQ2PI) * math.exp(-(1 + s) ** 2 / (2 * c * c))

d = json.load(open("/Users/davinyin1/Downloads/CS 2243/project/depth/out/team_theory_check.json"))
res = {}
for tag, Cf, best in (("coded_thmax", coded_C, False), ("report_thmax", report_C, False), ("report_best", report_C, True)):
    T.C_of = Cf
    fails = 0; pos = 0; n = 0; ed_fail = 0; ed_lt1 = 0; worst = []
    rows = {}
    for r in d["part1"]:
        M, c, lam = r["M"], r["c"], r["lam"]
        for beta in (0.5, 0.95):
            p = pstar_best(M, c, beta, lam) if best else T.pstar(M, c, beta, lam)[0]
            n += 1
            if p > 0: pos += 1
            if p > r[f"stay_{beta}"] + 1e-15:
                fails += 1; worst.append((M, lam, c, beta, p, r[f"stay_{beta}"]))
            rows[(M, lam, c, beta)] = p
        e = T.eps_d(M, c, 1e-3, 0.05)
        if e < 1: ed_lt1 += 1
        if r["Lcoarse"] > e + 1e-15: ed_fail += 1
        rows[(M, lam, c, "eps")] = e
    print(tag, "Thm5.1 cells", n, "positive", pos, "fails", fails, worst[:5])
    print(tag, "Cor5.2 rows", len(d["part1"]), "eps<1", ed_lt1, "fails", ed_fail)
    print("  A=50 lam=0.5 beta=0.95 p*:", [f"{rows[(50, 0.5, c, 0.95)]:.2g}" for c in (0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 1.9)])
    print("  A=50 lam=0.5 beta=0.5 p*:", [f"{rows[(50, 0.5, c, 0.5)]:.2g}" for c in (0.25, 0.35, 0.5, 0.7, 1.0, 1.4, 1.9)])
    print("  lam=0 c=0.25 A=3 p* b=.5,.95:", rows[(3, 0.0, 0.25, 0.5)], rows[(3, 0.0, 0.25, 0.95)])
    for M in (3, 5, 10, 50):
        print("  Cor5.2 lam=.5 M", M, [rows[(M, 0.5, c, "eps")] for c in (1.0, 1.9)])
    # part 2
    cert = 0; pfail = 0; out = []
    for r in d["part2"]:
        ok, chk, p0, Lam = T.certificate(r["c"], r["m"])
        if ok:
            cert += 1
            b = p0 * Lam ** -(r["n"] - 1)
            out.append((r["K"], r["m"], r["c"], r["s0"], round(r["path_min"], 4), round(b, 4)))
            if r["path_min"] < b: pfail += 1
    print(tag, "certified", cert, "of", len(d["part2"]), "path fails", pfail, out)
    ok, chk, p0, Lam = T.certificate(100.0, 1000); print("  c=100 m=1000 p0, Lam", p0, Lam)
