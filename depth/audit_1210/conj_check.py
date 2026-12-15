import os
import sys, math, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import team_theory_check as T
H = 1.0; rho = 1e-3; delta = 0.05
def lc(Aoh, lam, c):
    A = Aoh * H
    g = T.GMM([-A - H, -A + H, A - H, A + H])
    leaves = [A - H, A + H]
    r = c * H
    stages = [(r * r, rho * rho, lambda v, lam=lam: max(H - lam * math.sqrt(v), 0.0))]
    lo0, hi0 = A - H - 12 * r, A + H + 12 * r
    cons = [("end", 0, "lo", A - H - delta), ("end", 0, "hi", A + H + delta)]
    iv = T.event_interval(g, stages, cons, lo0, hi0, groups=[[0, 1]])
    p = T.leaf_prob(*iv[0], leaves, r)
    return 1 - p.mean(), 1 - p.min()
for Aoh in (1.5, 3.0):
    for c in (0.15, 0.5, 0.86, 1.5, 2.5):
        m, w = lc(Aoh, 0.0, c)
        print(f"A/H {Aoh} lam 0 onset {c}: mean L {m:.4f} worst L {w:.4f}", flush=True)
print("finite m, s0 = -1 vs +1 (path_mean, path_min)")
for (m, c) in ((3, 1.5), (3, 2), (5, 3), (10, 2)):
    for s0 in (1, -1):
        r = T.part2_one(3, m, c, s0=s0)
        print(m, c, s0, round(r["path_mean"], 4), round(r["path_min"], 4), flush=True)
