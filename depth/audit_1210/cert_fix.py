import os
import sys, math, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import team_theory_check as T

coded = T.C_of
def report_C(M, c):
    q = math.exp(-4 * M * M / (c * c))
    return M * (2 - q) / (1 - q) ** 2 + 1 / (1 - q)

def smallest(Cfun):
    T.C_of = Cfun
    best = None
    for m in range(20, 400):
        for c in np.arange(1.0, 80.0, 0.25):
            ok, chk, p0, Lam = T.certificate(float(c), m)
            if ok:
                return m, float(c), p0, Lam
    return None

print("coded:", smallest(coded))
print("report:", smallest(report_C))
# appendix check c=100, m=1000
for name, f in (("coded", coded), ("report", report_C)):
    T.C_of = f
    M = 999; c = 100.0
    print(name, "J at c=100,m=1000:", T.J_gamma(M, c, c * 1.20 + 1, 1))
