import os
import sys, math, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
import team_theory_check as T
exec(open("bound_fix.py").read().split("d = json.load")[0].split("import team_theory_check as T")[1])
T.C_of = report_C
d = json.load(open("/Users/davinyin1/Downloads/CS 2243/project/depth/out/team_theory_check.json"))
for which, sel in (("all", lambda r: True), ("A50 lam.5", lambda r: r["M"] == 50 and r["lam"] == 0.5)):
    for band, cs in (("0.7up", (0.7, 1.0, 1.4, 1.9)), ("0.5", (0.5,)), ("0.25", (0.25,))):
        rat = []
        for r in d["part1"]:
            if not sel(r) or r["c"] not in cs: continue
            for beta in (0.5, 0.95):
                p = pstar_best(r["M"], r["c"], beta, r["lam"])
                if p > 0: rat.append(r[f"stay_{beta}"] / p)
        print(which, band, len(rat), f"{min(rat):.3g} {max(rat):.3g}" if rat else "-")
# smallest c that certifies at some m
best = None
for c in np.arange(20.0, 40.0, 0.25):
    for m in (94, 100, 150, 200, 300, 1000, 3000, 10000):
        ok = T.certificate(float(c), m)[0]
        if ok:
            print("smallest c certified (any m up to 1e4):", c, "at m", m); best = c; break
    if best: break
for c in (30.0, 33.0, 35.5, 100.0):
    for m in range(90, 400):
        if T.certificate(c, m)[0]:
            print("c", c, "smallest m", m, "p0 Lam", T.certificate(c, m)[2:]); break
