import os
import sys, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import team_theory_check as T
P = "/Users/davinyin1/Downloads/CS 2243/project/depth/out/team_theory_check.json"
d = json.load(open(P))
for r in d["part1"]:
    for beta in (0.5, 0.95):
        ps, cert = T.pstar(r["M"], r["c"], beta, r["lam"])
        r[f"pstar_{beta}"] = ps; r[f"cert19_{beta}"] = cert
    r["eps_d"] = T.eps_d(r["M"], r["c"], 1e-3, 0.05)
for r in d["part2"]:
    ok, checks, p0, Lam = T.certificate(r["c"], r["m"])
    r["certified"] = ok; r["failed"] = [k for k, v in checks.items() if not v]
    r["bound"] = float(p0 * Lam ** -(r["n"] - 1)) if ok else None
d["note"] = "Bound fields recomputed 10 Dec with eq. (17)'s C and best theta; exact probabilities unchanged."
json.dump(d, open(P, "w"), indent=1)
print("rebound done")
