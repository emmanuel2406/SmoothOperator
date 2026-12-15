import json, os, math, itertools, numpy as np
from scipy.stats import spearmanr
OUT = "/Users/davinyin1/Downloads/CS 2243/project/rerun/out"
A = json.load(open(os.path.join(OUT, "jac_tail.json"))); B = json.load(open(os.path.join(OUT, "jac_fine.json")))
T = json.load(open(os.path.join(OUT, "copy_onset_table.json"))); C = json.load(open(os.path.join(OUT, "copy_onset.json")))
print("jac_fine nets", list(B.keys()), "copy_onset nets", list(C.keys()))
order = ["gen100", "mem12000", "reg", "gen", "gen100wd3", "gen100c32", "gen100c48"]
for nm in order:
    rows = sorted([r for r in A[nm]["rows"] if r["r0_w"] in (0.003, 0.03)] + B[nm]["rows"], key=lambda r: r["r0_w"])
    half = None
    for r1, r2 in zip(rows, rows[1:]):
        if r1["copies"] >= 0.5 > r2["copies"]:
            t = (r1["copies"] - 0.5) / (r1["copies"] - r2["copies"]); half = math.exp(math.log(r1["r0_w"]) + t * (math.log(r2["r0_w"]) - math.log(r1["r0_w"]))); break
    mono = all(a["copies"] >= b["copies"] for a, b in zip(rows, rows[1:]))
    t = T[nm]
    print(f"{nm:10s} " + " ".join(f"{r['r0_w']}:{r['copies']:.3f}" for r in rows) + f" | half {half:.5f} (table {t['onset_meas']:.5f}) never rises {mono} | rule {t['onset_rule']:.5f} shifted {t['onset_shifted']:.5f} shifted/meas {t['onset_shifted']/t['onset_meas']:.3f} rule/meas {t['rule_over_meas']:.3f} kappa {t['kappa']:.3f} alpha {t['alpha']:.2f}")
print()
per = {}
for nm, v in C.items():
    D, G = np.array(v["D"]), np.array(v["gap"]); cp = (D / G) < 0.025
    agree_all = float((cp.all(0) | (~cp).all(0)).mean()); p = cp.mean()
    u, lg = np.log(D / G).mean(0), np.log(G).mean(0)
    per[nm] = dict(n=v["n"], u=u, lg=lg, copy=cp.mean(0) >= 0.5)
    print(f"{nm:10s} n {v['n']} r0_w {v['r0_w']:.5f} shape {D.shape} copies {p:.3f} by draw {[round(float(c), 3) for c in cp.mean(1)]} all-or-none {agree_all:.3f} (json {v['agree_all']:.3f}) indep {p**4 + (1-p)**4:.3f} | spearman(u, -ln g) {spearmanr(u, -lg)[0]:.3f} same_image {v['same_image']:.3f}")
print()
n100 = [nm for nm in per if per[nm]["n"] == 100]; print("100-per-class nets in copy_onset:", n100)
for a, b in itertools.combinations(n100, 2):
    print(f"  {a:10s} {b:10s} copy calls agree {float((per[a]['copy'] == per[b]['copy']).mean()):.3f} corr u {np.corrcoef(per[a]['u'], per[b]['u'])[0, 1]:.3f}")
ag = [float((per[a]["copy"] == per[b]["copy"]).mean()) for a, b in itertools.combinations(n100, 2)]
print("agree range", min(ag), max(ag), "pairs", len(ag))
for a in per:
    if per[a]["n"] != 100:
        print("other net", a, per[a]["n"])
