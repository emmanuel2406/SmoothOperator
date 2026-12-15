"""Reads theory/p4_doubt.jsonl. Fits flips at the peak on the hierarchies (plus 2-class MNIST sets) against each
predictor and prints the residual of every image set, by class count."""
import json, os, numpy as np
from scipy.stats import spearmanr
H = os.path.dirname(os.path.abspath(__file__)); R = [json.loads(l) for l in open(os.path.join(H, os.environ.get("IN", "p4_doubt.jsonl")))]
MIS = dict(hier=0.0, mnist=0.005, fmnist=0.027)
for r in R: r["fx"] = r["flip"] - MIS[r["fam"]]                      # flips with the measured same-class misreads taken out
fit = [r for r in R if (r["fam"] == "hier" and r["cw"] < 2.2) or (r["fam"] == "mnist" and r["k"] == 2)]
models = {}
c = np.polyfit([r["cw"] for r in fit], np.log([max(r["fx"], 0) + 0.003 for r in fit]), 1); models["cw"] = lambda r, c=c: np.exp(np.polyval(c, r["cw"])) - 0.003
for key in ("q", "e", "x2"):
    x = np.array([r[key] for r in fit]); y = np.array([r["fx"] for r in fit]); a = float(x @ y / (x @ x)); models[key] = lambda r, a=a, key=key: a * r[key]
    c2 = np.polyfit(x, y, 2); models[key + "^2"] = lambda r, c2=c2, key=key: float(np.polyval(c2, r[key]))
    print(f"{key}: flips = {a:.3f} {key} (through 0); quadratic {np.round(c2, 3)}")
print("fit set:", len(fit), "| residual sd on the fit set:", {m: round(float(np.std([r['fx'] - f(r) for r in fit])), 3) for m, f in models.items()})
def grp(r):
    if r["fam"] == "hier": return "hier >2.2" if r["cw"] >= 2.2 else "hier"
    kk = "2" if r["k"] == 2 else "3-5" if r["k"] <= 5 else "6-10"; return f"{r['fam']} k {kk}"
print("mean residual (flips minus misreads minus model), and rms, by family:")
for gname in sorted(set(map(grp, R))):
    rs = [r for r in R if grp(r) == gname]
    print(f"  {gname:14s} n {len(rs):2d} | " + " | ".join(f"{m} {np.mean([r['fx'] - f(r) for r in rs]):+.3f} ({np.sqrt(np.mean([(r['fx'] - f(r)) ** 2 for r in rs])):.3f})" for m, f in models.items()))
im = [r for r in R if r["fam"] != "hier"]
print("image sets, Spearman of flips-minus-misreads with:", {k: round(spearmanr([r[k] for r in im], [r["fx"] for r in im]).correlation, 2) for k in ("cw", "q", "e", "x2")})
print("all sets:", {k: round(spearmanr([r[k] for r in R], [r["fx"] for r in R]).correlation, 2) for k in ("cw", "q", "e", "x2")})
blind = [r for r in im if not (r["fam"] == "mnist" and r["k"] == 2)]
print("blind image sets", len(blind), "within 0.03:", {m: sum(abs(r["fx"] - f(r)) <= 0.03 for r in blind) for m, f in models.items()}, "within 0.02:", {m: sum(abs(r["fx"] - f(r)) <= 0.02 for r in blind) for m, f in models.items()})
if os.environ.get("ROWS"):
    for r in sorted(im, key=lambda r: r["q"]): print(f"  {r['tag']:22s} k {r['k']:2d} cw {r['cw']:.2f} q {r['q']:.3f} e {r['e']:.3f} x2 {r['x2']:.3f} flip-mis {r['fx']:.3f} | res cw {r['fx'] - models['cw'](r):+.3f} q {r['fx'] - models['q'](r):+.3f} e {r['fx'] - models['e'](r):+.3f} e^2 {r['fx'] - models['e^2'](r):+.3f}")
