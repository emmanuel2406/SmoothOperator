import json, math, numpy as np
OUT = "/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
P = json.load(open(OUT + "phase2_table.json"))
tags = sorted({x["tag"] for x in P if x["kind"] == "fmnist" or x["tag"].startswith("hier_G2C")})
S = [json.load(open(OUT + t + ".json")) for t in tags]
print(len(S), "sets;", sum(t.startswith("hier") for t in tags), "hier,", sum(t.startswith("fmnist") for t in tags), "fmnist")
def stat(name, num, den):
    pts = [(a, b) for a, b in zip(num, den) if a and b]
    r = np.array([a / b for a, b in pts]); lr = np.log(r)
    print(f"  {name:42s} n {len(r):2d} median {np.median(r):.3f}  max/min {r.max()/r.min():.3f}  SD log {lr.std(ddof=1):.3f} (ddof0 {lr.std():.3f})  range {r.min():.3f}..{r.max():.3f}")
    return r
W = lambda k: [s["windows"].get(k) for s in S]; L = lambda k: [s["windows_pred"].get(k) for s in S]; SC = lambda k: [s["scales"].get(k) for s in S]
stat("fine / h_fine (nearest same-class half-gap)", W("fine"), SC("h_fine"))
stat("fine / law", W("fine"), L("fine"))
stat("class / h_coarse (nearest other-class)", W("class"), SC("h_coarse"))
stat("class / h_mean (class-mean half-gap)", W("class"), SC("h_mean"))
stat("class / law", W("class"), L("class"))
stat("group / h_group (scales)", W("group"), SC("h_group"))
stat("group / law", W("group"), L("group"))
for fam in ("hier", "fmnist"):
    idx = [i for i, t in enumerate(tags) if t.startswith(fam)]
    print(" family", fam)
    for nm, num, den in (("fine/h_fine", W("fine"), SC("h_fine")), ("fine/law", W("fine"), L("fine")), ("class/h_coarse", W("class"), SC("h_coarse")), ("class/h_mean", W("class"), SC("h_mean")), ("class/law", W("class"), L("class")), ("group/h_group", W("group"), SC("h_group")), ("group/law", W("group"), L("group"))):
        stat("   " + nm, [num[i] for i in idx], [den[i] for i in idx])
print("keys in scales:", S[0]["scales"].keys(), S[-1]["scales"].keys())
# rule with a constant fitted (median) vs law with constant fitted: the SD of log ratio is the constant-free comparison (already above).
# best-onset over fine window claims (headline text) and 'damage limit before peak'
for kp in (0.5, 1.0):
    for fam in ("hier", "fmnist"):
        rows = [x for x in P if x["kappa"] == kp and x["tag"] in tags and x["tag"].startswith(fam)]
        print(f"kappa {kp} {fam}: r_best < r_peak (limit before peak) in {sum(x['r_best'] < x['r_peak'] - 1e-9 for x in rows)} of {len(rows)}; r_peak/w_fine range {min(x['r_peak']/x['w_fine'] for x in rows):.2f}..{max(x['r_peak']/x['w_fine'] for x in rows):.2f}")
# Gate-2 as pre-registered: best onset against the window across conditions (log-log)
def fit(x, y):
    x, y = np.log(x), np.log(y); sl, ic = np.polyfit(x, y, 1); return sl, np.corrcoef(x, y)[0, 1], math.exp(x.max() - x.min())
for kp in (0.5, 1.0):
    for name, sel in (("fmnist (11)", lambda x: x["kind"] == "fmnist"), ("hier G2C (16)", lambda x: x["tag"].startswith("hier_G2C")), ("hier all (20)", lambda x: x["kind"] == "hier"), ("all 31", lambda x: True), ("27 headline", lambda x: x["tag"] in tags)):
        rows = [x for x in P if x["kappa"] == kp and sel(x) and x["r_best"]]
        for wk in ("w_fine", "law_fine"):
            sl, r, span = fit([x[wk] for x in rows], [x["r_best"] for x in rows])
            sl2, r2, _ = fit([x[wk] for x in rows], [x["r_peak"] for x in rows])
            print(f"  kappa {kp} {name:14s} vs {wk:8s}: BEST onset slope {sl:+.2f} corr {r:+.3f} | PEAK onset slope {sl2:+.2f} corr {r2:+.3f} | window span x{span:.2f} n {len(rows)}")
