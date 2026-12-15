import json, math, numpy as np
from collections import Counter
OUT = "/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
g = json.load(open(OUT + "gate2_points.json"))
win, cls, cond = g["windows"], g["classes"], g["conditions"]
print("n windows", len(win), "n classes rows", len(cls), "n cond rows", len(cond))
print("windows by family/level", Counter((p["family"], p["level"]) for p in win))
print("tags", len({p["tag"] for p in win}), Counter(p["family"] for p in {(p["tag"], p["family"]) for p in win} for p in [dict(family=p[1])]))
print("class rows by family/kappa", Counter((p["family"], p["kappa"]) for p in cls))
print("class rows missing w_fine", sum(1 for p in cls if not p["w_fine"]), "missing law", sum(1 for p in cls if not p["law_fine"]))

def fit(x, y, name):
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    sl, ic = np.polyfit(x, y, 1); rat = np.exp(y - x)
    r = np.corrcoef(x, y)[0, 1]
    # OLS standard error for slope
    res = y - (sl * x + ic); se = math.sqrt(res.var(ddof=2) / ((x - x.mean()) ** 2).sum()) if len(x) > 2 else float("nan")
    print(f"  {name}: n={len(x)} slope {sl:.3f} (se {se:.3f}) corr {r:.4f} ratio med {np.median(rat):.3f} range {rat.min():.3f}..{rat.max():.3f} x range {math.exp(x.min()):.3f}..{math.exp(x.max()):.3f} (span x{math.exp(x.max()-x.min()):.2f})")
    return sl, r

print("\n== Row 1: windows vs law")
fit([p["law"] for p in win], [p["measured"] for p in win], "all 91?")
print("  measured range", min(p["measured"] for p in win), max(p["measured"] for p in win), " law range", min(p["law"] for p in win), max(p["law"] for p in win))
for fam in ("FashionMNIST", "Gaussian hierarchy"):
    q = [p for p in win if p["family"] == fam]
    fit([p["law"] for p in q], [p["measured"] for p in q], fam + " all levels")
    for lvl in ("fine", "class", "group"):
        q = [p for p in win if p["family"] == fam and p["level"] == lvl]
        if q: fit([p["law"] for p in q], [p["measured"] for p in q], f"{fam} {lvl}")
for lvl in ("fine", "class", "group"):
    q = [p for p in win if p["level"] == lvl]
    fit([p["law"] for p in q], [p["measured"] for p in q], f"both families {lvl}")

print("\n== Row 2: per-class fine window vs law")
k0 = cls[0]["kappa"]
q = [p for p in cls if p["w_fine"] and p["law_fine"] and p["kappa"] == k0]
fit([p["law_fine"] for p in q], [p["w_fine"] for p in q], "per-class fine")
for fam in ("FashionMNIST", "Gaussian hierarchy"):
    qq = [p for p in q if p["family"] == fam]
    fit([p["law_fine"] for p in qq], [p["w_fine"] for p in qq], "  " + fam)

for kp in (0.5, 1.0):
    print(f"\n== Row: I peak of class vs own fine window, kappa {kp}")
    q = [p for p in cls if p["kappa"] == kp and p["w_fine"]]
    fit([p["w_fine"] for p in q], [p["peak"] for p in q], "both")
    for fam in ("FashionMNIST", "Gaussian hierarchy"):
        qq = [p for p in q if p["family"] == fam]
        fit([p["w_fine"] for p in qq], [p["peak"] for p in qq], "  " + fam)
    # within-family: by tag-group of hierarchy
    fams = {}
    for p in q:
        if p["family"] == "Gaussian hierarchy":
            key = "spread" if "spread" in p["tag"] else p["tag"].split("_ratio")[0]
        else: key = "FMNIST"
        fams.setdefault(key, []).append(p)
    for key, qq in fams.items():
        if len(qq) >= 3: fit([p["w_fine"] for p in qq], [p["peak"] for p in qq], "    sub " + key)
    # within-condition (demeaned by tag) slope/corr
    x = np.log([p["w_fine"] for p in q]); y = np.log([p["peak"] for p in q]); tags = [p["tag"] for p in q]
    xd, yd = x.copy(), y.copy()
    for t in set(tags):
        m = np.array([tt == t for tt in tags]); xd[m] -= x[m].mean(); yd[m] -= y[m].mean()
    print(f"    within-training-set (demeaned per set): slope {np.sum(xd*yd)/np.sum(xd*xd):.3f} corr {np.corrcoef(xd, yd)[0,1]:.3f}  sd x {xd.std():.4f}")
    for fam in ("FashionMNIST", "Gaussian hierarchy"):
        m = np.array([p["family"] == fam for p in q])
        print(f"      {fam}: within-set slope {np.sum(xd[m]*yd[m])/np.sum(xd[m]*xd[m]):.3f} corr {np.corrcoef(xd[m], yd[m])[0,1]:.3f} sd logx {xd[m].std():.4f}, n {m.sum()}")
    # between-family: two-cluster structure
    for fam in ("FashionMNIST", "Gaussian hierarchy"):
        m = np.array([p["family"] == fam for p in q])
        print(f"      {fam}: mean log w {x[m].mean():.3f} (w {math.exp(x[m].mean()):.3f}) mean log peak {y[m].mean():.3f}; sd log w {x[m].std():.3f}")
    mF = np.array([p["family"] == "FashionMNIST" for p in q])
    print(f"      slope of line joining family centroids: {(y[mF].mean()-y[~mF].mean())/(x[mF].mean()-x[~mF].mean()):.3f}")
    # share of variance of log w that is between-family
    tot = ((x - x.mean())**2).sum(); between = mF.sum()*(x[mF].mean()-x.mean())**2 + (~mF).sum()*(x[~mF].mean()-x.mean())**2
    print(f"      share of var(log w_fine) between families: {between/tot:.3f}")
    # number of distinct hierarchy w_fine values
    print("      hierarchy w_fine distinct (rounded 3):", sorted(set(round(p['w_fine'],3) for p in q if p['family']!='FashionMNIST'))[:60])

print("\n== cond-level rows")
for kp in (0.5, 1.0):
    for fam in ("FashionMNIST", "Gaussian hierarchy"):
        q = [p for p in cond if p["family"] == fam and p["kappa"] == kp]
        print(f" {fam} kappa {kp}: n {len(q)}")
        q3 = [p for p in q if p["r_L"] and p["r_L_event"]]
        if len(q3) >= 3: fit([p["r_L_event"] for p in q3], [p["r_L"] for p in q3], "L=0.1 onset vs exact solution's")
        q2 = [p for p in q if p["r_best"] and p["r_best_event"]]
        if len(q2) >= 3:
            fit([p["r_best_event"] for p in q2], [p["r_best"] for p in q2], "best onset vs exact solution's")
            dI = np.abs(np.array([p["I_best"] for p in q2]) - np.array([p["I_best_event"] for p in q2]))
            print(f"     best I err mean {dI.mean():.4f} max {dI.max():.4f}; same grid {sum(abs(p['r_best']/p['r_best_event']-1)<1e-6 for p in q2)} of {len(q2)}")
        fit([p["w_fine"] for p in q], [p["peak"] for p in q], "I peak (cond) vs fine window")
        fit([p["peak_event"] for p in q], [p["peak"] for p in q], "I peak vs exact solution's peak")
