import json, math, numpy as np
from collections import Counter
OUT = "/Users/davinyin1/Downloads/CS 2243/project/rerun/out/"
g = json.load(open(OUT + "gate2_points.json")); cls, cond = g["classes"], g["conditions"]
wset = {(c["tag"], c["kappa"]): c["w_fine"] for c in cond}
def fit(x, y):
    x, y = np.log(np.asarray(x, float)), np.log(np.asarray(y, float)); sl, ic = np.polyfit(x, y, 1); return sl, np.corrcoef(x, y)[0, 1]
fm = [p for p in cls if p["family"] == "FashionMNIST" and p["kappa"] == 0.5]
print("FMNIST class points:", len(fm), "distinct class names:", len({p["cls"] for p in fm}), Counter(p["cls"] for p in fm))
print("FMNIST sets:", sorted({p["tag"] for p in fm}))
for kp in (0.5, 1.0):
    q = [p for p in cls if p["kappa"] == kp]
    x = [p["w_fine"] for p in q]; y = [p["peak"] for p in q]
    print(f"\nkappa {kp}: all 202: slope %.3f corr %.4f" % fit(x, y))
    sub = lambda f: [p for p in q if f(p)]
    for name, f in (("drop hier_spread (186)", lambda p: "spread" not in p["tag"]),
                    ("hier G2C only (144)", lambda p: p["tag"].startswith("hier_G2C")),
                    ("hier_spread only (16)", lambda p: "spread" in p["tag"]),
                    ("FMNIST only (42)", lambda p: p["family"] == "FashionMNIST"),
                    ("FMNIST + hier_spread (58)", lambda p: p["family"] == "FashionMNIST" or "spread" in p["tag"]),
                    ("FMNIST, one set per class-set (drop n100..n3000 subsamples) ", lambda p: p["family"] == "FashionMNIST" and "_n" not in p["tag"].replace("fmnist_cond_", ""))):
        qq = sub(f); sl, r = fit([p["w_fine"] for p in qq], [p["peak"] for p in qq])
        span = max(p["w_fine"] for p in qq) / min(p["w_fine"] for p in qq)
        print(f"   {name:62s} n {len(qq):3d} slope {sl:+.3f} corr {r:+.3f} window span x{span:.2f}")
    # set-level window instead of the class's own window (does the class's OWN window add anything?)
    sl, r = fit([wset[(p["tag"], kp)] for p in q], y); print(f"   peak of class vs the SET's pooled fine window (not the class's own): slope {sl:.3f} corr {r:.4f}")
    for fam in ("FashionMNIST", "Gaussian hierarchy"):
        qq = [p for p in q if p["family"] == fam]
        sl, r = fit([wset[(p["tag"], kp)] for p in qq], [p["peak"] for p in qq]); sl2, r2 = fit([p["w_fine"] for p in qq], [p["peak"] for p in qq])
        print(f"      {fam}: vs set window slope {sl:.3f} corr {r:.3f} | vs own window slope {sl2:.3f} corr {r2:.3f}")
    # family dummy only: R^2 of log peak explained by a family indicator
    ly = np.log(y); isf = np.array([p["family"] == "FashionMNIST" for p in q]); pred = np.where(isf, ly[isf].mean(), ly[~isf].mean())
    print(f"   R^2 of log(peak) from a family dummy alone: {1 - ((ly - pred) ** 2).sum() / ((ly - ly.mean()) ** 2).sum():.3f}; R^2 from own window: {fit(x, y)[1] ** 2:.3f}")
    # cluster bootstrap over training sets
    tags = sorted({p["tag"] for p in q}); rng = np.random.default_rng(0); sls, rs = [], []
    by = {t: [p for p in q if p["tag"] == t] for t in tags}
    for _ in range(2000):
        pick = rng.choice(len(tags), len(tags)); qq = [p for i in pick for p in by[tags[i]]]
        sl, r = fit([p["w_fine"] for p in qq], [p["peak"] for p in qq]); sls.append(sl); rs.append(r)
    print(f"   cluster bootstrap over the 31 training sets: slope 95% interval {np.percentile(sls, 2.5):.3f}..{np.percentile(sls, 97.5):.3f}; corr {np.percentile(rs, 2.5):.3f}..{np.percentile(rs, 97.5):.3f}")
    # the same within FMNIST, clusters = 11 sets
    tf = sorted({p["tag"] for p in q if p["family"] == "FashionMNIST"}); sls, rs = [], []
    for _ in range(2000):
        pick = rng.choice(len(tf), len(tf)); qq = [p for i in pick for p in by[tf[i]]]
        sl, r = fit([p["w_fine"] for p in qq], [p["peak"] for p in qq]); sls.append(sl); rs.append(r)
    print(f"   FMNIST alone, cluster bootstrap over 11 sets: slope 95% interval {np.percentile(sls, 2.5):.3f}..{np.percentile(sls, 97.5):.3f}; corr {np.percentile(rs, 2.5):.3f}..{np.percentile(rs, 97.5):.3f}")
    # ratio peak/window by family
    for fam in ("FashionMNIST", "Gaussian hierarchy"):
        rt = np.array([p["peak"] / p["w_fine"] for p in q if p["family"] == fam]); print(f"      {fam}: peak/window median {np.median(rt):.3f} IQR {np.percentile(rt, 25):.3f}..{np.percentile(rt, 75):.3f} range {rt.min():.3f}..{rt.max():.3f}")
