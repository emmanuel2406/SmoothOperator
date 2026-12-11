"""T5: the window law on an idealised K-level tree, in closed form, against the measured hierarchy windows.

Tree as in hier_cond.py: G groups x C classes x M points, squared distances concentrated at
  same class 2 a_p^2, sibling class 2 a_p^2 + 2 a_c^2, other group 2 a_p^2 + 2 a_c^2 + 2 a_g^2.
Share of a start's own image / class / group under weights exp(-D^2 / 4r^2), crossed at the team's levels
(1/2, (1 + 1/k)/2, (1 + 1/G)/2). Separated-level limit: w_j = D_j / (2 sqrt(ln(theta_j (n_j - 1) / (1 - theta_j)))).
"""
import glob, json, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def shares(r, G, C, M, ap, ac, ag):
    D2 = np.array([0.0, 2 * ap**2, 2 * ap**2 + 2 * ac**2, 2 * ap**2 + 2 * ac**2 + 2 * ag**2])
    cnt = np.array([1, M - 1, (C - 1) * M, (G - 1) * C * M], float)
    w = cnt * np.exp(-(D2 - D2[None, :1].T[0]) / (4 * r * r)) if np.ndim(r) == 0 else None
    w = cnt * np.exp(-D2 / (4 * r * r)); tot = w.sum()
    return w[0] / tot, w[:2].sum() / tot, w[:3].sum() / tot


def window(level_idx, theta, G, C, M, ap, ac, ag):
    lo, hi = 1e-3, 1e3
    for _ in range(200):
        mid = math.sqrt(lo * hi)
        if shares(mid, G, C, M, ap, ac, ag)[level_idx] > theta: lo = mid
        else: hi = mid
    return math.sqrt(lo * hi)


def separated(D, n, theta):
    arg = theta * (n - 1) / (1 - theta)
    return D / (2 * math.sqrt(math.log(arg))) if arg > 1 else float("inf")


rows = []
for f in sorted(glob.glob(os.path.join(HERE, "out", "hier_G*C*_ratio*_d*.json"))):
    j = json.load(open(f))
    if j.get("spread", 1.0) != 1.0: continue
    G, C, M, ap, ac, ag, k = j["G"], j["C"], j["M"], j["a_p"], j["a_c"], j["a_g"], j["G"] * j["C"]
    th = [0.5, (1 + 1 / k) / 2, (1 + 1 / G) / 2]
    tree = [window(i, th[i], G, C, M, ap, ac, ag) for i in range(3)]
    Ds = [math.sqrt(2) * ap, math.sqrt(2 * ap**2 + 2 * ac**2), math.sqrt(2 * ap**2 + 2 * ac**2 + 2 * ag**2)]
    sep = [separated(Ds[0], M, th[0]), separated(Ds[1], C, th[1]), separated(Ds[2], G, th[2])]
    meas = [j["windows"][n] for n in ("fine", "class", "group")]
    law = [j["windows_pred"][n] for n in ("fine", "class", "group")]
    rows.append(dict(tag=j["tag"], d=j["d"], C=C, ratio=j["ratio"], measured=meas, law_real=law, tree=tree, separated=sep))

print(f"{'tag':28s} {'meas f/c/g':>20s} {'tree f/c/g':>20s} {'meas/tree':>18s} {'class/fine meas':>8s} {'tree':>6s}")
for r in rows:
    m, t = r["measured"], r["tree"]
    q = [a / b if a and b else float('nan') for a, b in zip(m, t)]
    print(f"{r['tag']:28s} {m[0]:5.2f} {m[1] or float('nan'):6.2f} {m[2] or float('nan'):6.2f}   {t[0]:5.2f} {t[1]:6.2f} {t[2]:6.2f}   "
          f"{q[0]:5.2f} {q[1]:5.2f} {q[2]:5.2f}   {(m[1] or np.nan) / m[0]:6.2f} {t[1] / t[0]:6.2f}")
for lv, nm in enumerate(("fine", "class", "group")):
    q = np.array([r["measured"][lv] / r["tree"][lv] for r in rows if r["measured"][lv]])
    print(f"{nm}: measured / tree median {np.median(q):.3f}, max/min {q.max() / q.min():.3f}, n {len(q)}")
json.dump(rows, open(os.path.join(HERE, "out", "t5_tree_law.json"), "w"), indent=1)
