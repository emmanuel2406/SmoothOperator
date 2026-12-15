"""Part 3 desk check. Reads stored dense-band JSONs only. Flips at the flips-only peak (grid argmax of I_flip below 3 fine
windows, kappa 0.5) against the class window in half-gaps. Fits ln(flips + 0.003) linear in the class window on the
hierarchies, then prints each image set's excess over that curve with its classifier accuracy and class count."""
import glob, json, os, re, collections, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
def point(f, kp=0.5):
    d = json.load(open(f))
    if not d.get("dense") and "_d17" not in f: return None
    rr = [r for r in d["rows"] if r["kappa"] == kp and r["r0"] < 3 * d["windows"]["fine"] and "L_flip" in r]
    if not rr or d["windows"]["class"] is None: return None
    b = max(rr, key=lambda r: r["I_flip"]); h = d["scales"]["h_fine"]
    cr = [r for r in rr if r["L_flip"] > 0.1]
    return dict(cw=d["windows"]["class"] / h, cwp=(d["windows_pred"]["class"] or float("nan")) / h, peak=b["r0"] / h, flip=b["L_flip"], I=b["I_flip"], acc=d.get("clf_acc"), k=len(d["classes"]),
                first=bool(cr and min(r["r0"] for r in cr) <= b["r0"]), cross=b.get("cross_onset"), N=d["N_ref"])
g = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(H, "out", "hierL*_d32_s?.json"))):
    p = point(f)
    if p: g[re.sub(r"_s\d$", "", os.path.basename(f)[:-5])].append(p)
hx = np.array([np.mean([p["cw"] for p in v]) for v in g.values()]); hy = np.array([np.mean([p["flip"] for p in v]) for v in g.values()])
m = hx < 2.2; c = np.polyfit(hx[m], np.log(hy[m] + 0.003), 1); curve = lambda x: np.exp(np.polyval(c, x)) - 0.003
res = hy[m] - curve(hx[m]); print(f"hierarchy configs {len(hx)} (fit on {m.sum()} below 2.2 h): ln(flip+0.003) = {c[1]:.2f} {c[0]:+.2f} cw ; residual sd {res.std():.3f} max {abs(res).max():.3f}")
print("curve at 0.7 0.8 0.9 1.0 1.1 1.2 1.5:", [round(float(curve(x)), 3) for x in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5)])
im = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(H, "out", "fmnist_cond_*_d17*.json"))):
    t = os.path.basename(f)[12:-5]
    if t.endswith("_k"): continue
    p = point(f)
    if p: im[re.sub(r"_s\d$", "", t)].append(p)
rows = []
for t, v in im.items():
    a = lambda q: float(np.mean([p[q] for p in v])); rows.append((a("cw"), t, len(v), v[0]["k"], v[0]["N"], a("acc"), a("peak"), a("flip"), a("flip") - float(curve(a("cw"))), sum(p["first"] for p in v), a("cwp")))
print("set seeds k N acc | cw cw_law | peak | flip | excess | limit first")
for cw, t, n, k, N, acc, pk, fl, ex, fi, cwp in sorted(rows): print(f"{t:22s} {n} {k:2d} {N:6d} {acc:.3f} | {cw:.2f} {cwp:.2f} | {pk:.2f} | {fl:.3f} | {ex:+.3f} | {fi}/{n}")
F = [r for r in rows if not r[1].startswith("mnist")]; ex = np.array([r[8] for r in F]); er = np.array([1 - r[5] for r in F]); kk = np.array([r[3] for r in F])
print("FashionMNIST excess mean", ex.mean().round(3), "corr with 1-acc", np.corrcoef(ex, er)[0, 1].round(2), "with k", np.corrcoef(ex, kk)[0, 1].round(2), "| fit excess = a*(1-acc):", (ex @ er / (er @ er)).round(2),
      "resid sd", (ex - er * (ex @ er / (er @ er))).std().round(3), "raw sd", ex.std().round(3))
Mn = [r for r in rows if r[1].startswith("mnist")]; print("MNIST excess", [round(r[8], 3) for r in Mn], "1-acc", [round(1 - r[5], 3) for r in Mn])
