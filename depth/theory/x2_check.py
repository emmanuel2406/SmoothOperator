"""Reads the X2 outputs (out/hierL{L}_b2M{M}_ratio{R}_d32_s*.json, dense band) and prints K1's peak (5-point parabola in
log onset below the class window) with I, L and the cross-class pair share at the peak. Reads only; runs nothing."""
import glob, json, math, os, re, sys, collections, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
want_L = [int(v) for v in sys.argv[1:]] or [4, 6, 8, 10]
g = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(H, "out", "hierL*_b2M*_ratio*_d32_s?.json"))):
    d = json.load(open(f))
    if not d.get("dense") or d["L"] not in want_L: continue
    wf, wc, h = d["windows"]["fine"], d["windows"]["class"], d["scales"]["h_fine"]
    for kp in d["kappas"]:
        rr = sorted((r for r in d["rows"] if r["kappa"] == kp and r["r0"] < wc), key=lambda r: r["r0"])
        I = np.array([r["I"] for r in rr]); lr = np.log([r["r0"] for r in rr]); j = int(I.argmax())
        a, b = max(0, j - 2), min(len(rr), j + 3); c = np.polyfit(lr[a:b], I[a:b], 2)
        lp = float(np.clip(-c[1] / (2 * c[0]) if c[0] < 0 else lr[j], lr[a], lr[b - 1]))
        it = lambda k: float(np.interp(lp, lr, [r[k] for r in rr]))
        g[(d["L"], d["M"], d["ratio"], kp)].append(dict(h=math.exp(lp) / h, fw=math.exp(lp) / wf, I=it("I"), L=it("L"), cross=it("cross_onset"), cw=wc / wf,
                                                       Lmax=max(r["L"] for r in rr), rL=d["best"][f"{kp:g}"]["measured"]["r_L"]))
rng = lambda v, f="{:.2f}": f.format(min(v)) + " to " + f.format(max(v)) if len(v) > 1 else f.format(v[0])
print("L M ratio kappa seeds | class/fine | peak h | peak fw | I | L at peak | mean L | cross_on | L=0.1 before peak (seeds)")
for k in sorted(g):
    v = g[k]; col = lambda q: [x[q] for x in v]
    print(*k, len(v), "|", rng(col("cw")), "|", rng(col("h")), "|", rng(col("fw")), "|", rng(col("I")), "|", rng(col("L"), "{:.3f}"), "|", f"{np.mean(col('L')):.3f}", "|",
          rng(col("cross"), "{:.3f}"), "|", sum(1 for x in v if x["L"] > 0.1))
