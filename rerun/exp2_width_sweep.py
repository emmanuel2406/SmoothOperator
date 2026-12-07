"""Exp 2 follow-up: blend width w vs novelty and variety, switching inside the breed window (r = 3)."""
import json, sys, types, numpy as np
src = open("exp2_hierarchy.py").read().split("# ---- windows")[0]   # reuse data + functions only
g = {}; exec(src, g)
out = []
for w in [1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]:
    g["W"] = w
    start = np.repeat(np.arange(48), 12)
    x0 = g["photos"][start] + 3.0 * g["rng"].standard_normal((576, 32))
    xf = g["clean"](x0, 3.0, "blend")
    lab, b, real = g["label"](xf, start)
    ok = lab == "new_same_breed"
    v = [np.trace(np.cov(xf[ok & (g["photo_breed"][start] == k)].T)) / np.trace(np.cov(g["photos"][g["photo_breed"] == k].T))
         for k in range(6) if (ok & (g["photo_breed"][start] == k)).sum() > 5]
    row = dict(w=w, copy=float((lab == "copy").mean()), novel_realistic=float(np.isin(lab, ["new_same_breed", "new_other_breed", "new_other_animal"]).mean()),
               same_breed=float(ok.mean()), variety_ratio=round(float(np.mean(v)), 3) if v else None)
    out.append(row); print(row, flush=True)
json.dump(out, open("out/exp2_width_sweep.json", "w"), indent=1)
