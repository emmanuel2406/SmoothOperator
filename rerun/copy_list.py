"""Do nets trained on the same images copy the same images (Corollary 15.3)? Reads the per-image tail distances D and gaps g
of out/copy_onset.json, taken at each net's own copy onset from the same 200 training images and the same 4 draws. Per
net: spreads across images of u = ln(D/g), ln D and ln g (draw-averaged), and the rank correlation of u with -ln g. Per pair
of nets on the same images: the correlation of u, the bound 1 - Var(ln D_a - ln D_b) / (2 sd u_a sd u_b), the correlation
of ln D, the share of images on which the median splits of u differ against Sheppard's arccos(r)/pi, and the share on which
the copy calls (copy ratio below 0.025 in at least 2 of 4 draws) differ. Per net also the share of copy calls matched by
the gap alone (the images with the largest gaps, as many as the net copies) against 1 - arccos(corr(u, -ln g)) / pi.
Writes out/copy_list.json."""
import itertools, json, math, os
import numpy as np
from scipy.stats import spearmanr

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
C = json.load(open(os.path.join(OUT, "copy_onset.json")))
CUT = 0.025

per = {}
for nm, v in C.items():
    D, G = np.array(v["D"]), np.array(v["gap"])
    u, lD, lg = np.log(D / G).mean(0), np.log(D).mean(0), np.log(G).mean(0)
    per[nm] = dict(n=v["n"], u=u, lD=lD, lg=lg, copy=((D / G) < CUT).mean(0) >= 0.5)

nets = {nm: dict(n=p["n"], sd_u=float(p["u"].std()), sd_lD=float(p["lD"].std()), sd_lg=float(p["lg"].std()),
                 corr_lD_lg=float(np.corrcoef(p["lD"], p["lg"])[0, 1]), slope_lD_lg=float(np.polyfit(p["lg"], p["lD"], 1)[0]),
                 spearman_u_inv_gap=float(spearmanr(p["u"], -p["lg"])[0]),
                 copies=float(p["copy"].mean()),
                 gap_only_agree=float(((p["lg"] > np.quantile(p["lg"], 1 - p["copy"].mean())) == p["copy"]).mean()),
                 gap_only_sheppard=1 - math.acos(float(np.corrcoef(p["u"], -p["lg"])[0, 1])) / math.pi) for nm, p in per.items()}

pairs = []
for a, b in itertools.combinations(per, 2):
    pa, pb = per[a], per[b]
    if pa["n"] != pb["n"] or not np.allclose(pa["lg"], pb["lg"], atol=0.01): continue
    sa, sb = pa["u"].std(), pb["u"].std(); vd = float(np.var(pa["lD"] - pb["lD"]))
    r = float(np.corrcoef(pa["u"], pb["u"])[0, 1])
    pairs.append(dict(a=a, b=b, corr_u=r, bound=1 - vd / (2 * sa * sb), spearman_u=float(spearmanr(pa["u"], pb["u"])[0]),
                      corr_lD=float(np.corrcoef(pa["lD"], pb["lD"])[0, 1]), var_dlD=vd, var_u=float(sa * sb),
                      sheppard=math.acos(r) / math.pi,
                      split_differ=float(((pa["u"] < np.median(pa["u"])) != (pb["u"] < np.median(pb["u"]))).mean()),
                      copy_differ=float((pa["copy"] != pb["copy"]).mean())))

for nm, x in nets.items():
    print(f"{nm:10s} n {x['n']} | sd u {x['sd_u']:.3f} ln D {x['sd_lD']:.3f} ln g {x['sd_lg']:.3f} | corr(lnD, lng) "
          f"{x['corr_lD_lg']:.2f} | spearman(u, 1/g) {x['spearman_u_inv_gap']:.3f} | copies {x['copies']:.2f}")
for p in pairs:
    print(f"{p['a']:9s} {p['b']:9s} corr u {p['corr_u']:.3f} bound {p['bound']:.3f} | corr lnD {p['corr_lD']:.2f} | "
          f"split differ {p['split_differ']:.3f} sheppard {p['sheppard']:.3f} | copy calls differ {p['copy_differ']:.3f}")
json.dump(dict(nets=nets, pairs=pairs), open(os.path.join(OUT, "copy_list.json"), "w"), indent=1)
