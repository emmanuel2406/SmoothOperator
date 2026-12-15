import json, math, glob, os, numpy as np
from collections import Counter
OUT = "/Users/davinyin1/Downloads/CS 2243/project/rerun/out/"
H = json.load(open(OUT + "headline_table.json"))
P = json.load(open(OUT + "phase2_table.json"))
print("== headline rows (from headline_table.json)")
for k, r in H["rows"].items():
    print(k, {kk: (np.round(v, 3).tolist() if isinstance(v, list) else v) for kk, v in r.items()})
tot_same = sum(H["rows"][k]["same_grid"] for k in ("hier_k0.5", "hier_k1", "fmnist_k0.5", "fmnist_k1"))
tot_n = sum(H["rows"][k]["n"] for k in ("hier_k0.5", "hier_k1", "fmnist_k0.5", "fmnist_k1"))
print("total same grid", tot_same, "of", tot_n)

# recompute from phase2_table.json
print("\n== recomputed from phase2_table.json")
for kind in ("hier", "fmnist"):
    for kp in (0.5, 1.0):
        sel = [x for x in P if x["kind"] == kind and x["kappa"] == kp and (kind != "hier" or x["tag"].startswith("hier_G2C"))]
        miss = [x["tag"] for x in sel if not (x.get("r_best") and x.get("r_best_event"))]
        sel = [x for x in sel if x.get("r_best") and x.get("r_best_event")]
        wm = np.array([x["w_fine"] for x in sel]); wl = np.array([x["law_fine"] for x in sel])
        bm = np.array([x["r_best"] for x in sel]); bp = np.array([x["r_best_event"] for x in sel])
        dI = np.abs(np.array([x["I_best"] for x in sel]) - np.array([x["I_best_event"] for x in sel]))
        rb = bm / bp
        print(f"{kind} k{kp}: n {len(sel)} dropped-for-None {miss}; w_meas {wm.min():.3f}..{wm.max():.3f}; law {wl.min():.3f}..{wl.max():.3f}; best_meas {bm.min():.3f}..{bm.max():.3f}; best_pred {bp.min():.3f}..{bp.max():.3f}")
        print(f"    win ratio med {np.median(wm/wl):.3f} ({(wm/wl).min():.3f}..{(wm/wl).max():.3f}); best ratio med {np.median(rb):.3f} ({rb.min():.3f}..{rb.max():.3f}); same grid {int(np.sum(np.abs(rb-1)<1e-6))}; dI mean {dI.mean():.4f} max {dI.max():.4f}; best/wfine med {np.median(bm/wm):.3f} ({(bm/wm).min():.3f}..{(bm/wm).max():.3f})")
        for x in sel:
            if abs(x["r_best"] / x["r_best_event"] - 1) > 1e-6: print("    MISS", x["tag"], x["r_best"], x["r_best_event"], "I", x["I_best"], x["I_best_event"])
