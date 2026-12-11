import json, math, glob, os, numpy as np
OUT = "/Users/davinyin1/Downloads/CS 2243/project/rerun/out/"
P = json.load(open(OUT + "phase2_table.json")); in_table = {x["tag"] for x in P}
def best_idx(rows, Ik, Lk, eps=0.1):
    ok = [i for i, r in enumerate(rows) if r[Lk] <= eps]
    return max(ok, key=lambda i: rows[i][Ik]) if ok else None
print("== events-vs-measured same-grid on condition files NOT in the headline")
tot = [0, 0]; tot_sp = [0, 0]
for fn in sorted(glob.glob(OUT + "hier_*.json")):
    s = json.load(open(fn)); tag = s["tag"]
    headline = tag in in_table and tag.startswith("hier_G2C")
    if headline: continue
    for kp in s["kappas"]:
        rows = [r for r in s["rows"] if r["kappa"] == kp and r["r0"] < s["r0s"][-1]]
        jm, je = best_idx(rows, "I", "L"), best_idx(rows, "I_event", "L_event")
        grp = tot_sp if "spread" in tag else tot
        grp[1] += 1; grp[0] += int(jm == je)
        if jm != je: print(f"   miss {tag} k{kp}: measured idx {jm} (r0 {rows[jm]['r0']:.3f}, I {rows[jm]['I']:.3f}) events idx {je} (r0 {rows[je]['r0']:.3f}); measured I at events' choice {rows[je]['I']:.3f}")
print(f"  14 later hierarchies (ratio 0.5..1.3, made after phase2_table.json): same grid {tot[0]} of {tot[1]}")
print(f"  4 hier_spread sets (in phase2_table, excluded from headline): same grid {tot_sp[0]} of {tot_sp[1]}")

print("\n== same data, different protocol: does the measured best grid onset move?")
def show(tag):
    s = json.load(open(OUT + tag + ".json"))
    for kp in s["kappas"]:
        b = s["best"][f"{kp:g}"]
        print(f"  {tag:28s} k{kp}: grid n {len(s['r0s'])-1} measured best r0 {b['measured']['r0']:.3f} I {b['measured']['I']:.3f} L {b['measured']['L']:.3f} r_L {b['measured']['r_L']:.3f} | events best r0 {b['events']['r0']:.3f} I {b['events']['I']:.3f} r_L {b['events']['r_L']:.3f} | peak {b['measured']['r_peak']:.3f}")
    return s
a = show("fmnist_cond_s2c2_n1000"); b = show("fmnist_cond_steps96_n1000")
for kp in (0.5, 1.0):
    ra = [r for r in a["rows"] if r["kappa"] == kp]; rb = [r for r in b["rows"] if r["kappa"] == kp]
    assert all(abs(x["r0"] - y["r0"]) < 1e-4 for x, y in zip(ra, rb))
    dI = np.array([x["I"] - y["I"] for x, y in zip(ra, rb)]); dL = np.array([x["L"] - y["L"] for x, y in zip(ra, rb)])
    dIe = np.array([x["I_event"] - y["I_event"] for x, y in zip(ra, rb)])
    eI24 = np.array([x["I_event"] - x["I"] for x in ra]); eI96 = np.array([y["I_event"] - y["I"] for y in rb])
    print(f"   k{kp}: I(24 steps) - I(96 steps): mean {dI.mean():+.4f} max abs {np.abs(dI).max():.4f}; L diff max abs {np.abs(dL).max():.4f}; I_event diff max abs {np.abs(dIe).max():.4f}")
    print(f"        signed mean of I_event - I: 24 steps {eI24.mean():+.4f} | 96 steps {eI96.mean():+.4f}; mean abs: {np.abs(eI24).mean():.4f} | {np.abs(eI96).mean():.4f}")
show("fmnist_cond_s2c2_full"); show("fmnist_cond_gate1")
s = json.load(open(OUT + "fmnist_onset_s2c2.json"))
for kp in (0.5, 1.0):
    rr = [r for r in s["rows"] if r["kappa"] == kp and r["r0"] < 80]; j = best_idx(rr, "I", "L")
    print(f"  fmnist_onset_s2c2 (16-onset grid) k{kp}: measured best r0 {rr[j]['r0']:.3f} I {rr[j]['I']:.3f}")
print("\n== signed bias of the exact solution: mean(I_event - I) per set (positive = predictor over-counts interpolants)")
for fn in sorted(glob.glob(OUT + "fmnist_cond_*.json") + glob.glob(OUT + "hier_G2C2_ratio[1-5]*.json"))[:40]:
    s = json.load(open(fn)); d = np.array([r["I_event"] - r["I"] for r in s["rows"]]); print(f"  {s['tag']:30s} mean signed {d.mean():+.4f} share of cells with I_event >= I: {np.mean(d >= 0):.2f}")
try:
    f9 = json.load(open(OUT + "f9_seed.json")); print("\nf9_seed.json keys:", list(f9.keys())[:20] if isinstance(f9, dict) else (len(f9), f9[0]))
except Exception as e: print("f9", e)
