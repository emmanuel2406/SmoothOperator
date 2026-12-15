import json, os, math, numpy as np
OUT = "/Users/davinyin1/Downloads/CS 2243/project/rerun/out"
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
L = json.load(open(os.path.join(OUT, "mixture_ladder.json")))
print("ladder keys", list(L.keys()), "row keys", list(L["100"]["rows"][0].keys()), "top keys", list(L["100"].keys()))
for n, v in L.items():
    rows = sorted(v["rows"], key=lambda r: r["M"])
    print(f"set {n}: " + "  ".join(f"M{r['M']}:split {r.get('split', float('nan')):.3f} G {r['gamma']:+.3f} on {r.get('onset') if r.get('onset') is None else round(r['onset'],3)}" for r in rows))
    neg = [r for r in rows if r["gamma"] < 0]; pos = [r for r in rows if r["gamma"] > 0]
    print(f"    largest M with G<0: {neg[-1]['M']} split {neg[-1].get('split'):.3f} G {neg[-1]['gamma']:+.3f} | smallest M with G>0: {pos and (pos[0]['M'], round(pos[0].get('split', float('nan')), 3), round(pos[0]['gamma'], 3))}; max split among G<0 {max(r.get('split', 0) for r in neg):.3f}; any G<0 above a G>0 M? {[r['M'] for r in neg if pos and r['M'] > pos[0]['M']]}")
mc = json.load(open(os.path.join(OUT, "mode_count.json")))
for r in mc:
    print(f"mode_count n {r['n']} {r['net']:11s} M_eff {r['M_eff'] and round(r['M_eff'], 2)} img/mode {r['images_per_mode'] and round(r['images_per_mode'], 2)} split@ {r['split_at_M_eff'] and round(r['split_at_M_eff'], 3)} gamma {r['gamma'] and round(r['gamma'], 3)} near {r['near']}")
    if r["net"] == "gen": print("     ratio_by_M", {k: round(v, 3) for k, v in r["ratio_by_M"].items()})
# M=64 at 6000
r64 = [r for r in L["6000"]["rows"] if r["M"] == 64][0]; print("6000 M64:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r64.items() if not isinstance(v, list)})
sg = json.load(open(os.path.join(OUT, "split_gain.json"))); print("split_gain keys", list(sg.keys()), [list(v.keys())[:6] if isinstance(v, dict) else type(v) for v in sg.values()][:2])
# tails on the full set
W = P2["fmnist_cond_s2c2_full"]["w_fine"]
runs = {t: json.load(open(os.path.join(OUT, f"fmnist_net_switch_{t}.json"))) for t in ("w_full", "w_fullM16", "w_fullM64", "w_fullM256", "d3")}
z = np.load(os.path.join(OUT, "fmnist_net_switch_d3_outputs.npz"))
print("r0/w | I: M1 M16 M64 net | near: M1 M16 M64 net | rho: M64 net | dI(M64-net) drho")
for i, r in enumerate(runs["d3"]["rows"][:-1]):
    a, b, c = runs["w_full"]["rows"][i], runs["w_fullM16"]["rows"][i], runs["w_fullM64"]["rows"][i]
    assert abs(a["r0"] - r["r0"]) < 1e-9
    nn = float((z[f"k0_r{r['r0']:.3f}_rho"] < 1 / 3).mean())
    print(f"  {r['r0']/W:.3f} | {a['I']:.3f} {b['I']:.3f} {c['I']:.3f} {r['I']:.3f} | {a['near']:.3f} {b['near']:.3f} {c['near']:.3f} {nn:.3f} | {c['rho_med']:.3f} {r['rho_med']:.3f} | {c['I']-r['I']:+.3f} {c['rho_med']-r['rho_med']:+.3f} | L64 {c['L']:.3f} pairI {c.get('pair_I')}")
# 64-comp far interpolants with L<=0.1
for t in ("w_fullM64", "w_fullM256"):
    zz = np.load(os.path.join(OUT, f"fmnist_net_switch_{t}_outputs.npz")); best = None
    for r in runs[t]["rows"][:-1]:
        key = f"k0_r{r['r0']:.3f}"; rho = zz[key + "_rho"]; cat = zz[key + "_cat"]; far = float(((cat == 2) & (rho >= 1 / 3)).mean())
        if r["L"] <= 0.1 and (best is None or far > best[0]): best = (far, r["r0"] / W, r["L"])
    print(t, "best far itp with L<=0.1:", best, "near at lowest onset", runs[t]["rows"][0]["near"])
