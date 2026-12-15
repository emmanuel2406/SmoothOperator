import json, math, os, numpy as np
OUT = "/Users/davinyin1/Downloads/CS 2243/project/depth/out"
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
WF = {"d3": P2["fmnist_cond_s2c2_full"]["w_fine"], "d3lo": P2["fmnist_cond_s2c2_full"]["w_fine"], "d3v": P2["fmnist_cond_s2c2_n3000"]["w_fine"]}
def up_cross(r, v, lev):
    for i in range(1, len(r)):
        if v[i - 1] < lev <= v[i]:
            f = (lev - v[i - 1]) / (v[i] - v[i - 1]); return math.exp(math.log(r[i - 1]) + f * (math.log(r[i]) - math.log(r[i - 1])))
    return None
for t in ("d3", "d3lo", "d3v"):
    W = WF[t]
    J = json.load(open(os.path.join(OUT, f"fmnist_net_switch_{t}.json"))); z = np.load(os.path.join(OUT, f"fmnist_net_switch_{t}_outputs.npz"))
    print(t, "w_fine", round(W, 4), "above", J["above"], "below", J["below"], "N_ref", J["N_ref"], "best", J["best"] and {k: round(v, 3) for k, v in J["best"].items() if k in ("r0", "I", "L")})
    rows = []
    print("  r0     r0/w    I     L    mem   near  far_itp rho_med same  n | I_nosw mem_nosw")
    for r in J["rows"]:
        key = f"k0_r{r['r0']:.3f}"; rho = z[key + "_rho"]; cat = z[key + "_cat"]
        near = float(np.mean(rho < 1/3)); far = float(((cat == 2) & (rho >= 1/3)).mean())
        rows.append(dict(r0=r["r0"], w=r["r0"] / W, I=r["I"], L=r["L"], mem=r["mem"], near=near, far=far, rho=float(np.median(rho)), same=r["same_top1"]))
        print(f"  {r['r0']:7.3f} {r['r0']/W:6.3f} {r['I']:.3f} {r['L']:.3f} {r['mem']:.3f} {near:.3f} {far:.3f} {np.median(rho):.3f} {r['same_top1']:.3f} {len(rho)} | {r['I_noswitch']:.3f} {r['mem_noswitch']:.3f}")
    rr = rows[:-1]
    s = [(x["w"], x["same"]) for x in rr]
    half = next((math.exp(math.log(a0) + (h0 - 0.5) / (h0 - h1) * (math.log(a1) - math.log(a0))) for (a0, h0), (a1, h1) in zip(s, s[1:]) if h0 >= 0.5 > h1), None)
    rl = up_cross([x["r0"] for x in rr], [x["L"] for x in rr], 0.1)
    ok = [x for x in rr if x["L"] <= 0.1]
    bi = max(ok, key=lambda x: x["I"]) if ok else None; bf = max(ok, key=lambda x: x["far"]) if ok else None
    print(f"  same half at {half}; L=0.1 at {rl and rl / W}; best I L<=0.1 {bi and (round(bi['I'],3), round(bi['w'],3))}; best far {bf and (round(bf['far'],3), round(bf['w'],3))}")
    first = next((x for x in rr if x["L"] > 0.1), None); print("  first onset with L>0.1:", first and round(first["w"], 3))
p3 = json.load(open(os.path.join(OUT, "phase3_table.json")))
for t in ("d3", "d3v", "d2", "d2x"):
    if t in p3:
        q = p3[t]; print(t, "phase3:", {k: ({kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in q.items()})
sp = json.load(open(os.path.join(OUT, "d3_split_d3.json")))
for x in sp: print("split d3", round(x["r0"], 3), round(x["r0"] / WF["d3"], 3), "L", round(x["L"], 3), "class_change", round(x["class_change"], 3), "conf_lost", round(x["conf_lost"], 3), "sum-L", round(x["class_change"] + x["conf_lost"] - x["L"], 4), "same", round(x["same_nn"], 3))
dn = json.load(open(os.path.join(OUT, "d3_near.json")))
for kap in (0.5, 1.0):
    rk = [r for r in dn["spl"] if r["kappa"] == kap and r["r0"] < 79]; ok = [r for r in rk if r["L"] <= 0.1]
    bi = max(ok, key=lambda r: r["I"]); bf = max(ok, key=lambda r: r["far_itp"])
    print("S-PL kappa", kap, "best I", round(bi["I"], 3), "at", round(bi["r0_w"], 3), "best far", round(bf["far_itp"], 3), "at", round(bf["r0_w"], 3), "n onsets", len(rk))
for t in ("d3lo", "d3", "d3v"):
    rk = [r for r in dn[t] if r["r0"] < 79]; ok = [r for r in rk if r["L"] <= 0.1]
    bi = max(ok, key=lambda r: r["I"]); bf = max(ok, key=lambda r: r["far_itp"])
    print("d3_near", t, "best I", round(bi["I"], 3), "at", round(bi["r0_w"], 3), "best far", round(bf["far_itp"], 3), "at", round(bf["r0_w"], 3))
for f in ("fmnist_net_train_gen.log", "fmnist_net_train_gen3k.log"):
    print(f); print(open(os.path.join(OUT, f)).read().strip()[:140], "...", open(os.path.join(OUT, f)).read().strip()[-260:])
