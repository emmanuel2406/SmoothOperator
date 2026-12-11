import json, math, os, numpy as np
OUT = "/Users/davinyin1/Downloads/CS 2243/project/rerun/out"
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
W = P2["fmnist_cond_s2c2_n100"]["w_fine"]; print("w_fine n100", W)
for t in ("d2", "d2x"):
    J = json.load(open(os.path.join(OUT, f"fmnist_net_switch_{t}.json"))); z = np.load(os.path.join(OUT, f"fmnist_net_switch_{t}_outputs.npz"))
    print(t, "above", J["above"], "below", J["below"], "N_ref", J["N_ref"], "scales", {k: round(v, 3) for k, v in J["scales"].items()}, "best", J["best"])
    rows = []
    for r in J["rows"]:
        key = f"k0_r{r['r0']:.3f}"
        rho = z[key + "_rho"]; cat = z[key + "_cat"]
        rows.append((r["r0"] / W, r["I"], r["L"], r["mem"], float(np.mean(rho < 1/3)), float(np.median(rho)), r["rho_med"], r["same_top1"], float((cat == 2).mean()), float((cat == 0).mean()), float((cat == 1).mean()), len(rho), float((rho < 0.025).mean()), r["L_noswitch"], r["mem_noswitch"], r["I_noswitch"]))
    print(" r0/w    I     L    mem   near  rho_med(npz) rho_med(json) same | I(cat) L(cat) mem(cat) n  share(rho<.025) | L_nosw mem_nosw I_nosw")
    for x in rows: print("  " + " ".join(f"{v:.3f}" if isinstance(v, float) else str(v) for v in x))
    s = [(x[0], x[7]) for x in rows]
    half = next((math.exp(math.log(a0) + (h0 - 0.5) / (h0 - h1) * (math.log(a1) - math.log(a0))) for (a0, h0), (a1, h1) in zip(s, s[1:]) if h0 >= 0.5 > h1), None)
    print("  same falls through 1/2 at", half, "; min L over onsets", min(x[2] for x in rows[:-1]), "min L incl throughout", min(x[2] for x in rows))
d2 = json.load(open(os.path.join(OUT, "d2_table.json")))
print("d2_table alone:", d2["alone"], "same_half", {k: v["same_half_w"] for k, v in d2["runs"].items()})
for t in ("d2", "d2x"):
    s = json.load(open(os.path.join(OUT, f"d3_split_{t}.json")))
    print(t, "split:", [(round(x["r0"] / W, 2), round(x["L"], 3), round(x["class_change"], 3), round(x["conf_lost"], 3)) for x in s[:4]])
for f in ("mem_check_mem_final.jsonl", "mem_check_reg.jsonl", "mem_check_d2ref.log"):
    print(f, open(os.path.join(OUT, f)).read().strip())
for f in ("fmnist_net_train_mem.log", "fmnist_net_train_reg.log"):
    print(f); print(open(os.path.join(OUT, f)).read().strip()[-700:])
