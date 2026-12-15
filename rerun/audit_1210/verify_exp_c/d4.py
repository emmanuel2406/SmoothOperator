import json, math, os, numpy as np
OUT = "/Users/davinyin1/Downloads/CS 2243/project/rerun/out"
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
def gamma(s, g, top):
    ls = np.log(s); keep = s <= top
    x = np.append(ls[keep], math.log(top)); y = np.append(g[keep], np.interp(math.log(top), ls, g))
    return float(2 * np.trapz(y - 1, x))
def show(fn, wtag, nets):
    G = json.load(open(os.path.join(OUT, fn))); W = P2[wtag]["w_fine"]; h = G["h_med"]
    print("==", fn, "w_fine", round(W, 4), "h_med", round(h, 4), "h_fine(scales)", round(G["sigmas"][0] / 0.1, 4))
    s = np.array(G["sigmas"])
    print("  sigma/w  :", " ".join(f"{v:7.3f}" for v in s / W))
    print("  sigma/h  :", " ".join(f"{v:7.3f}" for v in s / h))
    for probe in ("gain_orth", "gain"):
        for nm in ["exact", "spl_0.5", "spl_1", "spl_2"] + nets:
            L = G[probe][nm]
            print(f"  {probe:9s} {nm:8s} g_med:", " ".join(f"{x['g_med']:7.3f}" for x in L))
            if nm in nets or nm == "exact":
                print(f"  {probe:9s} {nm:8s} >1 shr:", " ".join(f"{x['share_g_above_1']:7.3f}" for x in L))
            if nm.startswith("spl"):
                print(f"  {probe:9s} {nm:8s} keff  :", " ".join(f"{x['keff_med']:7.3f}" for x in L))
    for nm in nets:
        d = max(abs(a["g_med"] - b["g_med"]) for a, b in zip(G["gain"][nm], G["gain_orth"][nm]))
        print(f"  {nm}: max |g_full - g_orth| = {d:.4f}")
        g = np.array([x["g_med"] for x in G["gain_orth"][nm]]); print(f"  {nm}: Gamma to w_fine {gamma(s, g, W):+.3f}")
    return G, W
G, W = show("fmnist_net_gain_full_cpu.json", "fmnist_cond_s2c2_full", ["gen"])
G2, _ = show("fmnist_net_gain_full.json", "fmnist_cond_s2c2_full", ["gen"])
a = np.array([x["g_med"] for x in G["gain_orth"]["gen"]]); b = np.array([x["g_med"] for x in G2["gain_orth"]["gen"]])
print("GPU vs CPU gen max rel diff", np.max(np.abs(a / b - 1)), "full-probe", np.max(np.abs(np.array([x["g_med"] for x in G["gain"]["gen"]]) / np.array([x["g_med"] for x in G2["gain"]["gen"]]) - 1)))
a = np.array([x["g_med"] for x in G["gain_orth"]["exact"]]); b = np.array([x["g_med"] for x in G2["gain_orth"]["exact"]]); print("exact GPU vs CPU", np.max(np.abs(a / b - 1)))
G3, W3 = show("fmnist_net_gain_n100.json", "fmnist_cond_s2c2_n100", ["mem", "reg"])
G4 = json.load(open(os.path.join(OUT, "fmnist_net_gain_ladder12000.json")))
a = np.array([x["g_med"] for x in G3["gain_orth"]["mem"]]); b = np.array([x["g_med"] for x in G4["gain_orth"]["mem12000"]]); print("mem GPU(n100) vs CPU ladder12000 max rel diff", np.max(np.abs(a / b - 1)))
# exact isolated-pair expectation h^2/sigma^2 at lowest level
s0 = G["sigmas"][0]; print("h_med^2/s0^2 =", (G["h_med"] / s0) ** 2, " h_fine^2/s0^2 = 100; s0/h_med =", s0 / G["h_med"])
