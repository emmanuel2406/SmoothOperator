import json, math, os, numpy as np
OUT = "/Users/davinyin1/Downloads/CS 2243/project/rerun/out"
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
WF = {100: "n100", 300: "n300", 1000: "n1000", 3000: "n3000", 6000: "full"}
def onset(s, ge, gn, fac=2.0):
    lr = np.abs(np.log(ge / gn)); L = math.log(fac)
    for i in range(len(s) - 2, -1, -1):
        if lr[i] > L >= lr[i + 1]:
            f = (L - lr[i + 1]) / (lr[i] - lr[i + 1]); return math.exp(math.log(s[i + 1]) + f * (math.log(s[i]) - math.log(s[i + 1])))
def gamma(s, g, top, lo=None):
    ls = np.log(s); keep = s <= top
    x = np.append(ls[keep], math.log(top)); y = np.append(g[keep], np.interp(math.log(top), ls, g))
    if lo is not None:
        k2 = x >= math.log(lo); x = np.insert(x[k2], 0, math.log(lo)); y = np.insert(y[k2], 0, np.interp(math.log(lo), ls, g))
    return float(2 * np.trapz(y - 1, x))
NETS = [(f"mem{S}", f"ladder{S}", f"mem{S}", 100) for S in range(3000, 13000, 1000)]
NETS += [("reg", "n100", "reg", 100), ("gen100", "size100", "gen100", 100), ("gen300", "size300", "gen300", 300), ("gen1000", "size1000", "gen1000", 1000), ("gen3k", "size3000", "gen3k", 3000), ("gen", "full", "gen", 6000),
         ("gen100wd03", "wd100", "gen100wd03", 100), ("gen100wd1", "wd100", "gen100wd1", 100), ("gen100wd3", "wd100", "gen100wd3", 100), ("gen100c32", "ch100", "gen100c32", 100), ("gen100c48", "ch100", "gen100c48", 100)]
print(f"{'net':11s} G[lowest,w_f] (reported)  G[lowest,onset]  G[0.21w,w_f]  G[0.29w,w_f]  g at lowest level")
flips = []
for lab, fn, key, n in NETS:
    G = json.load(open(os.path.join(OUT, f"fmnist_net_gain_{fn}.json")))["gain_orth"]; W = P2["fmnist_cond_s2c2_" + WF[n]]["w_fine"]
    s = np.array([x["sigma"] for x in G["exact"]]); ge = np.array([x["g_med"] for x in G["exact"]]); gn = np.array([x["g_med"] for x in G[key]])
    on = onset(s, ge, gn); g0 = gamma(s, gn, W); g1 = gamma(s, gn, on); g2 = gamma(s, gn, W, s[1]); g3 = gamma(s, gn, W, s[2])
    if g0 * g1 < 0: flips.append(lab)
    print(f"{lab:11s} {g0:+.3f}                   {g1:+.3f}           {g2:+.3f}        {g3:+.3f}        {gn[0]:.3f}")
print("sign flips when the upper limit is the net's own onset instead of the fine window:", flips)
