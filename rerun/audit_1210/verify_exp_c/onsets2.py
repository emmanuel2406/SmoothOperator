import json, math, os, numpy as np
OUT = "/Users/davinyin1/Downloads/CS 2243/project/rerun/out"
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
WF = {100: "n100", 300: "n300", 1000: "n1000", 3000: "n3000", 6000: "full"}
probe = {r["net"]: r for r in json.load(open(os.path.join(OUT, "theory_ext2_check.json")))["probe"]}
def onset(s, ge, gn, fac=2.0, loglog=True):
    lr = np.abs(np.log(np.maximum(ge, 1e-9) / np.maximum(gn, 1e-9))); L = math.log(fac)
    for i in range(len(s) - 2, -1, -1):
        if lr[i] > L >= lr[i + 1]:
            if loglog:
                f = (L - lr[i + 1]) / (lr[i] - lr[i + 1]); return math.exp(math.log(s[i + 1]) + f * (math.log(s[i]) - math.log(s[i + 1]))), (s[i], s[i + 1])
            # linear in sigma, linear in ratio
            ra, rb = math.exp(lr[i]), math.exp(lr[i + 1]); f = (fac - rb) / (ra - rb); return s[i + 1] + f * (s[i] - s[i + 1]), (s[i], s[i + 1])
    return None, None
NETS = [(f"mem{S}", f"ladder{S}", f"mem{S}", 100, f"mem{S}") for S in range(3000, 13000, 1000)]
NETS += [("reg", "n100", "reg", 100, "reg"), ("gen100", "size100", "gen100", 100, "gen100"), ("gen300", "size300", "gen300", 300, "gen300"), ("gen1000", "size1000", "gen1000", 1000, "gen1000"),
         ("gen3k", "size3000", "gen3k", 3000, "gen3k"), ("gen", "full", "gen", 6000, "gen"), ("gen100wd03", "wd100", "gen100wd03", 100, "gen100"), ("gen100wd1", "wd100", "gen100wd1", 100, "gen100"),
         ("gen100wd3", "wd100", "gen100wd3", 100, "gen100"), ("gen100c32", "ch100", "gen100c32", 100, "gen100"), ("gen100c48", "ch100", "gen100c48", 100, "gen100")]
res = []
print(f"{'net':11s} {'file':28s} meas@2  bracket(fw)      lin-interp  q25    q75   | model@1.6 @2 @2.4 | meas-model")
for lab, fn, key, n, pk in NETS:
    G = json.load(open(os.path.join(OUT, f"fmnist_net_gain_{fn}.json")))["gain_orth"]; W = P2["fmnist_cond_s2c2_" + WF[n]]["w_fine"]
    s = np.array([x["sigma"] for x in G["exact"]]) / W
    ge = np.array([x["g_med"] for x in G["exact"]]); gn = np.array([x["g_med"] for x in G[key]])
    o, br = onset(s, ge, gn); ol, _ = onset(s, ge, gn, loglog=False)
    o25, _ = onset(s, np.array([x["g_q25"] for x in G["exact"]]), np.array([x["g_q25"] for x in G[key]]))
    o75, _ = onset(s, np.array([x["g_q75"] for x in G["exact"]]), np.array([x["g_q75"] for x in G[key]]))
    model = np.array(probe[pk]["model"]); assert np.allclose(np.array(probe[pk]["sigma_w"]), s, atol=1e-6)
    om = [onset(s, model, gn, f)[0] for f in (1.6, 2.0, 2.4)]
    res.append(dict(lab=lab, o=o, ol=ol, o25=o25, o75=o75, om=om, n=n))
    fmt = lambda v: "  nan " if v is None else f"{v:6.3f}"
    print(f"{lab:11s} fmnist_net_gain_{fn+'.json':16s} {o:6.3f}  [{br[1]:.3f},{br[0]:.3f}]  {ol:6.3f}   {fmt(o25)} {fmt(o75)} | {fmt(om[0])} {fmt(om[1])} {fmt(om[2])} | {o - om[1]:+.3f}")
for k, name in (("o", "measured, median, log interp"), ("ol", "measured, linear interp"), ("o25", "measured, q25 curves"), ("o75", "measured, q75 curves")):
    v = [r[k] for r in res if r[k] is not None]; print(f"{name}: n {len(v)} range {min(v):.3f} .. {max(v):.3f}")
for j, f in enumerate((1.6, 2.0, 2.4)):
    v = [r["om"][j] for r in res if r["om"][j] is not None]; print(f"model onset fac {f}: n {len(v)} range {min(v):.3f} .. {max(v):.3f}")
d = [r["o"] - r["om"][1] for r in res]; print("measured - model: all", round(min(d), 3), round(max(d), 3), "| n=100 (17):", round(min(x["o"] - x["om"][1] for x in res if x["n"] == 100), 3), round(max(x["o"] - x["om"][1] for x in res if x["n"] == 100), 3), "| n>=300:", round(min(x["o"] - x["om"][1] for x in res if x["n"] > 100), 3), round(max(x["o"] - x["om"][1] for x in res if x["n"] > 100), 3))
