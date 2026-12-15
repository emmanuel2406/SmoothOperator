"""Effective mode count of each trained U-Net. For every net, the ratio of its gain to the gain of the mixture with M
k-means components per class (out/mixture_ladder.json), median over the probe levels below 1.3 fine windows. M_eff is
where that ratio crosses 1, interpolated in log M and log ratio. Also the share of nearest pairs split across
components at M_eff, and the net's Gamma and near copies. Writes out/mode_count.json."""
import json, math, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
L = json.load(open(os.path.join(OUT, "mixture_ladder.json")))
d5 = {r["net"]: r for r in json.load(open(os.path.join(OUT, "d5_size.json")))}
lad = {f"mem{r['step']}": r for r in json.load(open(os.path.join(OUT, "d5_ladder.json")))["rows"]}
wd = {r["net"]: r for r in json.load(open(os.path.join(OUT, "d5_wd.json")))} if os.path.exists(os.path.join(OUT, "d5_wd.json")) else {}
wd.update({r["net"]: r for r in json.load(open(os.path.join(OUT, "f7_width.json"))) if r["net"] != "gen100"} if os.path.exists(os.path.join(OUT, "f7_width.json")) else {})
wd.update({r["net"]: r for r in json.load(open(os.path.join(OUT, "f9_seed.json")))["rows"] if r["net"] in ("gen100s1", "gen100s2")} if os.path.exists(os.path.join(OUT, "f9_seed.json")) else {})
NETS = [(100, "size100", "gen100"), (100, "size100", "reg"), (100, "size100", "mem")]
NETS += [(100, f"ladder{st}", f"mem{st}") for st in range(3000, 12000, 1000)]
NETS += [(100, "wd100", nm) for nm in ("gen100wd03", "gen100wd1", "gen100wd3")]
NETS += [(100, "ch100", nm) for nm in ("gen100c32", "gen100c48")]
NETS += [(100, "seed100", nm) for nm in ("gen100s1", "gen100s2")]
NETS += [(300, "size300", "gen300"), (1000, "size1000", "gen1000"), (3000, "size3000", "gen3k"), (6000, "full", "gen")]
GAMMA_REG, NEAR_REG = -1.97, None
rows = []
for n, tag, net in NETS:
    f = os.path.join(OUT, f"fmnist_net_gain_{tag}.json")
    if str(n) not in L or not os.path.exists(f): continue
    G = json.load(open(f))["gain_orth"]
    if net not in G: continue
    lad_n = L[str(n)]; s_w = np.array(lad_n["sigma_w"]); keep = s_w < 1.3
    gn = np.array([x["g_med"] for x in G[net]])
    Ms = np.array([r["M"] for r in lad_n["rows"]], float)
    rat = np.array([float(np.median(gn[keep] / np.array(r["gain"])[keep])) for r in lad_n["rows"]])
    spl = np.array([r.get("split", np.nan) for r in lad_n["rows"]]); gam = np.array([r["gamma"] for r in lad_n["rows"]])
    order = np.argsort(Ms); Ms, rat, spl, gam = Ms[order], rat[order], spl[order], gam[order]
    m_eff = None; split_eff = None
    for i in range(len(Ms) - 1):
        if (rat[i] - 1) * (rat[i + 1] - 1) <= 0 and rat[i] != rat[i + 1]:
            f_ = (math.log(rat[i])) / (math.log(rat[i]) - math.log(rat[i + 1]))
            m_eff = math.exp(math.log(Ms[i]) + f_ * (math.log(Ms[i + 1]) - math.log(Ms[i])))
            split_eff = float(spl[i] + f_ * (spl[i + 1] - spl[i])); break
    info = d5.get(net) or lad.get(net) or wd.get(net) or {}
    gamma_net = info.get("gamma"); near = info.get("near", info.get("share_third"))
    if net == "reg": gamma_net = GAMMA_REG
    if net == "mem": gamma_net, near = lad.get("mem12000", {}).get("gamma"), lad.get("mem12000", {}).get("share_third")
    r = dict(n=n, net=net, M_eff=m_eff, images_per_mode=m_eff and n / m_eff, split_at_M_eff=split_eff, gamma=gamma_net, near=near,
             ratio_by_M={str(int(m)): float(x) for m, x in zip(Ms, rat)})
    rows.append(r)
    print(f"{n:5d} {net:11s} M_eff {m_eff and round(m_eff, 1)} per class | images per mode {r['images_per_mode'] and round(r['images_per_mode'], 2)}"
          f" | split at M_eff {split_eff and round(split_eff, 2)} | Gamma {gamma_net and round(gamma_net, 2)} | near copies {near}")
print()
for n, v in L.items():
    print(f"set {n}: M / split / Gamma: " + "  ".join(f"{r['M']}/{r.get('split', float('nan')):.2f}/{r['gamma']:+.2f}" for r in sorted(v["rows"], key=lambda r: r["M"])))
json.dump(rows, open(os.path.join(OUT, "mode_count.json"), "w"), indent=1)
