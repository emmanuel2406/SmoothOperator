import json, math, os, glob, re, sys
import numpy as np
OUT = "/Users/davinyin1/Downloads/CS 2243/project/depth/out"
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
WF = {100: P2["fmnist_cond_s2c2_n100"]["w_fine"], 300: P2["fmnist_cond_s2c2_n300"]["w_fine"], 1000: P2["fmnist_cond_s2c2_n1000"]["w_fine"],
      3000: P2["fmnist_cond_s2c2_n3000"]["w_fine"], 6000: P2["fmnist_cond_s2c2_full"]["w_fine"]}
HF = {100: P2["fmnist_cond_s2c2_n100"]["h_fine"], 6000: P2["fmnist_cond_s2c2_full"]["h_fine"]}
print("w_fine", WF, "h_fine", HF)

def onset(s, ge, gn, fac=2.0):
    lr = np.log(np.maximum(ge, 1e-9) / np.maximum(gn, 1e-9))
    L = math.log(fac)
    for i in range(len(s) - 2, -1, -1):
        if abs(lr[i]) > L >= abs(lr[i + 1]):
            f = (L - abs(lr[i + 1])) / (abs(lr[i]) - abs(lr[i + 1]))
            return math.exp(math.log(s[i + 1]) + f * (math.log(s[i]) - math.log(s[i + 1])))
    return None if abs(lr[0]) > L else float(s[0])

def cross1(s, g):
    for i in range(len(s) - 1):
        if g[i] > 1 >= g[i + 1]:
            f = (g[i] - 1) / (g[i] - g[i + 1])
            return math.exp(math.log(s[i]) + f * (math.log(s[i + 1]) - math.log(s[i])))
    return None

def gamma(s, g, top):
    ls = np.log(s); keep = s <= top
    x = np.append(ls[keep], math.log(top)); y = np.append(g[keep], np.interp(math.log(top), ls, g))
    return float(2 * np.trapz(y - 1, x))

NETS = []  # (label, file, netkey, n)
for S in range(3000, 13000, 1000): NETS.append((f"mem{S}", f"fmnist_net_gain_ladder{S}.json", f"mem{S}", 100))
NETS += [("reg (n100.json)", "fmnist_net_gain_n100.json", "reg", 100),
         ("gen100", "fmnist_net_gain_size100.json", "gen100", 100), ("gen300", "fmnist_net_gain_size300.json", "gen300", 300),
         ("gen1000", "fmnist_net_gain_size1000.json", "gen1000", 1000), ("gen3k", "fmnist_net_gain_size3000.json", "gen3k", 3000),
         ("gen (full.json GPU)", "fmnist_net_gain_full.json", "gen", 6000),
         ("gen100wd03", "fmnist_net_gain_wd100.json", "gen100wd03", 100), ("gen100wd1", "fmnist_net_gain_wd100.json", "gen100wd1", 100),
         ("gen100wd3", "fmnist_net_gain_wd100.json", "gen100wd3", 100),
         ("gen100c32", "fmnist_net_gain_ch100.json", "gen100c32", 100), ("gen100c48", "fmnist_net_gain_ch100.json", "gen100c48", 100)]
EXTRA = [("gen (full_cpu.json)", "fmnist_net_gain_full_cpu.json", "gen", 6000), ("mem (n100.json)", "fmnist_net_gain_n100.json", None, 100)]
for f in sorted(glob.glob(os.path.join(OUT, "fmnist_net_gain_*.json"))):
    G = json.load(open(f)); print(os.path.basename(f), "keys", list(G.keys()), "nets", list(G["gain_orth"].keys()), "h_med", round(G["h_med"], 4), "sig0", round(G["sigmas"][0], 4), "sigN", round(G["sigmas"][-1], 3), len(G["sigmas"]))

FACS = [1.6, 2 ** 0.8, 2.0, 2 ** 1.2, 2.4]
def row(label, fn, key, n, allkeys=False):
    G = json.load(open(os.path.join(OUT, fn)))["gain_orth"]; W = WF[n]
    s = np.array([x["sigma"] for x in G["exact"]]); ge = np.array([x["g_med"] for x in G["exact"]])
    gn = np.array([x["g_med"] for x in G[key]])
    ons = [onset(s, ge, gn, f) for f in FACS]
    lr = np.abs(np.log(ge / gn))
    c1 = cross1(s, gn); ce = cross1(s, ge)
    return dict(label=label, file=fn, n=n, on=[o and o / W for o in ons], gamma=gamma(s, gn, W), g0=gn[0], s0=s[0] / W, c1=c1 and c1 / W, ce=ce and ce / W,
                g112=float(np.interp(math.log(1.12 * W), np.log(s), gn)), lr=lr, s=s / W, gn=gn, ge=ge, G=G, key=key)
rows = [row(*x) for x in NETS]
print("\nfacs", [round(f, 3) for f in FACS])
print(f"{'net':22s} {'on@1.6':>7s} {'on@1.74':>7s} {'on@2.0':>7s} {'on@2.30':>7s} {'on@2.4':>7s} | Gamma  g_low  s_low  g=1   exact g=1  g@1.12")
for r in rows:
    print(f"{r['label']:22s} " + " ".join(f"{(o if o is not None else float('nan')):7.3f}" for o in r["on"]) + f" | {r['gamma']:+.3f} {r['g0']:.3f} {r['s0']:.3f} {(r['c1'] or float('nan')):.3f} {(r['ce'] or float('nan')):.3f} {r['g112']:.3f}")
for j, f in enumerate(FACS):
    v = [r["on"][j] for r in rows]
    print(f"fac {f:.3f}: n={sum(o is not None for o in v)} min {min(o for o in v if o is not None):.3f} max {max(o for o in v if o is not None):.3f}")
    v3 = [r["on"][j] for r in rows if r["n"] >= 300]; v1 = [r["on"][j] for r in rows if r["n"] == 100]
    print(f"     n>=300: {min(v3):.3f}..{max(v3):.3f}   n=100 (17 nets): {min(v1):.3f}..{max(v1):.3f}")
print("\n|log(exact/net)| per level (level in fine windows : ratio exact/net)")
for r in rows:
    print(r["label"], " ".join(f"{a:.2f}:{math.exp(b) if e>=g else -math.exp(b):.2f}" for a, b, e, g in zip(r["s"], r["lr"], r["ge"], r["gn"])))
print("\nextra")
for x in EXTRA:
    if x[2] is None:
        G = json.load(open(os.path.join(OUT, x[1])))["gain_orth"]
        for k in G:
            if k not in ("exact",) and not k.startswith("spl"):
                r = row(k + " (n100.json)", x[1], k, 100)
                print(f"{r['label']:22s} " + " ".join(f"{(o if o is not None else float('nan')):7.3f}" for o in r["on"]) + f" | {r['gamma']:+.3f} {r['g0']:.3f} {r['s0']:.3f} {(r['c1'] or float('nan')):.3f} {(r['ce'] or float('nan')):.3f} {r['g112']:.3f}")
    else:
        r = row(*x)
        print(f"{r['label']:22s} " + " ".join(f"{(o if o is not None else float('nan')):7.3f}" for o in r["on"]) + f" | {r['gamma']:+.3f} {r['g0']:.3f} {r['s0']:.3f} {(r['c1'] or float('nan')):.3f} {(r['ce'] or float('nan')):.3f} {r['g112']:.3f}")
