"""Mini D5: the memorising U-Net (100 images per class) along its training run.
For each saved step S: copied share and copy ratio (out/mem_check_mem.jsonl), and the orthogonal-probe gain
(out/fmnist_net_gain_ladder{S}.json) against the exact gain: the net's onset (lowest noise down to which its gain stays
within a factor 2 of the exact gain), its gain at the lowest noise, the share of pairs it stretches there, and
Gamma = 2 * integral of (g - 1) d ln(sigma) from the lowest noise up to the fine window.
Writes out/d5_ladder.json."""
import glob, json, math, os, re
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
W_F = next(x["w_fine"] for x in json.load(open(os.path.join(OUT, "phase2_table.json"))) if x["tag"] == "fmnist_cond_s2c2_n100")


def onset(s, ge, gn, fac=2.0):
    """scan from high noise down; first noise where the net leaves the exact gain by more than fac, log-interpolated"""
    lr = np.log(np.maximum(ge, 1e-9) / np.maximum(gn, 1e-9))
    for i in range(len(s) - 2, -1, -1):
        if abs(lr[i]) > math.log(fac) >= abs(lr[i + 1]):
            f = (math.log(fac) - abs(lr[i + 1])) / (abs(lr[i]) - abs(lr[i + 1]))
            return math.exp(math.log(s[i + 1]) + f * (math.log(s[i]) - math.log(s[i + 1])))
    return None if abs(lr[0]) > math.log(fac) else float(s[0])


def cross1(s, g):
    """lowest noise where the gain falls through 1 going up in noise, log-interpolated"""
    for i in range(len(s) - 1):
        if g[i] > 1 >= g[i + 1]:
            f = (g[i] - 1) / (g[i] - g[i + 1])
            return math.exp(math.log(s[i]) + f * (math.log(s[i + 1]) - math.log(s[i])))
    return None


def gamma(s, g, top):
    ls = np.log(s); keep = s <= top
    x = np.append(ls[keep], math.log(top)); y = np.append(g[keep], np.interp(math.log(top), ls, g))
    return float(2 * np.trapz(y - 1, x))


mem = {}
for f in [os.path.join(OUT, "mem_check_mem.jsonl")] + glob.glob(os.path.join(OUT, "mem_check_mem[0-9]*.jsonl")):
    if not os.path.exists(f): continue
    for line in open(f):
        r = json.loads(line)
        if r["steps"] not in mem or "share_third" in r: mem[r["steps"]] = r

rows = []
for f in sorted(glob.glob(os.path.join(OUT, "fmnist_net_gain_ladder*.json")), key=lambda p: int(re.findall(r"ladder(\d+)", p)[0])):
    S = int(re.findall(r"ladder(\d+)", f)[0]); G = json.load(open(f))["gain_orth"]
    nm = f"mem{S}"; s = np.array([x["sigma"] for x in G[nm]])
    gn = np.array([x["g_med"] for x in G[nm]]); ge = np.array([x["g_med"] for x in G["exact"]])
    on = onset(s, ge, gn)
    row = dict(step=S, share=mem.get(S, {}).get("share"), share_third=mem.get(S, {}).get("share_third"), rho_med=mem.get(S, {}).get("rho_med"),
               onset_w=None if on is None else on / W_F, g_low=float(gn[0]), above1_low=G[nm][0]["share_g_above_1"],
               gamma=gamma(s, gn, W_F), g=gn.tolist(), sigma_w=(s / W_F).tolist(),
               cross1_w=None if cross1(s, gn) is None else cross1(s, gn) / W_F, cross1_exact_w=None if cross1(s, ge) is None else cross1(s, ge) / W_F)
    rows.append(row)
    print(f"step {S:6d} | copied {row['share'] if row['share'] is not None else float('nan'):.2f} rho_med {row['rho_med'] if row['rho_med'] is not None else float('nan'):.2f}"
          f" near {row['share_third'] if row['share_third'] is not None else float('nan'):.2f} | onset {row['onset_w'] if row['onset_w'] is not None else float('nan'):.2f} w_f | g at {s[0] / W_F:.2f} w_f {row['g_low']:.2f}"
          f" (stretch share {row['above1_low']:.2f}) | Gamma {row['gamma']:+.2f} | g = 1 at {row['cross1_w'] or float('nan'):.2f} w_f (exact {row['cross1_exact_w'] or float('nan'):.2f})")
    print("   g/w_f: " + " ".join(f"{a:.2f}:{b:.2f}" for a, b in zip(s / W_F, gn)))
if rows:
    print("   exact: " + " ".join(f"{a:.2f}:{b:.2f}" for a, b in zip(s / W_F, ge)))
json.dump(dict(w_fine=W_F, rows=rows), open(os.path.join(OUT, "d5_ladder.json"), "w"), indent=1)
