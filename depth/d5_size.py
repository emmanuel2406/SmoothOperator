"""D5 data-size knob: the general U-Net recipe on 100, 300, 1,000, 3,000 and 6,000 images per class.
Gain from out/fmnist_net_gain_size{n}.json (gen at 6,000: out/fmnist_net_gain_full.json), copy checks from
out/mem_check_{net}.jsonl, fine windows from out/phase2_table.json. Onset, gain = 1 point and Gamma as in d5_ladder.py.
Writes out/d5_size.json."""
import json, math, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
src = open(os.path.join(HERE, "d5_ladder.py")).read(); ns = {}
exec(src[src.index("def onset"):src.index("mem = {}")], {"np": np, "math": math}, ns)
onset, cross1, gamma = ns["onset"], ns["cross1"], ns["gamma"]
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
SIZES = [(100, "gen100", "size100", "fmnist_cond_s2c2_n100"), (300, "gen300", "size300", "fmnist_cond_s2c2_n300"),
         (1000, "gen1000", "size1000", "fmnist_cond_s2c2_n1000"), (3000, "gen3k", "size3000", "fmnist_cond_s2c2_n3000"),
         (6000, "gen", "full", "fmnist_cond_s2c2_full")]
rows = []
for n, net, tag, ctag in SIZES:
    f = os.path.join(OUT, f"fmnist_net_gain_{tag}.json")
    if not os.path.exists(f): print(f"{n:5d}: no gain file yet"); continue
    G = json.load(open(f))["gain_orth"]; W = P2[ctag]["w_fine"]; h = P2[ctag]["h_fine"]
    s = np.array([x["sigma"] for x in G["exact"]]); ge = np.array([x["g_med"] for x in G["exact"]]); g = np.array([x["g_med"] for x in G[net]])
    on = onset(s, ge, g); c1 = cross1(s, g); ce = cross1(s, ge)
    mc = os.path.join(OUT, f"mem_check_{net}.jsonl"); m = json.loads(open(mc).readlines()[-1]) if os.path.exists(mc) else {}
    r = dict(n=n, net=net, w_fine=W, h_fine=h, onset=on, onset_w=on and on / W, g_low=float(g[0]), sigma_low_w=float(s[0] / W),
             gamma=gamma(s, g, W), cross1_w=c1 and c1 / W, cross1_exact_w=ce and ce / W,
             copies=m.get("share"), near=m.get("share_third"), rho_med=m.get("rho_med"))
    rows.append(r)
    print(f"{n:5d} per class | fine window {W:.2f} | onset {on and round(on, 2)} = {r['onset_w'] and round(r['onset_w'], 2)} w_f | g at {r['sigma_low_w']:.2f} w_f {r['g_low']:.2f}"
          f" | Gamma {r['gamma']:+.2f} | g = 1 at {r['cross1_w'] and round(r['cross1_w'], 2)} w_f | near copies {m.get('share_third')} rho_med {m.get('rho_med')}")
if len(rows) >= 3:
    x = np.log([r["w_fine"] for r in rows if r["onset"]]); y = np.log([r["onset"] for r in rows if r["onset"]])
    sl = np.polyfit(x, y, 1)[0]; print(f"log onset against log fine window: slope {sl:.2f}, correlation {np.corrcoef(x, y)[0, 1]:.3f}")
json.dump(rows, open(os.path.join(OUT, "d5_size.json"), "w"), indent=1)
