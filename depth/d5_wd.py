"""D5 weight-decay knob: the general U-Net recipe on 100 images per class with AdamW weight decay 0, 0.3, 1 and 3.
Gains from out/fmnist_net_gain_size100.json (weight decay 0) and out/fmnist_net_gain_wd100.json, copy checks from
out/mem_check_{net}.jsonl, training loss from out/fmnist_net_train_{net}.log. Onset, gain = 1 point and Gamma as in
d5_ladder.py. Model onset from the simplex probe gain of Proposition 12 (out/theory_ext2_check.json, key probe).
Writes out/d5_wd.json."""
import json, math, os, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
src = open(os.path.join(HERE, "d5_ladder.py")).read(); ns = {}
exec(src[src.index("def onset"):src.index("mem = {}")], {"np": np, "math": math}, ns)
onset, cross1, gamma = ns["onset"], ns["cross1"], ns["gamma"]
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
W = P2["fmnist_cond_s2c2_n100"]["w_fine"]
probe = {r["net"]: r for r in json.load(open(os.path.join(OUT, "theory_ext2_check.json")))["probe"]}
model = np.array(probe["gen100"]["model"])
rows = []
for wd, net, tag in [(0.0, "gen100", "size100"), (0.3, "gen100wd03", "wd100"), (1.0, "gen100wd1", "wd100"), (3.0, "gen100wd3", "wd100")]:
    f = os.path.join(OUT, f"fmnist_net_gain_{tag}.json")
    if not os.path.exists(f): print(f"wd {wd}: no gain file yet"); continue
    G = json.load(open(f))["gain_orth"]
    if net not in G: print(f"wd {wd}: {net} not in {tag}"); continue
    s = np.array([x["sigma"] for x in G["exact"]]); ge = np.array([x["g_med"] for x in G["exact"]]); g = np.array([x["g_med"] for x in G[net]])
    on = onset(s, ge, g); c1 = cross1(s, g); onm = onset(s / W, model, g)
    mc = os.path.join(OUT, f"mem_check_{net}.jsonl"); m = json.loads(open(mc).readlines()[-1]) if os.path.exists(mc) else {}
    lg = os.path.join(OUT, f"fmnist_net_train_{net}.log"); loss = None
    if os.path.exists(lg):
        L = re.findall(r"step (\d+)/\d+ loss ([0-9.]+)", open(lg).read()); loss = float(L[-1][1]) if L else None
    r = dict(wd=wd, net=net, loss=loss, onset_w=on and on / W, onset_model_w=onm, g_low=float(g[0]), sigma_low_w=float(s[0] / W),
             g_112=float(np.interp(math.log(1.12 * W), np.log(s), g)), gamma=gamma(s, g, W), cross1_w=c1 and c1 / W,
             copies=m.get("share"), near=m.get("share_third"), rho_med=m.get("rho_med"))
    rows.append(r)
    print(f"wd {wd:4.1f} | loss {loss} | onset {r['onset_w'] and round(r['onset_w'], 2)} fine windows, model {onm and round(onm, 2)}"
          f" | gain at {r['sigma_low_w']:.2f} w_f {r['g_low']:.2f}, at 1.12 w_f {r['g_112']:.2f} | Gamma {r['gamma']:+.2f}"
          f" | g = 1 at {r['cross1_w'] and round(r['cross1_w'], 2)} | copies {m.get('share')} near {m.get('share_third')} rho_med {m.get('rho_med')}")
json.dump(rows, open(os.path.join(OUT, "d5_wd.json"), "w"), indent=1)
