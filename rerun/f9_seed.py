"""Seed control (PLAN.md F9): the 100-per-class U-Net retrained at init seeds 1 and 2 on the same 400 images, against
seed 0 (gen100). Gains from out/fmnist_net_gain_size100.json and out/fmnist_net_gain_seed100.json, copy checks from
out/mem_check_{net}.jsonl, M_eff from out/mode_count.json, tr J and tail copy ratios from out/jac_tail.json, best far
interpolants from out/f4_near.json. Onset, gain = 1 point and Gamma as in d5_ladder.py. Reports each quantity's spread
over the 3 seeds next to its change under weight decay (F5) and width (F7). Writes out/f9_seed.json."""
import json, math, os, re
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
src = open(os.path.join(HERE, "d5_ladder.py")).read(); ns = {}
exec(src[src.index("def onset"):src.index("mem = {}")], {"np": np, "math": math}, ns)
onset, cross1, gamma = ns["onset"], ns["cross1"], ns["gamma"]
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
W = P2["fmnist_cond_s2c2_n100"]["w_fine"]
ld = lambda f: json.load(open(os.path.join(OUT, f))) if os.path.exists(os.path.join(OUT, f)) else {}
MC = {r["net"]: r for r in (ld("mode_count.json") if isinstance(ld("mode_count.json"), list) else ld("mode_count.json").get("rows", []))}
JT, F4 = ld("jac_tail.json"), ld("f4_near.json")
NETS = [("gen100", 0, "size100", "d3n100"), ("gen100s1", 1, "seed100", "d3s1"), ("gen100s2", 2, "seed100", "d3s2"),
        ("gen100wd03", None, "wd100", "d3wd03"), ("gen100wd1", None, "wd100", "d3wd1"), ("gen100wd3", None, "wd100", "d3wd3"),
        ("gen100c32", None, "ch100", "d3c32"), ("gen100c48", None, "ch100", "d3c48")]
rows = []
for net, seed, tag, sw in NETS:
    f = os.path.join(OUT, f"fmnist_net_gain_{tag}.json")
    if not os.path.exists(f): print(f"{net}: no gain file yet"); continue
    G = json.load(open(f))["gain_orth"]
    if net not in G: print(f"{net} not in {tag}"); continue
    s = np.array([x["sigma"] for x in G["exact"]]); ge = np.array([x["g_med"] for x in G["exact"]]); g = np.array([x["g_med"] for x in G[net]])
    on = onset(s, ge, g); c1 = cross1(s, g)
    mc = os.path.join(OUT, f"mem_check_{net}.jsonl"); m = json.loads(open(mc).readlines()[-1]) if os.path.exists(mc) else {}
    lg = os.path.join(OUT, f"fmnist_net_train_{net}.log"); loss = None
    if os.path.exists(lg):
        L = re.findall(r"step (\d+)/\d+ loss ([0-9.]+)", open(lg).read()); loss = float(L[-1][1]) if L else None
    jt = {r["r0_w"]: r for r in JT.get(net, {}).get("rows", [])}
    bf = (F4.get(sw) or {}).get("best_far")
    r = dict(net=net, seed=seed, loss=loss, onset_w=on and on / W, g_low=float(g[0]), gamma=gamma(s, g, W), cross1_w=c1 and c1 / W,
             M_eff=MC.get(net, {}).get("M_eff"), copies=m.get("share"), near=m.get("share_third"), rho_med=m.get("rho_med"),
             trJ_003=jt.get(0.03, {}).get("trJ_med"), rho_015=jt.get(0.15, {}).get("rho_med"), copies_0003=jt.get(0.003, {}).get("copies"),
             best_far=bf and bf["far_itp"], best_far_w=bf and bf["r0_w"])
    rows.append(r)
    print(f"{net:11s} seed {seed} | loss {loss} | onset {r['onset_w'] and round(r['onset_w'], 2)} | Gamma {r['gamma']:+.2f} | M_eff {r['M_eff']} | "
          f"copies {r['copies']} near {r['near']} | trJ(0.03) {r['trJ_003']} rho(0.15) {r['rho_015']} copies(0.003) {r['copies_0003']} | best far {r['best_far']}")
seeds = [r for r in rows if r["seed"] is not None]
spread = {}
if len(seeds) >= 2:
    for k in ("loss", "onset_w", "gamma", "M_eff", "copies", "near", "rho_med", "trJ_003", "rho_015", "copies_0003", "best_far"):
        v = [r[k] for r in seeds if r[k] is not None]
        if len(v) >= 2: spread[k] = dict(min=min(v), max=max(v), range=max(v) - min(v), sd=float(np.std(v, ddof=1)))
    print("seed spread", {k: round(v["range"], 3) for k, v in spread.items()})
json.dump(dict(rows=rows, seed_spread=spread), open(os.path.join(OUT, "f9_seed.json"), "w"), indent=1)
