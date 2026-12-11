import json, os, math, numpy as np
OUT = "/Users/davinyin1/Downloads/CS 2243/project/rerun/out"
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
W = P2["fmnist_cond_s2c2_n100"]["w_fine"]
for t in ("w_n100", "w_n100M5", "w_n100M20", "w_n100M40", "w_n100M50", "w_n100M60", "w_n100M70", "w_n100M80"):
    J = json.load(open(os.path.join(OUT, f"fmnist_net_switch_{t}.json"))); rows = J["rows"][:-1]
    ok = [r for r in rows if r["L"] <= 0.1]; b = max(ok, key=lambda r: r["I"]) if ok else None
    r39 = min(rows, key=lambda r: abs(r["r0"] / W - 0.39))
    print(f"{t:10s} below {J['below']:10s} copies@{rows[0]['r0']/W:.3f}: {rows[0]['mem']:.4f} near@{r39['r0']/W:.3f}: {r39['near']:.4f} best I L<=0.1: {b and (round(b['I'], 3), round(b['r0']/W, 3))} | minL {min(r['L'] for r in rows):.3f} | copies by onset: " + " ".join(f"{r['mem']:.2f}" for r in rows[:8]))
rc = json.load(open(os.path.join(OUT, "rank_copy.json"))); print("rank_copy type", type(rc), list(rc.keys())[:20] if isinstance(rc, dict) else len(rc))
def sh(x, dep=0, mx=3):
    if isinstance(x, dict):
        for k, v in list(x.items())[:25]:
            print(" " * dep + str(k), type(v).__name__, (round(v, 4) if isinstance(v, float) else v) if not isinstance(v, (dict, list)) else (len(v)))
            if isinstance(v, (dict, list)) and dep < mx * 2: sh(v, dep + 2, mx)
    elif isinstance(x, list) and x:
        if isinstance(x[0], (dict, list)): sh(x[0], dep + 2, mx)
        else: print(" " * dep, [round(q, 3) if isinstance(q, float) else q for q in x[:16]])
sh(rc, 0, 2)
