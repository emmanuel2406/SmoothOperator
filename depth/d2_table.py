"""D2 table from out/fmnist_net_switch_{d2,d2x}.json and their _outputs.npz (per-sample copy ratios), plus the
512-sample copy checks of each net alone (out/mem_check_{mem_final,reg}.jsonl). Writes out/d2_table.json."""
import json, math, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
W_F = next(x["w_fine"] for x in json.load(open(os.path.join(OUT, "phase2_table.json"))) if x["tag"] == "fmnist_cond_s2c2_n100")
res = dict(w_fine=W_F, runs={}, alone={})
for t in ("d2", "d2x"):
    J = json.load(open(os.path.join(OUT, f"fmnist_net_switch_{t}.json"))); z = np.load(os.path.join(OUT, f"fmnist_net_switch_{t}_outputs.npz"))
    rows = []
    for r in J["rows"]:
        rho = z[f"k0_r{r['r0']:.3f}_rho"]
        rows.append(dict(r0=r["r0"], r0_w=r["r0"] / W_F, I=r["I"], L=r["L"], copies=r["mem"], near=float(np.mean(rho < 1 / 3)),
                         rho_med=r["rho_med"], same=r["same_top1"], L_noswitch=r["L_noswitch"], mem_noswitch=r["mem_noswitch"]))
    s = [(x["r0_w"], x["same"]) for x in rows]
    half = next((math.exp(math.log(a0) + (h0 - 0.5) / (h0 - h1) * (math.log(a1) - math.log(a0))) for (a0, h0), (a1, h1) in zip(s, s[1:]) if h0 >= 0.5 > h1), None)
    res["runs"][t] = dict(above=J["above"], below=J["below"], rows=rows, best=J["best"], same_half_w=half)
    print(f"{t}: {J['above']} above, {J['below']} below | best {J['best']} | same nearest image falls through 1/2 at {half and round(half, 2)} w_f")
    for x in rows: print(f"  {x['r0_w']:6.2f} w_f  I {x['I']:.3f} L {x['L']:.3f} copies {x['copies']:.3f} near {x['near']:.3f} rho_med {x['rho_med']:.2f} same {x['same']:.2f}")
for nm in ("mem_final", "reg"):
    r = [json.loads(l) for l in open(os.path.join(OUT, f"mem_check_{nm}.jsonl"))][-1]; res["alone"][nm] = r
    print(f"{nm} alone: copies {r['share']:.3f} near {r['share_third']:.3f} rho_med {r['rho_med']:.3f}")
json.dump(res, open(os.path.join(OUT, "d2_table.json"), "w"), indent=1)
