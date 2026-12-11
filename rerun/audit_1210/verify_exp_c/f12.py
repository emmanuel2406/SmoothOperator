import json, os, numpy as np
OUT = "/Users/davinyin1/Downloads/CS 2243/project/rerun/out"
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
wg = json.load(open(os.path.join(OUT, "wiener_gain.json")))
for r in wg:
    sw = np.array(r["sigma_w"])
    print(f"n {r['n']}: gamma_classes {r['gamma_classes']:+.3f} onset_classes {r['onset_classes']:.3f} gamma_pooled {r['gamma_pooled']:+.3f}")
    for nm, q in r["nets"].items():
        rc = np.array(q["ratio_classes"])
        print(f"   {nm}: onset(vs posterior-variance exact) {q['onset']:.3f} gamma {q['gamma']:+.3f} | net/classes ratio:", " ".join(f"{a:.2f}:{b:.3f}" for a, b in zip(sw, rc)))
        print(f"      |onset_classes - onset_net| = {abs(r['onset_classes'] - q['onset']):.3f}; max |ratio-1| for sigma_w<=2.19: {np.max(np.abs(rc[sw <= 2.2] - 1)):.3f}; all levels: {np.max(np.abs(rc - 1)):.3f}")
wt = json.load(open(os.path.join(OUT, "wiener_tail_table.json")))
for s in wt:
    P = [x for x in s["rows"] if x["net_I"] is not None]
    if not P: print(s["tag"], "no pair"); continue
    dI = [x["I"] - x["net_I"] for x in P]; dr = [abs(x["rho"] - x["net_rho"]) for x in P]; dL = [x["L"] - x["net_L"] for x in P]
    print(f"{s['tag']:12s} n {s['n']} below {s['below']} onsets {len(P)}: |dI| max {max(map(abs, dI)):.3f} min {min(map(abs, dI)):.3f} (signed dI range {min(dI):+.3f}..{max(dI):+.3f}) |dL| max {max(map(abs, dL)):.3f} |drho| max {max(dr):.3f}; minL mixture {min(x['L'] for x in P):.3f} net {min(x['net_L'] for x in P):.3f}; onset range {P[0]['onset_w']:.3f}..{P[-1]['onset_w']:.3f}")
    if s["tag"] in ("w_fulllo",):
        for x in s["rows"]: print(f"     {x['onset_w']:.4f} I {x['I']:.3f} L {x['L']:.3f} copies {x['copies']:.3f} near {x['near']:.3f} rho {x['rho']:.4f} pred {x['rho_pred']:.4f} relerr {abs(x['rho_pred']/x['rho']-1):.3f} | net I {x['net_I']:.3f} rho {x['net_rho']:.3f}")
    if s["tag"] in ("w_n300", "w_n1000", "w_n3000", "w_full", "w_n100"):
        ok = [x for x in P if x["net_L"] <= 0.1]
        print("     net L<=0.1 up to", ok and round(max(x["onset_w"] for x in ok), 3), "| mixture I < net I at all onsets:", all(d < 0 for d in dI), "| rows (w, I, netI, L, netL):", [(round(x["onset_w"], 2), round(x["I"], 3), round(x["net_I"], 3), round(x["L"], 3), round(x["net_L"], 3)) for x in P[:4]])
# pair tags
for t in ("w_n100", "w_n300", "w_n1000", "w_n3000", "w_full", "w_fulllo"):
    lg = open(os.path.join(OUT, f"fmnist_wiener_{t}.log")).read().split("\n")
    print(t, "|", lg[0][:160])
