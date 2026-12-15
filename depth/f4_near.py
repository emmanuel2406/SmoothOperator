"""PLAN.md F2 to F4 summary. Near copies and far interpolants (copy ratio >= 1/3) of the switched runs with a U-Net or a
Gaussian-mixture tail, by the rule of d3_near.py. Best I with L <= 0.1, and best far interpolants with L <= 0.1.
Reads out/fmnist_net_switch_{tag}_outputs.npz. Writes out/f4_near.json."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
C = {100: "fmnist_cond_s2c2_n100", 300: "fmnist_cond_s2c2_n300", 1000: "fmnist_cond_s2c2_n1000", 3000: "fmnist_cond_s2c2_n3000", 6000: "fmnist_cond_s2c2_full"}
RUNS = [("d3n100", 100), ("d3n300", 300), ("d3n1000", 1000), ("d3", 6000), ("d2x", 100), ("d3wd03", 100), ("d3wd1", 100), ("d3wd3", 100), ("d3c32", 100), ("d3c48", 100), ("d3s1", 100), ("d3s2", 100),
        ("w_n100", 100), ("w_n100M5", 100), ("w_n100M20", 100), ("w_n100M40", 100), ("w_n100M50", 100), ("w_n100M60", 100), ("w_n100M70", 100), ("w_n100M80", 100), ("w_n300", 300), ("w_n1000", 1000),
        ("w_n3000", 3000), ("w_full", 6000), ("w_fullM4", 6000), ("w_fullM16", 6000), ("w_fullM64", 6000), ("w_fullM256", 6000), ("w_fullM1024", 6000)]
res = {}
for tag, n in RUNS:
    f = os.path.join(OUT, f"fmnist_net_switch_{tag}_outputs.npz")
    if not os.path.exists(f): continue
    z = np.load(f); W = P2[C[n]]["w_fine"]; rows = []
    for k in [k for k in z.keys() if k.endswith("_rho")]:
        base = k[:-4]; r0 = float(base.split("_r")[1])
        if r0 >= 79: continue
        rho = z[k]; cat = z[base + "_cat"]; itp = cat == 2
        rows.append(dict(r0=r0, r0_w=r0 / W, I=float(itp.mean()), L=float((cat == 0).mean()), copies=float((cat == 1).mean()),
                         near=float((rho < 1 / 3).mean()), far_itp=float((itp & (rho >= 1 / 3)).mean()), rho_med=float(np.median(rho))))
    rows.sort(key=lambda r: r["r0"])
    ok = [r for r in rows if r["L"] <= 0.1]
    bi = max(ok, key=lambda r: r["I"]) if ok else None; bf = max(ok, key=lambda r: r["far_itp"]) if ok else None
    res[tag] = dict(n=n, rows=rows, best_I=bi, best_far=bf)
    print(f"{tag:12s} n {n:5d} | best I with L <= 0.1 {bi and round(bi['I'], 3)} at {bi and round(bi['r0_w'], 3)} w_f (near {bi and round(bi['near'], 3)})"
          f" | best far interpolants {bf and round(bf['far_itp'], 3)} at {bf and round(bf['r0_w'], 3)} w_f | L reaches 0.1 at "
          f"{next((round(r['r0_w'], 2) for r in rows if r['L'] > 0.1), None)} w_f")
    for r in rows[:9]:
        print(f"   {r['r0_w']:6.3f} w_f | I {r['I']:.3f} L {r['L']:.3f} copies {r['copies']:.3f} near {r['near']:.3f} far {r['far_itp']:.3f} rho_med {r['rho_med']:.3f}")
json.dump(res, open(os.path.join(OUT, "f4_near.json"), "w"), indent=1)
