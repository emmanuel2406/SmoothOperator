"""Near copies in the D3 runs and in S-PL, from the per-sample outputs.
Near copy: copy ratio < 1/3 (as D2). Far interpolant: an interpolant with copy ratio >= 1/3.
Reads out/fmnist_net_switch_{d3lo,d3,d3v}_outputs.npz and out/fmnist_cond_s2c2_full_outputs.npz.
Writes out/d3_near.json."""
import json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
FW = {"d3lo": 2.10, "d3": 2.10, "d3v": 2.19, "spl": 2.10}
SRC = {"d3lo": "fmnist_net_switch_d3lo", "d3": "fmnist_net_switch_d3", "d3v": "fmnist_net_switch_d3v", "spl": "fmnist_cond_s2c2_full"}
res = {}
for tag, name in SRC.items():
    z = np.load(os.path.join(OUT, name + "_outputs.npz"))
    rows = []
    for k in [k for k in z.keys() if k.endswith("_rho")]:
        base = k[:-4]; kap = float(base.split("_r")[0][1:]); r0 = float(base.split("_r")[1])
        rho = z[k]; cat = z[base + "_cat"]; itp = cat == 2
        rows.append(dict(kappa=kap, r0=r0, r0_w=r0 / FW[tag], I=float(itp.mean()), L=float((cat == 0).mean()), copies=float((cat == 1).mean()),
                         near=float((rho < 1 / 3).mean()), far_itp=float((itp & (rho >= 1 / 3)).mean()), rho_med=float(np.median(rho))))
    rows.sort(key=lambda r: (r["kappa"], r["r0"])); res[tag] = rows
    for kap in sorted({r["kappa"] for r in rows}):
        rk = [r for r in rows if r["kappa"] == kap and r["r0"] < 79]
        ok = [r for r in rk if r["L"] <= 0.1]
        bi = max(ok, key=lambda r: r["I"]) if ok else None; bf = max(ok, key=lambda r: r["far_itp"]) if ok else None
        print(f"{tag} kappa {kap:g}: best I with L <= 0.1 {bi and round(bi['I'], 3)} at {bi and round(bi['r0_w'], 3)} w_f;"
              f" best far interpolants with L <= 0.1 {bf and round(bf['far_itp'], 3)} at {bf and round(bf['r0_w'], 3)} w_f")
        for r in rk:
            print(f"   onset {r['r0']:7.3f} = {r['r0_w']:6.3f} w_f | I {r['I']:.3f} L {r['L']:.3f} copies {r['copies']:.3f}"
                  f" near {r['near']:.3f} far interpolants {r['far_itp']:.3f} rho_med {r['rho_med']:.3f}")
json.dump(res, open(os.path.join(OUT, "d3_near.json"), "w"), indent=1)
