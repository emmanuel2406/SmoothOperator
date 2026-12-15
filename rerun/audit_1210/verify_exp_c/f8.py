import json, os, math, numpy as np
OUT = "/Users/davinyin1/Downloads/CS 2243/project/rerun/out"
J = json.load(open(os.path.join(OUT, "jac_tail.json"))); T = json.load(open(os.path.join(OUT, "jac_tail_table.json")))
print("jac_tail nets:", list(J.keys()))
order = ["gen100", "mem3000", "mem12000", "gen100wd03", "gen100wd1", "gen100wd3", "gen100c32", "gen100c48", "reg", "gen300", "gen1000", "gen3k", "gen"]
print("net        | " + " | ".join(f"r0w {r['r0_w']}: copies rho same trJ past" for r in J["gen100"]["rows"]))
for nm in order:
    if nm not in J: print(nm, "MISSING"); continue
    print(f"{nm:10s} | " + " | ".join(f"{r['copies']:.3f} {r['rho_med']:.3f} {r['same_image']:.3f} {r['trJ_med']:.0f} {r['tail_ge_err']:.2f} pred {r['rhopred_med']:.3f} err {r['rho_err_med']:.4f}" for r in J[nm]["rows"]))
print("table: n_good", T["n_good"], "n_cells", T["n_cells"], "max_drho_good", T["max_drho_good"], "max_drho_switched", T["max_drho_switched"])
cells = [(nm, c["r0_w"], c["rho"], c["switched"], c["switched_r0_w"]) for nm, v in T["nets"].items() for c in v if c["switched"] is not None and c["r0_w"] >= 0.1]
print("switched cells (>=0.15):", len(cells), "max |d|", max(abs(a[2] - a[3]) for a in cells))
for a in cells: print("   ", a[0], a[1], round(a[2], 3), round(a[3], 3), "sw at", round(a[4], 3), "d", round(abs(a[2] - a[3]), 3))
print("nets in table:", list(T["nets"].keys()))
# cells within 0.09 (theory claim 42 of 52)
allc = [(nm, c) for nm, v in T["nets"].items() for c in v if nm in order]
print("cells total (13 nets)", len(allc), "within 0.09:", sum(abs(c["rho"] - c["rho_pred"]) <= 0.09 for _, c in allc))
fc = json.load(open(os.path.join(OUT, "floor_check.json"))); print("floor_check:", json.dumps(fc)[:1000])
