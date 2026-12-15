import json, os, math, numpy as np
OUT = "/Users/davinyin1/Downloads/CS 2243/project/depth/out"
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
C = {100: "n100", 300: "n300", 1000: "n1000", 3000: "n3000", 6000: "full"}
def run(tag, n, show=6):
    f = os.path.join(OUT, f"fmnist_net_switch_{tag}_outputs.npz")
    if not os.path.exists(f): print(tag, "MISSING npz"); return None
    z = np.load(f); W = P2["fmnist_cond_s2c2_" + C[n]]["w_fine"]; J = json.load(open(os.path.join(OUT, f"fmnist_net_switch_{tag}.json")))
    rows = []
    for r in J["rows"][:-1]:
        key = f"k0_r{r['r0']:.3f}"; rho = z[key + "_rho"]; cat = z[key + "_cat"]; itp = cat == 2
        rows.append(dict(w=r["r0"] / W, I=float(itp.mean()), L=float((cat == 0).mean()), copies=float((cat == 1).mean()), near=float((rho < 1/3).mean()), far=float((itp & (rho >= 1/3)).mean()), rho=float(np.median(rho)), n=len(rho), Ij=r["I"], Lj=r["L"]))
    ok = [r for r in rows if r["L"] <= 0.1]; bi = max(ok, key=lambda r: r["I"]) if ok else None; bf = max(ok, key=lambda r: r["far"]) if ok else None
    first = next((r["w"] for r in rows if r["L"] > 0.1), None)
    print(f"{tag:8s} n/class {n} samples {rows[0]['n']} below {J['below']} | lowest onset {rows[0]['w']:.3f}: near {rows[0]['near']:.4f} rho {rows[0]['rho']:.4f} far {rows[0]['far']:.3f} copies {rows[0]['copies']:.3f} | first L>0.1 at {first and round(first, 3)} | best I {bi and (round(bi['I'], 4), round(bi['w'], 3))} | best far {bf and (round(bf['far'], 4), round(bf['w'], 3))} | max L<=0.1 onset {ok and round(max(r['w'] for r in ok), 3)} | max copies any onset {max(r['copies'] for r in rows):.3f}")
    if show: print("      w:near/far/rho/L  " + "  ".join(f"{r['w']:.2f}:{r['near']:.3f}/{r['far']:.3f}/{r['rho']:.3f}/{r['L']:.3f}" for r in rows[:show]))
    return rows
R = {}
for tag, n in [("d3n100", 100), ("d3n300", 300), ("d3n1000", 1000), ("d3", 6000), ("d3wd03", 100), ("d3wd1", 100), ("d3wd3", 100), ("d3c32", 100), ("d3c48", 100)]:
    R[tag] = run(tag, n, 7)
# wd03 vs wd0 max diffs
for a, b in (("d3wd03", "d3n100"),):
    print(a, "vs", b, "max |dI|", max(abs(x["I"] - y["I"]) for x, y in zip(R[a], R[b])), "max |drho|", max(abs(x["rho"] - y["rho"]) for x, y in zip(R[a], R[b])))
# f4_near.json consistency
F = json.load(open(os.path.join(OUT, "f4_near.json")))
for t in ("d3n100", "d3n300", "d3n1000", "d3", "d3wd03", "d3wd1", "d3wd3", "d3c32", "d3c48"):
    q = F[t]; print("f4_near", t, "best_I", q["best_I"] and (round(q["best_I"]["I"], 4), round(q["best_I"]["r0_w"], 3)), "best_far", q["best_far"] and (round(q["best_far"]["far_itp"], 4), round(q["best_far"]["r0_w"], 3)))
print("f4_near has seeds?", [t for t in F if t in ("d3s1", "d3s2")])
# rank_copy comparisons
rc = json.load(open(os.path.join(OUT, "rank_copy.json")))
for n, v in rc.items():
    w = v["r0_w"]
    for row in v["rows"]:
        for src in ("mixture", "net"):
            if src in row:
                dn = [abs(a - b) for a, b in zip(row["near"], row[src]["near"])]; dr = [abs(a - b) for a, b in zip(row["rho_med"], row[src]["rho_med"])]
                print(f"rank_copy n {n} M {row['M']} rank {row['rank_med']:.0f} {src} {row[src]['tag']}: max|d near| {max(dn):.3f} (first {row['near'][0]:.3f} vs {row[src]['near'][0]:.3f}) | |d rho| by onset " + " ".join(f"{a:.2f}:{b:.3f}" for a, b in zip(w, dr)))
