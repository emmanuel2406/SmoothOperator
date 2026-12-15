import json, math, numpy as np
OUT = "/Users/davinyin1/Downloads/CS 2243/project/rerun/out/"
s = json.load(open(OUT + "fmnist_onset_s2c2.json"))
print("C2: n", s["n"], "onsets", len(s["r0s"]), "(incl. 80)", "kappas", s["kappas"], "clf_acc", s["clf_acc"], "windows", s["windows"])
rows = s["rows"]; print("cells", len(rows))
def crossL(rr, key, eps=0.1):
    for u, v in zip(rr[:-1], rr[1:]):
        if u[key] <= eps < v[key]:
            f = (eps - u[key]) / (v[key] - u[key]); return math.exp(math.log(u["r0"]) + f * (math.log(v["r0"]) - math.log(u["r0"])))
    return None
team = {0.25: 0.75, 0.5: 0.67, 1.0: 0.58, 2.0: 0.20}
for kp in s["kappas"]:
    rr = [r for r in rows if r["kappa"] == kp]; fin = [r for r in rr if r["r0"] < 80]
    ok = [r for r in fin if r["L"] <= 0.1]; b = max(ok, key=lambda r: r["I"])
    ok_all = [r for r in rr if r["L"] <= 0.1]; b_all = max(ok_all, key=lambda r: r["I"])
    oks = [r for r in fin if r["L_snap"] <= 0.1]; bs = max(oks, key=lambda r: r["I_snap"])
    I = np.array([r["I"] for r in fin]); Is = np.array([r["I_snap"] for r in fin]); If = np.array([r["I_fwd"] for r in fin])
    corr = np.corrcoef(I, Is)[0, 1]
    low = [r for r in fin if r["r0"] <= 2.25]
    dfw = max(abs(r["I_snap"] - r["I_fwd"]) for r in low)
    print(f"kappa {kp:5g}: best (finite onsets) r0 {b['r0']:.2f} I {b['I']:.3f} L {b['L']:.3f} | incl. onset 80: r0 {b_all['r0']:.2f} I {b_all['I']:.3f} | team I {team.get(kp)} | snap best r0 {bs['r0']:.2f} I {bs['I_snap']:.3f} | "
          f"corr(I, I_snap) over finite onsets {corr:.3f}, incl 80: {np.corrcoef([r['I'] for r in rr], [r['I_snap'] for r in rr])[0,1]:.3f} | mean(I_snap - I) {np.mean(Is - I):+.3f} | L=0.1 onset meas {crossL(fin, 'L')} snap {crossL(fin, 'L_snap')} | max|I_snap-I_fwd| r0<=2.24: {dfw:.3f}")
R = np.array([[r["I"], r["I_snap"], r["L"], r["L_snap"], r["I_fwd"], r["L_fwd"]] for r in rows])
print("170 cells: I snap err mean %.4f max %.4f ; L snap err mean %.4f max %.4f; signed mean I_snap - I %.4f" % (np.abs(R[:,0]-R[:,1]).mean(), np.abs(R[:,0]-R[:,1]).max(), np.abs(R[:,2]-R[:,3]).mean(), np.abs(R[:,2]-R[:,3]).max(), (R[:,1]-R[:,0]).mean()))
print("stored err:", s["err_I_snap"], s["err_L_snap"])
# C10 row check
print("C10 best I with L<=0.1 (incl. onset 80):", {kp: round(max((r for r in rows if r["kappa"] == kp and r["L"] <= 0.1), key=lambda r: r["I"])["I"], 3) for kp in s["kappas"]})
# C7
print("C7 kappa 0.5:", [(round(r["r0"], 2), round(r["L"], 3), round(r["L_group"], 3)) for r in rows if r["kappa"] == 0.5])
rr = [r for r in rows if r["kappa"] == 0.5 and r["r0"] < 80]
print("   class damage crosses 0.1 at", crossL(rr, "L"), "group at", crossL(rr, "L_group"))

print("\nC4")
f = json.load(open(OUT + "fmnist_fate_s2c2.json")); fr = f["rows"]
ks = sorted({r["kappa"] for r in fr}); r0s = sorted({r["r0"] for r in fr})
print("kappas", ks, "onsets", [round(x, 2) for x in r0s])
for kp in ks:
    rr = sorted([r for r in fr if r["kappa"] == kp], key=lambda r: r["r0"])
    sel = [r for r in rr if r["r0"] <= 2.93]
    print(f"kappa {kp}: n onsets<=2.92: {len(sel)} top1 {np.mean([r['top1_kept'] for r in sel]):.4f} pair kept {np.mean([r['pair_kept'] for r in sel]):.3f} switches {np.mean([r['switches'] for r in sel]):.3f} "
          f"snap_itp_real_itp {np.mean([r['snap_itp_real_itp'] for r in sel]):.3f}  | 1-pair_kept range over those onsets {1-max(r['pair_kept'] for r in sel):.2f}..{1-min(r['pair_kept'] for r in sel):.2f} | same_pair_relax {min(r['same_pair_relax'] for r in sel):.3f}..{max(r['same_pair_relax'] for r in sel):.3f} mean {np.mean([r['same_pair_relax'] for r in sel]):.3f}; all onsets mean {np.mean([r['same_pair_relax'] for r in rr]):.3f}")
print({k: v for k, v in f.items() if k != "rows"})
print("same_pair_relax over all cells: min %.3f max %.3f mean %.3f" % (min(r["same_pair_relax"] for r in fr), max(r["same_pair_relax"] for r in fr), np.mean([r["same_pair_relax"] for r in fr])))
for kp in ks:
    rr = [r for r in fr if r["kappa"] == kp]
    print("  kappa", kp, "same_pair_relax mean over all onsets %.3f ; onsets<=2.92 %.3f" % (np.mean([r["same_pair_relax"] for r in rr]), np.mean([r["same_pair_relax"] for r in rr if r["r0"] <= 2.93])))
