"""Table of the FashionMNIST conditions of Phase 2 (C5 data size, C6 class sets): windows, peak and best onsets, damage split."""
import glob, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from fig_gate2_lib import peak
SKIP = ("fmnist_cond_gate1", "fmnist_cond_s2c2_n3000v", "fmnist_cond_steps96")
files = sorted((f for f in glob.glob(os.path.join(HERE, "out", "fmnist_cond_*.json")) if not os.path.basename(f).startswith(SKIP)),
               key=lambda f: (json.load(open(f))["N_ref"], f))


def cross_at(rr, key, level):
    for u, v in zip(rr[:-1], rr[1:]):
        if u[key] <= level < v[key]:
            f = (level - u[key]) / (v[key] - u[key]); return math.exp(math.log(u["r0"]) + f * (math.log(v["r0"]) - math.log(u["r0"])))
    return None


f2 = lambda v: "  -  " if v is None else f"{v:5.2f}"
out = []
for kp in (0.5, 1.0):
    print(f"\nkappa {kp:g}")
    print(f"{'condition':12s} {'N':>6s} | h_fine | windows fine class group | law fine class group | cross0 | peak  /fine  Ipk | best  I    L   | L=.1  pred | blend@fine | early=.1 /class | grpL=.1 /group | errI errL agree")
    for fn in files:
        s = json.load(open(fn)); w, wp = s["windows"], s["windows_pred"]
        rr = [r for r in s["rows"] if r["kappa"] == kp and r["r0"] < s["r0s"][-1]]
        if not rr: continue
        r0 = [r["r0"] for r in rr]; pk, Ipk = peak(r0, [r["I"] for r in rr]); b = s["best"][f"{kp:g}"]; m, e = b["measured"], b["events"]
        near = min(rr, key=lambda r: abs(math.log(r["r0"] / w["fine"])))
        has = "L_blend" in rr[0]
        re_ = cross_at(rr, "L_early", 0.1) if has else None
        rg = cross_at(rr, "L_group", 0.1) if "L_group" in rr[0] else None
        row = dict(tag=s["tag"].replace("fmnist_cond_", ""), N=s["N_ref"], kappa=kp, h_fine=s["scales"]["h_fine"], w=w, law=wp, cross0=rr[0].get("cross_onset"), peak=pk, I_peak=Ipk,
                   r_best=m["r0"], I_best=m["I"], L_best=m["L"], r_L=m["r_L"], r_L_pred=e["r_L"], blend_at_fine=near.get("L_blend"), r_early=re_, r_group=rg,
                   errI=s["err"]["I_event"]["mean"], errI_max=s["err"]["I_event"]["max"], errL_max=s["err"]["L_event"]["max"], agree=s["agree_event"])
        out.append(row)
        print(f"{row['tag']:12s} {s['N_ref']:6d} | {row['h_fine']:5.2f}  | {f2(w['fine'])} {f2(w['class'])} {f2(w.get('group'))} | {f2(wp['fine'])} {f2(wp['class'])} {f2(wp.get('group'))} | {f2(row['cross0'])} | "
              f"{pk:5.2f} {pk / w['fine']:5.2f} {Ipk:5.2f} | {f2(m['r0'])} {f2(m['I'])} {f2(m['L'])} | {f2(m['r_L'])} {f2(e['r_L'])} | {f2(row['blend_at_fine'])}      | {f2(re_)} {f2(re_ / w['class'] if re_ else None)} | "
              f"{f2(rg)} {f2(rg / w['group'] if rg and w.get('group') else None)} | {row['errI']:.3f} {row['errL_max']:.3f} {row['agree']:.3f}")
json.dump(out, open(os.path.join(HERE, "out", "phase2_fmnist.json"), "w"), indent=1)
