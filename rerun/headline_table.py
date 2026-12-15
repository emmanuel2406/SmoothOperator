"""Headline table of PLAN.md: window and best onset, measured and predicted, in each setting.

Four-point toy: fine window from the forward posterior (plan_toy.json), law D / (2 sqrt(ln 3)) with D = 2a,
best onset = argmax of simulated I under L <= 0.1 (gap-aware S-PL), prediction = T1 closed form.
Hierarchies and FashionMNIST: Gate 2 conditions (phase2_table.json), window law from distances,
best onset predicted by the exact solution from the onset state.
Writes out/headline_table.json and prints markdown rows.
"""
import json, math, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
TAU = 0.05


def t1_best(kappa, tau=TAU):
    lam = math.log((2 - tau) / tau) / (1 - tau)
    return 2 / (kappa + math.sqrt(kappa * kappa + 2 * lam))


def toy():
    t = json.load(open(os.path.join(OUT, "plan_toy.json")))
    law = 2 / (2 * math.sqrt(math.log(3)))                     # pair of points 2a apart, crossing at 3/4
    rows = {}
    for kp in (0.5, 1.0):
        meas, ratio_w = [], []
        for c in t["cells"]:
            if c["kind"] != "spl_aware" or c["kappa"] != kp:
                continue
            r0 = np.array(c["r0"]); I = np.array(c["meas"]["I_pair_0.05"], float)
            L = np.nan_to_num(np.array(c["meas"]["L_pair_0.05"], float), nan=1.0)
            j = int(np.argmax(np.where(L <= 0.1, I, -1)))
            meas.append(float(r0[j]))
        wf = [t["windows"][str(r)]["fine"] for r in (3, 5, 10, 25, 50)]
        rows[kp] = dict(n=len(meas), w_meas=wf, w_law=[law] * len(wf), best_meas=meas, best_pred=[t1_best(kp)] * len(meas))
    return rows


def gate2(kind):
    p = json.load(open(os.path.join(OUT, "phase2_table.json")))
    rows = {}
    for kp in (0.5, 1.0):
        sel = [x for x in p if x["kind"] == kind and x["kappa"] == kp and x.get("r_best") and x.get("r_best_event")
               and (kind != "hier" or x["tag"].startswith("hier_G2C"))]          # equal-gap hierarchies; unequal gaps are per class in Gate 2
        rows[kp] = dict(n=len(sel), tags=[x["tag"] for x in sel],
                        w_meas=[x["w_fine"] for x in sel], w_law=[x["law_fine"] for x in sel],
                        best_meas=[x["r_best"] for x in sel], best_pred=[x["r_best_event"] for x in sel],
                        I_meas=[x["I_best"] for x in sel], I_pred=[x["I_best_event"] for x in sel])
    return rows


def summ(r):
    wm, wl, bm, bp = (np.array(r[k]) for k in ("w_meas", "w_law", "best_meas", "best_pred"))
    rw, rb = wm / wl, bm / bp
    return dict(n=r["n"], w_meas=(wm.min(), wm.max()), w_law=(wl.min(), wl.max()), best_meas=(bm.min(), bm.max()),
                best_pred=(bp.min(), bp.max()), ratio_w=(np.median(rw), rw.min(), rw.max()),
                ratio_best=(np.median(rb), rb.min(), rb.max()),
                best_over_w=(np.median(bm / wm), (bm / wm).min(), (bm / wm).max()),
                same_grid=int(np.sum(np.abs(rb - 1) < 1e-6)),
                dI=(float(np.mean(np.abs(np.array(r["I_meas"]) - np.array(r["I_pred"])))), float(np.max(np.abs(np.array(r["I_meas"]) - np.array(r["I_pred"]))))) if "I_meas" in r else None)


if __name__ == "__main__":
    kinds = [x["kind"] for x in json.load(open(os.path.join(OUT, "phase2_table.json")))]
    print("kinds in phase2_table:", sorted(set(kinds)))
    data = {"toy": toy(), "hier": gate2("hier"), "fmnist": gate2("fmnist")}
    res = {}
    rng = lambda a: f"{a[0]:.2f} to {a[1]:.2f}" if abs(a[1] - a[0]) > 5e-3 else f"{a[0]:.2f}"
    rat = lambda a: f"{a[0]:.2f} ({a[1]:.2f} to {a[2]:.2f})"
    for name, d in data.items():
        for kp, r in d.items():
            s = summ(r); res[f"{name}_k{kp:g}"] = {k: [float(v) for v in vv] if isinstance(vv, tuple) and vv is not None else vv for k, vv in s.items()}
            print(f"| {name} κ={kp:g} n={s['n']} | {rng(s['w_meas'])} | {rng(s['w_law'])} | {rng(s['best_meas'])} | {rng(s['best_pred'])} "
                  f"| win ratio {rat(s['ratio_w'])} | best ratio {rat(s['ratio_best'])} | best/w_f {rat(s['best_over_w'])} | same grid {s['same_grid']} | dI {s['dI']} |")
    json.dump(dict(rows=res, raw={k: {str(kp): v for kp, v in d.items()} for k, d in data.items()}),
              open(os.path.join(OUT, "headline_table.json"), "w"), indent=1)
