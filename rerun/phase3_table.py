"""Phase 3 (D2, D3, D4, T7): switched samplers with a trained U-Net against S-PL on the same reference set.
Reads out/fmnist_net_switch_{tag}.json and out/fmnist_net_gain_{tag}.json, writes out/phase3_table.json."""
import json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from fig_gate2_lib import peak

BASE = {"d3": "s2c2_full", "d2": "s2c2_n100", "d2x": "s2c2_n100", "d3v": "s2c2_n3000"}
J = lambda f: json.load(open(os.path.join(HERE, "out", f)))
ex = lambda f: os.path.exists(os.path.join(HERE, "out", f))


def up_cross(r, v, lev):
    for i in range(1, len(r)):
        if v[i - 1] < lev <= v[i]:
            f = (lev - v[i - 1]) / (v[i] - v[i - 1]); return math.exp(math.log(r[i - 1]) + f * (math.log(r[i]) - math.log(r[i - 1])))
    return None


def summ(r, I, L, wf):
    r, I, L = map(np.asarray, (r, I, L)); rp, Ip = peak(r, I); rl = up_cross(r, L, 0.1); ok = L <= 0.1
    return dict(peak=rp, peak_w=rp / wf, I_peak=Ip, r_L=rl, r_L_w=rl / wf if rl else None, best_I=float(I[ok].max()) if ok.any() else 0.0,
                best_r=float(r[ok][I[ok].argmax()]) if ok.any() else None)


out = {}
for tag, base in BASE.items():
    if not ex(f"fmnist_net_switch_{tag}.json"): continue
    s, b = J(f"fmnist_net_switch_{tag}.json"), J(f"fmnist_cond_{base}.json"); wf, wc = b["windows"]["fine"], b["windows"]["class"]
    rows = s["rows"][:-1]; thr = s["rows"][-1]
    r = [x["r0"] for x in rows]
    res = dict(above=s["above"], below=s["below"], N_ref=s["N_ref"], w_fine=wf, w_class=wc,
               net=summ(r, [x["I"] for x in rows], [x["L"] for x in rows], wf),
               throughout=dict(I=thr["I"], L=thr["L"], mem=thr["mem"]),
               noswitch=dict(I=thr["I_noswitch"], L=thr["L_noswitch"], mem=thr["mem_noswitch"]),
               mem_at_peak=float(np.interp(math.log(peak(r, [x["I"] for x in rows])[0]), np.log(r), [x["mem"] for x in rows])))
    for kp in b["kappas"]:
        br = [x for x in b["rows"] if x["kappa"] == kp]
        res[f"spl_{kp:g}"] = summ([x["r0"] for x in br], [x["I"] for x in br], [x["L"] for x in br], wf)
    out[tag] = res
    print(f"\n{tag}: above {s['above']}, below {s['below']}, {s['N_ref']} images, fine window {wf:.2f}, class window {wc:.2f}")
    print(f"{'onset':>6s} {'/w_f':>5s} {'I':>6s} {'L':>6s} {'mem':>6s} {'rho_med':>7s} {'I_nosw':>6s} {'mem_nosw':>8s} {'same_nn':>7s}")
    for x in s["rows"]:
        print(f"{x['r0']:6.2f} {x['r0'] / wf:5.2f} {x['I']:6.3f} {x['L']:6.3f} {x['mem']:6.3f} {x['rho_med']:7.3f} {x['I_noswitch']:6.3f} {x['mem_noswitch']:8.3f} {x['same_top1']:7.2f}")
    for nm in ["net"] + [f"spl_{kp:g}" for kp in b["kappas"]]:
        q = res[nm]; f2 = lambda v: "none" if v is None else f"{v:.2f}"
        print(f"  {nm:8s} peak {q['peak']:.2f} ({q['peak_w']:.2f} w_f) I_peak {q['I_peak']:.3f} | L=0.1 at {f2(q['r_L'])} ({f2(q['r_L_w'])} w_f) | best I under L<=0.1 {q['best_I']:.3f} at {f2(q['best_r'])}")
    print(f"  throughout: I {thr['I']:.3f} L {thr['L']:.3f} mem {thr['mem']:.3f}; above-model alone: I {thr['I_noswitch']:.3f} mem {thr['mem_noswitch']:.3f}")

for gt, probe in [(gt, pr) for gt in ("full", "full_cpu", "n100") for pr in ("gain", "gain_orth")]:
    if not ex(f"fmnist_net_gain_{gt}.json"): continue
    g = J(f"fmnist_net_gain_{gt}.json"); h = g["h_med"]
    if probe not in g: continue
    key = f"gain_{gt}" + ("_orth" if probe == "gain_orth" else ""); out[key] = {}
    print(f"\n{key}: median gap h {h:.2f}")
    for nm, lst in g[probe].items():
        s_ = np.array([x["sigma"] for x in lst]); gm = np.array([x["g_med"] for x in lst]); ke = np.array([x["keff_med"] for x in lst])
        down = None
        for i in range(1, len(s_)):
            if gm[i - 1] > 1 >= gm[i]: down = math.exp(math.log(s_[i - 1]) + (gm[i - 1] - 1) / (gm[i - 1] - gm[i]) * (math.log(s_[i]) - math.log(s_[i - 1]))); break
        out[key][nm] = dict(sigma=s_.tolist(), g_med=gm.tolist(), keff=ke.tolist(), gain_window=down)
        print(f"  {nm:8s} gain window {('%.2f' % down) if down else 'none':>5s} | g: " + " ".join(f"{v:5.2f}" for v in gm) + " | k_eff: " + " ".join(f"{v:5.2f}" for v in ke))
json.dump(out, open(os.path.join(HERE, "out", "phase3_table.json"), "w"), indent=1, default=float)
