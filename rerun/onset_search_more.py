"""O1: sweeps with fewer trajectories, forward-events prior plus 3-4 runs, and reusing the kappa = 0.5 onset at kappa = 1.
Run from rerun/ (imports onset_search.py). Reads out/*.json and *_outputs.npz only."""
import sys, json, math, numpy as np; sys.path.insert(0, ".")
from onset_search import *
OUT = "/Users/davinyin1/Downloads/CS 2243/project/rerun/out/"
rng = np.random.default_rng(0)
# A. multi-fidelity: sweep all onsets with m trajectories, pick argmax (+parabola), score on all 512
for tag in ("fmnist_cond_s2c2_full", "fmnist_cond_s2c2_n3000v"):
    z = np.load(OUT + tag + "_outputs.npz")
    for kp in (0.5, 1):
        keys = sorted([k for k in z.files if k.startswith(f"k{kp:g}_r") and k.endswith("_cat")], key=lambda k: float(k.split("_r")[1].split("_")[0]))
        r = np.array([float(k.split("_r")[1].split("_")[0]) for k in keys]); keep = r < 80; r = r[keep]
        itp = np.stack([z[k] for k, ok in zip(keys, keep) if ok]) == 2; Ifull = itp.mean(1)
        for m in (32, 64, 128):
            reg = []
            for _ in range(400):
                sub = rng.choice(itp.shape[1], m, replace=False); Is = itp[:, sub].mean(1)
                p, _ = peak(r, Is); reg.append(Ifull.max() - np.interp(math.log(p), np.log(r), Ifull))
            reg = np.array(reg)
            print(f"[A] {tag} k{kp} sweep with {m} trajectories (= {len(r)*m/512:.1f} full runs): I regret med {np.median(reg):.3f} q90 {np.quantile(reg,.9):.3f} max {reg.max():.3f}")
# B. predict-then-verify: centre at the no-sampler peak of I_event_fwd, 3 runs at x{1/1.3,1,1.3} (+1 if edge), parabola
for nm, S in (("gate", load(gate)), ("extra", load(extra))):
    for kp in (0.5, 1.0):
        reg = []
        for c in [c for c in S if c["kp"] == kp]:
            x0 = math.log(peak(c["r"], c["Ief"])[0]); sp = math.log(1.3); xs = np.array([x0 - sp, x0, x0 + sp])
            fv = np.array([interp(c, math.exp(x)) for x in xs])
            if fv.argmax() == 0: xs = np.r_[xs[0] - sp, xs]; fv = np.r_[interp(c, math.exp(xs[0])), fv]
            elif fv.argmax() == len(fv) - 1: xs = np.r_[xs, xs[-1] + sp]; fv = np.r_[fv, interp(c, math.exp(xs[-1]))]
            j = int(fv.argmax()); xb = xs[j]
            if 0 < j < len(xs) - 1:
                p = np.polyfit(xs[j - 1:j + 2], fv[j - 1:j + 2], 2)
                if p[0] < 0: xb = float(np.clip(-p[1] / (2 * p[0]), xs[j - 1], xs[j + 1]))
            reg.append(regret(c, math.exp(xb)))
        print(f"[B] {nm} k{kp:g} fwd-event prior + 3-4 runs: I regret {q(reg)}")
# C. same onset for every kappa (ratio 1) vs T1 ratio, excluding spread sets
C = load(gate); by = {}
for c in C: by.setdefault(c["tag"], {})[c["kp"]] = c
for fam in "FH":
    r1 = [regret(d[1.0], peak(d[0.5]["r"], d[0.5]["I"])[0]) for t, d in by.items() if d[0.5]["fam"] == fam and "spread" not in t]
    print(f"[C] {fam}: kappa=1 run at the kappa=0.5 peak (no transfer): I regret {q(r1)}")
