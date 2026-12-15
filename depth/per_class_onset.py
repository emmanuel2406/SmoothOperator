"""C8: one onset per class against one shared onset, under the same overall damage limit L <= 0.1.

Reads the per-class curves I_c(r0), L_c(r0) of every condition file and searches all per-class onset combinations.
"""
import glob, itertools, json, os
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
SKIP = ("fmnist_cond_gate1", "fmnist_cond_s2c2_n3000v", "fmnist_cond_steps96")
files = sorted(f for f in glob.glob(os.path.join(HERE, "out", "fmnist_cond_*.json")) if not os.path.basename(f).startswith(SKIP))
out = []
for kp in (0.5, 1.0):
    print(f"\nkappa {kp:g}: condition | shared onset, I, L | per-class onsets / own fine window, I, L | gain")
    for fn in files:
        s = json.load(open(fn)); cl = s["classes"]; w = s["windows"]
        rr = [r for r in s["rows"] if r["kappa"] == kp and r["r0"] < s["r0s"][-1]]
        r0 = np.array([r["r0"] for r in rr]); I = np.array([[r[f"I_{c}"] for r in rr] for c in cl]); L = np.array([[r[f"L_{c}"] for r in rr] for c in cl])
        Ia, La = np.array([r["I"] for r in rr]), np.array([r["L"] for r in rr])
        ok = La <= 0.1; j = int(np.argmax(np.where(ok, Ia, -1)))
        best = (-1, None)
        for combo in itertools.product(range(len(r0)), repeat=len(cl)):
            Lm = np.mean([L[c, i] for c, i in enumerate(combo)])
            if Lm > 0.1: continue
            Im = np.mean([I[c, i] for c, i in enumerate(combo)])
            if Im > best[0]: best = (Im, combo, Lm)
        Im, combo, Lm = best
        ratio = [r0[i] / w[f"fine_{c}"] for c, i in zip(cl, combo)]
        tag = s["tag"].replace("fmnist_cond_", "")
        out.append(dict(tag=tag, kappa=kp, shared=dict(r0=float(r0[j]), I=float(Ia[j]), L=float(La[j])), per_class=dict(r0=[float(r0[i]) for i in combo], ratio=[float(v) for v in ratio], I=float(Im), L=float(Lm))))
        print(f"  {tag:11s} | {r0[j]:5.2f} {Ia[j]:.3f} {La[j]:.3f} | " + " ".join(f"{r0[i]:.2f}/{v:.2f}" for i, v in zip(combo, ratio)) + f" | {Im:.3f} {Lm:.3f} | {Im - Ia[j]:+.3f}")
    g = [o["per_class"]["I"] - o["shared"]["I"] for o in out if o["kappa"] == kp]
    print(f"  gain mean {np.mean(g):.3f}, range {min(g):.3f} to {max(g):.3f}")
json.dump(out, open(os.path.join(HERE, "out", "per_class_onset.json"), "w"), indent=1)
