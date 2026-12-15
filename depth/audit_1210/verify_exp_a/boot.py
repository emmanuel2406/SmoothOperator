import os
for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"
import json, numpy as np
from collections import Counter
OUT = "/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
for tag in ("fmnist_cond_s2c2_full", "fmnist_cond_s2c2_n3000v"):
    s = json.load(open(OUT + tag + ".json")); z = np.load(OUT + tag + "_outputs.npz")
    r0s = s["r0s"][:-1]
    for kp in s["kappas"]:
        cats = np.stack([z[f"k{kp:g}_r{r0:.3f}_cat"] for r0 in r0s])      # [n_onsets, n]; 0 damaged, 1 copy, 2 interpolant
        n = cats.shape[1]; I = (cats == 2).mean(1); L = (cats == 0).mean(1)
        rows = [r for r in s["rows"] if r["kappa"] == kp and r["r0"] < s["r0s"][-1]]
        assert np.allclose(I, [r["I"] for r in rows]) and np.allclose(L, [r["L"] for r in rows]), "npz does not reproduce the saved I, L"
        jm = int(np.argmax(np.where(L <= 0.1, I, -1)))
        rng = np.random.default_rng(0); B = 4000; picks = []
        for _ in range(B):
            idx = rng.integers(0, n, n); c = cats[:, idx]; Ib = (c == 2).mean(1); Lb = (c == 0).mean(1)
            picks.append(int(np.argmax(np.where(Lb <= 0.1, Ib, -1))))
        cnt = Counter(picks)
        print(f"{tag} kappa {kp}: n {n}; measured best idx {jm} (r0 {r0s[jm]:.3f}); bootstrap over trajectories (B={B}): share picking the same grid point {cnt[jm]/B:.3f}; distribution {dict(sorted((k, round(v/B, 3)) for k, v in cnt.items()))}")
