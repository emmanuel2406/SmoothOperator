"""O1: headroom of a per-trajectory onset (oracle) against one global onset, from the saved per-trajectory categories
of fmnist_cond_s2c2_full and fmnist_cond_s2c2_n3000v. Reads out/ only."""
import json, numpy as np
OUT = "/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
for tag in ("fmnist_cond_s2c2_full", "fmnist_cond_s2c2_n3000v"):
    z = np.load(OUT + tag + "_outputs.npz"); s = json.load(open(OUT + tag + ".json"))
    W = s["windows"]["fine"]
    for kp in (0.5, 1):
        keys = sorted([k for k in z.files if k.startswith(f"k{kp:g}_r") and k.endswith("_cat")], key=lambda k: float(k.split("_r")[1].split("_")[0]))
        r = np.array([float(k.split("_r")[1].split("_")[0]) for k in keys]); keep = r < 80; r = r[keep]
        cat = np.stack([z[k] for k, ok in zip(keys, keep) if ok])          # [onsets, n] 0 deg 1 mem 2 itp
        itp = cat == 2; deg = cat == 0; n = cat.shape[1]
        I = itp.mean(1); L = deg.mean(1)
        j = I.argmax(); okL = L <= 0.1; jb = np.flatnonzero(okL)[I[okL].argmax()]
        any_itp = itp.any(0).mean()
        # oracle restricted to onsets with global L <= 0.1 (no class damage allowed for that sample either)
        any_itp_ok = itp[okL].any(0).mean()
        # contiguity of each trajectory's interpolating onsets
        runs = [(np.diff(np.r_[0, itp[:, i].astype(int), 0]) == 1).sum() for i in range(n)]
        multi = np.mean(np.array(runs) > 1)
        # per class oracle: each class (starts sorted by class, n/k per class) gets its best onset
        k = len(s["classes"]); per = n // k
        cls_best = np.mean([itp[:, c * per:(c + 1) * per].mean(1).max() for c in range(k)])
        # 2-onset mix: best pair of onsets, each trajectory takes whichever interpolates (oracle assignment)
        best2 = max((itp[a] | itp[b]).mean() for a in range(len(r)) for b in range(a, len(r)))
        # per trajectory first itp onset (going down from high noise) and its position in fine windows
        print(f"{tag} k{kp}: global best I {I[j]:.3f} at {r[j]/W:.2f} W (L {L[j]:.3f}); best with L<=0.1 {I[jb]:.3f}; "
              f"per-class best {cls_best:.3f}; per-sample oracle {any_itp:.3f} (onsets with L<=0.1 only {any_itp_ok:.3f}); "
              f"best 2-onset oracle {best2:.3f}; trajectories whose interpolating onsets are not one interval {multi:.3f}")
