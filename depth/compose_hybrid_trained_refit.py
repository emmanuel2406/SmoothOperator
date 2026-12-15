"""Refit the read width for the trained switch: recompute predictions (dense path only, no sampling below w) at
several read factors k (posterior read at k*w) and compare with measured shares in out/compose_hybrid_trained.json."""
import json
import numpy as np, torch
src = open("compose_hybrid_trained.py").read()
exec(src.split("    r_all = judge_samples")[0].replace("NS_ = 600", "NS_ = 600"))
meas = json.load(open("out/compose_hybrid_trained.json"))
meas = meas["results"] if isinstance(meas, dict) and "results" in meas else meas
mw = {round(r["w"], 4): r["measured_share"] for r in meas}
out = {}
with torch.no_grad():
    for k in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
        rows = []
        for i in idxs:
            w = sig[i]; xw = states[i]
            pL = post(xw[..., :28], TL, k * w) @ onehot(labL); pR = post(xw[..., 28:], TR, k * w) @ onehot(labR)
            rows.append((float(w), float(((pL @ unseen) * pR).sum(1).mean()), mw[round(float(w), 4)]))
        err = np.array([p - m for _, p, m in rows])
        out[k] = dict(rows=rows, max_abs=float(np.abs(err).max()), mean_abs=float(np.abs(err).mean()))
        print(f"k={k:.1f}: max |err| {out[k]['max_abs']:.3f} mean {out[k]['mean_abs']:.3f} | " +
              " ".join(f"{w:.2f}:{p:.3f}/{m:.3f}" for w, p, m in rows), flush=True)
json.dump(out, open("out/compose_hybrid_trained_refit.json", "w"), indent=1)
print("DONE", flush=True)
