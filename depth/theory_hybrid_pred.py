"""Predict the hybrid sampler's new-combination rate (theory_compose.py: exact above w, part-by-part below).
Below the switch the style block is denoised on its own, so the final style is (to first order) drawn from the
style-block posterior at the switch:  p(s | x_style(w)) prop. to  count(s) exp(-|x_style - a_s f_s|^2 / (2 w^2)).
If the class is already fixed at w, the new-combination rate is
    pred(w) = mean over samples of  sum_{s unseen with the final class}  p(s | x_style(w)).
Exact path recomputed on the CPU with the same seeds as theory_compose.py; compared with its measured 'hybrid' curve."""
import json
import numpy as np, torch
src = open("theory_compose.py").read()
src = src.replace('DEV = "mps" if torch.backends.mps.is_available() else "cpu"', 'DEV = "cpu"')
exec(src.split("res = {}")[0])
meas = json.load(open("out/theory_compose.json"))["results"]
out = {}
for name, (ac, as_, ai) in {"M2": (4.0, 2.0, 1.0), "M3": (9.0, 3.0, 1.0)}.items():
    Y = build(ac, as_, ai); T = torch.tensor(Y, device=DEV); sq = (T ** 2).sum(1)
    R = torch.tensor(np.linalg.qr(rng.standard_normal((dim, dim)))[0].astype(np.float32), device=DEV)   # keep rng in step
    blocks_rand = np.split(rng.permutation(dim), np.cumsum([K, S]))
    post = lambda x, s: torch.softmax(-((x ** 2).sum(1, keepdim=True) - 2 * x @ T.T + sq[None]) / (2 * s * s), 1)
    smax, smin = 30 * float(np.sqrt(2 * (ac * ac + as_ * as_ + ai * ai))), 0.01
    sig = np.exp(np.linspace(np.log(smax), np.log(smin), STEPS + 1))
    W = np.exp(np.linspace(np.log(0.2 * ai), np.log(1.5 * ac), 14)); need = {int(np.argmax(sig <= w)): w for w in W}
    x = T.mean(0) + smax * torch.randn(N, dim, device=DEV); states = {}
    for i, (s, s2) in enumerate(zip(sig[:-1], sig[1:])):
        if i in need: states[i] = x.clone()
        f = lambda x, s: (x - post(x, s) @ T) / s
        k1 = f(x, s); xe = x + (s2 - s) * k1; x = x + (s2 - s) * 0.5 * (k1 + f(xe, s2))
    cfin = labc[post(x, smin).argmax(1).numpy()]
    cnt = np.bincount(labs, minlength=S).astype(float)
    rows = []
    for (i, w), m in zip(sorted(need.items(), key=lambda t: t[1]), meas[name]["sweep"]):
        xs = states[i][:, K:K + S].numpy()
        lw = np.log(cnt)[None] - ((xs[:, None, :] - as_ * np.eye(S)[None]) ** 2).sum(-1) / (2 * w * w)
        p = np.exp(lw - lw.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
        # class at the switch: share already committed to the final class
        pc = post(states[i], w).numpy(); pcls = np.stack([pc[:, labc == k].sum(1) for k in range(K)], 1)
        pred = float((p * ~seen[cfin]).sum(1).mean())
        rows.append(dict(w=float(w), predicted=pred, measured=m["hybrid"]["new_combo"], class_mass_on_final=float(np.median(pcls[np.arange(N), cfin]))))
        print(f"{name} w={w:6.3f}: predicted new combos {pred:.3f} | measured {m['hybrid']['new_combo']:.3f} | median class mass on final class {rows[-1]['class_mass_on_final']:.2f}", flush=True)
    out[name] = rows
json.dump(out, open("out/theory_hybrid_pred.json", "w"), indent=1)
print("DONE", flush=True)
