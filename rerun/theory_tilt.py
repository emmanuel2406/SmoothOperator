"""How precisely must the parts be found? Tilt the true class block toward the style block by angle theta
(and vice versa), run the block-local sampler, and count new combinations. Follow-up to theory_findparts.py:
blocks recovering 96-97% of each part (theta ~ 0.2 rad) gave no new combinations when class is twice style."""
import json
import numpy as np, torch
exec(open("theory_findparts.py").read().split("res = {}")[0])
res = {}
for name, (ac, as_, ai) in {"class4_style2": (4.0, 2.0, 1.0), "equal3": (3.0, 3.0, 1.0), "class2_style4": (2.0, 4.0, 1.0)}.items():
    Y = build(ac, as_, ai); T = torch.tensor(Y, dtype=torch.float32, device=DEV)
    smax, smin = 30 * float(np.sqrt(2 * (ac * ac + as_ * as_ + ai * ai))), 0.01
    sig = np.exp(np.linspace(np.log(smax), np.log(smin), STEPS + 1))
    x0 = T.mean(0) + smax * torch.randn(N, dim, device=DEV)
    rows = []
    for th in [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3]:
        E = np.eye(dim); c, s_ = np.cos(th), np.sin(th)
        Bc = c * E[:, :K] + s_ * E[:, K:K + S]; Bs = -s_ * E[:, :K] + c * E[:, K:K + S]          # rotate the pair of blocks
        blocks = [Bc, Bs, E[:, K + S:]]
        Bt = [torch.tensor(B, dtype=torch.float32, device=DEV) for B in blocks]; TB = [(T @ B, ((T @ B) ** 2).sum(1)) for B in Bt]
        def D(x, s):
            o = torch.zeros_like(x)
            for B, (tb, tq) in zip(Bt, TB):
                xb = x @ B; P = torch.softmax(-((xb ** 2).sum(1, keepdim=True) - 2 * xb @ tb.T + tq[None]) / (2 * s * s), 1)
                o = o + (P @ tb) @ B.T
            return o
        x = x0.clone()
        for s, s2 in zip(sig[:-1], sig[1:]):
            f = lambda x, s: (x - D(x, s)) / s
            k1 = f(x, s); xe = x + (s2 - s) * k1; x = x + (s2 - s) * 0.5 * (k1 + f(xe, s2))
        m = measure(x.cpu().numpy(), ac, as_, ai); m["theta"] = th; m["captured"] = float(np.cos(th) ** 2); rows.append(m)
        print(f"{name:14s} theta {th:.2f} (captures {np.cos(th)**2:.3f}) class_clean {m['class_clean']:.2f} style_clean {m['style_clean']:.2f} "
              f"NEW COMBO {m['new_combo']:.3f} ({m['distinct_new_combos']}/50)", flush=True)
    res[name] = rows
json.dump(res, open("out/theory_tilt.json", "w"), indent=1)
print("DONE", flush=True)
