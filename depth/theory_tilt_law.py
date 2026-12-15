"""Tolerance law for part recovery (follow-up to theory_tilt.py). Leakage argument: a block tilted by theta toward
the other part carries a_big * sin(theta) of the larger part into the smaller part's coordinates, so the smaller
part stops being clean when a_big sin(theta) ~ q a_small (q set by the cleanliness cut-off), i.e. theta* ~ q a_small / a_big.
Sweep a_c / a_s at fixed a_s = 2, find theta_half where new combinations fall to half their theta = 0 value."""
import json
import numpy as np, torch
src = open("theory_findparts.py").read().replace('DEV = "mps" if torch.backends.mps.is_available() else "cpu"', 'DEV = "cpu"')
exec(src.split("res = {}")[0])
N_, ST = 1000, 160
TH = np.array([0, 0.01, 0.02, 0.03, 0.045, 0.06, 0.08, 0.1, 0.13, 0.17])
res = {}
for ratio in [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]:
    as_ = 2.0; ac = ratio * as_; ai = 0.5
    Y = build(ac, as_, ai); T = torch.tensor(Y, dtype=torch.float64)
    smax = 30 * float(np.sqrt(2 * (ac * ac + as_ * as_ + ai * ai))); sig = np.exp(np.linspace(np.log(smax), np.log(0.005), ST + 1))
    torch.manual_seed(0); x0 = T.mean(0) + smax * torch.randn(N_, dim, dtype=torch.float64)
    E = np.eye(dim); nc = []
    for th in TH:
        c, s_ = np.cos(th), np.sin(th)
        Bs = [torch.tensor(B) for B in (c * E[:, :K] + s_ * E[:, K:K + S], -s_ * E[:, :K] + c * E[:, K:K + S], E[:, K + S:])]
        TB = [(T @ B, ((T @ B) ** 2).sum(1)) for B in Bs]
        def D(x, s):
            o = torch.zeros_like(x)
            for B, (tb, tq) in zip(Bs, TB):
                xb = x @ B; P = torch.softmax(-((xb ** 2).sum(1, keepdim=True) - 2 * xb @ tb.T + tq[None]) / (2 * s * s), 1)
                o = o + (P @ tb) @ B.T
            return o
        x = x0.clone()
        for a, b in zip(sig[:-1], sig[1:]):
            f = lambda x, s: (x - D(x, s)) / s
            k1 = f(x, a); xe = x + (b - a) * k1; x = x + (b - a) * 0.5 * (k1 + f(xe, b))
        nc.append(measure(x.numpy(), ac, as_, ai)["new_combo"])
    nc = np.array(nc); half = nc[0] / 2
    j = int(np.argmax(nc < half)); th_half = float(np.interp(half, [nc[j], nc[j - 1]], [TH[j], TH[j - 1]])) if j > 0 else float("nan")
    res[ratio] = dict(theta=TH.tolist(), new_combo=nc.tolist(), theta_half=th_half, small_over_big=min(ac, as_) / max(ac, as_))
    print(f"a_c/a_s {ratio:3.1f}: new combos {' '.join(f'{v:.2f}' for v in nc)} | theta_half {th_half:.3f} | "
          f"theta_half / (small/big) = {th_half / res[ratio]['small_over_big']:.3f}", flush=True)
json.dump({str(k): v for k, v in res.items()}, open("out/theory_tilt_law.json", "w"), indent=1)
print("DONE", flush=True)
