"""Is the tilt-law constant just the cleanliness cut-off? (follow-up to theory_tilt_law.py, which found
theta_half ~ 0.105 x small/big with 'clean' = top >= 0.9, runner-up <= 0.1.) Generalise clean to top >= 1-q,
runner-up <= q and measure theta_half for q in {0.05, 0.1, 0.2} on the same samples. Prediction: theta_half ~ q x small/big."""
import json
import numpy as np, torch
src = open("theory_findparts.py").read().replace('DEV = "mps" if torch.backends.mps.is_available() else "cpu"', 'DEV = "cpu"')
exec(src.split("res = {}")[0])
N_, ST = 1000, 160
TH = np.array([0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.065, 0.08, 0.1, 0.125, 0.15, 0.2, 0.25, 0.3])
QS = [0.05, 0.1, 0.2]
def newc(x, ac, as_, q):
    def clean(C):
        s = np.sort(C, 1); return C.argmax(1), (s[:, -1] >= 1 - q) & (s[:, -2] <= q)
    c, cc = clean(x[:, :K] / ac); s, sc = clean(x[:, K:K + S] / as_)
    return float((cc & sc & ~seen[c, s]).mean())
res = {}
for ratio in [1.0, 2.0]:
    as_ = 2.0; ac = ratio * as_; ai = 0.5
    Y = build(ac, as_, ai); T = torch.tensor(Y, dtype=torch.float64)
    smax = 30 * float(np.sqrt(2 * (ac * ac + as_ * as_ + ai * ai))); sig = np.exp(np.linspace(np.log(smax), np.log(0.005), ST + 1))
    torch.manual_seed(0); x0 = T.mean(0) + smax * torch.randn(N_, dim, dtype=torch.float64)
    E = np.eye(dim); nc = {q: [] for q in QS}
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
        for q in QS: nc[q].append(newc(x.numpy(), ac, as_, q))
    small = min(ac, as_) / max(ac, as_); res[ratio] = {}
    for q in QS:
        v = np.array(nc[q]); half = v[0] / 2; j = int(np.argmax(v < half))
        thh = float(np.interp(half, [v[j], v[j - 1]], [TH[j], TH[j - 1]])) if j > 0 else float("nan")
        res[ratio][q] = dict(new_combo=v.tolist(), theta_half=thh)
        print(f"a_c/a_s {ratio}: q {q:.2f} new combos {' '.join(f'{u:.2f}' for u in v)} | theta_half {thh:.3f} | "
              f"theta_half/(small/big) {thh/small:.3f} | /q {thh/small/q:.2f}", flush=True)
json.dump({str(k): {str(q): w for q, w in v.items()} for k, v in res.items()}, open("out/theory_tilt_cutoff.json", "w"), indent=1)
print("DONE", flush=True)
