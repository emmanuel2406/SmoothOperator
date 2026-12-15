"""Does a small learned score behave like Chen's S-PL with some effective onset r0 and kappa?
(EXPERIMENTS.md section 2.5 to-do.)

Data: four points -A-a, -A+a, A-a, A+a with a = 1, A = 5 (two 'classes' of two 'images').
Model: ReLU MLP denoiser, input (c_in x, log sigma), EDM preconditioning, trained by denoising score matching
with weight decay lambda in {0, 1e-4, 1e-3, 1e-2}. Sampler: PF-ODE (Heun) from sigma = 40 to 0.002.
Measured: copies (within 0.05 of a point), interpolants inside a within-class gap / the between-class gap,
and the share in each gap's central half; then the S-PL timing law (theory_timing.py closed form, any r0, kappa)
is fitted to those numbers to read off the network's effective onset and kappa.
Also reports, per sigma, how far the learned denoiser is from the exact one at the within-class gap midpoint.
"""
import json, time
import numpy as np, torch, torch.nn as nn
from scipy.stats import norm
from scipy.optimize import minimize

torch.manual_seed(0); np.random.seed(0)
a, A = 1.0, 5.0
Y = torch.tensor([-A - a, -A + a, A - a, A + a])
SD = float(Y.std())


class Net(nn.Module):
    def __init__(s, h=256):
        super().__init__()
        s.f = nn.Sequential(nn.Linear(2, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, 1))

    def forward(s, x, sig):                          # EDM preconditioning
        cs = SD ** 2 / (sig ** 2 + SD ** 2); co = sig * SD / (sig ** 2 + SD ** 2).sqrt(); ci = 1 / (sig ** 2 + SD ** 2).sqrt()
        return cs * x + co * s.f(torch.stack([ci * x, sig.log() / 4], -1)).squeeze(-1)


def exact_D(x, sig):
    lw = -(x[:, None] - Y[None]) ** 2 / (2 * sig[:, None] ** 2)
    return (torch.softmax(lw, 1) * Y[None]).sum(1)


def train(wd, steps=12000, bs=4096):
    net = Net(); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for it in range(steps):
        y = Y[torch.randint(0, 4, (bs,))]
        sig = torch.exp(torch.randn(bs) * 1.6 - 0.4).clamp(0.002, 60)
        x = y + sig * torch.randn(bs)
        w = (sig ** 2 + SD ** 2) / (sig * SD) ** 2
        loss = (w * (net(x, sig) - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return net


@torch.no_grad()
def sample(D, N=60000, steps=400):
    sig = torch.exp(torch.linspace(np.log(40), np.log(0.002), steps + 1))
    x = sig[0] * torch.randn(N)
    for s, s2 in zip(sig[:-1], sig[1:]):
        f1 = (x - D(x, s.expand(N))) / s; xe = x + (s2 - s) * f1
        x = x + (s2 - s) * 0.5 * (f1 + (xe - D(xe, s2.expand(N))) / s2)
    return x.numpy()


y = Y.numpy(); gaps = [(-A, a), (0.0, A - a), (A, a)]


def metrics(x):
    near = np.abs(x[:, None] - y[None]).min(1) < 0.05
    fine_in = (np.abs(x - gaps[0][0]) < a - 0.05) | (np.abs(x - gaps[2][0]) < a - 0.05)
    coarse_in = np.abs(x) < (A - a) - 0.05
    return dict(copies=float(near.mean()), fine_interp=float(fine_in.mean()), coarse_interp=float(coarse_in.mean()),
                fine_central=float(((np.abs(x - gaps[0][0]) < a / 2) | (np.abs(x - gaps[2][0]) < a / 2)).mean()),
                coarse_central=float((np.abs(x) < (A - a) / 2).mean()),
                outside=float(((x < y[0] - 0.05) | (x > y[-1] + 0.05)).mean()))


def spl_law(r0, kappa, send=0.002):
    """closed form (theory_timing.py): interpolant share and central-half share for each gap type."""
    out = {}
    for name, (m, h) in [("fine", gaps[0]), ("coarse", gaps[1])]:
        if kappa * r0 >= h: out[name + "_interp"] = out[name + "_central"] = np.nan; continue
        c = (h - kappa * send) / (h - kappa * r0)
        mid = lambda half: sum(0.25 * (norm.cdf((m + half - yk) / r0) - norm.cdf((m - half - yk) / r0)) for yk in y)
        k = 2 if name == "fine" else 1
        out[name + "_interp"] = k * mid(h - kappa * r0); out[name + "_central"] = k * mid(h / (2 * c))
    return out


res = {}
mex = {}

res["exact"] = mex
for wd in [0.1, 1.0, 3.0, 10.0]:
    t = time.time(); net = train(wd)
    with torch.no_grad():
        m = metrics(sample(lambda x, s: net(x, s)))
        dev = {}
        for s in [0.05, 0.1, 0.2, 0.3, 0.5, 1.0, 2.0]:          # learned vs exact denoiser across the fine gap
            xs = torch.linspace(-A - a, -A + a, 201); ss = torch.full_like(xs, s)
            dev[s] = float((net(xs, ss) - exact_D(xs, ss)).abs().max())
    # fit effective (r0, kappa) of the S-PL law to the four gap numbers
    target = np.array([m["fine_interp"], m["fine_central"], m["coarse_interp"], m["coarse_central"]])
    def loss(p):
        r0, k = np.exp(p); L = spl_law(r0, k)
        v = np.array([L["fine_interp"], L["fine_central"], L["coarse_interp"], L["coarse_central"]])
        return 1e3 if np.isnan(v).any() else float(((v - target) ** 2).sum())
    best = min((minimize(loss, np.log([r, k]), method="Nelder-Mead") for r in [0.2, 0.5, 1.0] for k in [0.3, 1.0, 2.0]), key=lambda o: o.fun)
    r0, k = np.exp(best.x); fit = spl_law(r0, k)
    res[str(wd)] = dict(metrics=m, max_dev_from_exact_D=dev, fit_r0=float(r0), fit_kappa=float(k), fit=fit, fit_sq_err=float(best.fun))
    print(f"wd={wd}: {time.time()-t:.0f}s  " + " ".join(f"{kk} {vv:.4f}" for kk, vv in m.items()), flush=True)
    print(f"    |learned D - exact D| max over fine gap at sigma " + ", ".join(f"{s}: {v:.3f}" for s, v in dev.items()), flush=True)
    print(f"    best S-PL fit: r0 {r0:.3f}, kappa {k:.3f} -> fine interp {fit['fine_interp']:.4f} central {fit['fine_central']:.4f}, "
          f"coarse interp {fit['coarse_interp']:.4f} central {fit['coarse_central']:.4f} (sq err {best.fun:.2e})", flush=True)
    np.save(f"out/learned_samples_wd{wd}.npy", sample(lambda x, s: net(x, s), N=20000))
json.dump(res, open("out/theory_learned_strong.json", "w"), indent=1, default=float)
print("DONE")
