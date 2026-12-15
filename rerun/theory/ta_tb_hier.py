"""T-A and T-B desk Monte Carlo for QUEUE_next.md. No sampler prefix: the onset state is a training point plus noise
(x = y0 + r0 Z, the exact marginal of the exact-score ODE), then the S-PL finish (Heun, 24 steps, as onset_lib) and the
exact finish from the same state as the reference. Same training sets as hierL_cond.py (same generator and seed).
Reports per (levels, M, ratio, seed, kappa): half-gap, fine and class window, peak onset (parabola in log r through the
5 points at the top, below the class window), I and L at the peak, L split into flips and low confidence, and the share of
onset states whose two nearest images differ in class.
Usage: ta_tb_hier.py CONFIGS  with CONFIGS like "4:128:3:0,1,2 4:128:1.5:0" (levels:M:ratio:seeds). Appends to theory/ta_tb_hier.jsonl.
"""
import json, math, os, sys, time
import numpy as np, torch
torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__))
D, B = 32, 2
N_TRAJ = int(os.environ.get("N_TRAJ", "2048")); N_R0 = int(os.environ.get("N_R0", "20"))
LO, HI = float(os.environ.get("R_LO", "0.4")), float(os.environ.get("R_HI", "1.5"))   # onset band in half-gaps
KS = [float(v) for v in os.environ.get("KS", "0.5 1").split()]


def hierarchy(L, M, R, seed):
    g = torch.Generator().manual_seed(2000 + seed)
    unit = lambda *s: torch.randn(*s, D, generator=g) / math.sqrt(D)
    centre = torch.zeros(*([B] * (L - 1)), D)
    for q in range(1, L):
        u = unit(*([B] * q)); centre = centre + R ** (L - q) * u.reshape(*([B] * q), *([1] * (L - 1 - q)), D)
    up = unit(*([B] * (L - 1)), M)
    Y = (centre[..., None, :] + up).reshape(-1, D).double(); k = B ** (L - 1)
    return Y, torch.arange(k).repeat_interleave(M), centre.reshape(k, D).double()


def sched(r0, steps=24, smin=1e-4, rho=7.0):
    i = np.arange(steps); s = (r0 ** (1 / rho) + i / (steps - 1) * (smin ** (1 / rho) - r0 ** (1 / rho))) ** rho
    return list(s) + [0.0]


def crossing(rs, vs, level):
    for i in range(len(rs) - 1, 0, -1):
        if vs[i] < level <= vs[i - 1]:
            f = (level - vs[i]) / (vs[i - 1] - vs[i]); return float(math.exp(math.log(rs[i]) + f * (math.log(rs[i - 1]) - math.log(rs[i]))))
    return None


def run(L, M, R, seed):
    T0 = time.time(); Y, lab, cen = hierarchy(L, M, R, seed); N, k = len(Y), len(cen); y2 = (Y ** 2).sum(1)
    sq = lambda x: ((x ** 2).sum(1, keepdim=True) - 2 * x @ Y.T + y2[None]).clamp_min_(0)
    g = torch.Generator().manual_seed(77 + seed)
    probe = torch.randperm(N, generator=g)[:2000]
    d = sq(Y[probe]).sqrt(); d[torch.arange(len(probe)), probe] = float("inf")
    h = float(torch.where(lab[probe][:, None] == lab[None], d, torch.full_like(d, float("inf"))).min(1).values.median()) / 2
    n = N_TRAJ; src = torch.randint(0, N, (n,), generator=g); Z = torch.randn(n, D, generator=g, dtype=torch.float64)
    y0, c0 = Y[src], lab[src]; ar = torch.arange(n)

    def exact(x, s):
        return torch.softmax(-sq(x) / (2 * s * s), 1) @ Y

    def spl(x, s, kp):
        d2 = sq(x); idx = d2.topk(2, dim=1, largest=False).indices
        y1, yb = Y[idx[:, 0]], Y[idx[:, 1]]; m, e = (y1 + yb) / 2, (y1 - yb) / 2
        h2 = (e ** 2).sum(1).clamp_min(1e-12); u = ((x - m) * e).sum(1) / h2; delta = kp * s / h2.sqrt()
        lam = (1 + (u / (1 - delta).clamp_min(1e-6)).clamp(-1, 1)) / 2
        out = lam[:, None] * y1 + (1 - lam[:, None]) * yb
        un = delta >= 1
        if un.any(): out[un] = torch.softmax(-d2[un] / (2 * s * s), 1) @ Y
        return out

    def ode(fn, x, r0):
        sg = sched(r0)
        for a, b in zip(sg[:-1], sg[1:]):
            d0 = (x - fn(x, a)) / a; xn = x + (b - a) * d0
            if b > 0: xn = x + (b - a) * 0.5 * (d0 + (xn - fn(xn, b)) / b)
            x = xn
        return x

    def classify(x):
        d2 = torch.cat([((xc[:, None] - cen[None]) ** 2).sum(-1) for xc in x.split(64)])
        return torch.softmax(-D * d2 / 2, 1).max(1)

    # windows as onset_lib measures them
    rg = np.geomspace(0.05 * h, 6 * R * h + 6 * h, 60); wf, wc = [], []
    for r in rg:
        w = torch.softmax(-sq(y0 + r * Z) / (2 * r * r), 1)
        wf.append(float(w[ar, src].mean())); wc.append(float((w * (lab[None] == c0[:, None])).sum(1).mean()))
    fine, cls = crossing(rg, wf, 0.5), crossing(rg, wc, (1 + 1 / k) / 2)
    r0s = np.geomspace(LO * h, HI * h, N_R0); rows = []
    for r0 in r0s:
        x = y0 + r0 * Z
        idx0 = sq(x).topk(2, dim=1, largest=False).indices; cross_on = float((lab[idx0[:, 0]] != lab[idx0[:, 1]]).double().mean())
        rc, rp = classify(ode(exact, x, r0))
        for kp in KS:
            xo = ode(lambda a, s: spl(a, s, kp), x, r0); conf, pred = classify(xo)
            dd, idx = sq(xo).topk(2, dim=1, largest=False); d12 = (Y[idx[:, 0]] - Y[idx[:, 1]]).norm(dim=1)
            rho = dd[:, 0].sqrt() / d12.clamp_min(1e-8)
            flip = pred != rp; low = ~flip & (conf < 0.8) & (rc >= 0.8); deg = flip | low
            rows.append(dict(kappa=kp, r0=float(r0), I=float((~deg & ~(rho < 0.025)).double().mean()), L=float(deg.double().mean()),
                             L_flip=float(flip.double().mean()), L_low=float(low.double().mean()), cross_onset=cross_on,
                             cross_out=float((lab[idx[:, 0]] != lab[idx[:, 1]]).double().mean()), src_flip=float((rp != c0).double().mean())))
    res = dict(L=L, M=M, ratio=R, seed=seed, n=n, h=h, fine=fine, cls=cls, rows=rows, peak={})
    for kp in KS:
        rr = [r for r in rows if r["kappa"] == kp and (cls is None or r["r0"] < cls)]
        I = np.array([r["I"] for r in rr]); lr = np.log([r["r0"] for r in rr]); j = int(I.argmax())
        a, b = max(0, j - 2), min(len(rr), j + 3); c = np.polyfit(lr[a:b], I[a:b], 2)
        lp = -c[1] / (2 * c[0]) if c[0] < 0 else lr[j]; lp = float(np.clip(lp, lr[a], lr[b - 1])); rp_ = math.exp(lp)
        itp = lambda key: float(np.interp(lp, lr, [r[key] for r in rr]))
        res["peak"][f"{kp:g}"] = dict(r=rp_, half_gaps=rp_ / h, fine_windows=rp_ / fine if fine else None, edge=bool(j in (0, len(rr) - 1)),
                                      **{key: itp(key) for key in ("I", "L", "L_flip", "L_low", "cross_onset", "cross_out")})
    p = res["peak"][f"{KS[0]:g}"]; q = res["peak"][f"{KS[1]:g}"]
    print(f"L{L} M{M} R{R:g} s{seed}: h {h:.3f} fine/h {fine / h:.3f} class/fine {(cls or float('nan')) / fine:.2f} | k{KS[0]:g} peak {p['half_gaps']:.3f} h = "
          f"{p['fine_windows']:.3f} fw I {p['I']:.3f} L {p['L']:.3f} (flip {p['L_flip']:.3f} low {p['L_low']:.3f}) cross_on {p['cross_onset']:.3f} "
          f"cross_out {p['cross_out']:.3f}{' EDGE' if p['edge'] else ''} | k{KS[1]:g} peak {q['half_gaps']:.3f} h = {q['fine_windows']:.3f} fw I {q['I']:.3f} L {q['L']:.3f} "
          f"({time.time() - T0:.0f}s)", flush=True)
    open(os.path.join(HERE, os.environ.get("OUT", "ta_tb_hier.jsonl")), "a").write(json.dumps(res) + "\n")


for cfg in sys.argv[1:]:
    L, M, R, seeds = cfg.split(":")
    for s in seeds.split(","): run(int(L), int(M), float(R), int(s))
print("DONE", flush=True)
