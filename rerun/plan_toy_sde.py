"""PLAN.md A4 and T8: the four-point toy with noise re-injected below the onset.

Below the onset the sampler takes
    dx = (1 + eta) r s(x, r) |dr| + sqrt(2 eta r |dr|) xi,
eta = 0 is the probability-flow ODE of plan_toy.py, eta = 1 the reverse SDE. The exact score still runs above the
onset, so the onset state is (uniform training point) + r0 z in every case.

T8 ramp formula. Inside a resolved gap the S-PL score is linear, s = kappa z / (r (h - kappa r)). So a particle that
stays in the ramp ends at
    z_out = G0^(1 + eta) z_0 + sqrt(V) xi,   G(r) = h / (h - kappa r),   V = int_0^r0 2 eta r G(r)^(2 + 2 eta) dr.
The ODE stretches the ramp by G0. The SDE stretches it by G0^2 and adds noise of variance V. The formula ignores
particles that leave the ramp for a core and particles that come back.
"""
import json, math, os, sys, time
import numpy as np
from multiprocessing import Pool
from scipy.special import ndtr

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import plan_toy as pt

a = pt.a
RATIOS, KAPPAS, ETAS, KINDS = [10, 50], [0.25, 0.5, 1.0, 2.0], [0.0, 0.25, 1.0], ["spl_aware", "spl_nn2"]
N, STEPS, SMIN, N_ONSET = 4000, 1000, 1e-3, 24


def integrate(score, x, r0s, eta, rng, steps=STEPS):
    sg = np.exp(np.linspace(np.log(r0s), math.log(SMIN), steps + 1))
    for i in range(steps):
        s, s2 = sg[i][:, None], sg[i + 1][:, None]; dr = s - s2
        x = x + (1 + eta) * s * score(x, s) * dr
        if eta > 0: x = x + np.sqrt(2 * eta * s * dr) * rng.standard_normal(x.shape)
    return x


def ramp_formula(r0s, kappa, eta, tol, M=4000):
    """I from the ramp formula on one pair (half-gap a), onset state = point + r0 z"""
    out = []
    q = pt.ndtri((np.arange(M) + 0.5) / M)
    for r0 in r0s:
        if kappa * r0 >= a: out.append(0.0); continue
        G0 = a / (a - kappa * r0)
        rr = np.linspace(0, r0, 2001); V = np.trapz(2 * eta * rr * (a / (a - kappa * rr)) ** (2 + 2 * eta), rr)
        z0 = a + r0 * q; z0 = z0[np.abs(z0) < a - kappa * r0]                       # ramp particles of the point at +a
        mu = G0 ** (1 + eta) * z0
        if V <= 0: p = (np.abs(mu) < a - tol).astype(float)
        else: p = ndtr((a - tol - mu) / math.sqrt(V)) - ndtr((-a + tol - mu) / math.sqrt(V))
        out.append(float(p.sum() / M))
    return out


def run(arg):
    ratio, kappa, kind, eta = arg
    A = ratio * a; y = np.array([-A - a, -A + a, A - a, A + a])
    r0s = np.geomspace(0.05 * a, 3.0 * a, N_ONSET)
    rng = np.random.default_rng(7 + 1000 * ratio + int(100 * kappa) + int(10 * eta))
    k0 = rng.integers(0, 4, N); x0 = y[k0][None] + r0s[:, None] * rng.standard_normal((len(r0s), N))
    cs = np.where(k0 < 2, -A, A); cr = np.sign(x0) * A
    t0 = time.time()
    xo = integrate(pt.make_score(kind, y, kappa, A), x0.copy(), r0s, eta, rng)
    m = pt.metrics(xo, cs, cr, A)
    return dict(ratio=ratio, kappa=kappa, kind=kind, eta=eta, r0=r0s.tolist(), sec=time.time() - t0,
                meas={k: v.tolist() for k, v in m.items()}, ramp={str(t): ramp_formula(r0s, kappa, eta, t) for t in pt.TOLS})


if __name__ == "__main__":
    jobs = [(r, k, kind, e) for r in RATIOS for k in KAPPAS for kind in KINDS for e in ETAS]
    T0 = time.time(); cells = []
    with Pool(int(os.environ.get("TOY_PROCS", "3"))) as pool:
        for i, c in enumerate(pool.imap_unordered(run, jobs)):
            cells.append(c)
            print(f"[{i + 1}/{len(jobs)}] A/a {c['ratio']} kappa {c['kappa']} {c['kind']} eta {c['eta']} ({c['sec']:.0f}s, total {time.time() - T0:.0f}s)", flush=True)
    json.dump(dict(cells=cells), open(os.path.join(HERE, "out", "plan_toy_sde.json"), "w"))
    get = lambda r, k, kind, e: next(c for c in cells if (c["ratio"], c["kappa"], c["kind"], c["eta"]) == (r, k, kind, e))
    for tol in (0.05, 0.2):
        print(f"\nBest interpolation rate over onsets, tolerance {tol} (onset in a): ODE | eta 0.25 | SDE, each as measured (ramp formula)")
        for r in RATIOS:
            for k in KAPPAS:
                for kind in KINDS:
                    txt = []
                    for e in ETAS:
                        c = get(r, k, kind, e); I = np.array(c["meas"][f"I_pair_{tol}"]); L = np.array(c["meas"]["L_pair_0.05"]); F = np.array(c["ramp"][str(tol)])
                        j, jf = I.argmax(), F.argmax()
                        txt.append(f"r0 {c['r0'][j]:.2f} I {I[j]:.3f} L {L[j]:.3f} deep {c['meas']['Ideep_pair'][j]:.3f} ({c['r0'][jf]:.2f}, {F[jf]:.3f})")
                    print(f"  A/a {r:2d} kappa {k:4.2f} {kind:9s}: " + " | ".join(txt))
    print("\nCurves at A/a = 50, spl_aware, tolerance 0.05: onset: I ODE / eta 0.25 / SDE  (ramp formula for the SDE)")
    for k in KAPPAS:
        cs_ = [get(50, k, "spl_aware", e) for e in ETAS]
        print(f"  kappa {k}: " + "  ".join(f"{cs_[0]['r0'][j]:.2f}: {cs_[0]['meas']['I_pair_0.05'][j]:.2f}/{cs_[1]['meas']['I_pair_0.05'][j]:.2f}/{cs_[2]['meas']['I_pair_0.05'][j]:.2f} ({cs_[2]['ramp']['0.05'][j]:.2f})"
                                         for j in range(0, N_ONSET, 2)))
    print(f"\ntotal {time.time() - T0:.0f}s\nDONE")
