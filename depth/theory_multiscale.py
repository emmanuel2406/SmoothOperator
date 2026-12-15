"""One smoother, two gap sizes (follow-up to theory_asym.py's gap-mismatch result).

Data: two groups at -A and +A (A = 10, far apart so only the fine scale matters).
Left group half-gap aL = 1, right group half-gap aR in {0.5, 1, 2, 4}. Component width rho = 0.01.
Onset r0 in {0.3, 0.7, 1.5, 3}; exact score above the onset, a smoother below, down to rho.

Smoothers:
  box_fixed   proposal's box, half-width h = a0 - sigma/24 with a0 = 1 (tuned to the left gap only)
  box_oracle  same box but a0 = the half-gap of the group the sample is in (knows every gap: upper bound)
  box_prop    box with half-width lambda*sigma, lambda = 1 (scale-free, uses no gap at all)
  spl_k       Chen's S-PL built from the training points (gap midpoints and half-widths come from the data),
              ramp half-width delta = kappa*sigma, kappa in {0.25, 0.5}
  exact       control
Reported per group: share in the group's central part |z| <= 0.95 a_g ('bridge'), share at a training point
(within 3 rho), share outside the group's range, and wrong-group share.
Question: is there a smoother that interpolates in both groups without being told each gap?
"""
import json, time
import numpy as np
from scipy.special import logsumexp

A, aL, rho = 10.0, 1.0, 0.01
rng = np.random.default_rng(0)


def pts(aR):
    return np.array([-A - aL, -A + aL, A - aR, A + aR])


def logp(x, v, y):
    return logsumexp(-(x[:, None] - y) ** 2 / (2 * v), axis=1)


def exact_score(x, v, y):
    lw = -(x[:, None] - y) ** 2 / (2 * v); P = np.exp(lw - logsumexp(lw, 1, keepdims=True))
    return (P @ y - x) / v


def make_score(kind, y, aR):
    if kind == "exact":
        return exact_score
    if kind.startswith("box"):
        def s(x, v, y):
            sg = np.sqrt(v)
            if kind == "box_fixed": h = np.full_like(x, 1.0 - sg / 24)
            elif kind == "box_oracle": h = np.where(x < 0, aL, aR) - sg / 24
            else: h = np.full_like(x, 1.0 * sg)
            return (logp(x + h, v, y) - logp(x - h, v, y)) / (2 * h)
        return s
    kappa = float(kind.split("_")[1])
    gaps = [((y[i] + y[i + 1]) / 2, (y[i + 1] - y[i]) / 2) for i in range(len(y) - 1)]
    def s(x, v, y):
        d = kappa * np.sqrt(v)
        out = -(x - y[np.abs(x[:, None] - y[None]).argmin(1)]) / v
        for m, h in gaps:
            if h - d <= 0: continue
            mid = np.abs(x - m) < h - d
            out = np.where(mid, (x - m) * d / ((h - d) * v), out)
        return out
    return s


def run(kind, aR, r0, n=20000, steps=1000):
    y = pts(aR); S = make_score(kind, y, aR)
    k = rng.integers(0, 4, n); C = np.where(k < 2, -1, 1)
    x = y[k] + r0 * rng.standard_normal(n)
    sg = np.exp(np.linspace(np.log(r0), np.log(rho), steps + 1))
    f = lambda x, s: -s * S(x, s * s, y)
    for s, s2 in zip(sg[:-1], sg[1:]):
        k1 = f(x, s); xe = x + (s2 - s) * k1; x = x + (s2 - s) * 0.5 * (k1 + f(xe, s2))
    out = dict(kind=kind, aR=aR, r0=r0, wrong=float((C * x < 0).mean()))
    for g, ag, nm in [(-1, aL, "L"), (1, aR, "R")]:
        z = x[C == g] - g * A
        out[f"bridge_{nm}"] = float((np.abs(z) <= 0.95 * ag).mean())
        out[f"at_point_{nm}"] = float((np.abs(np.abs(z) - ag) < 3 * rho).mean())
        out[f"outside_{nm}"] = float((np.abs(z) > ag + 3 * rho).mean())
    return out


KINDS = ["exact", "box_fixed", "box_oracle", "box_prop", "spl_0.25", "spl_0.5"]
res = []
t = time.time()
for aR in [0.5, 1.0, 2.0, 4.0]:
    for r0 in [0.3, 0.7, 1.5, 3.0]:
        for kind in KINDS:
            if kind == "exact" and r0 != 1.5: continue
            o = run(kind, aR, r0); res.append(o)
            print(f"aR={aR:3.1f} r0={r0:3.1f} {kind:10s}: bridge L {o['bridge_L']:.3f} R {o['bridge_R']:.3f} | at point L {o['at_point_L']:.3f} "
                  f"R {o['at_point_R']:.3f} | outside L {o['outside_L']:.3f} R {o['outside_R']:.3f} | wrong {o['wrong']:.1e}  ({time.time()-t:.0f}s)", flush=True)
json.dump(res, open("out/theory_multiscale.json", "w"), indent=1)

# best onset per smoother: maximise min(bridge_L, bridge_R) subject to outside <= 5% in both groups
print("\nbest onset per smoother (maximise the worse group's bridge share, outside <= 5%):")
for aR in [0.5, 1.0, 2.0, 4.0]:
    for kind in KINDS[1:]:
        rows = [o for o in res if o["kind"] == kind and o["aR"] == aR and max(o["outside_L"], o["outside_R"]) <= 0.05]
        if not rows: print(f"aR={aR}: {kind:10s} none valid"); continue
        b = max(rows, key=lambda o: min(o["bridge_L"], o["bridge_R"]))
        print(f"aR={aR}: {kind:10s} best r0 {b['r0']}: worse-group bridge {min(b['bridge_L'], b['bridge_R']):.3f} (L {b['bridge_L']:.3f}, R {b['bridge_R']:.3f})", flush=True)
print("DONE", flush=True)
