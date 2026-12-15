"""Numerical check of CS_2243_Project_Proposal.pdf, Theorem 1 (four-component Gaussian mixture, box-averaged score).

Simulates the proposal's flow exactly:  S_v(x) = [log p_v(x+h) - log p_v(x-h)] / (2h),  h(v) = a - sqrt(v)/24,
dX/dv = -S_v(X)/2 from v = r^2 down to rho^2 (Heun on a log-sigma grid), start X ~ p_{r^2}.
Reports Pr{X in B_C}, Pr{X not in T_C}, Pr{C X < 0} against the stated bounds, the closed-form value from the
linear middle-region map (Chen Prop. 3 / theory_timing.py), and then the same quantities OUTSIDE the theorem's
assumptions (smaller A/a, earlier/later onsets) to see which assumptions matter.
"""
import json
import numpy as np
from scipy.stats import norm
from scipy.special import logsumexp

a, rho = 1.0, 0.01
rng = np.random.default_rng(0)


def logp(x, v, A):
    mu = np.array([-A - a, -A + a, A - a, A + a])
    return logsumexp(-(x[:, None] - mu) ** 2 / (2 * v), axis=1)


def flow(A, r, n=200000, steps=4000, kappa=1 / 24):
    C = rng.choice([-1, 1], n); J = rng.choice([-1, 1], n)
    x = C * A + J * a + r * rng.standard_normal(n)
    sg = np.exp(np.linspace(np.log(r), np.log(rho), steps + 1))
    def f(x, s):                                     # dx/dsigma = -sigma * S_{sigma^2}(x)
        v = s * s; h = a - kappa * s
        return -s * (logp(x + h, v, A) - logp(x - h, v, A)) / (2 * h)
    for s, s2 in zip(sg[:-1], sg[1:]):
        k1 = f(x, s); xe = x + (s2 - s) * k1; x = x + (s2 - s) * 0.5 * (k1 + f(xe, s2))
    return x, C


def closed_form_B(r, kappa=1 / 24):
    """middle region maps z -> z (a - kappa rho)/(a - kappa r): P(|z_end| < 0.95a) under N(+-a, r^2)."""
    thr = 0.95 * a * (a - kappa * r) / (a - kappa * rho)
    return float(norm.cdf((thr - a) / r) - norm.cdf((-thr - a) / r))


out = {}
print("--- inside the theorem: A = 30a, rho = a/100 ---", flush=True)
for A, r in [(30, 5.0), (30, 5.5), (30, 6.0)] + [(30, 0.3), (30, 0.7), (30, 1.0), (30, 2.0), (30, 3.0), (30, 10.0)] \
        + [(A, r) for A in [3, 5, 10] for r in [0.7, 1.0, 2.0, 5.0]]:
    x, C = flow(A, r)
    z = x - C * A
    B = float((np.abs(z) <= 0.95 * a).mean()); notT = float((np.abs(z) > a + 3 * rho).mean()); wrong = float((C * x < 0).mean())
    e = 0.5 * norm.cdf(-(A - a) / r) + 0.5 * norm.cdf(-(A + a) / r)
    fineTV = norm.cdf(a / r) - 0.5
    out[f"A={A},r={r}"] = dict(A=A, r=r, P_bridge=B, P_bridge_closed_form=closed_form_B(r), P_not_T=notT, P_wrong_group=wrong,
                               e_r=float(e), fine_TV=float(fineTV), coarse_TV=float(1 - 2 * e))
    print(f"A={A:2d} r={r:4.1f}: P(B_C) {B:.4f} (closed form {closed_form_B(r):.4f})  P(not T_C) {notT:.5f}  "
          f"P(wrong group) {wrong:.2e} (e(r) {e:.2e})  | fine TV {fineTV:.3f}  coarse TV {1-2*e:.6f}", flush=True)
json.dump(out, open("out/check_proposal.json", "w"), indent=1)
print("DONE")
