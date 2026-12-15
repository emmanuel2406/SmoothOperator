"""Local anchor for the score-smoothing experiment (CPU, $0).

Chen's two-training-point setting with the same prompt-free construction used for SD:
two near-Dirac modes ("cat" at +m, "dog" at -m) plus a broad, frequent complement class
("other") that is never sampled. Exact classifier posteriors, exact component scores.
For each (t_on, tau): fraction of samples between the modes (interpolation), distance to the
nearest training point, KL to uniform on the segment (d = 1), and paired mode flips.

    PYTHONPATH=. python experiments/smoothing_gmm.py
"""
from __future__ import annotations

import json
import math
import os
import time

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from kmode.content_modes import gmm_classifier_eval, make_content_eps_fn  # noqa: E402
from kmode.gmm import DiagGMM  # noqa: E402
from kmode.sampler import sd_alphas_cumprod, trailing_timesteps  # noqa: E402
from kmode.smoothing import T_ON, TAUS, run_branch, run_trunk, seed_stream, t_on_indices  # noqa: E402

OUT = "results/smoothing/gmm"
ABAR = sd_alphas_cumprod()
LAM = torch.tensor([0.5, 0.5], dtype=torch.float64).log()


def make_gmm(d: int, sep: float, s2_mode: float = 1e-4):
    """Modes at +/- m (|m| = sep/2) on axis e1; 'other' broad and off-axis (pi = 0.8)."""
    m = torch.zeros(3, d, dtype=torch.float64)
    m[0, 0], m[1, 0] = sep / 2, -sep / 2
    if d == 1:
        m[2, 0] = 3 * sep
    else:
        m[2, 1] = 2 * sep
    s2 = torch.tensor([[s2_mode], [s2_mode], [1.0]], dtype=torch.float64).expand(3, d).clone()
    return DiagGMM(m, s2, torch.tensor([0.1, 0.1, 0.8]), ABAR)


def metrics(z0: torch.Tensor, G: DiagGMM, sep: float, base_side=None):
    x = z0[:, 0] / (sep / 2)                         # +1 = cat point, -1 = dog point
    off = z0[:, 1:].norm(dim=1) / (sep / 2) if z0.shape[1] > 1 else torch.zeros_like(x)
    d_train = torch.minimum((z0 - G.m[0]).norm(dim=1), (z0 - G.m[1]).norm(dim=1)) / (sep / 2)
    between = ((x.abs() < 0.9) & (off < 0.5)).float().mean().item()
    side = torch.sign(x)
    out = {"between_frac": between, "mean_dist_to_train": d_train.mean().item(),
           "memorized_frac": (d_train < 0.05).float().mean().item(),
           "other_leak_frac": (off >= 0.5).float().mean().item(),
           # interpolation vs collapse: spread along the segment and how much of it is covered
           "x_std": x.std().item(), "collapsed_frac": (x.abs() < 0.1).float().mean().item(),
           "coverage": float(np.mean(np.histogram(x.clamp(-1, 1).numpy(), bins=10, range=(-1, 1))[0] >= 0.02 * len(x))),
           "cat_frac": (x > 0).float().mean().item()}
    if base_side is not None:
        out["flip_frac"] = (side != base_side).float().mean().item()
    if z0.shape[1] == 1:
        # KL(uniform[-1,1] || histogram density of samples), Chen Prop. 15 style; eps-smoothed bins
        h, _ = np.histogram(x.numpy(), bins=40, range=(-1, 1))
        p = (h + 0.5) / (h.sum() + 20)
        out["kl_uniform_vs_samples"] = float(np.sum((1 / 40) * np.log((1 / 40) / p)))
    return out, x


def chen_tau(kappa: float, sep: float):
    """Noise-scaled temperature reproducing Chen's smoothed score between two training points.

    Chen's smoothed denoiser is ~linear (score ~0) over the whole segment between the points,
    i.e. a transition of fixed width in data units, while the exact posterior's transition
    shrinks like 1/SNR_t: for point modes at +/- m the log-odds along the mode axis (data units
    u) is 2 SNR_t |m| u. Tempering by tau_t = 2 kappa SNR_t |m|^2 gives width kappa |m| at
    every t (kappa ~ 1: soft across the whole segment)."""
    def f(t):
        a = ABAR[t].item()
        return max(1.0, 2 * kappa * a / (1 - a) * (sep / 2) ** 2)
    return f


CHEN_KAPPAS = [0.25, 0.5, 1.0]


def run_config(name: str, d: int, sep: float, n: int, steps: int = 250):
    G = make_gmm(d, sep)
    eps_fn, lwf, _ = make_content_eps_fn(gmm_classifier_eval(G, (0, 1)), ABAR, G.log_lambda, LAM, (0, 1))
    ts = trailing_timesteps(steps)
    idx = t_on_indices(ts)
    zT, noises = seed_stream(0, (n, d), len(ts), dtype=torch.float64, lazy=d > 64)
    t0 = time.time()
    tr = run_trunk(eps_fn, ABAR, ts, zT, noises, LAM, idx, weights="fn", log_weight_fn=lwf)
    base, xb = metrics(tr.z0, G, sep)
    lo = (tr.log_traces[..., 0] - tr.log_traces[..., 1]).abs()      # classifier mode log-odds [N, B]
    settle = [(lo[:, b] > math.log(99)).float().argmax().item() for b in range(n)]
    res = {"d": d, "sep": sep, "n": n, "baseline": base,
           "median_settle_t": float(np.median([ts[i] for i in settle])),
           "log_odds_median_by_t_on": {T_ON[k]: lo[i].median().item() for k, i in enumerate(idx)}, "grid": {}}
    xs = {}
    levels = [(f"{tau}", tau) for tau in TAUS] + [(f"chen{k:g}", chen_tau(k, sep)) for k in CHEN_KAPPAS]
    for key, tau in levels:
        for k, i in enumerate(idx):
            br = run_branch(eps_fn, ABAR, ts, tr, noises, LAM, i, tau, weights="fn", log_weight_fn=lwf)
            m, x = metrics(br.z0, G, sep, base_side=torch.sign(xb))
            res["grid"][f"{T_ON[k]}|{key}"] = m
            xs[(T_ON[k], key)] = x.numpy()
    res["seconds"] = time.time() - t0
    return res, xs, xb.numpy()


def plot(name, res, xs, xb):
    import matplotlib.cm as cm
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
    keys = [(f"{tau}", "τ=∞" if math.isinf(tau) else f"τ={tau:g}") for tau in TAUS] + \
           [(f"chen{k:g}", f"Chen-scaled κ={k:g}") for k in CHEN_KAPPAS]
    for c, (tau, lab) in zip(colors, keys):
        y = [res["grid"][f"{t}|{tau}"]["between_frac"] for t in T_ON]
        axes[0].plot(T_ON, y, "-o", color=c, lw=2, ms=6, label=lab)
        y = [res["grid"][f"{t}|{tau}"]["flip_frac"] for t in T_ON]
        axes[1].plot(T_ON, y, "-o", color=c, lw=2, ms=6, label=lab)
    axes[0].axhline(res["baseline"]["between_frac"], color="#888", ls="--", lw=1, label="no smoothing")
    axes[0].set(xlabel="t_on (smoothing on from t_on to 0)", ylabel="fraction between the modes",
                title=f"{name}: interpolation")
    axes[1].set(xlabel="t_on", ylabel="fraction that changed mode vs unsmoothed", title="paired mode flips")
    for a in axes[:2]:
        a.invert_xaxis(); a.grid(alpha=0.3); a.legend(frameon=False, fontsize=8)
    # final positions along the mode axis for tau = 8 at several t_on
    bins = np.linspace(-1.3, 1.3, 60)
    axes[2].hist(xb, bins=bins, histtype="step", color="#888", lw=1.5, label="no smoothing")
    for c, t in zip(colors, [999, 700, 500, 300]):
        axes[2].hist(xs[(t, "chen0.5")], bins=bins, histtype="step", color=c, lw=1.5, label=f"Chen κ=0.5, t_on={t}")
    axes[2].set(xlabel="final position on mode axis (-1 dog, +1 cat)", ylabel="count", title="where samples land")
    axes[2].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{OUT}/{name}.png", dpi=120)
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    import sys
    configs = [("d1", 1, 2.0, 2000), ("d2", 2, 2.0, 2000), ("d16384", 16384, 25.0, 128)]
    if len(sys.argv) > 1:
        configs = [c for c in configs if c[0] in sys.argv[1:]]
    summary = {}
    if os.path.exists(f"{OUT}/summary.json"):
        summary = json.load(open(f"{OUT}/summary.json"))
    for name, d, sep, n in configs:
        res, xs, xb = run_config(name, d, sep, n)
        summary[name] = res
        plot(name, res, xs, xb)
        print(f"{name}: baseline {res['baseline']}, settle t~{res['median_settle_t']:.0f}, {res['seconds']:.0f}s",
              flush=True)
        for key in [f"{tau}" for tau in TAUS] + [f"chen{k:g}" for k in CHEN_KAPPAS]:
            row = " ".join(f"{res['grid'][f'{t}|{key}']['between_frac']:.2f}/{res['grid'][f'{t}|{key}']['flip_frac']:.2f}"
                           for t in T_ON)
            print(f"  {key:>8}: between/flip by t_on {T_ON}: {row}", flush=True)
        with open(f"{OUT}/summary.json", "w") as fh:
            json.dump(summary, fh, indent=1)


if __name__ == "__main__":
    main()
