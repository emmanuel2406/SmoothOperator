"""Phase 0a: test the theory on analytic Gaussian mixtures (local CPU, float64).

Configs
  2d       d=2,     means +-2u,     equal variances
  hd_mean  d=16384, means +-12.5u,  equal unit variances   (SD latent size, |dm| = 25)
  hd_cov   d=16384, as hd_mean, plus component 0 variance 0.6 on 2048 dims (covariance gap)

For N in {50, 250, 1000} (trailing spacing, SD scaled_linear schedule):
  A. Posterior tracking along exact trajectories (Prop. 3 + approximation (i)):
     Bayes-tracked gamma-hat (lambda init, and exact init) vs analytic gamma(z_t, t);
     path-KL (Prop. 5) and TV bound; final-step perturbation; init error at t=T (ii).
  B. Output laws: exact mixture-score sampler (reference, autograd), Bayes mixture,
     label-first, fixed-weight averaging, and true data; plus pathwise (E4) gap
     between Bayes mixture and reference under shared noise.

Usage: python experiments/gmm.py [--quick]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch

from kmode.gmm import DiagGMM
from kmode.sampler import mixture_sample, sd_alphas_cumprod, single_sample, trailing_timesteps

torch.set_num_threads(max(1, torch.get_num_threads()))
ABAR = sd_alphas_cumprod()
OUT = Path("results/gmm")


def make_config(name: str) -> tuple[DiagGMM, torch.Tensor]:
    g = torch.Generator().manual_seed(0)
    d = 2 if name == "2d" else 16384
    u = torch.randn(d, generator=g, dtype=torch.float64)
    u = u / u.norm()
    half = 2.0 if name == "2d" else 12.5
    means = torch.stack([half * u, -half * u])
    var = torch.full((2, d), 0.25 if name == "2d" else 1.0, dtype=torch.float64)
    if name == "hd_cov":
        var[0, :2048] = 0.6
    return DiagGMM(means, var, torch.tensor([0.5, 0.5]), ABAR), u


def logit(p: torch.Tensor) -> torch.Tensor:
    p = p.clamp(1e-12, 1 - 1e-12)
    return p.log() - (1 - p).log()


# ---------------------------------------------------------------------------- A
@torch.no_grad()
def track_along_exact(G: DiagGMM, ts: list[int], B: int, seed: int) -> dict:
    gen = torch.Generator().manual_seed(seed)
    z = torch.randn(B, G.d, generator=gen, dtype=torch.float64)
    lg0 = G.log_gamma(z, ts[0])
    init_logit = (lg0[:, 0] - lg0[:, 1])
    lam_logit = (G.log_lambda[0] - G.log_lambda[1]).expand(B)
    cum = torch.zeros(B, dtype=torch.float64)          # sum of Bayes log-odds increments
    exact_tr, lam_tr, ex_tr = [], [], []
    kl_lam = torch.zeros(B, dtype=torch.float64)
    kl_ex = torch.zeros(B, dtype=torch.float64)
    final_pert = {}
    N = len(ts)
    for i, t in enumerate(ts):
        a_t = ABAR[t]
        a_prev = ABAR[ts[i + 1]] if i + 1 < N else torch.tensor(1.0, dtype=torch.float64)
        alpha = a_t / a_prev
        beta = 1 - alpha
        var = beta * (1 - a_prev) / (1 - a_t)
        sbar = (1 - a_t).sqrt()

        eps = G.eps_components(z, t)                    # [B, 2, d]
        g = G.log_gamma(z, t).exp()
        l_exact = logit(g[:, 0])
        l_lam = lam_logit + cum
        l_ex = init_logit + cum
        exact_tr.append(l_exact)
        lam_tr.append(l_lam)
        ex_tr.append(l_ex)

        eps_A = (g[..., None] * eps).sum(1)
        diffs = {}
        for key, lgt in (("lam", l_lam), ("ex", l_ex)):
            gh0 = torch.sigmoid(lgt)
            gh = torch.stack([gh0, 1 - gh0], 1)
            diffs[key] = ((gh[..., None] * eps).sum(1) - eps_A).pow(2).sum(-1)   # |eps_hat - eps*_A|^2

        if i + 1 == N:
            for key in diffs:
                final_pert[key] = (sbar / a_t.sqrt() * diffs[key].sqrt()).mean().item()
            break
        c_t = beta ** 2 / (2 * var * alpha * sbar ** 2)
        kl_lam += c_t * diffs["lam"]
        kl_ex += c_t * diffs["ex"]

        mu_A = (z - beta / sbar * eps_A) / alpha.sqrt()
        z_next = mu_A + var.sqrt() * torch.randn(z.shape, generator=gen, dtype=torch.float64)
        D = -(beta / (sbar * alpha.sqrt())) * (eps - eps_A[:, None])       # mu_j - mu_A
        dd = (z_next - mu_A)[:, None]
        inc = ((dd * D).sum(-1) - 0.5 * (D * D).sum(-1)) / var             # [B, 2]
        cum = cum + (inc[:, 0] - inc[:, 1])
        z = z_next

    E = torch.stack(exact_tr)      # [N, B] exact log-odds (component 0 vs 1)
    L = torch.stack(lam_tr)
    X = torch.stack(ex_tr)
    pe = torch.sigmoid(E)
    window = (pe > 0.05) & (pe < 0.95)

    def stats(T):
        err_p = (torch.sigmoid(T) - pe).abs()
        return {
            "mean_abs_gamma_err": err_p.mean().item(),
            "mean_max_abs_gamma_err": err_p.max(0).values.mean().item(),
            "window_mean_abs_logodds_err": (T - E).abs()[window].mean().item() if window.any() else None,
            "final_mode_disagree": ((T[-1] > 0) != (E[-1] > 0)).double().mean().item(),
        }

    # step index at which the exact posterior first exceeds 0.99 for the eventual mode
    resolved = (torch.maximum(pe, 1 - pe) > 0.99)
    first = torch.where(resolved.any(0), resolved.double().argmax(0).double(), torch.tensor(float(N)))
    return {
        "init_exact_logodds_std": init_logit.std().item(),
        "init_mean_abs_gamma_minus_lambda": (torch.sigmoid(init_logit) - 0.5).abs().mean().item(),
        "window_fraction": window.double().mean().item(),
        "resolve_step_median_frac": (first.median() / N).item(),
        "tracked_lambda_init": {**stats(L), "path_kl": kl_lam.mean().item(),
                                "tv_bound": math.sqrt(kl_lam.mean().item() / 2), "final_step_pert": final_pert["lam"]},
        "tracked_exact_init": {**stats(X), "path_kl": kl_ex.mean().item(),
                               "tv_bound": math.sqrt(kl_ex.mean().item() / 2), "final_step_pert": final_pert["ex"]},
        "_traces": {"exact": E[:, :4].tolist(), "lam": L[:, :4].tolist(), "ex": X[:, :4].tolist()},
    }


# ---------------------------------------------------------------------------- B
def output_stats(G: DiagGMM, u: torch.Tensor, z0: torch.Tensor) -> dict:
    lg = G.log_gamma(z0, 0)
    mode = lg.argmax(1)
    gmax = lg.exp().max(1).values
    out = {"frac_mode0": (mode == 0).double().mean().item(),
           "hybrid_frac": (gmax < 0.99).double().mean().item()}
    for j in range(G.J):
        sel = mode == j
        if sel.sum() < 2:
            out[f"var_ratio_mode{j}"] = None
            out[f"proj_mean_mode{j}"] = None
            continue
        r = z0[sel] - G.m[j]
        out[f"var_ratio_mode{j}"] = ((r ** 2) / G.s2[j]).mean().item()   # 1.0 for exact data
        out[f"proj_mean_mode{j}"] = (z0[sel] @ u).mean().item()
    return out


@torch.no_grad()
def compare_samplers(G: DiagGMM, u: torch.Tensor, ts: list[int], B: int, seed: int) -> dict:
    z = torch.randn(B, G.d, generator=torch.Generator().manual_seed(seed), dtype=torch.float64)
    gen = lambda: torch.Generator().manual_seed(seed + 1)          # identical noise stream
    ref = single_sample(G.eps_mixture_autograd, ABAR, ts, z, generator=gen())
    bayes = mixture_sample(G.eps_components, ABAR, ts, z, G.log_lambda, generator=gen()).z0
    fixed = mixture_sample(G.eps_components, ABAR, ts, z, G.log_lambda, generator=gen(), weights="fixed").z0
    j = torch.multinomial(G.log_lambda.exp(), B, replacement=True, generator=torch.Generator().manual_seed(seed + 2))
    lf = single_sample(lambda zz, t: G.eps_components(zz, t)[torch.arange(B), j], ABAR, ts, z, generator=gen())
    data, _ = G.sample_data(B, torch.Generator().manual_seed(seed + 3))

    rms = lambda a, b: ((a - b).pow(2).mean(1).sqrt())
    mode = lambda x: G.log_gamma(x, 0).argmax(1)
    return {
        "E4_rms_gap_bayes_vs_ref_mean": rms(bayes, ref).mean().item(),
        "E4_rms_gap_bayes_vs_ref_max": rms(bayes, ref).max().item(),
        "E4_mode_flip_bayes_vs_ref": (mode(bayes) != mode(ref)).double().mean().item(),
        "labelfirst_mode_flip_vs_ref": (mode(lf) != mode(ref)).double().mean().item(),
        "stats": {name: output_stats(G, u, x) for name, x in
                  (("data", data), ("reference", ref), ("bayes", bayes), ("label_first", lf), ("fixed_avg", fixed))},
    }


# ---------------------------------------------------------------------------- plots
def plot(results: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C = {"exact": "#257de0", "lam": "#f47230", "ex": "#00b894"}   # categorical slots 1-3
    LABEL = {"exact": "exact γ(z_t,t)", "lam": "Bayes-tracked, λ init (Alg. 1)", "ex": "Bayes-tracked, exact init"}
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e6", "grid.linewidth": 0.8, "font.size": 9})

    # 1) posterior traces, N=1000, per config (4 trajectories each)
    cfgs = list(results)
    fig, axes = plt.subplots(len(cfgs), 4, figsize=(12, 2.4 * len(cfgs)), sharex=True, sharey=True)
    for r, cfg in enumerate(cfgs):
        tr = results[cfg]["N1000"]["A"]["_traces"]
        for c in range(4):
            ax = axes[r, c]
            for key in ("exact", "lam", "ex"):
                y = torch.sigmoid(torch.tensor(tr[key])[:, c]).numpy()
                ax.plot(y, color=C[key], lw=2 if key == "exact" else 1.5, ls="-" if key == "exact" else "--",
                        label=LABEL[key])
            ax.set_ylim(-0.03, 1.03)
            if c == 0:
                ax.set_ylabel(f"{cfg}\nγ̂₀ (mode 0)")
            if r == len(cfgs) - 1:
                ax.set_xlabel("sampler step (t = 999 → 0)")
    axes[0, 0].legend(loc="lower left", frameon=False, fontsize=8)
    fig.suptitle("Posterior traces along exact trajectories, N = 1000", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(OUT / "posterior_traces.png", dpi=150)
    plt.close(fig)

    # 2) tracking error vs N (small multiples: one panel per config)
    Ns = [50, 250, 1000]
    fig, axes = plt.subplots(1, len(cfgs), figsize=(4 * len(cfgs), 3), sharey=False)
    for ax, cfg in zip(axes, cfgs):
        for key, sub in (("lam", "tracked_lambda_init"), ("ex", "tracked_exact_init")):
            ys = [results[cfg][f"N{n}"]["A"][sub]["mean_abs_gamma_err"] for n in Ns]
            ax.plot(Ns, ys, color=C[key], lw=2, marker="o", ms=5, label=LABEL[key])
        ax.set_xscale("log")
        ax.set_xticks(Ns, [str(n) for n in Ns])
        ax.set_title(cfg, loc="left")
        ax.set_xlabel("sampler steps N")
    axes[0].set_ylabel("mean |γ̂ − γ| along trajectory")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "tracking_error_vs_N.png", dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="smaller batches for a fast check")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    for cfg in ("2d", "hd_mean", "hd_cov"):
        G, u = make_config(cfg)
        results[cfg] = {}
        for n in (50, 250, 1000):
            ts = trailing_timesteps(n)
            t0 = time.time()
            bA = (2000 if cfg == "2d" else 256) // (4 if args.quick else 1)
            bB = (4000 if cfg == "2d" else 256) // (4 if args.quick else 1)
            A = track_along_exact(G, ts, bA, seed=10)
            Bres = compare_samplers(G, u, ts, bB, seed=20)
            results[cfg][f"N{n}"] = {"A": A, "B": Bres}
            print(f"[{cfg} N={n}] {time.time() - t0:.1f}s  "
                  f"err(lam)={A['tracked_lambda_init']['mean_abs_gamma_err']:.4f} "
                  f"err(ex)={A['tracked_exact_init']['mean_abs_gamma_err']:.4f} "
                  f"init_std={A['init_exact_logodds_std']:.3f} "
                  f"E4gap={Bres['E4_rms_gap_bayes_vs_ref_mean']:.2e} flip={Bres['E4_mode_flip_bayes_vs_ref']:.3f}",
                  flush=True)
    plot(results)
    for cfg in results:
        for k in results[cfg]:
            results[cfg][k]["A"].pop("_traces")
    (OUT / "summary.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {OUT}/summary.json and plots")


if __name__ == "__main__":
    main()
