"""Local analysis of the SD runs (V1-V6), from files fetched with
    modal volume get kmode-outputs <run> results/sd/
Expected layout: results/sd/{smoke,r1,r2,r3,r4,r5,r6}/job_*.pt and results/sd/clf/classifier.pt.
Missing runs are skipped. Writes results/sd/summary.json and plots.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.metrics import bootstrap_prop, kid  # noqa: E402

SD = Path("results/sd")
H100_PER_S = 0.001097


def load(run: str) -> list[dict] | None:
    files = sorted((SD / run).glob("job_*.pt"))
    if not files:
        return None
    return [torch.load(f, map_location="cpu", weights_only=False) for f in files]


def cat(jobs, key):
    return torch.cat([j[key] for j in jobs])


def clip_labels(jobs):
    zs = cat(jobs, "zs_logits").float()
    p_cat = zs[:, :2].softmax(1)[:, 0]
    off = zs.argmax(1) >= 2
    return p_cat, off


def mode_stats(jobs):
    p_cat, off = clip_labels(jobs)
    return {"frac_cat_among_on_mode": bootstrap_prop((p_cat[~off] > 0.5).float()),
            "off_mode_rate": bootstrap_prop(off.float())}


def trace_stats(jobs):
    """Posterior dynamics (V2) from Bayes traces [N, B, J]."""
    tr = torch.cat([j["traces"].float() for j in jobs], 1)          # [N, B, 2]
    ts = torch.tensor(jobs[0]["timesteps"])
    w0 = tr[..., 0]
    resolved = torch.maximum(w0, 1 - w0) > 0.99
    first = torch.where(resolved.any(0), resolved.float().argmax(0), torch.tensor(len(ts) - 1))
    t_res = ts[first].float()
    lt = torch.cat([j["log_traces"].float() for j in jobs], 1)
    lo = lt[..., 0] - lt[..., 1]
    crossings = ((lo[1:] > 0) != (lo[:-1] > 0)).sum(0).float()
    # oscillation after resolution: does the side ever change after first resolve?
    final_side = lo[-1] > 0
    flips_after = torch.stack([((lo[first[b]:, b] > 0) != final_side[b]).any() for b in range(lo.shape[1])])
    return {
        "n": int(tr.shape[1]),
        "initial_w_cat_mean": w0[0].mean().item(),
        "resolve_t_quantiles(0.1,0.5,0.9)": [t_res.quantile(q).item() for q in (0.1, 0.5, 0.9)],
        "frac_resolved_before_t900": (t_res > 900).float().mean().item(),
        "mean_zero_crossings": crossings.mean().item(),
        "frac_side_change_after_resolution": flips_after.float().mean().item(),
        "final_w_cat_mean": w0[-1].mean().item(),
        "final_w_cat_frac_gt_half": (w0[-1] > 0.5).float().mean().item(),
    }


def cost(jobs):
    s = sum(j["sample_seconds"] for j in jobs)
    ev = sum(j["unet_evals"] for j in jobs)
    return {"gpu_sample_seconds": s, "unet_evals": ev, "evals_per_s": ev / s, "approx_cost_usd": s * H100_PER_S}


def load_classifier():
    p = SD / "clf" / "classifier.pt"
    if not p.exists():
        return None
    from kmode.classifier import NoisyLatentClassifier
    ck = torch.load(p, map_location="cpu")
    m = NoisyLatentClassifier(num_classes=2, ch=tuple(ck.get("arch", {}).get("ch", (64, 128, 256, 256))))
    m.load_state_dict(ck["state_dict"])
    return m.eval()


def main():
    S: dict = {}
    runs = {r: load(r) for r in ("smoke", "r1", "r2", "r3", "r4", "r5", "r6")}
    S["cost"] = {r: cost(j) for r, j in runs.items() if j}

    # V6 / A1: mode fidelity of SD's own conditionals at guidance 1
    if runs["r1"]:
        lab = cat(runs["r1"], "labels")
        p_cat, off = clip_labels(runs["r1"])
        S["V6_component_fidelity"] = {
            cap: {"intended_mode_rate": bootstrap_prop(((p_cat > 0.5) == (lab == 0))[lab == c].float()),
                  "off_mode_rate": bootstrap_prop(off[lab == c].float())}
            for c, cap in enumerate(runs["r1"][0]["captions"])}

    # V2 posterior dynamics
    for r in ("smoke", "r2", "r4", "r6"):
        if runs[r]:
            S[f"V2_traces_{r}"] = trace_stats(runs[r])

    # V2b: martingale / calibration check. Under the exact model w_t = P(final mode | z_t), so w_t must be a
    # calibrated predictor of the eventual mode. Outcome = CLIP cat/dog label of the final image (on-mode only).
    for r in ("r2", "r6"):
        if not runs[r]:
            continue
        tr = torch.cat([j["traces"].float() for j in runs[r]], 1)[..., 0]        # [N, B]
        ts = runs[r][0]["timesteps"]
        p_cat, off = clip_labels(runs[r])
        y = (p_cat > 0.5).float()
        keep = ~off
        rows = []
        for i in range(0, len(ts), 50):
            w = tr[i, keep]
            yy = y[keep]
            edges = torch.linspace(0, 1, 11)
            ece, bins = 0.0, []
            for k in range(10):
                m = (w >= edges[k]) & ((w < edges[k + 1]) if k < 9 else (w <= 1))
                if m.sum() > 0:
                    gap = (yy[m].mean() - w[m].mean()).item()
                    ece += m.float().mean().item() * abs(gap)
                    bins.append([round(w[m].mean().item(), 3), round(yy[m].mean().item(), 3), int(m.sum())])
            brier = ((w - yy) ** 2).mean().item()
            rows.append({"t": ts[i], "ece": ece, "brier": brier, "bins(mean_w, frac_cat, n)": bins})
        final_agree = ((tr[-1, keep] > 0.5).float() == y[keep]).float().mean().item()
        S[f"V2b_calibration_{r}"] = {"final_bayes_vs_clip_agreement": final_agree, "by_t": rows}

    # V3 marginal consistency + V6 mode stats on samplers
    for r in ("r2", "r3", "r4", "r6"):
        if runs[r]:
            S[f"mode_stats_{r}"] = mode_stats(runs[r])
    feats = {r: cat(runs[r], "clip_emb").float() for r in ("r1", "r2", "r3", "r4", "r6") if runs[r]}
    # standardize (per-dim z-score with R1 statistics) so the cubic KID kernel is well scaled;
    # raw unit-norm CLIP features make x.y/d ~ 1e-3 and KID ~ 0 regardless of the distributions
    ref = feats.get("r1", next(iter(feats.values()))) if feats else None
    if ref is not None:
        mu, sd = ref.mean(0), ref.std(0) + 1e-6
        feats = {k: (v - mu) / sd for k, v in feats.items()}
    if "r1" in feats:
        lab1 = cat(runs["r1"], "labels")
        feats["r1_cat"], feats["r1_dog"] = feats["r1"][lab1 == 0], feats["r1"][lab1 == 1]
    if runs["r2"]:
        # r4/r6 reuse r2's seeds 0..15 (same z_T) -> correlated samples break the unbiased KID estimator.
        # Compare them only with r2 jobs on disjoint seeds (16..31).
        n_shared = sum(j["z0"].shape[0] for j in runs["r2"] if j["job"]["seed"] < 16)
        feats["r2_disjoint"] = feats["r2"][n_shared:]
    pairs = [("r2", "r3"), ("r6", "r3"), ("r4", "r3"), ("r2_disjoint", "r4"), ("r2_disjoint", "r6"),
             ("r2", "r1"), ("r3", "r1"), ("r1_cat", "r1_dog")]
    S["V3_kid_clip"] = {f"{a}__vs__{b}": kid(feats[a], feats[b]) for a, b in pairs if a in feats and b in feats}
    if "r2" in feats:
        # within-run baseline: split-half KID of r2 (what "no difference" looks like at this n)
        n = len(feats["r2"]) // 2
        S["V3_kid_clip"]["r2_half__vs__r2_half"] = kid(feats["r2"][:n], feats["r2"][n:])

    # Init effect: r6 (classifier init) vs r2 (lambda init) share seeds -> same z_T and noise for 512 samples
    if runs["r2"] and runs["r6"]:
        n6 = sum(j["z0"].shape[0] for j in runs["r6"])
        p2, _ = clip_labels(runs["r2"])
        p6, _ = clip_labels(runs["r6"])
        S["init_effect_paired"] = {
            "mode_flip_rate_lambda_vs_classifier_init": bootstrap_prop(((p2[:n6] > 0.5) != (p6 > 0.5)).float()),
            "z0_rms_diff_mean": (cat(runs["r2"], "z0")[:n6].float() - cat(runs["r6"], "z0").float())
            .flatten(1).pow(2).mean(1).sqrt().mean().item(),
        }
        il = cat(runs["r6"], "init_log_weights")
        lo = il[:, 0] - il[:, 1]
        S["V1_prior_check"] = {"classifier_gamma_cat_at_T_mean": il.exp()[:, 0].mean().item(),
                               "classifier_logodds_at_T_std": lo.std().item(),
                               "mean_abs_gamma_minus_lambda": (il.exp()[:, 0] - 0.5).abs().mean().item()}

    # V5: Bayes-tracked vs classifier posterior on shared trajectories (r2 checkpoints, computed on Modal)
    v5p = SD / "v5" / "v5.pt"
    if v5p.exists():
        rows = torch.load(v5p, map_location="cpu", weights_only=False)
        by_t: dict = {}
        for r in rows:
            by_t.setdefault(r["t"], []).append(r)
        out = []
        for t in sorted(by_t, reverse=True):
            q = torch.cat([r["q_cat"] for r in by_t[t]])
            b = torch.cat([r["bayes_w_cat"] for r in by_t[t]])
            out.append({"t": t, "n": len(q), "mean_abs_diff": (q - b).abs().mean().item(),
                        "argmax_agree": ((q > .5) == (b > .5)).float().mean().item(),
                        "clf_w_cat_mean": q.mean().item(), "bayes_w_cat_mean": b.mean().item(),
                        "clf_confident_frac": (torch.maximum(q, 1 - q) > 0.9).float().mean().item(),
                        "bayes_confident_frac": (torch.maximum(b, 1 - b) > 0.9).float().mean().item()})
        S["V5_bayes_vs_classifier"] = out
    for name in ("head_report.json",):
        rep = SD / "clf" / name
        if rep.exists():
            S["classifier_calibration"] = json.loads(rep.read_text())

    # fp16 vs fp32 UNet (numerical noise in the Bayes recursion)
    if runs["r5"]:
        j = runs["r5"][0]
        l16, l32 = j["log_traces"].float(), j["log_traces_fp32"].float()
        lo16, lo32 = l16[..., 0] - l16[..., 1], l32[..., 0] - l32[..., 1]
        w16, w32 = j["traces"].float()[..., 0], j["traces_fp32"].float()[..., 0]
        S["fp16_vs_fp32"] = {"max_abs_w_diff_mean": (w16 - w32).abs().max(0).values.mean().item(),
                             "final_side_disagree": ((lo16[-1] > 0) != (lo32[-1] > 0)).float().mean().item(),
                             "z0_rms_diff": (j["z0"].float() - j["z0_fp32"].float()).flatten(1).pow(2).mean(1).sqrt().mean().item()}

    (SD / "summary.json").write_text(json.dumps(S, indent=2))
    print(json.dumps(S, indent=1)[:6000])
    plots(runs, S)


def plots(runs, S):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
    if runs["r2"]:
        tr = runs["r2"][0]["traces"].float()
        ts = runs["r2"][0]["timesteps"]
        fig, ax = plt.subplots(figsize=(6.5, 3))
        for b in range(min(24, tr.shape[1])):
            ax.plot(ts, tr[:, b, 0].numpy(), color="#257de0", lw=1, alpha=0.6)
        if runs["r6"]:
            tr6 = runs["r6"][0]["traces"].float()
            for b in range(min(24, tr6.shape[1])):
                ax.plot(ts, tr6[:, b, 0].numpy(), color="#f47230", lw=1, alpha=0.5, ls="--")
            ax.plot([], [], color="#f47230", ls="--", label="classifier init (r6)")
        ax.plot([], [], color="#257de0", label="λ init (r2)")
        ax.invert_xaxis()
        ax.set_xlabel("timestep t")
        ax.set_ylabel("w_cat (Bayes-tracked)")
        ax.set_title("SD 1.5 two-mode sampler: mode posterior traces", loc="left", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        fig.tight_layout()
        fig.savefig(SD / "traces.png", dpi=150)
        plt.close(fig)
    if "V5_bayes_vs_classifier" in S:
        rows = S["V5_bayes_vs_classifier"]
        fig, ax = plt.subplots(figsize=(6.5, 3))
        ax.plot([r["t"] for r in rows], [r["mean_abs_diff"] for r in rows], color="#257de0", lw=2, marker="o", ms=5)
        ax.invert_xaxis()
        ax.set_xlabel("timestep t")
        ax.set_ylabel("mean |w_Bayes − q_φ|")
        ax.set_title("V5: Bayes-tracked vs classifier posterior on shared trajectories", loc="left", fontsize=10)
        fig.tight_layout()
        fig.savefig(SD / "v5_bayes_vs_classifier.png", dpi=150)
        plt.close(fig)


if __name__ == "__main__":
    main()
