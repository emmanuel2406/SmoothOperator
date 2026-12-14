"""Analysis of the score-smoothing grid (local, $0).

    scripts/m volume get kmode-outputs smooth_caption results/smoothing/sd/
    scripts/m volume get kmode-outputs smooth_ref results/smoothing/sd/
    scripts/m volume get kmode-outputs smooth_smoke_caption results/smoothing/sd/
    PYTHONPATH=. python eval/smoothing_analyze.py [--mode caption]

Per (t_on, level) cell, paired with the unsmoothed trunk (same z_T, path before t_on, noise):
  novelty   - between-mode (CLIP cat-dog axis, band from clean R1, and CLIP p(cat)+p(dog) >= 0.5),
              NN distance to R1 above the baseline's 95th percentile (cat/dog-like samples only)
  in-dist.  - SD null-prompt denoising loss <= baseline q95 AND cat/dog-like (not off-mode);
              also CLIP quality and KID vs R1 (training proxy)
  creative  - novel AND in-distribution
  mechanism - mode flips vs trunk, final unsmoothed-model posterior, t_on vs settling time
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from eval.metrics import bootstrap_prop, kid  # noqa: E402
from kmode.labels import group_probs, labels_from_logits, quality_prob  # noqa: E402

T_ON = [999, 900, 800, 700, 600, 500, 400, 300, 200, 100]
LEVELS = ["2", "8", "32", "inf", "snr7", "snr14"]
LEVEL_LABEL = {"2": "τ=2", "8": "τ=8", "32": "τ=32", "inf": "τ=∞ (fixed ½/½)",
               "snr7": "τ_t=7·SNR_t", "snr14": "τ_t=14·SNR_t"}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"]   # reference categorical order
GRAY = "#666666"


def load_root(base: str, mode: str):
    root = f"{base}/smooth_{mode}"
    trunks = {}
    for f in sorted(glob.glob(f"{root}/trunk/seed_*.pt")):
        d = torch.load(f, map_location="cpu", weights_only=False)
        trunks[d["job"]["seed"]] = d
    cells = {}
    for f in sorted(glob.glob(f"{root}/branch/seed_*.pt")):
        d = torch.load(f, map_location="cpu", weights_only=False)
        seed, tau = d["job"]["seed"], d["job"]["tau"]
        for t_on, c in d["conds"].items():
            cells.setdefault((int(t_on), tau), {})[seed] = c
    return trunks, cells


def stack(per_seed: dict, key: str, seeds):
    return torch.cat([per_seed[s][key].float() for s in seeds])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="caption")
    ap.add_argument("--base", default="results/smoothing/sd")
    ap.add_argument("--out", default="results/smoothing")
    ap.add_argument("--grids-only", action="store_true", help="only redraw the image grids")
    args = ap.parse_args()
    if args.grids_only:
        image_grid(args, sorted(int(f.split("_")[-1][:4]) for f in glob.glob(f"{args.base}/smooth_{args.mode}/trunk/seed_*.pt")))
        return
    os.makedirs(args.out, exist_ok=True)

    trunks, cells = load_root(args.base, args.mode)
    seeds = sorted(trunks)
    print(f"trunks: {len(seeds)} seeds; cells: {len(cells)}")

    # ---------------- reference ("training data" proxy): R1 caption samples
    r1 = [torch.load(f, map_location="cpu", weights_only=False) for f in sorted(glob.glob("results/sd/r1/job_*.pt"))]
    ref_scores = torch.load(f"{args.base}/smooth_ref/r1_scores.pt", map_location="cpu", weights_only=False)
    R_emb = torch.cat([d["clip_emb"].float() for d in r1])
    R_lab = torch.cat([d["labels"] for d in r1])                     # caption used (0 cat, 1 dog)
    R_logits = torch.cat([r["clip_logits_all"] for r in ref_scores])
    R_real = torch.cat([r["realism"] for r in ref_scores])
    Rn = R_emb / R_emb.norm(dim=1, keepdim=True)
    # cat-dog axis and between-mode band from the clean part of R1 (caption and CLIP content agree);
    # NN novelty uses all of R1 (the caption-defined modes include their off-mode samples)
    R_content = labels_from_logits(R_logits)
    clean_c, clean_d = (R_lab == 0) & (R_content == 0), (R_lab == 1) & (R_content == 1)
    mu_c, mu_d = Rn[clean_c].mean(0), Rn[clean_d].mean(0)
    axis = mu_c - mu_d

    def axis_coord(E):
        En = E / E.norm(dim=1, keepdim=True)
        return ((En - mu_d) @ axis) / (axis @ axis)               # 0 = dog mean, 1 = cat mean

    s_ref = axis_coord(R_emb)
    band = (s_ref[clean_d].quantile(0.95).item(), s_ref[clean_c].quantile(0.05).item())
    assert band[0] < band[1], band
    mu, sd = R_emb.mean(0), R_emb.std(0) + 1e-6
    std = lambda E: (E - mu) / sd                                # noqa: E731

    def nn_dist(E):
        En = E / E.norm(dim=1, keepdim=True)
        return (1 - (En @ Rn.T).max(1).values)

    # ---------------- baseline (trunk)
    B = {k: torch.cat([trunks[s][k].float() for s in seeds]) for k in ("clip_emb", "clip_logits", "realism")}
    base_post = torch.cat([trunks[s]["post_log_traces"][-1].float() for s in seeds])   # Bayes at last step
    base_side = base_post.argmax(1)
    base_lab = labels_from_logits(B["clip_logits"])
    base_nn = nn_dist(B["clip_emb"])
    thr_nn = base_nn.quantile(0.95).item()
    thr_real = B["realism"].quantile(0.95).item()
    # settling step of each trunk trajectory (unsmoothed posterior max > 0.99)
    ts = trunks[seeds[0]]["timesteps"]
    settle_t = []
    for s in seeds:
        P = trunks[s]["post_log_traces"].float().exp().max(-1).values            # [N, B]
        hit = (P > 0.99).float()
        idx = torch.where(hit.any(0), hit.argmax(0), torch.full((P.shape[1],), len(ts) - 1))
        settle_t.append(torch.tensor([ts[i] for i in idx.tolist()]))
    settle_t = torch.cat(settle_t)

    def describe(E, logits, real, post_last=None, ref_side=None, t_on=None):
        s = axis_coord(E)
        lab = labels_from_logits(logits)
        gp = group_probs(logits)
        animal = (gp[:, 0] + gp[:, 1]) >= 0.5                 # CLIP: a cat, a dog, or something of both
        between = ((s > band[0]) & (s < band[1]) & animal).float()
        hybrid = ((gp[:, 0] >= 0.2) & (gp[:, 1] >= 0.2)).float()
        off = (~animal).float()
        nn = nn_dist(E)
        nn_novel = ((nn > thr_nn) & animal).float()
        realistic = (real <= thr_real).float()
        in_dist = realistic * animal.float()
        novel = ((between + nn_novel) > 0).float()
        creative = novel * in_dist
        flags = {"between": between.bool(), "nn_novel": nn_novel.bool(), "off": off.bool(),
                 "creative": creative.bool(), "realistic": realistic.bool(), "axis": s, "p_cat": gp[:, 0], "p_dog": gp[:, 1]}
        out = {"between": bootstrap_prop(between), "hybrid_clip": bootstrap_prop(hybrid),
               "off_mode": bootstrap_prop(off), "nn_novel": bootstrap_prop(nn_novel),
               "realistic": bootstrap_prop(realistic), "in_dist": bootstrap_prop(in_dist),
               "creative": bootstrap_prop(creative),
               "cat_frac_clip": (lab == 0).float().mean().item(),
               "nn_dist_median": nn.median().item(), "realism_median": real.median().item(),
               "quality_mean": quality_prob(logits).mean().item(),
               "axis_coord_std": s.std().item()}
        if post_last is not None:
            side = post_last.argmax(1)
            lo = (post_last[:, 0] - post_last[:, 1]).abs()
            out["final_bayes_abs_logodds_median"] = lo.median().item()
            out["final_bayes_uncertain_frac"] = (lo < math.log(9)).float().mean().item()
            if ref_side is not None:
                flip = (side != ref_side).float()
                out["flip_bayes"] = bootstrap_prop(flip)
                if t_on is not None:
                    before = settle_t < t_on              # trajectories not yet settled at t_on
                    out["flip_if_unsettled_at_t_on"] = flip[before].mean().item() if before.any() else None
                    out["flip_if_settled_at_t_on"] = flip[~before].mean().item() if (~before).any() else None
                    out["frac_unsettled_at_t_on"] = before.float().mean().item()
        return out, s, flags

    summary = {"mode": args.mode, "n_per_cell": len(base_lab), "band_axis": band, "thr_nn": thr_nn,
               "thr_realism": thr_real, "levels": LEVELS, "t_on": T_ON}
    base_desc, s_base, base_flags = describe(B["clip_emb"], B["clip_logits"], B["realism"], base_post)
    summary["baseline"] = base_desc
    summary["baseline"]["kid_vs_r1"] = kid(std(B["clip_emb"]), std(R_emb), subset=200)
    summary["reference_r1"] = {"realism_median": R_real.median().item(),
                               "realism_q95": R_real.quantile(0.95).item(),
                               "kid_split_half": kid(std(R_emb[::2]), std(R_emb[1::2]), subset=200),
                               "kid_cat_vs_dog": kid(std(R_emb[R_lab == 0]), std(R_emb[R_lab == 1]), subset=200),
                               "off_mode_frac": (labels_from_logits(R_logits) == 2).float().mean().item()}
    summary["settle_t_median"] = settle_t.float().median().item()

    grid, svals, per_sample = {}, {}, {"baseline": base_flags, "seeds": seeds}
    for t_on in T_ON:
        for lv in LEVELS:
            per = cells.get((t_on, lv))
            if not per or set(per) != set(seeds):
                continue
            E, L, Rr = stack(per, "clip_emb", seeds), stack(per, "clip_logits", seeds), stack(per, "realism", seeds)
            post = torch.cat([per[s]["post_log_traces"][-1].float() for s in seeds])
            d, s_ax, fl = describe(E, L, Rr, post, base_side, t_on)
            fl["flip"] = post.argmax(1) != base_side
            per_sample[f"{t_on}|{lv}"] = fl
            d["kid_vs_r1"] = kid(std(E), std(R_emb), subset=200)
            dr = Rr - B["realism"]
            d["realism_paired_diff"] = {"mean": dr.mean().item(),
                                        "ci95": [x.item() for x in torch.tensor(
                                            [dr[torch.randint(0, len(dr), (len(dr),), generator=torch.Generator().manual_seed(k))].mean()
                                             for k in range(1000)]).quantile(torch.tensor([0.025, 0.975]))]}
            d["clip_label_changed"] = (labels_from_logits(L) != base_lab).float().mean().item()
            grid[f"{t_on}|{lv}"] = d
            svals[(t_on, lv)] = s_ax.numpy()
    summary["grid"] = grid
    with open(f"{args.out}/summary.json", "w") as fh:
        json.dump(summary, fh, indent=1)
    torch.save(per_sample, f"{args.out}/per_sample_flags.pt")   # sample order: seeds ascending, 32 each
    print(f"cells analysed: {len(grid)}")
    plots(summary, svals, s_base.numpy(), s_ref, torch.where(clean_c, 0, torch.where(clean_d, 1, 2)), args)
    image_grid(args, seeds)
    table(summary)


# ------------------------------------------------------------------ outputs
def metric_matrix(summary, key, sub="mean"):
    M = np.full((len(T_ON), len(LEVELS)), np.nan)
    for i, t in enumerate(T_ON):
        for j, lv in enumerate(LEVELS):
            c = summary["grid"].get(f"{t}|{lv}")
            if c is None:
                continue
            v = c[key]
            M[i, j] = v[sub] if isinstance(v, dict) else (np.nan if v is None else v)
    return M


def plots(summary, svals, s_base, s_ref, R_lab, args):
    base = summary["baseline"]
    panels = [("creative", "creative: novel AND realistic", base["creative"]["mean"]),
              ("between", "between the modes (CLIP cat–dog axis)", base["between"]["mean"]),
              ("nn_novel", "far from every training sample (NN)", base["nn_novel"]["mean"]),
              ("off_mode", "off-mode (neither cat nor dog)", base["off_mode"]["mean"]),
              ("in_dist", "in-distribution (realistic and cat/dog-like)", base["in_dist"]["mean"]),
              ("flip_bayes", "changed mode vs unsmoothed (paired)", 0.0)]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5), sharex=True)
    for ax, (key, title, b) in zip(axes.flat, panels):
        for c, lv in zip(COLORS, LEVELS):
            y = metric_matrix(summary, key)[:, LEVELS.index(lv)]
            ax.plot(T_ON, y, "-o", color=c, lw=2, ms=5, label=LEVEL_LABEL[lv])
        ax.axhline(b, color=GRAY, ls="--", lw=1)
        ax.text(T_ON[0], b, " no smoothing", color=GRAY, fontsize=8, va="bottom", ha="left")
        ax.set_title(title, fontsize=10)
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].invert_xaxis()          # shared x: invert once (each call toggles all six)
    for ax in axes[1]:
        ax.set_xlabel("t_on: smoothing on from t_on to t=0 (left = earlier in denoising)")
    for ax in axes[:, 0]:
        ax.set_ylabel("fraction of samples")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(f"{args.out}/metrics_vs_t_on.png", dpi=130)
    plt.close(fig)

    # heatmaps (sequential, one hue) for the headline rates; diverging for the paired realism change
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for ax, (key, title, cmap, sub) in zip(axes, [("creative", "creative rate", "Blues", "mean"),
                                                   ("flip_bayes", "mode-flip rate", "Blues", "mean"),
                                                   ("realism_paired_diff", "Δ denoising loss vs unsmoothed", "RdBu_r", "mean")]):
        M = metric_matrix(summary, key, sub)
        if cmap == "RdBu_r":
            v = np.nanmax(np.abs(M)) or 1
            im = ax.imshow(M, cmap=cmap, vmin=-v, vmax=v, aspect="auto")
        else:
            im = ax.imshow(M, cmap=cmap, vmin=0, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if not np.isnan(M[i, j]):
                    ax.text(j, i, f"{M[i, j]:.2f}" if abs(M[i, j]) < 10 else f"{M[i, j]:.0f}", ha="center",
                            va="center", fontsize=7, color="#191919")
        ax.set_xticks(range(len(LEVELS)), [LEVEL_LABEL[lv].split(" ")[0] for lv in LEVELS], fontsize=8)
        ax.set_yticks(range(len(T_ON)), T_ON)
        ax.set_ylabel("t_on")
        ax.set_title(title, fontsize=10)
        fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(f"{args.out}/heatmaps.png", dpi=130)
    plt.close(fig)

    # where samples land on the cat-dog axis
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    bins = np.linspace(-0.6, 1.6, 70)
    for ax, lv in zip(axes, ["8", "snr14"]):
        ax.hist(s_ref[R_lab == 0].numpy(), bins=bins, density=True, histtype="stepfilled", alpha=0.15, color=GRAY)
        ax.hist(s_ref[R_lab == 1].numpy(), bins=bins, density=True, histtype="stepfilled", alpha=0.15, color=GRAY,
                label="R1 training proxy (clean cats / dogs)")
        ax.hist(s_base, bins=bins, density=True, histtype="step", color="#191919", lw=1.5, label="no smoothing")
        for c, t in zip(COLORS, [999, 700, 500, 300]):
            if (t, lv) in svals:
                ax.hist(svals[(t, lv)], bins=bins, density=True, histtype="step", color=c, lw=1.5, label=f"t_on={t}")
        ax.axvspan(*summary["band_axis"], color="#f2a600", alpha=0.12, lw=0)
        ax.set(title=f"{LEVEL_LABEL[lv]}: position on CLIP cat–dog axis (0 = dog, 1 = cat)",
               xlabel="axis coordinate (shaded: between-mode band)")
        ax.legend(frameon=False, fontsize=8)
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(f"{args.out}/axis_histograms.png", dpi=130)
    plt.close(fig)


def image_grid(args, seeds):
    """Final images (t = 0) for sample 0 of two seeds. Rows: t_on (smoothing on from t_on to 0).
    Columns: the noisy latent z_{t_on} where smoothing switches on (decoded; t_on = 999 is the
    pure-noise start), the unsmoothed final image, then the final image for each level."""
    from PIL import Image, ImageDraw
    root = f"{args.base}/smooth_{args.mode}/img"
    W, LW, TH = 160, 70, 34
    vae = None
    try:
        from diffusers import AutoencoderKL
        vae = AutoencoderKL.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", subfolder="vae").eval()
    except Exception as e:  # noqa: BLE001
        print(f"no local VAE ({e}); skipping the z_t_on column")
    ascii_lab = {"2": "tau=2", "8": "tau=8", "32": "tau=32", "inf": "tau=inf (fixed 1/2,1/2)",
                 "snr7": "tau_t=7*SNR_t", "snr14": "tau_t=14*SNR_t"}       # PIL default font: no Greek
    cols = (["state z at t_on"] if vae is not None else []) + ["unsmoothed", *[ascii_lab[lv] for lv in LEVELS]]
    for seed in seeds[:2]:
        tr = torch.load(f"{args.base}/smooth_{args.mode}/trunk/seed_{seed:04d}.pt", map_location="cpu", weights_only=False)
        im = Image.new("RGB", (LW + len(cols) * W, TH + len(T_ON) * W), "white")
        dr = ImageDraw.Draw(im)
        for j, c in enumerate(cols):
            dr.text((LW + j * W + 4, 2), c, fill="black")
        dr.text((LW + 4, 18), "<- noisy input" if vae is not None else "", fill="#666666")
        dr.text((LW + (1 if vae is not None else 0) * W + 4, 18), "final images (t = 0) ->", fill="#666666")
        dr.text((2, 2), "t_on", fill="black")
        for i, t in enumerate(T_ON):
            y = TH + i * W
            dr.text((4, y + W // 2 - 6), f"{t}", fill="black")
            j0 = 0
            if vae is not None:
                z = tr["checkpoints"][tr["t_on_idx"][i]][0].float()
                with torch.no_grad():
                    x = vae.decode(z[None] / vae.config.scaling_factor).sample[0]
                a = ((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()
                im.paste(Image.fromarray(a).resize((W, W)), (LW, y))
                j0 = 1
            for j, lv in enumerate(["trunk"] + LEVELS):
                f = (f"{root}/trunk/s{seed:04d}_00.jpg" if lv == "trunk" else f"{root}/t{t}_tau{lv}/s{seed:04d}_00.jpg")
                if os.path.exists(f):
                    im.paste(Image.open(f).resize((W, W)), (LW + (j0 + j) * W, y))
        im.save(f"{args.out}/image_grid_seed{seed}.jpg", quality=88)


def table(summary):
    print(f"\nbaseline: creative {summary['baseline']['creative']['mean']:.3f}  between {summary['baseline']['between']['mean']:.3f}"
          f"  nn_novel {summary['baseline']['nn_novel']['mean']:.3f}  off {summary['baseline']['off_mode']['mean']:.3f}")
    for key in ("creative", "between", "nn_novel", "off_mode", "realistic", "in_dist", "flip_bayes"):
        M = metric_matrix(summary, key)
        print(f"\n{key} (rows t_on, cols {LEVELS})")
        for i, t in enumerate(T_ON):
            print(f"  {t:4d} " + " ".join(f"{v:6.3f}" for v in M[i]))


if __name__ == "__main__":
    main()
