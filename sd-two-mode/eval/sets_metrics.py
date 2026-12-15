"""Per-sample measures for the mode-set smoothing experiments (local, $0). Definitions fixed before the runs.

    scripts/m volume get kmode-outputs judge results/sets/
    scripts/m volume get kmode-outputs sets results/sets/

Each sample is scored from the judge output (modal_sets.py), for a model with modes {c_1..c_k}:
  realistic  well-formed score (mean log-odds of five yes/no questions to a vision-language judge) >= THR, with
             THR picked on the earlier blind audit (degraded vs clear images), not on these experiments
  present    which of the model's own concepts the judge sees (P(yes) >= 0.5)
  in-set     at least one of the model's concepts is present
             (the judge also answers "cat" for tigers, so "cat" needs "no tiger"; cat + tiger in one image
             is therefore not measurable and only counts if judged a hybrid)
  combined   two or more of the model's concepts in one image, or one subject mixing two kinds (hybrid)
  nn-novel   DINOv2 distance to the nearest 'training' image (1024 per mode) above the unsmoothed q95
  creative   realistic AND in-set AND (combined OR nn-novel)
  switched   the model's own final posterior picks another mode than the paired unsmoothed run
  changed    DINOv2 cosine to the paired unsmoothed image < 0.7   (a visibly different picture)
  new_real   changed AND realistic: a new, well-formed image obtained from the same noise by smoothing
  switch_real switched AND realistic AND the judge sees the new mode's concept

After the runs, a blind audit (eval/sets_audit.py) confirmed 'realistic' (AUC 0.89 on new images) but not 'combined':
9 of 48 flagged smoothed images were true combinations. 'combined' and 'creative' are kept only for the record.
"""
from __future__ import annotations

import glob
import json
import os

import torch

ROOT = "results/sets"
SETS = {"cat-tiger": ["cat", "tiger"], "cat-dog": ["cat", "dog"], "cat-car": ["cat", "car"], "cat-lamp": ["cat", "lamp"],
        "cat-dog-tiger": ["cat", "dog", "tiger"], "cat-dog-lamp": ["cat", "dog", "lamp"],
        "cat-dog-tiger-rabbit": ["cat", "dog", "tiger", "rabbit"], "cat-dog-lamp-car": ["cat", "dog", "lamp", "car"]}
CHANGED_COS = 0.7


def _load(f):
    return torch.load(f, map_location="cpu", weights_only=False)


def unit(x):
    x = x.float()
    return x / x.norm(dim=1, keepdim=True)


def form(d):
    """Well-formed score: mean log-odds over five yes/no questions (signs as Q_FORM in modal_sets.py)."""
    p = d["form"].double().clamp(1e-6, 1 - 1e-6)
    return (torch.logit(p) * torch.tensor([1.0, -1.0, -1.0, 1.0, 1.0], dtype=torch.float64)).mean(1).float()


def audit_threshold(path=f"{ROOT}/judge/audit.pt", audit="results/smoothing/audit") -> dict:
    """Well-formed threshold with the best balanced accuracy for degraded (X) vs clear cat/dog (C, D) ratings."""
    d = _load(path)["cells"]["audit"]
    rat = json.load(open(f"{audit}/ratings.json"))
    codes = [rat[str(i + 1)] for i in range(len(d["real"]))]
    r = form(d)
    bad = torch.tensor([c == "X" for c in codes])
    good = torch.tensor([c in "CD" for c in codes])
    best = max(((((r[good] >= t).float().mean() + (r[bad] < t).float().mean()) / 2).item(), t.item())
               for t in torch.arange(-6.0, 8.0, 0.1))
    auc = (r[good][:, None] > r[bad][None]).float().mean() + 0.5 * (r[good][:, None] == r[bad][None]).float().mean()
    hyb = torch.tensor([c == "H" for c in codes])
    return {"threshold": best[1], "balanced_acc": best[0], "auc": auc.item(), "n_good": int(good.sum()), "n_bad": int(bad.sum()),
            "hybrid_recall": (d["hyb"][hyb] >= 0.5).float().mean().item(),
            "hybrid_false_pos_on_clear": (d["hyb"][good] >= 0.5).float().mean().item(), "n_hybrid": int(hyb.sum())}


def refs() -> dict:
    return {os.path.basename(f)[:-3]: _load(f)["cells"]["ref"] for f in sorted(glob.glob(f"{ROOT}/judge/refs/*.pt"))}


def load_set(name: str) -> dict:
    """{cell: {metric: [n, ...]}} with seeds concatenated; adds the sampler's traces ('post', 'used_w')."""
    out: dict = {}
    for f in sorted(glob.glob(f"{ROOT}/judge/{name}/seed_*.pt")):
        J, S = _load(f), _load(f.replace("/judge/", "/sets/"))
        for c, d in J["cells"].items():
            if c == "999|1|0":                                                    # numeric control, seed 0 only
                assert torch.equal(S["cells"][c]["z0"], S["trunk"]["z0"]), f"control mismatch in {f}"
                continue
            src = S["trunk"] if c == "trunk" else S["cells"][c]
            row = dict(d, post_last=src["post"][-1].float(), z0=src["z0"])
            if c == "trunk":
                row["post"] = src["post"].float().transpose(0, 1)                 # [B, N, k]
            for k, v in row.items():
                out.setdefault(c, {}).setdefault(k, []).append(v)
        out.setdefault("_ts", S["timesteps"])
    return {c: (d if c == "_ts" else {k: (sum(v, []) if k == "jpg" else torch.cat(v)) for k, v in d.items()})
            for c, d in out.items()}


def describe(data: dict, names: list[str], R: dict, thr: float) -> dict:
    """Per-sample 0/1 (and real) measures for every cell of one mode set."""
    T = data["trunk"]
    Rn = torch.cat([unit(R[c]["dino"]) for c in names])
    nn = lambda d: 1 - (unit(d["dino"]) @ Rn.T).max(1).values                     # noqa: E731
    thr_nn = nn(T).quantile(0.95).item()
    out = {}
    for c, d in data.items():
        if c == "_ts":
            continue
        has = torch.stack([d[f"has_{n}"] for n in names], 1) >= 0.5
        if "tiger" in names:                     # the judge calls tigers cats (95% of reference tigers): a cat only
            has[:, names.index("cat")] &= ~has[:, names.index("tiger")]     # counts without a tiger
        fm, dist = form(d), nn(d)
        real, hyb = fm >= thr, d["hyb"] >= 0.5
        combined = (has.sum(1) >= 2) | (hyb & has.any(1))
        inset, novel = has.any(1), dist > thr_nn
        m = {"form": fm, "realistic": real, "inset": inset, "combined": combined, "hybrid": hyb & has.any(1),
             "coexist": (has.sum(1) >= 2) & ~hyb, "nn_dist": dist, "nn_novel": novel,
             "creative": real & inset & (combined | novel), "combined_real": real & combined,
             "single_real": real & (has.sum(1) == 1) & ~hyb, "has": has}
        if "post_last" in d:
            m["side"] = d["post_last"].argmax(1)
            m["switched"] = m["side"] != T["post_last"].argmax(1)
            m["cos_pair"] = (unit(d["dino"]) * unit(T["dino"])).sum(1)
            m["changed"] = m["cos_pair"] < CHANGED_COS
            m["new_real"] = m["changed"] & real
            m["switch_real"] = m["switched"] & real & has.gather(1, m["side"][:, None])[:, 0]
        m["nn_real"] = real & novel
        out[c] = m
    out["_thr_nn"] = thr_nn
    return out


def settle_t(post: torch.Tensor, ts: list[int], thr: float = 0.99) -> torch.Tensor:
    """Timestep after which the unsmoothed posterior stays above thr for its final mode (ts[-1] if never)."""
    P = post.exp()
    final = P[:, -1].argmax(1)
    ok = P.gather(2, final[:, None, None].expand(-1, P.shape[1], 1))[..., 0] > thr
    stays = ok.flip(1).float().cumprod(1).flip(1).bool()
    idx = torch.where(stays.any(1), stays.float().argmax(1), torch.full((len(P),), len(ts) - 1))
    return torch.tensor(ts)[idx]
