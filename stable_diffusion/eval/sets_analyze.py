"""Summaries of the three mode-set experiments -> results/sets/summary.json (and printed tables).

    PYTHONPATH=. python eval/sets_analyze.py
"""
from __future__ import annotations

import glob
import json
import os

import torch

from eval.metrics import bootstrap_prop, kid
from eval.sets_metrics import ROOT, SETS, audit_threshold, describe, form, load_set, refs, settle_t, unit

RATES = ["realistic", "inset", "combined", "hybrid", "coexist", "nn_novel", "creative", "combined_real", "single_real",
         "switched", "changed", "new_real", "switch_real", "nn_real"]


def paired_diff(a, b, n=2000):
    """Mean of a - b over paired samples, 95% bootstrap interval."""
    d = a.double() - b.double()
    idx = torch.randint(0, len(d), (n, len(d)), generator=torch.Generator().manual_seed(0))
    bs = d[idx].mean(1)
    return {"mean": d.mean().item(), "ci95": [bs.quantile(0.025).item(), bs.quantile(0.975).item()]}


def main():
    th = audit_threshold()
    thr = th["threshold"]
    R = refs()
    out = {"judge_audit": th, "refs": {}, "sets": {}}
    for c, d in R.items():
        out["refs"][c] = {"realistic": (form(d) >= thr).float().mean().item(),
                          **{f"has_{n}": (d[f"has_{n}"] >= 0.5).float().mean().item() for n in R}}
    flags = {}
    for name, names in SETS.items():
        if not glob.glob(f"{ROOT}/judge/{name}/seed_*.pt"):
            continue
        data = load_set(name)
        S = describe(data, names, R, thr)
        flags[name] = S
        Rd = torch.cat([unit(R[c]["dino"]) for c in names])
        mu, sd = Rd.mean(0), Rd.std(0) + 1e-6
        st = settle_t(data["trunk"]["post"], data["_ts"]).float()
        cent = torch.stack([unit(R[c]["dino"]).mean(0) for c in names])
        pd = torch.cdist(cent, cent)
        post = data["trunk"]["post"]
        lo = post.topk(2, dim=2).values
        s = {"modes": names, "n": len(st), "thr_nn": S["_thr_nn"],
             "settle_t": {"median": st.median().item(), "q25": st.quantile(0.25).item(), "q75": st.quantile(0.75).item()},
             "settle_all": st.tolist(), "centroid_dist": {f"{names[i]}-{names[j]}": pd[i, j].item()
                                                          for i in range(len(names)) for j in range(i)},
             "median_top2_logodds": [x.item() for x in (lo[..., 0] - lo[..., 1]).median(0).values[::10]],
             "timesteps": data["_ts"][::10], "cells": {}}
        for c, m in S.items():
            if c == "_thr_nn":
                continue
            r = {k: bootstrap_prop(m[k].float()) for k in RATES if k in m}
            r["diff_vs_unsmoothed"] = {k: paired_diff(m[k].float(), S["trunk"][k].float())
                                       for k in ("realistic", "combined_real", "nn_real")}
            r["kid"] = kid((unit(data[c]["dino"]) - mu) / sd, (Rd - mu) / sd, subset=100)
            r["form_mean"] = m["form"].mean().item()
            r["mode_frac"] = torch.bincount(m["side"], minlength=len(names)).float().div(len(m["side"])).tolist()
            r["has_frac"] = m["has"].float().mean(0).tolist()
            T = torch.zeros(len(names), len(names))
            for a, b in zip(S["trunk"]["side"].tolist(), m["side"].tolist()):
                T[a, b] += 1
            r["transitions"] = T.tolist()                                  # rows: unsmoothed mode, cols: smoothed
            s["cells"][c] = r
        out["sets"][name] = s
    if glob.glob(f"{ROOT}/judge/old/*.pt"):
        out["t_on_grid"] = first_grid(R, thr)
    os.makedirs(ROOT, exist_ok=True)
    json.dump(out, open(f"{ROOT}/summary.json", "w"), indent=1)
    torch.save(flags, f"{ROOT}/per_sample.pt")
    table(out)


def first_grid(R, thr):
    """The earlier cat/dog switch-on grid (kept on to t = 0), re-scored with the new judge."""
    data: dict = {}
    for s in range(8):
        for f in [f"{ROOT}/judge/old/trunk_{s:04d}.pt"] + sorted(glob.glob(f"{ROOT}/judge/old/seed_{s:04d}_*.pt")):
            for c, d in torch.load(f, map_location="cpu", weights_only=False)["cells"].items():
                for k, v in d.items():
                    if k != "jpg":
                        data.setdefault(c, {}).setdefault(k, []).append(v)
    data = {c: {k: torch.cat(v) for k, v in d.items()} for c, d in data.items()}
    S = describe(data, ["cat", "dog"], R, thr)
    return {c: {k: bootstrap_prop(m[k].float()) for k in RATES if k in m} for c, m in S.items() if c != "_thr_nn"}


def table(out):
    print("judge:", {k: round(v, 3) for k, v in out["judge_audit"].items()})
    for c, r in out["refs"].items():
        print("ref", c, {k: round(v, 2) for k, v in r.items()})
    cols = ["realistic", "inset", "combined", "combined_real", "nn_novel", "nn_real", "switched", "switch_real", "changed", "new_real"]
    for name, s in out["sets"].items():
        print(f"\n== {name}  n={s['n']}  settle t median {s['settle_t']['median']:.0f}")
        print(f"{'cell':14s}" + "".join(f"{c[:11]:>12s}" for c in cols) + f"{'KID':>8s}  modes")
        for c, r in s["cells"].items():
            print(f"{c:14s}" + "".join(f"{r[k]['mean']:12.3f}" if k in r else f"{'-':>12s}" for k in cols)
                  + f"{r['kid']['kid_x1e3']:8.0f}  {[round(x, 2) for x in r['mode_frac']]}")
    if "t_on_grid" in out:
        print("\n== first grid (t_on | tau | 0)")
        for c, r in out["t_on_grid"].items():
            print(f"{c:14s}" + "".join(f"{r[k]['mean']:12.3f}" if k in r else f"{'-':>12s}" for k in cols))


if __name__ == "__main__":
    main()
