"""Do outputs land on training points, with and without smoothing? (local, $0). Definitions fixed before sampling.

    scripts/m volume get kmode-outputs memo/... results/memo/   (see RESULTS_MEMORIZATION.md)
    PYTHONPATH=. python eval/memo_analyze.py

Per model (16 or 512 photos per class; 0 = original SD scored against the same photos) and condition:
  landed     best SSCD similarity to a training photo >= 0.5 (<= 1% of unseen photos pass, for both sizes)
  copy_1pct  same with the size's own 1% cutoff
  near       the nearest photo among {training set, equally many unseen photos} is a training photo (chance 0.5)
  outcome    same photo | other photo, same animal | other photo, other animal (relative to the unsmoothed run's
             nearest photo, landed images only) | not landed, realistic | not landed, broken
"""
from __future__ import annotations

import glob
import json
import math
import os

import torch

from eval.metrics import bootstrap_prop
from eval.sets_metrics import audit_threshold, form

ROOT = "results/memo"
LAND = 0.5
CELLS = ["trunk", "fresh|1|600", "999|8|0", "999|inf|600", "999|inf|0"]
NAME = {"trunk": "no smoothing", "fresh|1|600": "no smoothing, fresh noise from 600", "999|8|0": "tau=8, never off",
        "999|inf|600": "tau=inf, off at 600", "999|inf|0": "tau=inf, never off"}
OUTCOMES = ["same photo", "other photo, same animal", "other photo, other animal", "not a copy, realistic", "not a copy, broken"]


def load(f):
    return torch.load(f, map_location="cpu", weights_only=False)


def mcnemar(a, b):
    lost, gained = int((a & ~b).sum()), int((~a & b).sum())
    n = lost + gained
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(min(lost, gained) + 1)) / 2 ** n) if n else 1.0


def diff(a, b, n=2000):
    d = a.double() - b.double()
    bs = d[torch.randint(0, len(d), (n, len(d)), generator=torch.Generator().manual_seed(0))].mean(1)
    return [d.mean().item(), bs.quantile(0.025).item(), bs.quantile(0.975).item()]


def collect(tag: str) -> dict:
    """{cell: {sscd, dino, real}} with seeds concatenated."""
    out: dict = {}
    for f in sorted(glob.glob(f"{ROOT}/feat/{tag}/seed_*.pt")):
        s = os.path.basename(f)
        J = load(f"results/sets/judge/cat-dog/{s}" if tag == "n0" else f"{ROOT}/judge/{tag}/{s}")["cells"]
        S = load(f"results/sets/sets/cat-dog/{s}" if tag == "n0" else f"{ROOT}/{tag}/{s}")
        for c, d in load(f).items():
            if c not in CELLS:
                continue
            side = (S["trunk"] if c == "trunk" else S["cells"][c])["post"][-1].float().argmax(1)
            for k, v in {"sscd": d["sscd"], "dino": d["dino"], "real": form(J[c]), "side": side}.items():
                out.setdefault(c, {}).setdefault(k, []).append(v)
    return {c: {k: torch.cat(v) for k, v in d.items()} for c, d in out.items()}


def analyze(data: dict, E: dict, n: int, thr_real: float) -> tuple[dict, dict]:
    sp = E["splits"][n]
    T, U, y = E["sscd"][sp["train"]], E["sscd"][sp["unseen"]], E["label"][sp["train"]]
    P = {}
    for c, d in data.items():
        m, i = (d["sscd"] @ T.T).max(1)
        u = (d["sscd"] @ U.T).max(1).values
        P[c] = {"sim": m, "idx": i, "landed": m >= LAND, "copy_1pct": m >= sp["thr"], "near": m > u,
                "unseen_landed": u >= LAND, "real": d["real"] >= thr_real, "side": d["side"]}
    b = P["trunk"]
    res = {}
    for c, p in P.items():
        same, animal = p["idx"] == b["idx"], y[p["idx"]] == y[b["idx"]]
        o = torch.where(p["landed"], torch.where(same, 0, torch.where(animal, 1, 2)), torch.where(p["real"], 3, 4))
        p["outcome"] = o
        hits = torch.bincount(p["idx"][p["landed"]], minlength=len(T)).float()
        q = hits[hits > 0] / hits.sum()
        r = {k: bootstrap_prop(p[k].float()) for k in ("landed", "copy_1pct", "near", "unseen_landed", "real")}
        r.update(median_sim=p["sim"].median().item(), distinct_photos=int((hits > 0).sum()),
                 effective_photos=float(torch.exp(-(q * q.log()).sum())) if len(q) else 0.0,
                 outcome={OUTCOMES[k]: (o == k).float().mean().item() for k in range(5)},
                 switched=bootstrap_prop((p["side"] != b["side"]).float()),
                 new_realistic=bootstrap_prop((o == 3).float()),
                 landed_diff=diff(p["landed"], b["landed"]), landed_p=mcnemar(b["landed"], p["landed"]),
                 new_realistic_diff=diff(o == 3, b["outcome"] == 3) if c != "trunk" else [0, 0, 0],
                 same_photo_given_both=(same[p["landed"] & b["landed"]]).float().mean().item())
        res[c] = r
    return res, P


def main():
    E = load(f"{ROOT}/emb.pt")
    thr = audit_threshold()["threshold"]
    out, per = {"land_cutoff": LAND, "cutoff_1pct": {n: s["thr"] for n, s in E["splits"].items()}, "models": {}}, {}
    for n in (16, 512):
        for tag, name in ((f"n{n}", f"fine-tuned on {n}+{n}"), ("n0", f"original SD vs the {n}+{n} photos")):
            if not glob.glob(f"{ROOT}/feat/{tag}/seed_*.pt"):
                continue
            res, P = analyze(collect(tag), E, n, thr)
            out["models"][f"{tag}|{n}"], per[f"{tag}|{n}"] = {"name": name, "cells": res}, P
            print(f"\n== {name}")
            print(f"{'condition':36s} landed  [95% CI]       1%cut  near  realistic distinct eff.  switched | same / other same-animal / other animal / new real / broken   p(landed)")
            for c in CELLS:
                if c not in res:
                    continue
                r = res[c]
                print(f"{NAME[c]:36s} {r['landed']['mean']:.3f}  [{r['landed']['ci95'][0]:.2f}, {r['landed']['ci95'][1]:.2f}]   {r['copy_1pct']['mean']:.3f}  "
                      f"{r['near']['mean']:.2f}  {r['real']['mean']:.2f}      {r['distinct_photos']:4d}  {r['effective_photos']:5.1f}  {r['switched']['mean']:.2f}     | "
                      + " / ".join(f"{v:.2f}" for v in r["outcome"].values()) + f"   {r['landed_p']:.2g}")
    json.dump(out, open(f"{ROOT}/summary.json", "w"), indent=1)
    torch.save(per, f"{ROOT}/per_sample.pt")


if __name__ == "__main__":
    main()
