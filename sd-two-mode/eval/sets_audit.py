"""Second blind audit: do the judge's 'well-formed' and 'combined' labels hold up on the new experiments?

Protocol (fixed before rating):
  * random part: 8 random images from each of {no smoothing, tau=inf released at 600, tau=inf kept on} x
    {cat-dog, cat-lamp, cat-dog-lamp-car} (72 images): tests the well-formed score, no look at judge labels.
  * flagged part: up to 12 random images per (set, cell) among those the judge calls realistic AND combined, from
    the same three sets, plus 12 realistic-and-not-combined smoothed images as decoys.
  * all shuffled and numbered; the condition and judge labels stay in key.json until ratings.json is written.
  * two codes per image: W well-formed (recognizable, intact subject or scene) or B broken; then content:
    1 a single concept of the set, 2 two or more of the set's concepts as separate things, H one subject
    mixing two kinds, N none of the set's concepts.

    PYTHONPATH=. python eval/sets_audit.py make ; (write ratings.json) ; PYTHONPATH=. python eval/sets_audit.py score
"""
from __future__ import annotations

import io
import json
import os
import random
import sys

import torch
from PIL import Image, ImageDraw, ImageFont

from eval.sets_metrics import ROOT

OUT = f"{ROOT}/audit"
NAMES = ["cat-dog", "cat-lamp", "cat-dog-lamp-car"]
CELLS = ["trunk", "999|inf|600", "999|inf|0"]
W, COLS, ROWS = 250, 7, 4


def make():
    F = torch.load(f"{ROOT}/per_sample.pt", weights_only=False)
    rng = random.Random(1)
    items = []
    for n in NAMES:
        for c in CELLS:
            N = len(F[n][c]["side"])
            items += [("random", n, c, i) for i in rng.sample(range(N), 8)]
            hit = torch.where(F[n][c]["combined_real"])[0].tolist()
            items += [("flagged", n, c, i) for i in rng.sample(hit, min(12, len(hit)))]
        miss = torch.where(F[n]["999|inf|600"]["realistic"] & ~F[n]["999|inf|600"]["combined"])[0].tolist()
        items += [("decoy", n, "999|inf|600", i) for i in rng.sample(miss, 4)]
    rng.shuffle(items)
    os.makedirs(OUT, exist_ok=True)
    json.dump(items, open(f"{OUT}/key.json", "w"))
    font, per = ImageFont.load_default(14), COLS * ROWS
    for p in range(0, len(items), per):
        im = Image.new("RGB", (COLS * (W + 4), ROWS * (W + 20)), "white")
        d = ImageDraw.Draw(im)
        for k, (_, n, c, i) in enumerate(items[p:p + per]):
            J = torch.load(f"{ROOT}/judge/{n}/seed_{i // 32:04d}.pt", map_location="cpu", weights_only=False)["cells"][c]
            x, y = k % COLS * (W + 4), k // COLS * (W + 20)
            im.paste(Image.open(io.BytesIO(J["jpg"][i % 32])).resize((W, W), Image.LANCZOS), (x, y + 18))
            d.text((x + 2, y + 1), f"{p + k + 1}  [{n}]", fill="black", font=font)      # the set is needed to rate content
        im.save(f"{OUT}/sheet_{p // per + 1}.jpg", quality=92)
    print(len(items), "images")


def score():
    F = torch.load(f"{ROOT}/per_sample.pt", weights_only=False)
    items, rat = json.load(open(f"{OUT}/key.json")), json.load(open(f"{OUT}/ratings.json"))
    rows = [dict(part=p, set=n, cell=c, good=rat[str(k + 1)][0] == "W", content=rat[str(k + 1)][1],
                 form=F[n][c]["form"][i].item(), j_real=bool(F[n][c]["realistic"][i]), j_comb=bool(F[n][c]["combined"][i]))
            for k, (p, n, c, i) in enumerate(items)]
    R = [r for r in rows if r["part"] == "random"]
    g, b = [r["form"] for r in R if r["good"]], [r["form"] for r in R if not r["good"]]
    out = {"n_random": len(R), "form_auc": sum((x > y) + 0.5 * (x == y) for x in g for y in b) / max(1, len(g) * len(b)),
           "agree_realistic": sum(r["good"] == r["j_real"] for r in R) / len(R),
           "judge_yes_rate_by_me": {c: {"me_well_formed": sum(r["good"] for r in R if r["cell"] == c) / 24,
                                        "judge": sum(r["j_real"] for r in R if r["cell"] == c) / 24} for c in CELLS},
           "combination_by_me_random": {c: sum(r["content"] in "2H" and r["good"] for r in R if r["cell"] == c) for c in CELLS},
           "flagged": {}}
    for n in NAMES:
        for c in CELLS:
            f = [r for r in rows if r["part"] == "flagged" and r["set"] == n and r["cell"] == c]
            if f:
                true = sum(r["content"] in "2H" for r in f)
                out["flagged"][f"{n}|{c}"] = {"n": len(f), "truly_combined": true, "truly_combined_and_well_formed":
                                              sum(r["content"] in "2H" and r["good"] for r in f),
                                              "hybrid": sum(r["content"] == "H" for r in f), "flag_rate": F[n][c]["combined_real"].float().mean().item()}
    d = [r for r in rows if r["part"] == "decoy"]
    out["decoys"] = {"n": len(d), "combined": sum(r["content"] in "2H" for r in d)}
    json.dump(out, open(f"{OUT}/audit_summary.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"make": make, "score": score}[sys.argv[1]]()
