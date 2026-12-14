"""Blind visual audit of what score smoothing changes (local CPU VAE decode, $0).

The automatic labels miss cat-dog chimeras (CLIP calls them "other"), and hybrid CLIP prompts fail
validation (35% of plain R1 cats/dogs come out "hybrid"), so the images are rated by eye.

Protocol (fixed before rating):
  * "changed" = CLIP image cosine to the paired unsmoothed sample < 0.9 (per-cell fraction reported).
  * per audited cell, up to 20 changed samples drawn at random (seed 0); plus 20 random unsmoothed
    trunk samples as a control. All shuffled together, numbered, condition hidden in key.json.
  * rating codes: C clear cat, D clear dog, H cat-dog hybrid (features of both in one animal),
    A other animal, P other content (person / scene / object, no cat or dog), X degraded
    (incoherent: texture, melted, no recognizable subject).

    PYTHONPATH=. python eval/smoothing_audit.py make      # writes sheets + key (do not read the key)
    # write results/smoothing/audit/ratings.json : {"1": "C", "2": "H", ...}
    PYTHONPATH=. python eval/smoothing_audit.py score
"""
from __future__ import annotations

import glob
import json
import os
import random
import sys

import torch
from PIL import Image, ImageDraw

MODEL_ID = "stable-diffusion-v1-5/stable-diffusion-v1-5"
BASE = "results/smoothing/sd/smooth_caption"
OUT = "results/smoothing/audit"
CELLS = ["999|2", "999|8", "999|32", "999|inf", "700|inf", "999|snr14"]
N_PER, COS_THR, W, COLS, ROWS = 20, 0.9, 224, 6, 5
CODES = {"C": "cat", "D": "dog", "H": "hybrid", "A": "other animal", "P": "other content", "X": "degraded"}


def load(seeds):
    tr = [torch.load(f"{BASE}/trunk/seed_{s:04d}.pt", map_location="cpu", weights_only=False) for s in seeds]
    T = {k: torch.cat([d[k] for d in tr]) for k in ("z0", "clip_emb")}
    br = {}
    for f in sorted(glob.glob(f"{BASE}/branch/seed_*.pt")):
        d = torch.load(f, map_location="cpu", weights_only=False)
        for t_on, c in d["conds"].items():
            key = f"{int(t_on)}|{d['job']['tau']}"
            if key in CELLS:
                br.setdefault(key, {})[d["job"]["seed"]] = c
    B = {k: {f: torch.cat([v[s][f] for s in seeds]) for f in ("z0", "clip_emb")} for k, v in br.items()}
    return T, B


def cos(a, b):
    a, b = a.float(), b.float()
    return (a / a.norm(dim=1, keepdim=True) * b / b.norm(dim=1, keepdim=True)).sum(1)


def make():
    from diffusers import AutoencoderKL
    torch.set_num_threads(os.cpu_count() or 4)
    seeds = list(range(8))
    T, B = load(seeds)
    rng = random.Random(0)
    items, changed_frac = [], {}
    for cell in CELLS:
        c = cos(B[cell]["clip_emb"], T["clip_emb"])
        idx = torch.where(c < COS_THR)[0].tolist()
        changed_frac[cell] = len(idx) / len(c)
        items += [(cell, i) for i in rng.sample(idx, min(N_PER, len(idx)))]
    items += [("trunk", i) for i in rng.sample(range(len(T["z0"])), N_PER)]
    rng.shuffle(items)
    os.makedirs(OUT, exist_ok=True)
    json.dump({"items": items, "changed_frac": changed_frac, "cos_thr": COS_THR}, open(f"{OUT}/key.json", "w"))
    vae = AutoencoderKL.from_pretrained(MODEL_ID, subfolder="vae").eval()
    per = COLS * ROWS
    for p in range(0, len(items), per):
        sheet = Image.new("RGB", (COLS * W, ROWS * (W + 14)), "white")
        dr = ImageDraw.Draw(sheet)
        for k, (cell, i) in enumerate(items[p:p + per]):
            z = T["z0"][i] if cell == "trunk" else B[cell]["z0"][i]
            with torch.no_grad():
                x = vae.decode(z[None].float() / vae.config.scaling_factor).sample[0]
            im = Image.fromarray(((x.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).numpy()).resize((W, W))
            r, cidx = divmod(k, COLS)
            sheet.paste(im, (cidx * W, r * (W + 14) + 14))
            dr.text((cidx * W + 3, r * (W + 14) + 1), f"{p + k + 1}", fill="black")
        sheet.save(f"{OUT}/sheet_{p // per + 1:02d}.jpg", quality=90)
        print(f"sheet {p // per + 1} done", flush=True)


def score():
    key = json.load(open(f"{OUT}/key.json"))
    ratings = json.load(open(f"{OUT}/ratings.json"))
    tab = {}
    for n, (cell, _) in enumerate(key["items"], 1):
        tab.setdefault(cell, []).append(ratings[str(n)])
    out = {}
    for cell in ["trunk"] + CELLS:
        rs = tab.get(cell, [])
        counts = {CODES[c]: rs.count(c) for c in CODES}
        out[cell] = {"n_rated": len(rs), "counts": counts,
                     "changed_frac": 1.0 if cell == "trunk" else key["changed_frac"][cell]}
        if cell != "trunk" and rs:
            # population estimate: fraction of ALL samples in the cell that smoothing turned into a hybrid
            out[cell]["hybrid_per_sample_est"] = out[cell]["changed_frac"] * rs.count("H") / len(rs)
            out[cell]["degraded_or_other_per_sample_est"] = out[cell]["changed_frac"] * \
                sum(rs.count(c) for c in "XP") / len(rs)
        print(f"{cell:10s} changed={out[cell]['changed_frac']:.3f} n={len(rs):2d} " +
              " ".join(f"{k}={v}" for k, v in counts.items()))
    json.dump(out, open(f"{OUT}/audit_summary.json", "w"), indent=1)


if __name__ == "__main__":
    {"make": make, "score": score}[sys.argv[1]]()
