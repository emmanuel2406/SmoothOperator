"""Hybrid-aware CLIP labels for the smoothing grid (local, $0; uses the saved CLIP image embeddings).

Visual inspection (eval/smoothing_inspect.py) showed that genuine cat-dog chimeras (e.g. a cat body
with a dog's snout) get p(cat) + p(dog) < 0.5 from the 3-group labels and are counted "off-mode",
because neither "a photo of a cat" nor "a photo of a dog" fits them. This adds a fixed set of hybrid
prompts as a 4th group (cat / dog / hybrid / other); label = argmax group mass. The hybrid
false-positive rate is measured on R1 (caption samples, the training proxy) and the unsmoothed trunk.

    PYTHONPATH=. python eval/smoothing_hybrid.py
"""
from __future__ import annotations

import glob
import json

import torch

from eval.metrics import bootstrap_prop
from kmode.labels import ALL_PROMPTS, CAT_PROMPTS, DOG_PROMPTS, LABEL_PROMPTS, OTHER_PROMPTS

CLIP_ID = "openai/clip-vit-base-patch32"
HYBRID_PROMPTS = ["a photo of a cat-dog hybrid", "a photo of an animal that is half cat and half dog",
                  "a photo of a cat with a dog's face", "a photo of a dog with a cat's face"]
PROMPTS4 = LABEL_PROMPTS + HYBRID_PROMPTS
GROUPS = ["cat", "dog", "other", "hybrid"]
BASE = "results/smoothing/sd/smooth_caption"
T_ON = [999, 900, 800, 700, 600, 500, 400, 300, 200, 100]
LEVELS = ["2", "8", "32", "inf", "snr7", "snr14"]


@torch.no_grad()
def text_emb(prompts):
    from transformers import CLIPModel, CLIPTokenizer
    m = CLIPModel.from_pretrained(CLIP_ID).eval()
    tok = CLIPTokenizer.from_pretrained(CLIP_ID)
    t = tok(prompts, return_tensors="pt", padding=True)
    f = m.text_projection(m.text_model(input_ids=t["input_ids"], attention_mask=t["attention_mask"]).pooler_output)
    return f / f.norm(dim=-1, keepdim=True)


def groups4(E, T):
    E = E.float() / E.float().norm(dim=1, keepdim=True)
    p = (100 * E @ T.T).softmax(1)
    nc, nd, no = len(CAT_PROMPTS), len(DOG_PROMPTS), len(OTHER_PROMPTS)
    g = torch.stack([p[:, :nc].sum(1), p[:, nc:nc + nd].sum(1), p[:, nc + nd:nc + nd + no].sum(1),
                     p[:, nc + nd + no:].sum(1)], 1)
    return g, g.argmax(1)


def main():
    T_all = text_emb(ALL_PROMPTS)
    saved = torch.load("results/smoothing/sd/smoke.pt", map_location="cpu", weights_only=False)["all_text"]
    cos = (T_all * saved).sum(1)
    print(f"local vs Modal text embeddings: min cos {cos.min():.5f}")
    assert cos.min() > 0.999
    T4 = text_emb(PROMPTS4)

    flags = torch.load("results/smoothing/per_sample_flags.pt", weights_only=False)
    seeds = flags["seeds"]
    r1 = [torch.load(f, map_location="cpu", weights_only=False) for f in sorted(glob.glob("results/sd/r1/job_*.pt"))]
    R_emb = torch.cat([d["clip_emb"] for d in r1])
    trunk = torch.cat([torch.load(f"{BASE}/trunk/seed_{s:04d}.pt", map_location="cpu", weights_only=False)["clip_emb"]
                       for s in seeds])

    def summ(E, real=None, base_lab=None):
        g, lab = groups4(E, T4)
        hyb = lab == 3
        out = {f"frac_{n}": (lab == k).float().mean().item() for k, n in enumerate(GROUPS)}
        out["hybrid"] = bootstrap_prop(hyb.float())
        if real is not None:
            out["hybrid_and_realistic"] = bootstrap_prop((hyb & real).float())
        if base_lab is not None:
            out["newly_hybrid"] = bootstrap_prop((hyb & (base_lab != 3)).float())
        return out, lab

    res = {"prompts_hybrid": HYBRID_PROMPTS, "r1": summ(R_emb)[0]}
    res["baseline"], base_lab = summ(trunk, flags["baseline"]["realistic"])
    grid = {}
    branch = {}
    for f in sorted(glob.glob(f"{BASE}/branch/seed_*.pt")):
        d = torch.load(f, map_location="cpu", weights_only=False)
        for t_on, c in d["conds"].items():
            branch.setdefault((int(t_on), d["job"]["tau"]), {})[d["job"]["seed"]] = c["clip_emb"]
    labs = {}
    for t in T_ON:
        for lv in LEVELS:
            E = torch.cat([branch[(t, lv)][s] for s in seeds])
            grid[f"{t}|{lv}"], labs[f"{t}|{lv}"] = summ(E, flags[f"{t}|{lv}"]["realistic"], base_lab)
    res["grid"] = grid
    json.dump(res, open("results/smoothing/hybrid_summary.json", "w"), indent=1)
    torch.save(labs, "results/smoothing/hybrid_labels.pt")

    print(f"R1 (training proxy): " + " ".join(f"{k}={v:.3f}" for k, v in res["r1"].items() if k.startswith("frac")))
    print(f"baseline: " + " ".join(f"{k}={v:.3f}" for k, v in res["baseline"].items() if k.startswith("frac")))
    for key in ("hybrid", "newly_hybrid", "hybrid_and_realistic"):
        print(f"\n{key} (rows t_on, cols {LEVELS})" + (f"  baseline {res['baseline'][key]['mean']:.3f}" if key in res['baseline'] else ""))
        for t in T_ON:
            print(f"  {t:4d} " + " ".join(f"{grid[f'{t}|{lv}'][key]['mean']:6.3f}" for lv in LEVELS))
    # spot check against the visually identified pairs
    for cell, ids in [("999|inf", [13, 35, 5, 19, 31, 46]), ("900|32", [13, 23, 5, 19, 8])]:
        print(cell, {i: GROUPS[labs[cell][i]] for i in ids})


if __name__ == "__main__":
    main()
