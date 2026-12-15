"""Analyze the timed-onset sweep: CLIP P(A) and similarity to pure A / pure B (same seed) vs onset r,
against the commit level measured by the prompt-switch experiment."""
import json
import numpy as np, torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "out/onset_imgs"
meta = json.load(open(f"{OUT}/meta.json"))
CLS = {"helicopter": "a photo of a helicopter", "cat": "a photo of a cat",
       "labrador": "a photo of a labrador retriever", "poodle": "a photo of a poodle"}
sw = json.load(open("out/sd_switch_results.json"))
commit = {(a, b): sw["r_commit"][sw["names"].index(a)][sw["names"].index(b)] for a in sw["names"] for b in sw["names"]}
clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")


@torch.no_grad()
def img_emb(paths):
    e = clip.get_image_features(**proc(images=[Image.open(p) for p in paths], return_tensors="pt"))
    e = getattr(e, "pooler_output", e)
    return torch.nn.functional.normalize(e, dim=-1)


@torch.no_grad()
def p_a(paths, a, b):
    inp = proc(text=[CLS[a], CLS[b]], images=[Image.open(p) for p in paths], return_tensors="pt", padding=True)
    return (clip(**inp).logits_per_image.argmax(1) == 0).float().numpy()


rO = np.array(meta["onset_r"]); kO = meta["onset_idx"]; S = meta["seeds"]
res = {}
fig, axs = plt.subplots(2, len(meta["pairs"]), figsize=(15, 7), sharex=True)
xr = np.where(np.isinf(rO), 12.0, rO)                      # plot onset=inf at r=12
for c, (a, b) in enumerate(meta["pairs"]):
    PA, simA, simB = [], [], []
    for s in S:
        files = [f"{OUT}/{a}__{b}__s{s}__k{k}.png" for k in kO]
        e = img_emb(files); eA, eB = img_emb([f"{OUT}/pure__{a}__s{s}.png", f"{OUT}/pure__{b}__s{s}.png"])
        PA.append(p_a(files, a, b)); simA.append((e @ eA).numpy()); simB.append((e @ eB).numpy())
    PA, simA, simB = map(np.array, (PA, simA, simB))
    res[f"{a}|{b}"] = dict(onset_r=meta["onset_r"], P_A=PA.mean(0).tolist(), simA=simA.mean(0).tolist(),
                           simB=simB.mean(0).tolist(), commit=commit[(a, b)])
    print(f"{a}|{b} commit {commit[(a, b)]:.2f}")
    for r, p, sa, sb in zip(meta["onset_r"], PA.mean(0), simA.mean(0), simB.mean(0)):
        print(f"   onset {r:6.2f}  P(A) {p:.2f}  simA {sa:.3f}  simB {sb:.3f}")
    ax = axs[0, c]
    ax.plot(xr, PA.mean(0), "o-", color="#4a72b0"); ax.axvline(commit[(a, b)], ls="--", color="gray")
    ax.set_xscale("log"); ax.set_ylim(-.05, 1.05); ax.set_title(f"A={a}, B={b}")
    ax.set_ylabel("P(classified as A)")
    ax.text(commit[(a, b)], .05, " measured\n commit", color="gray", fontsize=8)
    ax = axs[1, c]
    ax.plot(xr, simA.mean(0), "o-", label="sim to pure A", color="#4a72b0")
    ax.plot(xr, simB.mean(0), "o-", label="sim to pure B", color="#dd8452")
    ax.axvline(commit[(a, b)], ls="--", color="gray"); ax.set_xscale("log")
    ax.set_xlabel("onset r0 (A only above, A/B average below); rightmost = from start")
    ax.set_ylabel("CLIP image cosine"); ax.legend(fontsize=8)
fig.suptitle("Timed-onset switched sampler in SD 1.5")
fig.tight_layout(); fig.savefig("out/sd_onset.png", dpi=150)
json.dump(res, open("out/sd_onset_results.json", "w"), indent=1)

# sample grid, seed 0: pure A | onsets from latest to earliest | pure B
rows = []
for a, b in meta["pairs"]:
    paths = [f"{OUT}/pure__{a}__s0.png"] + [f"{OUT}/{a}__{b}__s0__k{k}.png" for k in reversed(kO)] + [f"{OUT}/pure__{b}__s0.png"]
    rows.append([Image.open(p).resize((192, 192)) for p in paths])
W = len(rows[0]); g = Image.new("RGB", (W * 196 + 4, len(rows) * 196 + 4), "white")
for i, row in enumerate(rows):
    for j, im in enumerate(row): g.paste(im, (4 + j * 196, 4 + i * 196))
g.save("out/sd_onset_grid.png")
