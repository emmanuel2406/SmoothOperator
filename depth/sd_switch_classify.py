"""Classify prompt-switch images with CLIP (A vs B), plot P(A) vs r and the commitment tree."""
import json, glob, itertools, re
import numpy as np, torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from scipy.cluster.hierarchy import linkage, dendrogram
from scipy.spatial.distance import squareform
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CLS = {"helicopter": "a photo of a helicopter", "cat": "a photo of a cat",
       "labrador": "a photo of a labrador retriever", "poodle": "a photo of a poodle"}
meta = json.load(open("out/switch_imgs/meta.json"))
rsw, kidx = meta["r_switch"], meta["switch_idx"]
clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

curves = {}
for a, b in itertools.permutations(CLS, 2):
    c = []
    for k in kidx:
        files = sorted(glob.glob(f"out/switch_imgs/{a}__{b}__s*__k{k}.png"))
        with torch.no_grad():
            inp = proc(text=[CLS[a], CLS[b]], images=[Image.open(f) for f in files], return_tensors="pt", padding=True)
            c.append(float((clip(**inp).logits_per_image.argmax(1) == 0).float().mean()))
    curves[(a, b)] = c
    print(a, b, [round(v, 2) for v in c])


def r_commit(c):
    """largest switch r at which A still wins >= 50% (A has committed); r grid is decreasing."""
    c = np.array(c); r = np.array(rsw)
    for i in range(len(c) - 1):
        if c[i] < 0.5 <= c[i + 1]:
            return float(np.exp(np.interp(0.5, [c[i], c[i + 1]], np.log([r[i], r[i + 1]]))))
    return float(r[0]) if c[0] >= 0.5 else float(r[-1])

names = list(CLS); n = len(names); D = np.zeros((n, n))
for i, j in itertools.combinations(range(n), 2):
    D[i, j] = D[j, i] = 0.5 * (r_commit(curves[(names[i], names[j])]) + r_commit(curves[(names[j], names[i])]))
print("symmetrised r_commit:\n", np.round(D, 2))
json.dump(dict(r_switch=rsw, curves={f"{a}|{b}": v for (a, b), v in curves.items()}, r_commit=D.tolist(), names=names),
          open("out/sd_switch_results.json", "w"), indent=1)

fig, axs = plt.subplots(1, 2, figsize=(13, 4), gridspec_kw=dict(width_ratios=[1.6, 1]))
col = {"helicopter": "C0", "cat": "C1", "labrador": "C2", "poodle": "C2"}
for (a, b), c in curves.items():
    kind = "helicopter vs animal" if "helicopter" in (a, b) else ("labrador vs poodle" if {a, b} == {"labrador", "poodle"} else "cat vs dog")
    axs[0].plot(rsw, c, ".-", color={"helicopter vs animal": "#4a72b0", "cat vs dog": "#dd8452", "labrador vs poodle": "#55a868"}[kind], alpha=.8, label=kind)
h, l = axs[0].get_legend_handles_labels(); u = dict(zip(l, h)); axs[0].legend(u.values(), u.keys())
axs[0].set_xscale("log"); axs[0].set_xlabel("noise level r at the switch (prompt A before, prompt B after)"); axs[0].set_ylabel("P(result classified as A)")
axs[0].set_title("Rerun: prompt switch, how late can B still take over?")
dendrogram(linkage(squareform(D), "average"), labels=names, ax=axs[1], color_threshold=0, above_threshold_color="k")
axs[1].set_ylabel("symmetrised r_commit (average linkage)"); axs[1].set_title("Commitment tree")
fig.tight_layout(); fig.savefig("out/sd_prompt_switch.png", dpi=150)
