"""Matched-seed FashionMNIST samples for the deck's qualitative slide.

Same 6 starting noises, three samplers, on the team's exact empirical score (Sneaker, Sandal, Shirt, Coat, all training
images) with Chen's S-PL below the onset (kappa = 0.5):
  exact   exact score all the way down
  best    S-PL from 1.22 fine windows (2.56), the median interpolation peak over both data families
  early   S-PL from 3 fine windows (6.3), above the class window (4.22) and below the group window (9.19)
Writes out/fig_story_samples_{exact,best,early}.png (2 x 3 grids) and out/fig_story_samples.json (copy ratios).
"""
import json, os, sys
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
torch.set_num_threads(2)
import data as fm
from esf import EmpiricalScore, load_reference
from model import SIGMA_MAX, SIGMA_MIN, sample_ode, sigma_schedule
from PIL import Image

FINE, N, KAPPA, SHOW, NEW = 2.10, 24, 0.5, 6, 0.025
R0 = dict(best=1.22 * FINE, early=3.0 * FINE)
names, class_idx = fm.parse_classes("Sneaker,Sandal,Shirt,Coat")
Y, labels = load_reference(class_idx, None, 0)
esf = EmpiricalScore(Y, labels, len(names), "cpu")
print("reference", tuple(Y.shape), flush=True)

g = torch.Generator().manual_seed(0)
z = torch.randn((N, 1, 32, 32), generator=g, dtype=torch.float64).float() * SIGMA_MAX


def run(fn_hi, fn_lo, r0):
    hi = sigma_schedule(32, r0, SIGMA_MAX)[:-1]
    x = sample_ode(fn_hi, N, sigmas=hi, x_init=z.clone(), device="cpu")
    return sample_ode(fn_lo, N, sigmas=sigma_schedule(24, SIGMA_MIN, r0), x_init=x, device="cpu")


spl = lambda x, t: esf.spl_denoise(x, t, KAPPA)
outs = dict(exact=run(esf.denoise, esf.denoise, R0["best"]), best=run(esf.denoise, spl, R0["best"]),
            early=run(esf.denoise, spl, R0["early"]))

info = {}
for nm, x in outs.items():
    d, idx = esf.nearest(x, 2)
    gap = (esf.Y[idx[:, 0]] - esf.Y[idx[:, 1]]).flatten(1).norm(dim=1)
    ratio = (d[:, 0] / gap).tolist()
    info[nm] = dict(r0=R0.get(nm), copy_ratio=[round(v, 4) for v in ratio], nearest_class=[names[int(labels[i])] for i in idx[:, 0]])
    info[nm]["new"] = int(sum(v > NEW for v in ratio))
    info[nm]["class_changed"] = int(sum(a != b for a, b in zip(info[nm]["nearest_class"], info["exact"]["nearest_class"])))
    tiles = ((x[:SHOW].clamp(-1, 1) + 1) * 127.5).squeeze(1).numpy().astype(np.uint8)
    pad, s, bw = 10, 32 * 5, 5
    sheet = Image.new("RGB", (3 * s + 2 * pad, 2 * s + pad), (253, 252, 247))
    for i, t in enumerate(tiles):
        x0, y0 = (i % 3) * (s + pad), (i // 3) * (s + pad)
        if ratio[i] > NEW:  # new image: orange frame
            sheet.paste((168, 72, 26), (x0, y0, x0 + s, y0 + s))
        sheet.paste(Image.fromarray(t).convert("RGB").resize((s - 2 * bw, s - 2 * bw), Image.NEAREST), (x0 + bw, y0 + bw))
    sheet.save(os.path.join(HERE, "out", f"fig_story_samples_{nm}.png"))
    print(nm, {k: v for k, v in info[nm].items() if k in ('r0', 'new', 'class_changed')}, flush=True)
json.dump(info, open(os.path.join(HERE, "out", "fig_story_samples.json"), "w"), indent=1)
print("done", flush=True)
