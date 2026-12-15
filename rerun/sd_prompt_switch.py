"""SD 1.5 prompt switching (slide 23), low-memory: one image at a time, images saved to disk.
Run prompt A for the steps above noise level r, then prompt B. Classification (CLIP, A vs B) and the
commitment tree are done afterwards by sd_switch_classify.py.
Reduced vs. their run: 4 seeds (theirs looks like 16), 15 DDIM steps, ~7 switch points in r = 0.3..9.
"""
import json, os, itertools, time
import numpy as np, torch
from PIL import Image
from sd_common import *

STEPS, SEEDS = 15, [0, 1, 2, 3]
CLS = {"helicopter": "a photo of a helicopter", "cat": "a photo of a cat",
       "labrador": "a photo of a labrador retriever", "poodle": "a photo of a poodle"}
pipe = load(STEPS); sch = pipe.scheduler; ts = sch.timesteps
rs = [r_of(pipe, t) for t in ts]
switch_idx = [k for k, r in enumerate(rs) if 0.3 <= r <= 9.5]
emb = {k: embed(pipe, [v]) for k, v in CLS.items()}
unc = embed(pipe, [""])
os.makedirs("out/switch_imgs", exist_ok=True)
json.dump(dict(r_switch=[rs[k] for k in switch_idx], switch_idx=switch_idx, steps=STEPS, seeds=SEEDS),
          open("out/switch_imgs/meta.json", "w"), indent=1)
print("switch r:", [round(rs[k], 2) for k in switch_idx], flush=True)


def step(x, k, cond):
    return sch.step(eps_cfg(pipe, x, ts[k], cond, unc), ts[k], x).prev_sample


def save(lat, path):
    im = decode(pipe, lat)[0]
    Image.fromarray((im.permute(1, 2, 0).numpy() * 255).astype("uint8")).save(path)


t0 = time.time(); done = 0
for a in CLS:
    for seed in SEEDS:
        x = init_latents([seed]); cache = {}
        for k in range(STEPS):                      # prompt-A trajectory, shared by every B
            cache[k] = x.clone(); x = step(x, k, emb[a])
        for b in CLS:
            if b == a: continue
            for k in switch_idx:
                path = f"out/switch_imgs/{a}__{b}__s{seed}__k{k}.png"
                if os.path.exists(path): continue     # resumable
                y = cache[k]
                for j in range(k, STEPS):
                    y = step(y, j, emb[b])
                save(y, path); done += 1
        print(f"{a} seed {seed} done, {done} images, {time.time()-t0:.0f}s", flush=True)
