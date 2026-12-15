"""Timed-onset switched sampler in SD 1.5 (the project's core claim: interpolate *at the right time*).
Above onset r0: follow prompt A only (coarse structure gets committed).
Below onset r0: plain average of the two prompts' guided eps (kappa=inf smoothing between the two modes).
Prediction from the measured commitment tree (helicopter|animal ~3.2, cat|dog ~2.4, labrador|poodle ~1.3):
the result keeps A's class when r0 is below that pair's commit level, and becomes a mixture when r0 is above it.
One image at a time, saved to disk, resumable. Pure A / pure B references saved per seed.
"""
import json, os, time
import torch
from PIL import Image
from sd_common import *

STEPS, SEEDS = 15, [0, 1, 2, 3]
CLS = {"helicopter": "a photo of a helicopter", "cat": "a photo of a cat",
       "labrador": "a photo of a labrador retriever", "poodle": "a photo of a poodle"}
PAIRS = [("labrador", "poodle"), ("cat", "labrador"), ("helicopter", "cat")]
OUT = "out/onset_imgs"
pipe = load(STEPS); sch = pipe.scheduler; ts = sch.timesteps
rs = [r_of(pipe, t) for t in ts]
# onset index k = first step that uses the blend; k=0 means blend from the start (onset = inf)
onset_idx = [0] + [k for k, r in enumerate(rs) if 0.3 <= r <= 9.5]
emb = {k: embed(pipe, [v]) for k, v in CLS.items()}
unc = embed(pipe, [""])
os.makedirs(OUT, exist_ok=True)
json.dump(dict(r=rs, onset_idx=onset_idx, onset_r=[float("inf") if k == 0 else rs[k] for k in onset_idx],
               steps=STEPS, seeds=SEEDS, pairs=PAIRS), open(f"{OUT}/meta.json", "w"), indent=1)
print("onset r:", ["inf" if k == 0 else round(rs[k], 2) for k in onset_idx], flush=True)


def step(x, k, cond):
    return sch.step(eps_cfg(pipe, x, ts[k], cond, unc), ts[k], x).prev_sample


def step_avg(x, k, ca, cb):
    e = 0.5 * (eps_cfg(pipe, x, ts[k], ca, unc) + eps_cfg(pipe, x, ts[k], cb, unc))
    return sch.step(e, ts[k], x).prev_sample


def save(lat, path):
    im = decode(pipe, lat)[0]
    Image.fromarray((im.permute(1, 2, 0).numpy() * 255).astype("uint8")).save(path)


t0 = time.time(); done = 0
for a, b in PAIRS:
    for seed in SEEDS:
        x = init_latents([seed]); cache = {}
        for k in range(STEPS):                       # pure-A trajectory, shared by every onset
            cache[k] = x.clone(); x = step(x, k, emb[a])
        if not os.path.exists(p := f"{OUT}/pure__{a}__s{seed}.png"): save(x, p)
        if not os.path.exists(p := f"{OUT}/pure__{b}__s{seed}.png"):
            y = init_latents([seed])
            for k in range(STEPS): y = step(y, k, emb[b])
            save(y, p)
        for k in onset_idx:
            path = f"{OUT}/{a}__{b}__s{seed}__k{k}.png"
            if os.path.exists(path): continue
            y = cache[k]
            for j in range(k, STEPS):
                y = step_avg(y, j, emb[a], emb[b])
            save(y, path); done += 1
        print(f"{a}|{b} seed {seed} done, {done} images, {time.time()-t0:.0f}s", flush=True)
print("ALL_DONE", flush=True)
