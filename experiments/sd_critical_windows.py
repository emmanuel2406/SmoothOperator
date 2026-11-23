"""Critical windows for a class tree in Stable Diffusion (UNTESTED DRAFT, needs a GPU).

Tree:   root -> { helicopter, animal -> { cat, dog -> { labrador, poodle } } }

Protocol A, forward-reverse ("noise then denoise", Li & Chen):
    generate z0 with a leaf prompt, noise it to timestep t, denoise back with a coarser
    reverse prompt (parent class or unconditional), then classify the result with CLIP.
    Retention at each tree level as a function of r(t) = sigma_t/alpha_t gives the window.
Protocol B, prompt switch:
    denoise with leaf prompt A for t > t_s and leaf prompt B for t <= t_s.  P(result looks like A)
    against t_s gives the time by which A has committed relative to B, for every leaf pair.

Both write one CSV row per image; `analyze_windows.py` turns them into windows and a tree.

    pip install -r requirements.txt
    python experiments/sd_critical_windows.py --protocol A --n_src 16 --reps 2
    python experiments/sd_critical_windows.py --protocol B --n_src 16
    python experiments/analyze_windows.py experiments/sd_out/windows_A.csv experiments/sd_out/windows_B.csv
"""

import argparse
import csv
import itertools
import math
import os

import torch
from diffusers import DDIMScheduler, StableDiffusionPipeline
from transformers import CLIPModel, CLIPProcessor

LEAVES = {
    "helicopter": "a photo of a helicopter",
    "cat": "a photo of a cat",
    "labrador": "a photo of a labrador retriever",
    "poodle": "a photo of a poodle",
}
# Tree, as the set of leaves under each internal node (used by the analysis script too).
TREE = {"animal": ["cat", "labrador", "poodle"], "dog": ["labrador", "poodle"]}
REVERSE = {  # protocol A reverse prompts: coarsest to finest
    "uncond": "",
    "animal": "a photo of an animal",
    "dog": "a photo of a dog",
}
CLIP_LABELS = {  # CLIP zero-shot classes; the distractors catch "none of the leaves"
    "helicopter": "a photo of a helicopter",
    "cat": "a photo of a cat",
    "labrador": "a photo of a labrador retriever",
    "poodle": "a photo of a poodle",
    "other_dog": "a photo of a dog of another breed",
    "other": "a photo of an object or a scene",
}

p = argparse.ArgumentParser()
p.add_argument("--protocol", choices=["A", "B"], required=True)
p.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
p.add_argument("--steps", type=int, default=50)
p.add_argument("--cfg", type=float, default=7.5)
p.add_argument("--eta", type=float, default=0.0, help="0 = DDIM / PF-ODE, 1 = DDPM-like SDE")
p.add_argument("--n_src", type=int, default=16, help="source seeds per leaf (A) or per pair (B)")
p.add_argument("--reps", type=int, default=2, help="A: fresh forward-noise draws per source and t")
p.add_argument("--n_t", type=int, default=16, help="number of noise levels / switch points")
p.add_argument("--batch", type=int, default=8)
p.add_argument("--res", type=int, default=512)
p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "sd_out"))
args = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
dtype = torch.float16 if dev != "cpu" else torch.float32
try:
    pipe = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=dtype, variant="fp16", safety_checker=None)
except (OSError, ValueError):
    pipe = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=dtype, safety_checker=None)
pipe = pipe.to(dev)
pipe.set_progress_bar_config(disable=True)
sched = DDIMScheduler.from_config(pipe.scheduler.config)
sched.set_timesteps(args.steps)
TS = sched.timesteps  # descending
abar = sched.alphas_cumprod.to(dev)
clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
os.makedirs(args.out, exist_ok=True)


@torch.no_grad()
def embed(text):
    ids = pipe.tokenizer(text, padding="max_length", max_length=pipe.tokenizer.model_max_length,
                         truncation=True, return_tensors="pt").input_ids.to(dev)
    return pipe.text_encoder(ids)[0]


UNCOND = embed("")
EMB = {k: embed(v) for k, v in {**LEAVES, **REVERSE}.items()}


def r_of(t):
    a = abar[int(t)].float()
    return float(((1 - a) / a).sqrt())


@torch.no_grad()
def denoise(z, start_idx, prompt_at, gen, end_idx=None):
    """Run steps start_idx..end_idx-1. prompt_at(i) -> key into EMB ('uncond' means no CFG)."""
    B = z.shape[0]
    for i in range(start_idx, len(TS) if end_idx is None else end_idx):
        t = TS[i]
        key = prompt_at(i)
        if key == "uncond":
            eps = pipe.unet(z, t, encoder_hidden_states=UNCOND.expand(B, -1, -1)).sample
        else:
            e = torch.cat([UNCOND.expand(B, -1, -1), EMB[key].expand(B, -1, -1)])
            eu, ec = pipe.unet(torch.cat([z, z]), t, encoder_hidden_states=e).sample.chunk(2)
            eps = eu + args.cfg * (ec - eu)
        z = sched.step(eps, t, z, eta=args.eta, generator=gen).prev_sample
    return z


@torch.no_grad()
def classify(z):
    img = pipe.vae.decode(z / pipe.vae.config.scaling_factor).sample
    img = ((img.float().clamp(-1, 1) + 1) / 2).cpu()
    inp = proc(text=list(CLIP_LABELS.values()), images=list(img), return_tensors="pt",
               padding=True, do_rescale=False).to(dev)
    return clip(**inp).logits_per_image.softmax(-1).cpu()  # (B, n_labels)


def noise_grid():
    idx = torch.linspace(0, len(TS) - 1, args.n_t + 2).round().long()[1:-1].tolist()
    return sorted(set(idx))


def write(rows, name):
    path = os.path.join(args.out, name)
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)


def latents(seeds):
    h = args.res // 8
    return torch.stack([torch.randn(4, h, h, generator=torch.Generator().manual_seed(s)) for s in seeds]).to(dev, dtype)


def rows_from(probs, base):
    labs = list(CLIP_LABELS)
    out = []
    for b in range(probs.shape[0]):
        row = dict(base[b])
        row.update({f"p_{k}": round(float(probs[b, j]), 4) for j, k in enumerate(labs)})
        row["top"] = labs[int(probs[b].argmax())]
        out.append(row)
    return out


if __name__ == "__main__":
    gen = torch.Generator(dev if dev == "cuda" else "cpu").manual_seed(0)
    if args.protocol == "A":
        for leaf in LEAVES:
            for s0 in range(0, args.n_src, args.batch):
                seeds = list(range(s0, min(s0 + args.batch, args.n_src)))
                z0 = denoise(latents(seeds), 0, lambda i: leaf, gen)
                base = [dict(protocol="A", leaf=leaf, seed=s, rev="none", i=len(TS), t=0, r=0.0, rep=0, eta=args.eta) for s in seeds]
                write(rows_from(classify(z0), base), "windows_A.csv")
                for i in noise_grid():
                    t = TS[i]
                    for rev in REVERSE:
                        for rep in range(args.reps):
                            zt = sched.add_noise(z0, torch.randn_like(z0), t.repeat(len(seeds)))
                            zf = denoise(zt, i, lambda _i: rev, gen)
                            base = [dict(protocol="A", leaf=leaf, seed=s, rev=rev, i=i, t=int(t), r=round(r_of(t), 4),
                                         rep=rep, eta=args.eta) for s in seeds]
                            write(rows_from(classify(zf), base), "windows_A.csv")
                print("A done:", leaf, seeds, flush=True)
    else:
        for a, b in itertools.permutations(LEAVES, 2):
            for s0 in range(0, args.n_src, args.batch):
                seeds = list(range(s0, min(s0 + args.batch, args.n_src)))
                z, done = latents(seeds), 0
                for k in noise_grid():  # prompt a for steps < k, prompt b from step k on
                    z = denoise(z, done, lambda i: a, gen, end_idx=k)  # shared prefix under prompt a
                    done = k
                    zf = denoise(z.clone(), k, lambda i: b, gen)
                    t = TS[k]
                    base = [dict(protocol="B", a=a, b=b, seed=s, i=k, t=int(t), r=round(r_of(t), 4), eta=args.eta)
                            for s in seeds]
                    write(rows_from(classify(zf), base), "windows_B.csv")
            print("B done:", a, "->", b, flush=True)
