"""Critical windows for a class tree in Stable Diffusion (needs a GPU).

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
    python archive/sd_patch_mixture/sd_critical_windows.py --protocol A --n_src 16 --reps 2
    python archive/sd_patch_mixture/sd_critical_windows.py --protocol B --n_src 16
    python archive/sd_patch_mixture/analyze_windows.py sd_out/windows_A.csv sd_out/windows_B.csv
"""

import os

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Never fall back to ~/.cache (home quota): without HF_HOME, cache the weights inside the repo.
os.environ.setdefault("HF_HOME", os.path.join(_REPO, ".cache", "huggingface"))

import argparse
import csv
import itertools

import torch
from PIL import Image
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
p.add_argument("--batch", type=int, default=16, help="source seeds per call; A batches 3 reverse prompts x reps on top")
p.add_argument("--n_save", type=int, default=2, help="save 256 px images for the first n seeds (for figures)")
p.add_argument("--res", type=int, default=512)
p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "sd_out", "windows"))
args = p.parse_args()

dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
dtype = torch.float16 if dev != "cpu" else torch.float32
if dev == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
try:
    pipe = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=dtype, variant="fp16", safety_checker=None)
except (OSError, ValueError):
    pipe = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=dtype, safety_checker=None)
pipe = pipe.to(dev)
pipe.set_progress_bar_config(disable=True)
if dev == "cuda":
    pipe.unet.to(memory_format=torch.channels_last)
    pipe.vae.to(memory_format=torch.channels_last)
sched = DDIMScheduler.from_config(pipe.scheduler.config)
sched.set_timesteps(args.steps)
TS = sched.timesteps  # descending
abar = sched.alphas_cumprod.to(dev)
clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(dev).eval()
proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
os.makedirs(os.path.join(args.out, "img"), exist_ok=True)
CSV = os.path.join(args.out, f"windows_{args.protocol}.csv")
if os.path.exists(CSV):  # rows are appended during the run, so start clean
    os.remove(CSV)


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


def cond_of(keys):
    """Per-sample conditioning for a list of EMB keys ('uncond' -> the empty prompt, i.e. no guidance)."""
    return torch.cat([UNCOND if k == "uncond" else EMB[k] for k in keys])


@torch.no_grad()
def denoise(z, start_idx, keys, gen, end_idx=None):
    """Run steps start_idx..end_idx-1 with per-sample prompts `keys` (a str applies to the whole batch).

    Every sample uses CFG; for 'uncond' samples the conditional branch is the empty prompt, so the
    guided eps equals the unconditional one and the whole batch shares one UNet call.
    """
    B = z.shape[0]
    keys = [keys] * B if isinstance(keys, str) else keys
    e = torch.cat([UNCOND.expand(B, -1, -1), cond_of(keys)])
    for i in range(start_idx, len(TS) if end_idx is None else end_idx):
        t = TS[i]
        eu, ec = pipe.unet(torch.cat([z, z]), t, encoder_hidden_states=e).sample.chunk(2)
        eps = eu + args.cfg * (ec - eu)
        z = sched.step(eps, t, z, eta=args.eta, generator=gen).prev_sample
    return z


@torch.no_grad()
def classify(z, names=None):
    """CLIP probabilities for decoded latents; names[b] (or None) saves a 256 px PNG to <out>/img/."""
    img = torch.cat([pipe.vae.decode(zb / pipe.vae.config.scaling_factor).sample for zb in z.split(16)])
    img = ((img.float().clamp(-1, 1) + 1) / 2).cpu()
    for b, name in enumerate(names or []):
        if name:
            arr = (img[b].permute(1, 2, 0).numpy() * 255).round().astype("uint8")
            Image.fromarray(arr).resize((256, 256), Image.BICUBIC).save(os.path.join(args.out, "img", name + ".png"))
    inp = proc(text=list(CLIP_LABELS.values()), images=list(img), return_tensors="pt",
               padding=True, do_rescale=False).to(dev)
    return clip(**inp).logits_per_image.softmax(-1).cpu()  # (B, n_labels)


def noise_grid():
    idx = torch.linspace(0, len(TS) - 1, args.n_t + 2).round().long()[1:-1].tolist()
    return sorted(set(idx))


def write(rows, name):
    path = CSV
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
    import time

    gen = torch.Generator(dev if dev == "cuda" else "cpu").manual_seed(0)
    t0 = time.time()
    if args.protocol == "A":
        revs = list(REVERSE)
        combos = [(rev, rep) for rev in revs for rep in range(args.reps)]
        for leaf in LEAVES:
            for s0 in range(0, args.n_src, args.batch):
                seeds = list(range(s0, min(s0 + args.batch, args.n_src)))
                n = len(seeds)
                z0 = denoise(latents(seeds), 0, leaf, gen)
                base = [dict(protocol="A", leaf=leaf, seed=s, rev="none", i=len(TS), t=0, r=0.0, rep=0, eta=args.eta)
                        for s in seeds]
                names = [f"A_{leaf}_clean_s{s}" if s < args.n_save else None for s in seeds]
                write(rows_from(classify(z0, names), base), "windows_A.csv")
                # one call per noise level: every (reverse prompt, forward-noise draw) for every seed
                zz = z0.repeat(len(combos), 1, 1, 1)
                keys = [rev for rev, _ in combos for _ in seeds]
                for i in noise_grid():
                    t = TS[i]
                    zt = sched.add_noise(zz, torch.randn_like(zz), t.repeat(zz.shape[0]))
                    zf = denoise(zt, i, keys, gen)
                    base, names = [], []
                    for rev, rep in combos:
                        for s in seeds:
                            base.append(dict(protocol="A", leaf=leaf, seed=s, rev=rev, i=i, t=int(t),
                                             r=round(r_of(t), 4), rep=rep, eta=args.eta))
                            names.append(f"A_{leaf}_{rev}_i{i}_s{s}" if (s < args.n_save and rep == 0) else None)
                    write(rows_from(classify(zf, names), base), "windows_A.csv")
                print(f"A done: {leaf} seeds {seeds[0]}-{seeds[-1]}  ({time.time() - t0:.0f}s)", flush=True)
    else:
        for a in LEAVES:
            bs = [b for b in LEAVES if b != a]
            for s0 in range(0, args.n_src, args.batch):
                seeds = list(range(s0, min(s0 + args.batch, args.n_src)))
                z, done = latents(seeds), 0
                keys = [b for b in bs for _ in seeds]
                for k in noise_grid():  # prompt a for steps < k, prompt b from step k on
                    z = denoise(z, done, a, gen, end_idx=k)  # shared prefix under prompt a
                    done = k
                    zf = denoise(z.repeat(len(bs), 1, 1, 1), k, keys, gen)  # all targets b in one batch
                    t = TS[k]
                    base = [dict(protocol="B", a=a, b=b, seed=s, i=k, t=int(t), r=round(r_of(t), 4), eta=args.eta)
                            for b in bs for s in seeds]
                    names = [f"B_{a}_to_{b}_i{k}_s{s}" if s < args.n_save else None for b in bs for s in seeds]
                    write(rows_from(classify(zf, names), base), "windows_B.csv")
            print(f"B done: {a} -> {bs}  ({time.time() - t0:.0f}s)", flush=True)
