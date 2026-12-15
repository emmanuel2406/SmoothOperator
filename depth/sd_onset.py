"""The Stable Diffusion row (PLAN.md E1 and E4). SD 1.5, 25 DDIM steps (eta 0), CFG 7.5, 512 px, 8-px latent patches.

switch: prompt switching (the team's Protocol B). For each seed, denoise with prompt A alone, switch to prompt B from one of
  9 grid levels r = sigma/alpha from 7.56 to 0.67 on, and the reverse. sd_eval.py reads the commit level r_commit, where half the results
  still read as the first prompt.
onset: the team's gate. The exact two-prompt posterior gate (soft) runs above the onset r0. Below it the time-dependent
  S-PL gate (splt, kappa 1, r_ref = r_commit) or prompt averaging (avg) takes over, at r0 = q r_commit for 7 ratios q.
  The A-alone, B-alone and soft-throughout samples of the same seed are the references. The soft trajectory records, per
  step, the share of patches its gate has committed and the median signal-to-noise |e| / r of the patches.
A branch is a copy of its parent until its switch level, so each parent runs once and each branch only from its switch on.

Memory: MPS allocations capped by PYTORCH_MPS_HIGH_WATERMARK_RATIO 0.35, attention sliced with fp32 scores, at most --max_rows UNet rows
per call, one image decoded at a time. The run stops itself once resident plus MPS memory passes --cap_gb.
Resumable per (pair, mode, seed). Writes out/sd/<pair>/<mode>/s<seed>/ with <cell>.npy latents, <cell>.png and done.json.

    python sd_onset.py --mode switch --pairs lab_poodle cat_dog heli_cat dragon_donkey --seeds 0 1 2 3 4 5 6 7
    python sd_onset.py --mode onset  --pairs lab_poodle cat_dog heli_cat dragon_donkey --seeds 0 1 2 3 4 5 6 7
"""
import os

os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.35")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.3")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import argparse, gc, json, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out", "sd")
PAIRS = {
    "lab_poodle": ("a photo of a labrador retriever", "a photo of a poodle"),
    "cat_dog": ("a photo of a cat", "a photo of a dog"),
    "heli_cat": ("a photo of a helicopter", "a photo of a cat"),
    "dragon_donkey": ("a dragon flying in blue sky", "a donkey flying in blue sky"),
}
TEAM_RC = {"lab_poodle": 1.59, "cat_dog": 2.12, "heli_cat": 3.7}  # team Protocol B, FASRC, 16 seeds
Q = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]
A, B, SOFT, SPLT, AVG = range(5)
CODE = {"A": A, "B": B, "soft": SOFT, "splt": SPLT, "avg": AVG}

p = argparse.ArgumentParser()
p.add_argument("--mode", choices=["switch", "onset"], required=True)
p.add_argument("--pairs", nargs="+", default=list(PAIRS))
p.add_argument("--seeds", type=int, nargs="+", default=list(range(8)))
p.add_argument("--gates", nargs="+", default=["splt"], choices=["splt", "avg"])
p.add_argument("--kappa", type=float, default=1.0)
p.add_argument("--rref_scale", type=float, default=1.0, help="E5: r_ref = scale x r_commit for the splt gate")
p.add_argument("--steps", type=int, default=25)
p.add_argument("--cfg", type=float, default=7.5)
p.add_argument("--res", type=int, default=512)
p.add_argument("--patch", type=int, default=8)
p.add_argument("--max_rows", type=int, default=6, help="UNet rows per call (a mixed trajectory needs 3, one prompt 2)")
p.add_argument("--cap_gb", type=float, default=8.5)
p.add_argument("--no_png", action="store_true")
args = p.parse_args()
dev = torch.device("mps")
dtype = torch.float16


def mem_gb():
    rss = int(os.popen(f"ps -o rss= -p {os.getpid()}").read().strip() or 0) / 2 ** 20
    return rss + torch.mps.driver_allocated_memory() / 2 ** 30


def guard(where):
    m = mem_gb()
    if m > args.cap_gb:
        print(f"memory {m:.1f} GB above the cap {args.cap_gb} GB at {where}, stopping", flush=True)
        sys.exit(3)
    return m


def commit_levels():
    path = os.path.join(OUT, "commit.json")
    rc = dict(TEAM_RC)  # the team's levels where they exist, my own prompt-switching levels for the other pairs
    if os.path.exists(path):
        rc.update({k: v["r_commit"] for k, v in json.load(open(path)).items() if v.get("r_commit") and k not in TEAM_RC})
    return rc


from diffusers import DDIMScheduler, StableDiffusionPipeline

pipe = StableDiffusionPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-v1-5", torch_dtype=dtype,
                                               variant="fp16", safety_checker=None, requires_safety_checker=False)
sched = DDIMScheduler.from_config(pipe.scheduler.config)
sched.set_timesteps(args.steps)
timesteps = sched.timesteps.tolist()
abars = sched.alphas_cumprod.to(torch.float32)
R = [float(((1 - abars[t]) / abars[t]).sqrt()) for t in timesteps]
SWITCH_IDX = [i for i, r in enumerate(R) if 0.6 <= r <= 9][::2]  # at 25 steps: r 7.56, 5.13, ..., 0.67

prompts = sorted({""} | {q for nm in args.pairs for q in PAIRS[nm]})
with torch.no_grad():  # text encoder on the CPU in fp32, then dropped
    te = pipe.text_encoder.float()
    ids = pipe.tokenizer(prompts, padding="max_length", max_length=pipe.tokenizer.model_max_length, truncation=True,
                         return_tensors="pt").input_ids
    EMB = dict(zip(prompts, te(ids)[0].to(dev, dtype)))
unet, vae = pipe.unet, pipe.vae
del te, pipe
gc.collect()
unet, vae = unet.to(dev), vae.to(dev)
from diffusers.models.attention_processor import Attention
for m in unet.modules():  # fp16 sliced attention overflows to NaN on MPS; keep the scores in fp32
    if isinstance(m, Attention):
        m.upcast_attention = m.upcast_softmax = True
unet.set_attention_slice("auto")
abars = abars.to(dev)
print(f"loaded, {guard('load'):.1f} GB", flush=True)


def patch_sum(z, P):
    return F.avg_pool2d(z.sum(1, keepdim=True), P) * P * P


def gate(x, Da, Db, abar, code, rref):
    """The team's gates (SmoothOperator/archive/sd_patch_mixture/sd_patch_mixture.py) for one trajectory, in VE units."""
    xt, tau = x / abar.sqrt(), (1 - abar) / abar
    m, e = (Da + Db) / 2, (Da - Db) / 2
    ee = patch_sum(e * e, args.patch).clamp_min(1e-8)
    u = patch_sum((xt - m) * e, args.patch) / ee
    soft = torch.sigmoid(2 * u * ee / tau)
    if code == SOFT:
        lam = soft
    elif code == SPLT:
        lam = 0.5 * (1 + (u / (args.kappa * tau.sqrt() / rref).clamp_min(1e-6)).clamp(-1, 1))
    else:
        lam = torch.full_like(u, 0.5)
    return lam, soft, ee, tau


class Traj:
    def __init__(self, name, code, parent=None, start=0, rref=None):
        self.name, self.code, self.parent, self.start, self.rref = name, code, parent, start, rref
        self.x, self.lam, self.trace = None, None, None


def needs(tr, pa, pb):
    return [""] + ([pa] if tr.code != B else []) + ([pb] if tr.code != A else [])


@torch.no_grad()
def step(trs, i, t, pa, pb):
    abar = abars[t]
    chunks, cur, rows = [], [], 0
    for tr in trs:
        n = len(needs(tr, pa, pb))
        if cur and rows + n > args.max_rows:
            chunks.append(cur); cur, rows = [], 0
        cur.append(tr); rows += n
    if cur: chunks.append(cur)
    for ch in chunks:
        X = torch.cat([tr.x for tr in ch for _ in needs(tr, pa, pb)])
        E = torch.stack([EMB[s] for tr in ch for s in needs(tr, pa, pb)])
        eps = unet(X, t, encoder_hidden_states=E).sample.float()
        k = 0
        for tr in ch:
            nd = needs(tr, pa, pb); ep = dict(zip(nd, eps[k:k + len(nd)])); k += len(nd)
            eu = ep[""][None]
            ea = eu + args.cfg * (ep[pa][None] - eu) if pa in ep else None
            eb = eu + args.cfg * (ep[pb][None] - eu) if pb in ep else None
            xf = tr.x.float()
            if tr.code == A:
                em = ea
            elif tr.code == B:
                em = eb
            else:
                Da = (xf - (1 - abar).sqrt() * ea) / abar.sqrt()
                Db = (xf - (1 - abar).sqrt() * eb) / abar.sqrt()
                lam, soft, ee, tau = gate(xf, Da, Db, abar, tr.code, tr.rref)
                if tr.trace is not None:
                    tr.trace.append([R[i], float(((2 * soft - 1).abs() > 0.9).float().mean()),
                                     float((ee.sqrt() / tau.sqrt()).median()), float(soft.mean())])
                tr.lam = lam
                lamf = F.interpolate(lam, scale_factor=args.patch, mode="nearest")
                em = lamf * ea + (1 - lamf) * eb
            tr.x = sched.step(em.to(dtype), t, tr.x).prev_sample


def skip(nm, seed, d, where, secs):
    """fp16 on MPS can give non-finite latents, and once a process does, it tends to give them on every later seed. So the
    process exits with code 5 and run_sd_commit.sh starts a fresh one, which resumes. A seed that fails in two processes
    is marked and left out. sd_eval.py reads only seeds with done.json, so a left-out seed drops out."""
    first = os.path.join(d, "nonfinite_once.json")
    json.dump(dict(pair=nm, seed=seed, where=where, secs=secs), open(first if not os.path.exists(first) else
                                                                         os.path.join(d, "nonfinite.json"), "w"))
    print(f"{nm} s{seed}: non-finite latents at {where}, restarting the process", flush=True)
    sys.exit(5)


@torch.no_grad()
def run_seed(nm, seed, rc):
    pa, pb = PAIRS[nm]
    d = os.path.join(OUT, nm, args.mode + ("" if args.rref_scale == 1 else f"_rref{args.rref_scale:g}"), f"s{seed}")
    if os.path.exists(os.path.join(d, "done.json")):
        print(f"{nm} {args.mode} s{seed} kept", flush=True); return
    if os.path.exists(os.path.join(d, "nonfinite.json")):
        print(f"{nm} {args.mode} s{seed} non-finite in two processes, left out", flush=True); return
    os.makedirs(d, exist_ok=True)
    ref = os.path.join(OUT, nm, "switch", f"s{seed}")
    roots, branches = [], []
    if args.mode == "switch":
        roots = [Traj("A", A), Traj("B", B)]
        for k in SWITCH_IDX:
            branches += [Traj(f"AtoB_k{k}", B, "A", k), Traj(f"BtoA_k{k}", A, "B", k)]
    else:
        soft = Traj("soft", SOFT); soft.trace = []
        roots = [soft] + [Traj(c, CODE[c]) for c in ("A", "B") if not os.path.exists(os.path.join(ref, c + ".npy"))]
        for g in args.gates:
            for q in Q:
                k = next((i for i, r in enumerate(R) if r <= q * rc), None)
                if k is not None:
                    branches.append(Traj(f"{g}_q{q:g}", CODE[g], "soft", k, rref=args.rref_scale * rc))
    h = args.res // 8
    x0 = torch.randn(1, 4, h, h, generator=torch.Generator("cpu").manual_seed(seed)) * sched.init_noise_sigma
    for tr in roots:
        tr.x = x0.to(dev, dtype)
    byname = {tr.name: tr for tr in roots}
    t0 = time.time(); peak = 0.0
    for i, t in enumerate(timesteps):
        for br in branches:
            if br.start == i:
                br.x = byname[br.parent].x.clone()
        step(roots + [br for br in branches if br.x is not None], i, t, pa, pb)
        if i == 1 and not all(torch.isfinite(tr.x).all() for tr in roots):
            return skip(nm, seed, d, "step 1", time.time() - t0)
        peak = max(peak, guard(f"{nm} s{seed} step {i}"))
    cells = roots + branches
    bad = [tr.name for tr in cells if not torch.isfinite(tr.x).all()]
    if bad:
        return skip(nm, seed, d, f"the end, in {bad}", time.time() - t0)
    for tr in cells:
        np.save(os.path.join(d, tr.name + ".npy"), tr.x[0].float().cpu().numpy().astype(np.float16))
        if tr.lam is not None:
            np.save(os.path.join(d, tr.name + "_lam.npy"), tr.lam[0, 0].float().cpu().numpy())
        if not args.no_png:
            img = vae.decode(tr.x / vae.config.scaling_factor).sample[0].float().clamp(-1, 1)
            Image.fromarray(((img + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()).save(
                os.path.join(d, tr.name + ".png"))
    info = dict(pair=nm, prompts=[pa, pb], seed=seed, mode=args.mode, r_grid=R, steps=args.steps, cfg=args.cfg,
                kappa=args.kappa, rref_scale=args.rref_scale, r_commit=rc, secs=time.time() - t0, peak_gb=peak,
                cells={tr.name: dict(code=tr.code, parent=tr.parent, start=tr.start,
                                     r_switch=R[tr.start] if tr.parent else None, rref=tr.rref) for tr in cells})
    if args.mode == "onset":
        info["soft_trace"] = soft.trace  # [r, share of patches committed, median |e|/r, mean lambda]
    json.dump(info, open(os.path.join(d, "done.json"), "w"))
    torch.mps.empty_cache()
    print(f"{nm} {args.mode} s{seed}: {len(cells)} images, {info['secs']:.0f}s, peak {peak:.1f} GB", flush=True)


rcs = commit_levels()
pairs = [nm for nm in args.pairs if args.mode == "switch" or nm in rcs]
for nm in set(args.pairs) - set(pairs):
    print(f"{nm}: no commit level, run --mode switch and sd_eval.py commit first", flush=True)
for s in args.seeds:  # seeds outer, so a partial run covers every pair
    for nm in pairs:
        run_seed(nm, s, rcs.get(nm))
print("sd_onset ALL DONE", flush=True)
