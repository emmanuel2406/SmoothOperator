"""Per-patch two-class mixtures in Stable Diffusion via a gated score.

Idea: treat the class-conditional scores s_cat, s_dog as the two "modes" of a mixture
p = 1/2 p_cat + 1/2 p_dog.  The exact mixture score is
    s = lam * s_cat + (1 - lam) * s_dog,   lam = p_t(cat | x_t)   (posterior responsibility).
Chen's PL-ESF replaces the responsibility by a hard step; the smoothed PL-ESF replaces it by a
clipped linear ramp in the coordinate along the line joining the two denoised means.  We compute
lam *per latent patch*, so each patch can commit to cat, commit to dog, or land on the bridge.

Because s = -eps / sqrt(1 - abar), mixing scores is the same as mixing eps-predictions.

Gates (per patch p, in VE units x~ = x / sqrt(abar), tau = (1 - abar) / abar):
    m = (D_cat + D_dog)/2,  e = (D_cat - D_dog)/2,  u = <x~ - m, e> / ||e||^2     (u = +-1 at D_cat / D_dog)
    soft : lam = sigmoid(2 u ||e||^2 / tau)            two-Gaussian posterior (the "exact" GMM gate)
    hard : lam = 1[u > 0]                              PL-ESF (memorise one class per patch)
    spl  : lam = (1 + clip(u / (1 - delta), -1, 1))/2, delta = kappa * sqrt(tau) / ||e||   (S-PL ramp)
    avg  : lam = 1/2                                   prompt averaging, a fixed blend everywhere
Noise projected on the unit vector e/||e|| has std sqrt(tau), and u measures distance in units of the
half-gap ||e||, which gives the delta above.  Treat kappa as a knob; the paper uses 1.2 in 1D.  Before `onset` (a fraction of
the trajectory, 0 = never) the soft gate is used, after it the chosen gate: this is the proposal's t0 switch.

Every flag that describes a cell (--gate, --patch, --kappa, --onset, --seeds) takes a list, and the
script runs the full grid in one process: the model is loaded once and many trajectories (each with
its own gate / kappa / onset) share one batched UNet call per step.  Cells that differ only in a knob
the gate ignores are run once (soft ignores kappa and onset, hard and avg ignore kappa).

Usage (env: `source scripts/env.sh`, which keeps the HF cache off the home quota):
    python archive/sd_patch_mixture/sd_patch_mixture.py --gate spl --patch 8 --kappa 1.2 --onset 0.5 --seeds 0 1 2 3
    python archive/sd_patch_mixture/sd_patch_mixture.py --gate soft hard spl avg --kappa 0.5 1.2 2.0 \
        --onset 0.3 0.5 0.7 --seeds 0 1 2 3 4 5 6 7          # the 4 x 3 x 3 core sweep
Outputs PNGs, the final lam maps and summary.csv to sd_out/.
"""

import os

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Never fall back to ~/.cache (home quota): without HF_HOME, cache the weights inside the repo.
os.environ.setdefault("HF_HOME", os.path.join(_REPO, ".cache", "huggingface"))

import argparse
import csv
import itertools
import time

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, StableDiffusionPipeline
from PIL import Image

GATES = ["soft", "hard", "spl", "avg", "ramp", "A", "B", "splt"]  # A / B: prompt A or B alone (lam = 1 / 0)
# splt: time-dependent S-PL ramp, half-width w_t = kappa * r_t / r_ref (Chen: delta_t grows like sqrt(t))

p = argparse.ArgumentParser()
p.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
p.add_argument("--prompt_a", default="a photo of a cat")
p.add_argument("--prompt_b", default="a photo of a dog")
p.add_argument("--gate", choices=GATES, nargs="+", default=["spl"], help="A / B sample one prompt alone (reference)")
p.add_argument("--patch", type=int, nargs="+", default=[8], help="latent patch size (64 = whole image at 512px)")
p.add_argument("--kappa", type=float, nargs="+", default=[1.2])
p.add_argument("--r_ref", type=float, default=1.0,
               help="splt gate: noise level where the ramp half-width equals kappa (set to the measured r_commit)")
p.add_argument("--width", type=float, nargs="+", default=[1.0],
               help="ramp gate half-width in u units (0 = hard, inf = avg)")
p.add_argument("--onset", type=float, nargs="+", default=[0.5], help="fraction of steps run with the soft gate first")
p.add_argument("--onset_r", type=float, nargs="+", default=None,
               help="switch gates once r = sigma/alpha drops below this (list; overrides --onset; inf = from the start); "
                    "set it from the windows measured by sd_critical_windows.py")
p.add_argument("--steps", type=int, default=30)
p.add_argument("--cfg", type=float, default=7.5)
p.add_argument("--res", type=int, default=512)
p.add_argument("--seeds", type=int, nargs="+", default=[0])
p.add_argument("--batch", type=int, default=32, help="trajectories per UNet call (UNet batch = 3x this)")
p.add_argument("--vae_batch", type=int, default=8)
p.add_argument("--trace", action="store_true", help="save per-step gate statistics (<tag>_trace.npz)")
p.add_argument("--compile", action="store_true", help="torch.compile the UNet (fixed batch shape, compiles once)")
p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "sd_out"))
args = p.parse_args()
ONSET_R = args.onset_r is not None
if ONSET_R:  # cells carry the onset as a noise level r instead of a step fraction
    args.onset = args.onset_r

dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float16 if dev != "cpu" else torch.float32
if dev == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
try:  # fp16 weights halve the download (~2.5 GB)
    pipe = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=dtype, variant="fp16",
                                                   safety_checker=None, requires_safety_checker=False)
except (OSError, ValueError):
    pipe = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=dtype,
                                                   safety_checker=None, requires_safety_checker=False)
pipe = pipe.to(dev)
pipe.set_progress_bar_config(disable=True)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)  # eta = 0: deterministic PF-ODE solver
sched, unet, vae = pipe.scheduler, pipe.unet, pipe.vae
if dev == "cuda":
    unet.to(memory_format=torch.channels_last)
    vae.to(memory_format=torch.channels_last)
if args.compile:
    unet = torch.compile(unet, mode="max-autotune-no-cudagraphs", fullgraph=True)
sched.set_timesteps(args.steps)
timesteps = sched.timesteps.tolist()
abars = sched.alphas_cumprod.to(dev, torch.float32)
os.makedirs(args.out, exist_ok=True)


@torch.no_grad()
def embed(text):
    ids = pipe.tokenizer(text, padding="max_length", max_length=pipe.tokenizer.model_max_length,
                         truncation=True, return_tensors="pt").input_ids.to(dev)
    return pipe.text_encoder(ids)[0]


E3 = torch.cat([embed(""), embed(args.prompt_a), embed(args.prompt_b)])  # uncond, a, b
E = E3.repeat_interleave(args.batch, 0)  # matches torch.cat([x] * 3) for a batch of args.batch


def patch_sum(z, P):
    """Sum over channels and over P x P spatial patches -> (B, 1, H/P, W/P)."""
    return F.avg_pool2d(z.sum(1, keepdim=True), P) * P * P


def gate(x, Da, Db, abar, code, kappa, width, P):
    """Per-trajectory gate: code (B,) indexes GATES, kappa (B,) the S-PL knob, width (B,) the ramp half-width.

    Note u = (|eps_b|^2 - |eps_a|^2) / |eps_a - eps_b|^2 and delta = 2 kappa / |eps_a - eps_b| (per patch):
    both are independent of tau, so kappa sets a fixed ramp half-width 1 - delta <= 1.
    """
    xt = x / abar.sqrt()
    tau = (1 - abar) / abar
    m, e = (Da + Db) / 2, (Da - Db) / 2
    ee = patch_sum(e * e, P).clamp_min(1e-8)
    u = patch_sum((xt - m) * e, P) / ee
    lam_soft = torch.sigmoid(2 * u * ee / tau)
    lam_hard = (u > 0).to(x.dtype)
    # noise along the single direction e has std sqrt(tau); in units of the half-gap ||e||:
    delta = (kappa.view(-1, 1, 1, 1) * tau.sqrt() / ee.sqrt()).clamp(max=0.999)
    lam_spl = 0.5 * (1 + (u / (1 - delta)).clamp(-1, 1))
    # explicit ramp: half-width w in u units (w = 0 -> hard, w = inf -> avg)
    lam_ramp = 0.5 * (1 + (u / width.view(-1, 1, 1, 1).clamp_min(1e-6)).clamp(-1, 1))
    # time-dependent S-PL: wide (blending) at high noise, narrowing to a hard commit as r_t -> 0;
    # restores the sqrt(t) growth of Chen's delta_t that cancels out of `spl` in SD
    w_t = (kappa.view(-1, 1, 1, 1) * tau.sqrt() / args.r_ref).clamp_min(1e-6)
    lam_splt = 0.5 * (1 + (u / w_t).clamp(-1, 1))
    c = code.view(-1, 1, 1, 1)
    options = [lam_soft, lam_hard, lam_spl, 0.5, lam_ramp, 1.0, 0.0, lam_splt]  # indexed like GATES
    lam = torch.full_like(u, 0.5)
    for k, opt in enumerate(options):
        lam = torch.where(c == k, opt, lam)
    stats = {"u": u, "delta": delta, "gap": (ee / tau).sqrt()}  # gap = |e|/sqrt(tau) = |eps_a - eps_b|/2
    return F.interpolate(lam, scale_factor=P, mode="nearest"), lam, stats


def trace_row(lam, stats):
    """Per-trajectory summaries of one step (medians over patches)."""
    flat = lambda z: z.flatten(1)
    lam = flat(lam)
    return {
        "frac_A": (lam >= 0.95).float().mean(1), "frac_B": (lam <= 0.05).float().mean(1),
        "frac_bridge": ((lam > 0.05) & (lam < 0.95)).float().mean(1),
        "med_abs_u": flat(stats["u"]).abs().median(1).values,
        "med_delta": flat(stats["delta"]).median(1).values,
        "med_gap": flat(stats["gap"]).median(1).values,
    }


@torch.no_grad()
def run(cells, P):
    """Sample a batch of cells (gate, kappa, width, onset, seed) sharing patch size P; pads to args.batch."""
    n = len(cells)
    cells = cells + [cells[-1]] * (args.batch - n)
    h = args.res // 8
    x = torch.cat([torch.randn(1, 4, h, h, generator=torch.Generator("cpu").manual_seed(c[4])) for c in cells])
    x = (x * sched.init_noise_sigma).to(dev, dtype).contiguous(memory_format=torch.channels_last)
    gcode = torch.tensor([GATES.index(c[0]) for c in cells], device=dev)
    kappa = torch.tensor([c[1] for c in cells], device=dev, dtype=torch.float32)
    width = torch.tensor([c[2] for c in cells], device=dev, dtype=torch.float32)
    onset_step = torch.tensor([c[3] if ONSET_R else c[3] * args.steps for c in cells], device=dev)
    trace = []
    for i, t in enumerate(timesteps):
        eps = unet(torch.cat([x] * 3), t, encoder_hidden_states=E).sample
        eu, ea, eb = eps.float().chunk(3)
        ea = eu + args.cfg * (ea - eu)
        eb = eu + args.cfg * (eb - eu)
        abar = abars[t]
        xf = x.float()
        Da = (xf - (1 - abar).sqrt() * ea) / abar.sqrt()
        Db = (xf - (1 - abar).sqrt() * eb) / abar.sqrt()
        if ONSET_R:
            before = ((1 - abar) / abar).sqrt() > onset_step  # onset_step holds r thresholds here
        else:
            before = i < onset_step
        code = torch.where(before & (gcode < 5), 0, gcode)  # soft gate before onset (not for A / B)
        lam_full, lam, stats = gate(xf, Da, Db, abar, code, kappa, width, P)
        if args.trace:
            trace.append({k: v[:n].cpu().numpy() for k, v in trace_row(lam, stats).items()})
        e_mix = (lam_full * ea + (1 - lam_full) * eb).to(dtype)
        x = sched.step(e_mix, t, x).prev_sample
    x = x[:n] / vae.config.scaling_factor
    imgs = torch.cat([vae.decode(xb).sample for xb in x.split(args.vae_batch)])
    imgs = ((imgs.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    trace = {k: np.stack([r[k] for r in trace]) for k in trace[0]} if trace else None  # (steps, n)
    return imgs, lam[:n, 0].cpu().numpy(), trace


def canonical(g, k, w, o):
    """Drop knobs the gate ignores so equivalent cells run once."""
    if g in ("soft", "A", "B"):
        return g, 0.0, 0.0, 0.0
    if g in ("hard", "avg"):
        return g, 0.0, 0.0, o
    if g in ("spl", "splt"):
        return g, k, 0.0, o
    return g, 0.0, w, o


def make_tag(g, P, k, w, o, s):
    knob = f"w{w}" if g == "ramp" else f"k{k}"
    return f"{g}_P{P}_{knob}_{'onr' if ONSET_R else 'on'}{o}_s{s}"


if __name__ == "__main__":
    cells = sorted({(P,) + canonical(g, k, w, o) for P, g, k, w, o in
                    itertools.product(args.patch, args.gate, args.kappa, args.width, args.onset)})
    jobs = [(P, g, k, w, o, s) for (P, g, k, w, o) in cells for s in args.seeds]
    print(f"{len(cells)} cells x {len(args.seeds)} seeds = {len(jobs)} images, "
          f"batch {args.batch}, device {torch.cuda.get_device_name() if dev == 'cuda' else dev}", flush=True)

    summary_path = os.path.join(args.out, "summary.csv")
    fields = ["tag", "gate", "patch", "kappa", "width", "onset", "seed", "frac_A", "frac_B", "frac_bridge"]
    with open(summary_path, "w", newline="") as fh:
        csv.writer(fh).writerow(fields)

    t0, done = time.time(), 0
    for P, group in itertools.groupby(jobs, key=lambda j: j[0]):
        group = [j[1:] for j in group]
        for b in range(0, len(group), args.batch):
            chunk = group[b:b + args.batch]
            imgs, lams, trace = run(chunk, P)
            rows = []
            for idx, ((g, k, w, o, s), img, lam) in enumerate(zip(chunk, imgs, lams)):
                tag = make_tag(g, P, k, w, o, s)
                if trace is not None:
                    np.savez(os.path.join(args.out, tag + "_trace.npz"), **{a: v[:, idx] for a, v in trace.items()})
                Image.fromarray(img).save(os.path.join(args.out, tag + ".png"))
                np.save(os.path.join(args.out, tag + "_lam.npy"), lam)
                fa, fb = float((lam >= 0.95).mean()), float((lam <= 0.05).mean())
                fbr = float(((lam > 0.05) & (lam < 0.95)).mean())
                rows.append([tag, g, P, k, w, o, s, f"{fa:.4f}", f"{fb:.4f}", f"{fbr:.4f}"])
                print(f"{tag}: patches committed to A {fa:.2f}, to B {fb:.2f}, on the bridge {fbr:.2f}")
            with open(summary_path, "a", newline="") as fh:
                csv.writer(fh).writerows(rows)
            done += len(chunk)
            el = time.time() - t0
            print(f"[{done}/{len(jobs)}] {el:.0f}s elapsed, {el / done:.2f}s/image, "
                  f"ETA {el / done * (len(jobs) - done):.0f}s", flush=True)
