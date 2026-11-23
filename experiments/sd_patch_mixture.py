"""Per-patch two-class mixtures in Stable Diffusion via a gated score (UNTESTED DRAFT).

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

Usage (after `pip install torch diffusers transformers accelerate`):
    python experiments/sd_patch_mixture.py --gate spl --patch 8 --kappa 1.2 --onset 0.5 --seeds 0 1 2 3
Outputs PNGs plus the final lam map to experiments/sd_out/.
"""

import argparse
import os

import torch
import torch.nn.functional as F
from diffusers import DDIMScheduler, StableDiffusionPipeline

p = argparse.ArgumentParser()
p.add_argument("--model", default="stable-diffusion-v1-5/stable-diffusion-v1-5")
p.add_argument("--prompt_a", default="a photo of a cat")
p.add_argument("--prompt_b", default="a photo of a dog")
p.add_argument("--gate", choices=["soft", "hard", "spl", "avg"], default="spl")
p.add_argument("--patch", type=int, default=8, help="latent patch size (64 = whole image at 512px)")
p.add_argument("--kappa", type=float, default=1.2)
p.add_argument("--onset", type=float, default=0.5, help="fraction of steps run with the soft gate first")
p.add_argument("--onset_r", type=float, default=None,
               help="switch gates once r = sigma/alpha drops below this (overrides --onset); "
                    "set it from the windows measured by sd_critical_windows.py")
p.add_argument("--steps", type=int, default=30)
p.add_argument("--cfg", type=float, default=7.5)
p.add_argument("--res", type=int, default=512)
p.add_argument("--seeds", type=int, nargs="+", default=[0])
p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "sd_out"))
args = p.parse_args()

dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
dtype = torch.float16 if dev != "cpu" else torch.float32
try:  # fp16 weights halve the download (~2.5 GB)
    pipe = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=dtype, variant="fp16", safety_checker=None)
except (OSError, ValueError):
    pipe = StableDiffusionPipeline.from_pretrained(args.model, torch_dtype=dtype, safety_checker=None)
pipe = pipe.to(dev)
pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)  # eta = 0: deterministic PF-ODE solver
sched, unet, vae = pipe.scheduler, pipe.unet, pipe.vae
os.makedirs(args.out, exist_ok=True)


@torch.no_grad()
def embed(text):
    ids = pipe.tokenizer(text, padding="max_length", max_length=pipe.tokenizer.model_max_length,
                         truncation=True, return_tensors="pt").input_ids.to(dev)
    return pipe.text_encoder(ids)[0]


E = torch.cat([embed(""), embed(args.prompt_a), embed(args.prompt_b)])  # uncond, a, b


def patch_sum(z, P):
    """Sum over channels and over P x P spatial patches -> (B, 1, H/P, W/P)."""
    return F.avg_pool2d(z.sum(1, keepdim=True), P) * P * P


def gate(x, Da, Db, abar, use):
    xt = x / abar.sqrt()
    tau = (1 - abar) / abar
    m, e = (Da + Db) / 2, (Da - Db) / 2
    P = args.patch
    ee = patch_sum(e * e, P).clamp_min(1e-8)
    u = patch_sum((xt - m) * e, P) / ee
    if use == "soft":
        lam = torch.sigmoid(2 * u * ee / tau)
    elif use == "hard":
        lam = (u > 0).to(x.dtype)
    elif use == "spl":
        # noise along the single direction e has std sqrt(tau); in units of the half-gap ||e||:
        delta = (args.kappa * tau.sqrt() / ee.sqrt()).clamp(max=0.999)
        lam = 0.5 * (1 + (u / (1 - delta)).clamp(-1, 1))
    else:
        lam = torch.full_like(u, 0.5)
    return F.interpolate(lam, scale_factor=P, mode="nearest"), lam


@torch.no_grad()
def run(seed):
    g = torch.Generator("cpu").manual_seed(seed)
    h = args.res // 8
    x = torch.randn(1, 4, h, h, generator=g).to(dev, dtype) * sched.init_noise_sigma
    sched.set_timesteps(args.steps)
    for i, t in enumerate(sched.timesteps):
        eps = unet(torch.cat([x] * 3), t, encoder_hidden_states=E).sample
        eu, ea, eb = eps.chunk(3)
        ea = eu + args.cfg * (ea - eu)
        eb = eu + args.cfg * (eb - eu)
        abar = sched.alphas_cumprod[t].to(dev, torch.float32)
        Da = (x.float() - (1 - abar).sqrt() * ea.float()) / abar.sqrt()
        Db = (x.float() - (1 - abar).sqrt() * eb.float()) / abar.sqrt()
        r_t = float(((1 - abar) / abar).sqrt())
        before_onset = r_t > args.onset_r if args.onset_r is not None else i < args.onset * args.steps
        use = "soft" if before_onset else args.gate
        lam_full, lam = gate(x.float(), Da, Db, abar, use)
        e_mix = (lam_full * ea.float() + (1 - lam_full) * eb.float()).to(dtype)
        x = sched.step(e_mix, t, x).prev_sample
    img = vae.decode(x / vae.config.scaling_factor).sample
    img = ((img.float().clamp(-1, 1) + 1) * 127.5).round().byte()[0].permute(1, 2, 0).cpu().numpy()
    return img, lam[0, 0].cpu().numpy()


if __name__ == "__main__":
    from PIL import Image
    import numpy as np

    for s in args.seeds:
        img, lam = run(s)
        tag = f"{args.gate}_P{args.patch}_k{args.kappa}_on{args.onset}_s{s}"
        Image.fromarray(img).save(os.path.join(args.out, tag + ".png"))
        np.save(os.path.join(args.out, tag + "_lam.npy"), lam)
        frac_bridge = float(((lam > 0.05) & (lam < 0.95)).mean())
        print(f"{tag}: patches committed to A {float((lam >= 0.95).mean()):.2f}, "
              f"to B {float((lam <= 0.05).mean()):.2f}, on the bridge {frac_bridge:.2f}")
