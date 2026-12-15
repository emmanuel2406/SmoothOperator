import torch
from diffusers import StableDiffusionPipeline, DDIMScheduler

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL = "stable-diffusion-v1-5/stable-diffusion-v1-5"


def load(steps):
    pipe = StableDiffusionPipeline.from_pretrained(MODEL, torch_dtype=torch.float16, variant="fp16",
                                                   safety_checker=None, requires_safety_checker=False)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    pipe = pipe.to(DEV)
    # NOTE: attention slicing gives NaNs in fp16 on MPS (torch 2.12); default SDPA attention is used instead
    pipe.vae.enable_slicing(); pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)
    pipe.scheduler.set_timesteps(steps, device=DEV)
    return pipe


@torch.no_grad()
def embed(pipe, prompts):
    tok = pipe.tokenizer(prompts, padding="max_length", max_length=pipe.tokenizer.model_max_length,
                         truncation=True, return_tensors="pt")
    return pipe.text_encoder(tok.input_ids.to(DEV))[0]


def r_of(pipe, t):
    ab = pipe.scheduler.alphas_cumprod[int(t)]
    return float(((1 - ab) / ab).sqrt())


@torch.no_grad()
def eps_cfg(pipe, x, t, cond, uncond, g=7.5):
    n = x.shape[0]
    e = pipe.unet(torch.cat([x, x]), t, encoder_hidden_states=torch.cat([uncond.expand(n, -1, -1), cond.expand(n, -1, -1)])).sample
    eu, ec = e.chunk(2)
    return eu + g * (ec - eu)


@torch.no_grad()
def decode(pipe, lat):
    if torch.isnan(lat).any():
        raise RuntimeError("NaN latents - aborting instead of saving a black image")
    img = pipe.vae.decode(lat / pipe.vae.config.scaling_factor).sample
    return ((img.float().clamp(-1, 1) + 1) / 2).cpu()


def init_latents(seeds):
    return torch.cat([torch.randn(1, 4, 64, 64, generator=torch.Generator().manual_seed(s)) for s in seeds]).to(DEV, torch.float16)
