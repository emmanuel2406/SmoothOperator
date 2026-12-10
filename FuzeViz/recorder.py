"""Record sampling trajectories through a diffusers-style `callback_on_step_end`.

`TrajectoryRecorder` has the signature diffusers pipelines expect for `callback_on_step_end`
(https://github.com/huggingface/diffusers, `DiffusionPipeline.__call__`):

    callback(pipe, step_index, timestep, callback_kwargs) -> callback_kwargs

so the same object records a diffusers pipeline (e.g. Stable Diffusion) and the EDM / Heun sampler below:

    # diffusers pipeline (records whatever tensors you ask the pipeline to hand over)
    rec = TrajectoryRecorder(keys=("latents",), keep=16)
    pipe(prompt, latents=x_T, callback_on_step_end=rec, callback_on_step_end_tensor_inputs=["latents"])
    rec.record_initial(x_T, pipe.scheduler.timesteps[0])   # optional: diffusers never calls back before step 0

    # any VE / EDM denoiser D(x, t) with t = sigma^2 (e.g. SmoothOperator's experiments/fmnist + imagenet runs)
    rec = TrajectoryRecorder(keys=("latents", "denoised"))
    x = sample_ode_cb(lambda x, t: model.denoiser(x, t), n=64, steps=18, seed=0, shape=(3, 64, 64), callback=rec)
    traj = rec.state()       # {"latents": [S+1, N, C, H, W] fp16, "denoised": [S, N, C, H, W] fp16, ...}

Frames are copied to CPU in fp16 straight away, so recording costs no GPU memory beyond the batch itself.
The callback returns `callback_kwargs` unchanged, so it never alters the samples.
"""

import torch

from . import defaults as DF


def edm_sigmas(steps, sigma_min=DF.SIGMA_MIN, sigma_max=DF.SIGMA_MAX, rho=DF.RHO):
    """EDM (Karras et al. 2022) schedule: `steps` noise levels from sigma_max down to sigma_min, then 0 appended.
    float64; identical to experiments/fmnist/model.py::sigma_schedule."""
    i = torch.arange(steps, dtype=torch.float64)
    s = (sigma_max ** (1 / rho) + i / max(steps - 1, 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    return torch.cat([s, torch.zeros(1, dtype=torch.float64)])


class TrajectoryRecorder:
    """Collects `callback_kwargs[key]` at the end of every (or every `every`-th) sampler step.

    keys:  tensors to record from callback_kwargs (diffusers: whatever is in callback_on_step_end_tensor_inputs).
    keep:  None = every batch element; int n = the first n; or a list / tensor of batch indices.
    every: record every `every`-th step; the last step is always kept when the pipeline exposes `num_timesteps`.
    dtype: storage dtype on CPU (fp16 halves the size; trajectories are for plotting, not for resuming).
    """

    def __init__(self, keys=("latents",), keep=None, every=1, dtype=torch.float16):
        self.keys, self.keep, self.every, self.dtype = tuple(keys), keep, max(int(every), 1), dtype
        self.frames = {k: [] for k in self.keys}
        self.steps = {k: [] for k in self.keys}
        self.times = {k: [] for k in self.keys}

    def _take(self, v):
        v = v.detach()
        if self.keep is not None:
            idx = torch.arange(min(self.keep, v.shape[0])) if isinstance(self.keep, int) else torch.as_tensor(self.keep)
            v = v[idx.to(v.device)]
        return v.to("cpu", self.dtype, copy=True)

    def _add(self, key, value, step, t):
        self.frames[key].append(self._take(value))
        self.steps[key].append(int(step))
        self.times[key].append(float(t))

    def record_initial(self, latents, timestep, key="latents"):
        """The state before the first step (step index -1). diffusers only calls back at step *ends*."""
        if key in self.frames:
            self._add(key, latents, -1, timestep)

    def __call__(self, pipe, step_index, timestep, callback_kwargs):
        n = getattr(pipe, "num_timesteps", None) if pipe is not None else None
        last = n is not None and step_index == n - 1
        if step_index % self.every == 0 or last:
            for k in self.keys:
                v = callback_kwargs.get(k)
                if torch.is_tensor(v):
                    self._add(k, v, step_index, timestep)
        return callback_kwargs

    def state(self):
        """{key: [T, N, ...]} plus per-key step indices and timesteps (diffusers timestep, or sigma for the ODE)."""
        out = {k: torch.stack(v) for k, v in self.frames.items() if v}
        out["steps"] = {k: self.steps[k] for k in out}
        out["timesteps"] = {k: self.times[k] for k in out if k in self.times}
        return out


def concat_states(states):
    """Join the states of several recorders (one per sampling chunk) along the particle axis."""
    out = {}
    for k in states[0]:
        if torch.is_tensor(states[0][k]):
            out[k] = torch.cat([s[k] for s in states], dim=1)
        else:
            out[k] = states[0][k]
    return out


@torch.no_grad()
def sample_ode_cb(denoise_fn, n, steps=18, seed=0, solver="heun", shape=(1, 32, 32), device="cpu",
                  callback=None, sigmas=None, x_init=None):
    """Deterministic EDM / VE probability-flow ODE sampler (Euler or Heun) with a diffusers-style callback.

    denoise_fn(x, t) -> D_t(x), the x0-prediction at VE time t = sigma^2. Initial noise comes from a CPU generator
    seeded with `seed`, so it is identical on any device; with the default schedule the samples are bit-identical to
    SmoothOperator's experiments/fmnist/model.py::sample_ode.

    After step i (sigma_i -> sigma_{i+1}) the callback gets
        callback(None, i, sigma_{i+1}, {"latents": x_{i+1}, "denoised": D(x_i; sigma_i)})
    i.e. "denoised" is the network's x0-prediction at the *start* of the step, so over a run
        latents  frames sit at sigma_0 .. sigma_S   (S + 1 frames, incl. the initial noise via record_initial)
        denoised frames sit at sigma_0 .. sigma_{S-1} (S frames; at sigma_S = 0 the denoised state is x_S itself).
    Like diffusers, a callback may return modified "latents"; they replace x for the next step.
    """
    sig = edm_sigmas(steps) if sigmas is None else torch.as_tensor(sigmas, dtype=torch.float64)
    if x_init is None:
        g = torch.Generator().manual_seed(seed)
        x = (torch.randn((n, *shape), generator=g, dtype=torch.float64) * sig[0]).float().to(device)
    else:
        x = x_init.to(device)
    if callback is not None and hasattr(callback, "record_initial"):
        callback.record_initial(x, sig[0].item())
    for i in range(len(sig) - 1):
        s0, s1 = sig[i].item(), sig[i + 1].item()
        den = denoise_fn(x, s0 ** 2)
        d0 = (x - den) / s0
        x_next = x + (s1 - s0) * d0
        if solver == "heun" and s1 > 0:
            d1 = (x_next - denoise_fn(x_next, s1 ** 2)) / s1
            x_next = x + (s1 - s0) * 0.5 * (d0 + d1)
        x = x_next
        if callback is not None:
            x = callback(None, i, s1, {"latents": x, "denoised": den}).get("latents", x)
    return x, sig
