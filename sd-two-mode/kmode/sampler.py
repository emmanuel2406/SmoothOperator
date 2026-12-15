"""Posterior-weighted mixture sampler (Algorithm 1 of the paper), model-agnostic.

`eps_fn(z, t)` returns per-component noise predictions of shape [B, J, *S] for a
batch z of shape [B, *S] at integer timestep t. The same code drives the analytic
Gaussian-mixture experiments (CPU, float64) and Stable Diffusion (GPU).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import math

import numpy as np
import torch

EpsFn = Callable[[torch.Tensor, int], torch.Tensor]
LogWeightFn = Callable[[torch.Tensor, int], torch.Tensor]


def sd_alphas_cumprod(T: int = 1000, beta_start: float = 0.00085, beta_end: float = 0.012,
                      dtype=torch.float64) -> torch.Tensor:
    """SD 1.x `scaled_linear` schedule: betas = linspace(sqrt(b0), sqrt(b1), T)^2."""
    betas = torch.linspace(beta_start ** 0.5, beta_end ** 0.5, T, dtype=dtype) ** 2
    return torch.cumprod(1.0 - betas, dim=0)


def trailing_timesteps(num_steps: int, T: int = 1000) -> list[int]:
    """Diffusers' `timestep_spacing="trailing"`: 999, ..., (descending), N entries."""
    ts = np.round(np.arange(T, 0, -T / num_steps)).astype(np.int64) - 1
    return [int(t) for t in ts]


def _bsum(x: torch.Tensor, start: int) -> torch.Tensor:
    return x.flatten(start).sum(-1)


@dataclass
class SampleResult:
    z0: torch.Tensor                      # [B, *S] final latents
    traces: torch.Tensor                  # [N, B, J] weights used at each step
    timesteps: list[int]
    checkpoints: dict = field(default_factory=dict)   # step index -> z_t (cpu), if requested
    log_traces: Optional[torch.Tensor] = None          # [N, B, J] raw log-weights (before weight_transform)
    post_log_traces: Optional[torch.Tensor] = None     # [N, B, J] Bayes-tracked log posterior (bayes / track_bayes)
    checkpoint_log_g: dict = field(default_factory=dict)  # step index -> Bayes log-weights (full precision)
    checkpoint_x0: dict = field(default_factory=dict)     # step index -> x0-hat = (z_t - sbar eps_A)/sqrt(abar)


def tempered(tau, log_lambda: torch.Tensor) -> Callable[..., torch.Tensor]:
    """Mode-boundary score smoothing: w = softmax((log g - log lambda)/tau + log lambda).

    tau = 1 is the identity, tau = inf gives the fixed prior lambda (full mode blending).
    It divides the non-smooth part sum_j eps_j grad(g_j)^T of the mixture score's Jacobian by tau.
    tau may be a float or a callable t -> tau_t (noise-level-dependent smoothing).
    """
    def f(lw: torch.Tensor, t: Optional[int] = None) -> torch.Tensor:
        ll = log_lambda.to(device=lw.device, dtype=lw.dtype).expand_as(lw)
        ll = ll - ll.logsumexp(dim=1, keepdim=True)
        tt = tau(t) if callable(tau) else tau
        if tt == 1.0:
            return lw                          # exact identity (no roundoff: keeps branches paired)
        if math.isinf(tt):
            return ll.clone()
        x = (lw - ll) / tt + ll
        return x - x.logsumexp(dim=1, keepdim=True)
    return f


@torch.no_grad()
def mixture_sample(
    eps_fn: EpsFn,
    abar: torch.Tensor,
    timesteps: list[int],
    z: torch.Tensor,
    log_lambda: torch.Tensor,
    generator: Optional[torch.Generator] = None,
    weights: str = "bayes",
    log_weight_fn: Optional[LogWeightFn] = None,
    init_log_weights: Optional[torch.Tensor] = None,
    checkpoint_steps: Optional[set[int]] = None,
    noises: Optional[list[torch.Tensor]] = None,
    weight_transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
    track_bayes: bool = False,
) -> SampleResult:
    """DDPM ancestral sampling (fixed-small variance) with eps_A = sum_j w_j eps_j.

    weights:
      "bayes"  - Algorithm 1: w = softmax(l), l updated by the transition likelihood
                 (Proposition 3), initialised at log_lambda or `init_log_weights`.
      "fn"     - w = softmax(log_weight_fn(z_t, t)) (exact or classifier posterior).
      "fixed"  - w = lambda at every step (fixed-weight averaging, Remark 4a).
    z: initial z_T [B, *S] (float32 or float64; arithmetic stays in z.dtype).
    noises: optional list of N-1 pre-drawn standard normals (shared-noise tests);
            otherwise drawn from `generator`.
    weight_transform: optional map log w -> log w' applied to the weights the drift uses
            (score smoothing). The Bayes posterior keeps tracking the unsmoothed model.
    track_bayes: in "fn"/"fixed" mode, also run the Bayes recursion (Prop. 3) as a diagnostic,
            initialised at `init_log_weights` or log_lambda.
    Branching: pass timesteps[i:], noises[i:], z_i and the saved log-weights to resume a run.
    """
    dtype, device = z.dtype, z.device
    abar = abar.to(device=device, dtype=dtype)
    B = z.shape[0]
    J = log_lambda.shape[-1]
    log_g = log_lambda.to(device=device, dtype=dtype).expand(B, J).clone()
    if init_log_weights is not None:
        log_g = init_log_weights.to(device=device, dtype=dtype).clone()
    log_g = log_g - log_g.logsumexp(dim=1, keepdim=True)

    do_bayes = weights == "bayes" or track_bayes
    traces, log_traces, post_traces, ckpts, ckpt_lg, ckpt_x0 = [], [], [], {}, {}, {}
    N = len(timesteps)
    one = torch.ones((), device=device, dtype=dtype)
    for i, t in enumerate(timesteps):
        a_t = abar[t]
        a_prev = abar[timesteps[i + 1]] if i + 1 < N else one
        alpha = a_t / a_prev
        beta = 1 - alpha
        var = beta * (1 - a_prev) / (1 - a_t)
        sbar = (1 - a_t).sqrt()

        if checkpoint_steps is not None and i in checkpoint_steps:
            ckpts[i] = z.detach().cpu()
            ckpt_lg[i] = log_g.detach().cpu()

        eps = eps_fn(z, t).to(dtype)                       # [B, J, *S]
        if weights == "bayes":
            lw = log_g
        elif weights == "fn":
            lw = log_weight_fn(z, t).to(dtype)
            lw = lw - lw.logsumexp(dim=1, keepdim=True)
        elif weights == "fixed":
            lw = log_lambda.to(device=device, dtype=dtype).expand(B, J)
            lw = lw - lw.logsumexp(dim=1, keepdim=True)
        else:
            raise ValueError(weights)
        log_traces.append(lw.detach().float().cpu())
        if do_bayes:
            post_traces.append(log_g.detach().float().cpu())
        if weight_transform is not None:
            lw = weight_transform(lw, t)
        g = lw.exp()
        traces.append(g.detach().float().cpu())

        shape = (B, J) + (1,) * (z.dim() - 1)
        eps_A = (g.view(shape) * eps).sum(dim=1)
        mu_A = (z - beta / sbar * eps_A) / alpha.sqrt()
        if checkpoint_steps is not None and i in checkpoint_steps:      # read-only: no effect on sampling
            ckpt_x0[i] = ((z - sbar * eps_A) / a_t.sqrt()).detach().cpu()
        if i + 1 == N:
            z = mu_A                                        # var = 0 at the last step
            break
        xi = noises[i] if noises is not None else torch.randn(
            z.shape, generator=generator, device=device, dtype=dtype)
        z_next = mu_A + var.sqrt() * xi.to(dtype)

        if do_bayes:
            # log N(z'; mu_j, vI) up to a j-independent constant, relative to mu_A:
            #   -|z'-mu_j|^2/2v = -|d|^2/2v + (<d, D_j> - |D_j|^2/2)/v,  d = z'-mu_A, D_j = mu_j-mu_A
            D = -(beta / (sbar * alpha.sqrt())) * (eps - eps_A[:, None])
            d = (z_next - mu_A)[:, None]
            log_g = log_g + (_bsum(d * D, 2) - 0.5 * _bsum(D * D, 2)) / var
            log_g = log_g - log_g.logsumexp(dim=1, keepdim=True)
        z = z_next

    return SampleResult(z0=z, traces=torch.stack(traces), timesteps=list(timesteps),
                        checkpoints=ckpts, log_traces=torch.stack(log_traces), checkpoint_log_g=ckpt_lg,
                        checkpoint_x0=ckpt_x0,
                        post_log_traces=torch.stack(post_traces) if post_traces else None)


@torch.no_grad()
def ddim_sample(eps_fn: Callable[[torch.Tensor, int], torch.Tensor], abar: torch.Tensor,
                timesteps: list[int], z: torch.Tensor) -> torch.Tensor:
    """Deterministic DDIM (eta = 0) with a single predictor eps_fn(z, t) -> [B, *S]."""
    abar = abar.to(device=z.device, dtype=z.dtype)
    one = torch.ones((), device=z.device, dtype=z.dtype)
    for i, t in enumerate(timesteps):
        a_t = abar[t]
        a_s = abar[timesteps[i + 1]] if i + 1 < len(timesteps) else one
        eps = eps_fn(z, t).to(z.dtype)
        x0 = (z - (1 - a_t).sqrt() * eps) / a_t.sqrt()
        z = a_s.sqrt() * x0 + (1 - a_s).sqrt() * eps
    return z


@torch.no_grad()
def single_sample(eps_fn: EpsFn, abar: torch.Tensor, timesteps: list[int], z: torch.Tensor,
                  generator: Optional[torch.Generator] = None,
                  noises: Optional[list[torch.Tensor]] = None) -> torch.Tensor:
    """Plain DDPM ancestral sampling with a single predictor eps_fn(z, t) -> [B, *S].

    Uses exactly the same arithmetic and noise consumption as `mixture_sample`, so
    with shared (z_T, noise) the two are pathwise comparable (E4).
    """
    def wrapped(zz, tt):
        return eps_fn(zz, tt)[:, None]
    lam = torch.zeros(1, dtype=z.dtype, device=z.device)
    return mixture_sample(wrapped, abar, timesteps, z, lam, generator=generator,
                          weights="fixed", noises=noises).z0
