"""Gain-capped learned denoiser D~_theta (misc/exploratory_notes.md, Section 2). Data-free at sampling time.

The sampler only ever calls the trained denoiser D_theta(x, sigma) and its Jacobian-vector products; training images
are never touched here (they are used to fit theta and, outside the sampler, for evaluation).

Notation (VE time t = sigma^2, J = dD_theta/dx at the current x and t, J_sym = (J + J^T)/2):

    v, g        top eigenpair of J_sym by power iteration (JVP + VJP, never forming J), warm-started from the
                previous ODE call: v is the direction in which the denoiser pushes hardest, g = v^T J v its gain.
                In a gap between two learned modes v is the inter-mode direction; g > 1 means D_theta pushes the
                particle away from the gap midpoint (commitment), g <= 1 means it does not (nothing to tame).
    Delta       learned half-gap  Delta = sigma sqrt(g)  (two equal modes at m +- Delta v give g = Delta^2 / sigma^2
                at the midpoint). With delta_mode="onset" it is frozen per sample at the first capped call (t <= t0)
                where g > 1, which is what the retention result assumes. That is t = t0 itself whenever a gap already
                exists at the onset; for very early onsets (e.g. t0 = 80^2, where g ~ 0.1 and sigma sqrt(g) is the data
                scale, not a gap) it waits until a gap appears -- before that the cap would do nothing anyway.
                "running" re-estimates Delta at every call.
    target      w = Delta - kappa sigma,  g~ = Delta / w   (S-PL written as a gain; larger kappa -> larger g~ -> less
                smoothing; if w <= 0 the gap is not resolved at this noise level and D_theta is left unchanged)
    cap         if g > g~ > 1:  rho = (g~ - 1) / (g - 1)  in (0, 1), else rho = 1 (no change)
                D~ = D_theta - (1 - rho) v v^T (D_theta - x)
                i.e. only the v-component of the update D - x is scaled by rho, so the gain along v becomes
                1 + rho (g - 1) = g~. Directions orthogonal to v (within-mode detail) are untouched, and the gap
                midpoint m never has to be known.

Switching: for t > t0 the call returns D_theta unchanged; for t <= t0 it returns D~. With Delta frozen, the integrated
excess gain below t0 is finite (2 ln(Delta / w_t0)), so trajectories in the gap keep a finite amplification
g~(t0) instead of snapping to a mode.

Knobs: kappa, t0 (the two in the notes). Numerical, not modelling: n_power (power iterations per call, warm start)
and n_power_init (iterations on the first call, cold start). Modelling options from the notes: delta_mode, and
rank (cap the top r directions at once, the K > 2 extension; rank=1 is the single-gap cap described above).
kappa=None runs D_theta unchanged but still measures (v, g) -- used for diagnostics.

Cost per capped call: one forward with a VJP graph plus n_power x (JVP + VJP), about 4-5 forward passes for n_power=1.
Call model.requires_grad_(False) first: the transforms are w.r.t. x only, and a graph over the weights costs ~4x memory.
"""

import contextlib
import math

import torch

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except ImportError:  # older torch
    sdpa_kernel = None


def _math_attention(device):
    # forward-mode AD (JVP) is not implemented for the fused CUDA attention kernels
    if sdpa_kernel is not None and torch.device(device).type == "cuda":
        return sdpa_kernel(SDPBackend.MATH)
    return contextlib.nullcontext()


def _dot(a, b):
    return (a * b).flatten(1).sum(1)


def _unit(v):
    return v / v.flatten(1).norm(dim=1).clamp_min(1e-12).reshape(-1, *([1] * (v.ndim - 1)))


def _orth(V):
    """Orthonormalise the r directions of V [B, r, ...] per sample (QR); column order is kept."""
    q = torch.linalg.qr(V.flatten(2).transpose(1, 2))[0]  # [B, D, r]
    return q.transpose(1, 2).reshape(V.shape)


class GainCap:
    """D~(x, t): drop-in denoise_fn for model.sample_ode. One instance per batch of trajectories (it keeps per-sample
    state: the warm-started directions V and the frozen half-gaps Delta). Reset with .reset() for a new batch.

    rank=r caps the top r eigen-directions of J_sym at once (block power iteration + Rayleigh-Ritz). Each direction u_i
    gets its own gain g_i, half-gap Delta_i = sigma sqrt(g_i), target g~_i and rho_i, and
        D~ = D_theta - sum_i (1 - rho_i) u_i u_i^T (D_theta - x).
    Delta_i is frozen per rank index i (i-th largest gain) at the first capped call with g_i > 1 -- an approximation:
    if two directions swap order later, their frozen gaps swap with them. rank=1 is the single-direction cap above.
    Cost: the JVP/VJP run on r copies of the batch at once (r x memory, about r x the compute of rank 1)."""

    def __init__(self, denoise, t0, kappa=None, rank=1, n_power=1, n_power_init=8, delta_mode="onset", seed=0,
                 log=False):
        assert delta_mode in ("onset", "running")
        assert rank >= 1
        self.denoise, self.t0, self.kappa, self.rank = denoise, t0, kappa, rank
        self.n_power, self.n_power_init, self.delta_mode = n_power, n_power_init, delta_mode
        self.seed, self.log = seed, log
        self.reset()

    def reset(self):
        self.V = self.delta = None
        self.trace = []  # per capped call, if log: dict of per-sample tensors (cpu); [B] for rank 1, [B, r] otherwise

    def _eig(self, x, t):
        """D(x) [B, ...], top-r Ritz pairs of J_sym at x: U [B, r, ...] orthonormal, g [B, r] descending."""
        f = lambda xx: self.denoise(xx, t)
        B, r = x.shape[0], self.rank
        vshape = (B, r) + tuple(x.shape[1:])
        if self.V is None or self.V.shape != vshape:
            gen = torch.Generator().manual_seed(self.seed)
            self.V = _orth(torch.randn(vshape, generator=gen).to(x.device, x.dtype))
            iters = self.n_power_init
        else:
            iters = self.n_power
        V = self.V
        xr = x.unsqueeze(1).expand(vshape).reshape((B * r,) + tuple(x.shape[1:]))  # r copies, one per direction
        with torch.enable_grad(), _math_attention(x.device):
            dr, vjp_fn = torch.func.vjp(f, xr)
            for _ in range(max(iters, 1)):
                Vf = V.reshape(xr.shape)
                _, jv = torch.func.jvp(f, (xr,), (Vf,))
                S = (0.5 * (jv + vjp_fn(Vf)[0])).reshape(vshape)  # J_sym V
                V_prev, V = V, _orth(S)
        # Rayleigh-Ritz on the basis the last products were taken at: H = V^T J_sym V (r x r per sample)
        Vp, Sf = V_prev.flatten(2).detach(), S.flatten(2).detach()
        H = torch.einsum("bid,bjd->bij", Vp, Sf)
        g, Q = torch.linalg.eigh(0.5 * (H + H.transpose(1, 2)))
        g, Q = g.flip(-1), Q.flip(-1)                                           # descending gains
        U = torch.einsum("bjk,bjd->bkd", Q, Vp).reshape(vshape)                 # Ritz vectors
        self.V = _orth(torch.einsum("bjk,bjd->bkd", Q, Sf).reshape(vshape))     # warm start, top direction first
        d = dr.detach().reshape(vshape)[:, 0]
        return d, U, g

    @torch.no_grad()
    def __call__(self, x, t):
        if t > self.t0:
            return self.denoise(x, t)
        d, U, g = self._eig(x, t)  # g [B, r]
        sigma = math.sqrt(t)
        delta = sigma * g.clamp_min(0).sqrt()
        if self.delta_mode == "onset":  # freeze per sample and rank index at the first capped call that sees g > 1
            if self.delta is None or self.delta.shape != delta.shape:
                self.delta = torch.full_like(delta, float("nan"))
            self.delta = torch.where(self.delta.isnan() & (g > 1), delta, self.delta)
            delta = self.delta
        rho = torch.ones_like(g)
        if self.kappa is not None:
            w = (delta - self.kappa * sigma).nan_to_num(-1.0)  # no gap seen yet -> leave D_theta unchanged
            g_target = delta / w.clamp_min(1e-12)
            active = (w > 0) & (g > 1) & (g > g_target)
            rho = torch.where(active, ((g_target - 1) / (g - 1).clamp_min(1e-12)).clamp(0, 1), rho)
            coef = (1 - rho) * torch.einsum("bkd,bd->bk", U.flatten(2), (d - x).flatten(1))  # [B, r]
            d = d - (coef.reshape(coef.shape + (1,) * (x.ndim - 1)) * U).sum(1)
        if self.log:
            sq = (lambda z: z[:, 0]) if self.rank == 1 else (lambda z: z)
            self.trace.append({"sigma": sigma, "g": sq(g).cpu(), "rho": sq(rho).cpu(), "delta": sq(delta).cpu()})
        return d


def capped(denoise, kappa, t0, **kw):
    """Convenience: a fresh GainCap. Use one per sample_ode call (per batch)."""
    return GainCap(denoise, t0=t0, kappa=kappa, **kw)
