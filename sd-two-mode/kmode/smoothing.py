"""Score-smoothing experiment: unsmoothed trunk + branches with smoothing switched on at t_on.

Branches resume from the trunk's saved state (z, log-weights) at step i_on with the trunk's
own noise from i_on onward, so every smoothed sample is paired with its unsmoothed version.
Model-agnostic: used by the analytic GMM anchor and by the SD runs.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence

import torch

from kmode.sampler import SampleResult, mixture_sample, tempered

T_ON = [999, 900, 800, 700, 600, 500, 400, 300, 200, 100]
TAUS = [2.0, 8.0, 32.0, float("inf")]


def t_on_indices(ts: Sequence[int], t_ons: Sequence[int] = T_ON) -> list[int]:
    """First step index whose timestep is <= t_on (smoothing is on from there to the end)."""
    return [next(i for i, t in enumerate(ts) if t <= t_on) for t_on in t_ons]


class LazyNoise:
    """Per-step noises regenerated on demand from (seed, step): same values every time, O(1) memory.
    Supports noises[i] and noises[i:] (as mixture_sample / run_branch use them)."""

    def __init__(self, seed, shape, n, device="cpu", dtype=torch.float32, offset=0):
        self.seed, self.shape, self.n, self.device, self.dtype, self.offset = seed, tuple(shape), n, device, dtype, offset

    def __len__(self):
        return self.n - self.offset

    def __getitem__(self, i):
        if isinstance(i, slice):
            assert i.stop is None and (i.step in (None, 1))
            return LazyNoise(self.seed, self.shape, self.n, self.device, self.dtype, self.offset + (i.start or 0))
        g = torch.Generator(device=self.device).manual_seed(self.seed * 100_003 + self.offset + i + 1)
        return torch.randn(self.shape, generator=g, device=self.device, dtype=self.dtype)


def seed_stream(seed: int, shape: Sequence[int], n_steps: int, device="cpu", dtype=torch.float32, lazy=False):
    """z_T and the n_steps-1 ancestral noises, reproducible per seed (lazy: regenerated per step)."""
    if lazy:
        g = torch.Generator(device=device).manual_seed(seed * 100_003)
        zT = torch.randn(tuple(shape), generator=g, device=device, dtype=dtype)
        return zT, LazyNoise(seed, shape, n_steps - 1, device, dtype)
    gen = torch.Generator(device=device).manual_seed(seed)
    zT = torch.randn(tuple(shape), generator=gen, device=device, dtype=dtype)
    noises = [torch.randn(tuple(shape), generator=gen, device=device, dtype=dtype) for _ in range(n_steps - 1)]
    return zT, noises


def run_trunk(eps_fn, abar, ts, zT, noises, log_lambda, idx: Sequence[int], weights: str = "fn",
              log_weight_fn: Optional[Callable] = None) -> SampleResult:
    """Unsmoothed run; saves z and the Bayes log-weights at the t_on indices (for resuming)."""
    return mixture_sample(eps_fn, abar, ts, zT, log_lambda, weights=weights, log_weight_fn=log_weight_fn,
                          noises=noises, checkpoint_steps=set(idx), track_bayes=True)


def run_branch(eps_fn, abar, ts, trunk: SampleResult, noises, log_lambda, i_on: int, tau: float,
               weights: str = "fn", log_weight_fn: Optional[Callable] = None, device=None,
               checkpoint_steps: Optional[set] = None) -> SampleResult:
    """Resume the trunk at step i_on with smoothing temperature tau from there to t = 0.
    checkpoint_steps are relative to i_on (index k here is step i_on + k of the full run)."""
    z = trunk.checkpoints[i_on]
    device = device or z.device
    z = z.to(device=device, dtype=noises[0].dtype if len(noises) else z.dtype)
    init = trunk.checkpoint_log_g[i_on].to(device=device, dtype=z.dtype)   # Bayes state at i_on
    return mixture_sample(eps_fn, abar, ts[i_on:], z, log_lambda, weights=weights, log_weight_fn=log_weight_fn,
                          noises=noises[i_on:], init_log_weights=init, weight_transform=tempered(tau, log_lambda),
                          track_bayes=True, checkpoint_steps=checkpoint_steps)


def tau_from_spec(spec: str, abar: torch.Tensor):
    """'2', '8', 'inf' -> constant temperature; 'snrK' -> tau_t = max(1, K * SNR_t), SNR = abar/(1-abar).

    The SNR-scaled form keeps the soft mode boundary at a fixed width in data space, as in
    Chen's smoothed score (the exact posterior sharpens like SNR_t for point-like modes)."""
    if spec.startswith("snr"):
        k = float(spec[3:])
        a = abar.double().cpu()
        snr = (a / (1 - a)).tolist()
        return lambda t: max(1.0, k * snr[int(t)])
    return float(spec)


# ------------------------------------------------------------------ windowed smoothing, any number of modes
def cell_key(t_on: int, tau: str, t_off: int = 0) -> str:
    """Smoothing level tau applied at steps with t_on >= t > t_off (t_off = 0: kept on to the end)."""
    return f"{t_on}|{tau}|{t_off}"


def run_cells(eps_fn, abar, ts, zT, noises, log_lambda, taus: Sequence[str], windows: dict, late: dict,
              device=None, control: bool = False, fresh: Optional[tuple] = None) -> tuple[SampleResult, dict]:
    """Unsmoothed trunk plus every smoothing cell of one (mode set, seed), sharing z_T, noise and process.

    taus:    levels switched on at the first step and kept on.
    windows: {tau: [t_off, ...]} additionally switch that run back to the exact score at t_off. The release
             runs resume the always-on run's state, so the smoothed prefix is computed once.
    late:    {tau: [t_on, ...]} smoothing switched on later and kept on.
    fresh:   (t, other_noises): no smoothing, but the trunk continues from t with different noise (how much
             outputs change without any smoothing); stored as cell "fresh|1|t".
    control: also rerun the trunk as a tau = 1 branch (must be identical; measures numeric noise).
    """
    late_idx = {t: t_on_indices(ts, [t])[0] for v in late.values() for t in v}
    trunk = run_trunk(eps_fn, abar, ts, zT, noises, log_lambda,
                      {0, *late_idx.values(), *([t_on_indices(ts, [fresh[0]])[0]] if fresh else [])}, weights="bayes")
    T0 = ts[0]
    out = {}
    for tau_s in taus:
        off = {t: t_on_indices(ts, [t])[0] for t in windows.get(tau_s, [])}
        on = run_branch(eps_fn, abar, ts, trunk, noises, log_lambda, 0, tau_from_spec(tau_s, abar),
                        weights="bayes", device=device, checkpoint_steps=set(off.values()))
        out[cell_key(T0, tau_s)] = on
        for t_off, i in off.items():
            out[cell_key(T0, tau_s, t_off)] = run_branch(eps_fn, abar, ts, on, noises, log_lambda, i, 1.0,
                                                         weights="bayes", device=device)
    for tau_s, t_ons in late.items():
        for t in t_ons:
            out[cell_key(t, tau_s)] = run_branch(eps_fn, abar, ts, trunk, noises, log_lambda, late_idx[t],
                                                 tau_from_spec(tau_s, abar), weights="bayes", device=device)
    if fresh:
        out[f"fresh|1|{fresh[0]}"] = run_branch(eps_fn, abar, ts, trunk, fresh[1], log_lambda,
                                                t_on_indices(ts, [fresh[0]])[0], 1.0, weights="bayes", device=device)
    if control:
        out[cell_key(T0, "1")] = run_branch(eps_fn, abar, ts, trunk, noises, log_lambda, 0, 1.0,
                                            weights="bayes", device=device)
    return trunk, out
