"""Record full sampling trajectories of the gain-capped D_theta for FuzeViz (data-free sampling).

For noise seeds 0..n-1 (x_T = 80 z with z from torch.Generator().manual_seed(seed), the same starts as cap_sweep.py, so
particle i here is seed i in the cap_grid / cap_seeds figures), one Heun PF-ODE per (onset, cell):

    ref        D_theta unchanged
    cap_k<k>   D_theta for t > t0, GainCap(D_theta, kappa, t0) for t <= t0

Each trajectory is saved in FuzeViz's format to <run>/gaincap/traj/traj_r<r0>_<cell>.pt:
    {"latents": [S+1, N, 1, 32, 32] fp16 (x_t), "denoised": [S, N, 1, 32, 32] fp16 (the denoiser output actually used),
     "sigmas": [S+1], "meta": {...}}
Plot with cap_umap.py (FuzeViz projections; the training set enters only there, after sampling).

    python experiments/fmnist/cap_record.py --run experiments/sd_out/fmnist/s2c2 --n 64
"""

import argparse
import os

import torch

import store
from gaincap import GainCap
from model import SIGMA_MAX, sigma_schedule
from sample import load_run

p = argparse.ArgumentParser()
p.add_argument("--run", required=True)
p.add_argument("--n", type=int, default=64)
p.add_argument("--r0", type=float, nargs="+", default=[1.03, 3.05, 8.99])
p.add_argument("--kappa", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
p.add_argument("--steps", type=int, default=24, help="Heun steps from sigma = 80")
p.add_argument("--rank", type=int, default=1, help="cap the top-r Jacobian directions (gaincap.GainCap rank)")
p.add_argument("--n_power", type=int, default=1)
p.add_argument("--n_power_init", type=int, default=8)
p.add_argument("--out", default=None)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = p.parse_args()

dev = torch.device(a.device)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
out = a.out or os.path.join(a.run, "gaincap", "traj")
model, cfg = load_run(a.run, dev)
model.requires_grad_(False)  # JVP/VJP are w.r.t. x only; a weight graph would cost ~4x the memory
D = lambda x, t: model.denoiser(x, t)
Z = torch.cat([torch.randn((1, 1, 32, 32), generator=torch.Generator().manual_seed(s)) for s in range(a.n)])


@torch.no_grad()
def heun(fn, x, sig):
    """model.sample_ode's Heun loop, recording x_t and the denoiser output at every step."""
    lat, den = [x.cpu().half()], []
    for i in range(len(sig) - 1):
        s0, s1 = sig[i].item(), sig[i + 1].item()
        d = fn(x, s0 ** 2)
        den.append(d.cpu().half())
        d0 = (x - d) / s0
        x_next = x + (s1 - s0) * d0
        if s1 > 0:
            x_next = x + (s1 - s0) * 0.5 * (d0 + (x_next - fn(x_next, s1 ** 2)) / s1)
        x = x_next
        lat.append(x.cpu().half())
    return torch.stack(lat), torch.stack(den)


sig = sigma_schedule(a.steps)
for r0 in a.r0:
    for cell, kp in [("ref", None)] + [(f"cap_k{k:g}", k) for k in a.kappa]:
        fn = D if kp is None else GainCap(D, t0=r0 * r0, kappa=kp, rank=a.rank, n_power=a.n_power, n_power_init=a.n_power_init)
        lat, den = heun(fn, (Z * SIGMA_MAX).to(dev), sig)
        traj = {"latents": lat, "denoised": den, "sigmas": sig, "labels": None,
                "meta": {"run": a.run, "cell": cell, "kappa": kp, "rank": a.rank, "r0": r0, "t0": r0 * r0, "seeds": list(range(a.n)),
                         "steps": a.steps, "solver": "heun", "image": [1, 32, 32], "n": a.n,
                         "note": "latents at sigmas[0..S]; denoised (used by the sampler) at sigmas[0..S-1]; VE"}}
        store.save_torch(traj, out, f"traj_r{r0:g}_{cell}.pt")
        print(f"[cap_record] r0={r0:g} {cell}: saved", flush=True)
