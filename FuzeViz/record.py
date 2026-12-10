"""Sample N PF-ODE trajectories and save x_t and D(x_t) at every step to the Modal Volume.

Library:
    from FuzeViz import record, storage
    traj = record(denoise_fn, shape=(3, 64, 64), n=256)            # denoise_fn(x, t, label=None, cfg=1.0)
    storage.save(traj, "experiments/sd_out/.../fuzeviz/traj_x.pt")

CLI (SmoothOperator runs, via FuzeViz/smoothop.py):
    python -m FuzeViz.record --run experiments/sd_out/imagenet/ej_imagenet --n 256
    python -m FuzeViz.record --run experiments/sd_out/fmnist/s2c2 --n 512 --seed 1
    python -m FuzeViz.record --run ... --cfg 2.0 --conditional      # cond=label runs: balanced labels + guidance

Writes <run>/fuzeviz/traj_<tag>.pt (tag defaults to <solver><steps>_s<seed>_n<n>) on the Volume.
Chunk j of `batch` particles uses seed + j, so the samples equal SmoothOperator's sample.py for the same
(n, batch, seed, steps).
"""

import argparse
import os
import time

import torch

from .recorder import TrajectoryRecorder, concat_states, sample_ode_cb


@torch.no_grad()
def record(denoise_fn, shape, n, steps=18, seed=0, solver="heun", device="cpu", batch=256, label=None, cfg=1.0,
           keys=("latents", "denoised"), meta=None):
    """Trajectory dict for n particles of a VE / EDM denoiser.

    denoise_fn(x, t, label=None, cfg=1.0) -> D_t(x) at VE time t = sigma^2 (label / cfg only for conditional models).
    Returns {"latents": [S+1, N, *shape] fp16 (x_t at sigmas[0..S], the last frame is the sample),
             "denoised": [S, N, *shape] fp16 (D(x_t) at sigmas[0..S-1]), "sigmas": [S+1] float64,
             "labels": [N] or None, "meta": {...}}.
    Size: N * (2S + 1) * prod(shape) * 2 bytes (256 particles of 3x64x64 at 18 steps = 230 MB).
    """
    flags = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    states, sig = [], None
    try:
        for j, i in enumerate(range(0, n, batch)):
            m = min(batch, n - i)
            lab = None if label is None else label[i:i + m].to(device)
            rec = TrajectoryRecorder(keys=keys)
            D = lambda x, t: denoise_fn(x, t, lab, cfg)
            _, sig = sample_ode_cb(D, m, steps, seed + j, solver, shape=shape, device=device, callback=rec)
            states.append(rec.state())
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags
    st = concat_states(states)
    out = {k: st[k] for k in keys if k in st}
    out.update(sigmas=sig, labels=label, meta=dict(meta or {}, image=list(shape), n=n, steps=steps, solver=solver,
                                                   seed=seed, batch=batch, cfg=cfg, timesteps=st["timesteps"],
                                                   note="latents at sigmas[0..S]; denoised at sigmas[0..S-1]; "
                                                        "VE x_t = x_0 + sigma z"))
    return out


def default_tag(n, steps=18, seed=0, solver="heun", cfg=1.0, conditional=False):
    return f"{solver}{steps}_s{seed}_n{n}" + (f"_cfg{cfg:g}" if conditional or cfg != 1.0 else "")


def main(argv=None):
    from . import smoothop, storage
    p = argparse.ArgumentParser(prog="python -m FuzeViz.record", description=__doc__.split("\n")[0])
    p.add_argument("--run", required=True, help="experiments/sd_out/<fmnist|imagenet>/<run>")
    p.add_argument("--n", type=int, default=256, help="number of particles (trajectories)")
    p.add_argument("--steps", type=int, default=18)
    p.add_argument("--solver", choices=["heun", "euler"], default="heun")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch", type=int, default=256, help="particles per sampling chunk (chunk j uses seed + j)")
    p.add_argument("--cfg", type=float, default=1.0, help="guidance weight (cond=label runs only)")
    p.add_argument("--conditional", action="store_true", help="cond=label runs: balanced labels 0..k-1")
    p.add_argument("--keys", default="latents,denoised", help="what to store: latents (x_t) and/or denoised (D(x_t))")
    p.add_argument("--ckpt", default="ema.pt")
    p.add_argument("--tag", default=None)
    p.add_argument("--local", action="store_true", help="keep a plain local file instead of writing to the Volume")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)

    t0 = time.time()
    denoise_fn, cfg, shape = smoothop.load_model(a.run, a.device, a.ckpt)
    label = None
    if cfg["cond"] == "label" and (a.conditional or a.cfg != 1.0):
        label = torch.arange(a.n) % cfg["k"]
    tag = a.tag or default_tag(a.n, a.steps, a.seed, a.solver, a.cfg, label is not None)
    meta = {"run": os.path.basename(os.path.normpath(a.run)), "family": cfg["family"], "classes": cfg["classes"],
            "k": cfg["k"], "ckpt": a.ckpt, "tag": tag}
    keys = tuple(k.strip() for k in a.keys.split(",") if k.strip())
    traj = record(denoise_fn, shape, a.n, a.steps, a.seed, a.solver, a.device, a.batch, label, a.cfg, keys, meta)
    mb = sum(v.numel() * v.element_size() for v in traj.values() if torch.is_tensor(v)) / 2 ** 20
    print(f"[fuzeviz] {a.n} trajectories x {a.steps} {a.solver} steps of {shape} in {time.time() - t0:.1f}s, {mb:.0f} MB",
          flush=True)
    storage.save(traj, smoothop.traj_path(a.run, tag), local=a.local)


if __name__ == "__main__":
    main()
