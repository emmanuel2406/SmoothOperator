"""SD 1.5 time-dependent S-PL gate between two prompts (slides 24-25). Our reconstruction:
per 8x8 latent patch, locate the current (rescaled) latent on the segment between the two prompts'
clean-image predictions D_A, D_B:  u = <x/sqrt(abar) - m, d> / |d|^2, m = (D_A+D_B)/2, d = D_B - D_A.
Gate weight on B:  hard (kappa=0) 1[u>0];  S-PL  clip(0.5 + u/(2 w), 0, 1)  with half-width
w(t) = kappa * r_t / r_ref;  kappa=inf -> 0.5 (plain averaging).  eps = (1-lam) eps_A + lam eps_B.
'bridge patches' = fraction of patches with 0 < lam < 1 at the last step. Onset inf, seed 1.
"""
import math, time, json, torch
import torch.nn.functional as F
from PIL import Image


def save_image(t, path, nrow, padding=4):
    t = (t.clamp(0, 1) * 255).byte().permute(0, 2, 3, 1).numpy()
    n, h, w, _ = t.shape; rows = (n + nrow - 1) // nrow
    canvas = Image.new("RGB", (nrow * (w + padding) + padding, rows * (h + padding) + padding), "white")
    for i, im in enumerate(t):
        canvas.paste(Image.fromarray(im), (padding + (i % nrow) * (w + padding), padding + (i // nrow) * (h + padding)))
    canvas.save(path)
from sd_common import *

STEPS, P, R_REF, SEED = 20, 8, 1.0, 1
ROWS = [("a photo of a labrador retriever", "a photo of a poodle"),
        ("a photo of a cat", "a photo of a dog"),
        ("a dragon flying in blue sky", "a donkey flying in blue sky")]
KAPPAS = [0, 0.25, 0.5, 1, 2, 4, 8, math.inf]
pipe = load(STEPS); sch = pipe.scheduler; ts = sch.timesteps
unc = embed(pipe, [""])


def patch_sum(z):  # (1,4,64,64) -> (1,1,8,8) sum over channels and 8x8 patch
    return F.avg_pool2d(z.float().sum(1, keepdim=True), P) * P * P


def up(l):
    return l.repeat_interleave(P, 2).repeat_interleave(P, 3)


@torch.no_grad()
def run_row(cA, cB, cols):
    """Columns given in cols, same seed (called with one column at a time in low-memory mode)."""
    n = len(cols)
    x = init_latents([SEED] * n); bridge = [0.0] * n
    t_start = time.time()
    for i, t in enumerate(ts):
        ab = sch.alphas_cumprod[int(t)].to(DEV)
        eA = eps_cfg(pipe, x, t, cA, unc); eB = eps_cfg(pipe, x, t, cB, unc)
        DA = (x - (1 - ab).sqrt() * eA) / ab.sqrt(); DB = (x - (1 - ab).sqrt() * eB) / ab.sqrt()
        m, d = (DA + DB) / 2, DB - DA
        u = patch_sum((x / ab.sqrt() - m) * d) / patch_sum(d * d).clamp_min(1e-6)
        r = float(((1 - ab) / ab).sqrt())
        lam = torch.zeros_like(u)
        for j, k in enumerate(cols):
            if k == "A": lam[j] = 0
            elif k == "B": lam[j] = 1
            elif k == 0: lam[j] = (u[j] > 0).float()
            elif math.isinf(k): lam[j] = 0.5
            else: lam[j] = (0.5 + u[j] / (2 * k * r / R_REF)).clamp(0, 1)
        bridge = ((lam > 0) & (lam < 1)).float().mean((1, 2, 3)).tolist()
        e = (1 - up(lam)).half() * eA + up(lam).half() * eB
        x = sch.step(e, t, x).prev_sample
        print(f"  step {i+1}/{len(ts)} {time.time()-t_start:.0f}s", flush=True)
    return decode(pipe, x), dict(zip(map(str, cols), bridge))


imgs, log = [], {}
for a, b in ROWS:
    cA, cB = embed(pipe, [a]), embed(pipe, [b])
    br = {}
    for col in ["A"] + KAPPAS + ["B"]:
        im, b1 = run_row(cA, cB, [col]); imgs.append(im); br.update(b1)
        print("   col", col, "done", flush=True)
    log[f"{a} | {b}"] = br
    print(a, "|", b, {k: round(v, 2) for k, v in br.items()}, flush=True)
    save_image(torch.cat(imgs), "out/sd_kappa_gate_grid.png", nrow=len(KAPPAS) + 2, padding=4)
    json.dump(log, open("out/sd_kappa_gate_bridge.json", "w"), indent=1)
