"""Small UNet denoiser for 32x32 (padded) FashionMNIST, in the repo's VE convention.

Forward process  x_t = x_0 + sqrt(t) z          (sigma = sqrt(t), EDM notation)
Denoiser         D_t(x) ~ E[x_0 | x_t = x]
Score            s_t(x) = (D_t(x) - x) / t
PF-ODE           dx/dt = -1/2 s_t(x)   <=>   dx/dsigma = (x - D(x, sigma)) / sigma

The network is EDM-preconditioned (Karras et al. 2022):
    D(x, sigma) = c_skip x + c_out F(c_in x, c_noise),  c_noise = log(sigma) / 4.

No text, no CLIP. With cond="label" a learned embedding over 0..k-1 plus a null token (index k) is
added to the time embedding; label=None means the null token, so classifier-free guidance is
    D_cfg = D(x, t, null) + w (D(x, t, y) - D(x, t, null)).

Interface for gating experiments (cf. archive/sd_patch_mixture/sd_patch_mixture.py):
    model.denoiser(x, t, label=None)        # t is the VE time (scalar or [B])
    model.score(x, t, label=None)
    sample_ode(denoise_fn, n, steps, seed)  # denoise_fn(x, t) -> D_t(x); wrap or gate it freely

Template credit: architecture layout (down/up UNet with additive time and class embeddings) follows
https://github.com/Xilillusion/Diffusion-Model_Fashion-MNIST (no license file; nothing copied).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

SIGMA_DATA = 0.5
SIGMA_MIN, SIGMA_MAX, RHO = 0.002, 80.0, 7.0


def _gn(c):
    return nn.GroupNorm(math.gcd(32, c), c)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, emb_dim, dropout=0.0):
        super().__init__()
        self.n1, self.c1 = _gn(cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * cout)  # scale + shift (FiLM)
        self.n2, self.c2 = _gn(cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.drop = nn.Dropout(dropout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        nn.init.zeros_(self.c2.weight)
        nn.init.zeros_(self.c2.bias)

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.emb(emb)[:, :, None, None].chunk(2, dim=1)
        h = F.silu(self.n2(h) * (1 + scale) + shift)
        return self.skip(x) + self.c2(self.drop(h))


class Attn(nn.Module):
    def __init__(self, c, heads=4):
        super().__init__()
        self.n, self.qkv, self.proj, self.heads = _gn(c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1), heads
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x):
        B, C, H, W = x.shape
        q, k, v = self.qkv(self.n(x)).reshape(B, 3, self.heads, C // self.heads, H * W).transpose(-1, -2).unbind(1)
        h = F.scaled_dot_product_attention(q, k, v)  # [B, heads, HW, C/heads]
        return x + self.proj(h.transpose(-1, -2).reshape(B, C, H, W))


class UNet(nn.Module):
    """F(x_in, c_noise, label). Resolutions 32 -> 16 -> 8, attention at 8x8."""

    def __init__(self, ch=(64, 128, 128), blocks=2, attn_res=(8,), num_labels=0, dropout=0.1, img=32, in_ch=1):
        super().__init__()
        e = 4 * ch[0]
        self.register_buffer("freqs", torch.randn(ch[0] // 2) * 16.0)  # random Fourier features of c_noise
        self.t_mlp = nn.Sequential(nn.Linear(ch[0], e), nn.SiLU(), nn.Linear(e, e))
        self.label_emb = nn.Embedding(num_labels + 1, e) if num_labels else None  # index num_labels = null
        self.num_labels = num_labels
        self.inp = nn.Conv2d(in_ch, ch[0], 3, padding=1)  # in_ch: 1 for FashionMNIST, 3 for RGB (imagenet)

        self.down, skips, c, res = nn.ModuleList(), [ch[0]], ch[0], img
        for i, co in enumerate(ch):
            for _ in range(blocks):
                self.down.append(nn.ModuleList([ResBlock(c, co, e, dropout), Attn(co) if res in attn_res else nn.Identity()]))
                c = co
                skips.append(c)
            if i < len(ch) - 1:
                self.down.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
                skips.append(c)
                res //= 2
        self.mid = nn.ModuleList([ResBlock(c, c, e, dropout), Attn(c), ResBlock(c, c, e, dropout)])
        self.up = nn.ModuleList()
        for i, co in reversed(list(enumerate(ch))):
            for _ in range(blocks + 1):
                self.up.append(nn.ModuleList([ResBlock(c + skips.pop(), co, e, dropout),
                                              Attn(co) if res in attn_res else nn.Identity()]))
                c = co
            if i > 0:
                self.up.append(nn.Upsample(scale_factor=2, mode="nearest"))
                res *= 2
        self.out = nn.Sequential(_gn(c), nn.SiLU(), nn.Conv2d(c, in_ch, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, c_noise, label=None):
        f = c_noise[:, None] * self.freqs[None] * 2 * math.pi
        emb = self.t_mlp(torch.cat([f.cos(), f.sin()], dim=1))
        if self.label_emb is not None:
            if label is None:
                label = torch.full((x.shape[0],), self.num_labels, device=x.device, dtype=torch.long)
            emb = emb + self.label_emb(label)
        emb = F.silu(emb)
        h, hs = self.inp(x), []
        hs.append(h)
        for m in self.down:
            if isinstance(m, nn.ModuleList):
                h = m[1](m[0](h, emb))
            else:
                h = m(h)
            hs.append(h)
        h = self.mid[2](self.mid[1](self.mid[0](h, emb)), emb)
        for m in self.up:
            if isinstance(m, nn.ModuleList):
                h = m[1](m[0](torch.cat([h, hs.pop()], dim=1), emb))
            else:
                h = m(h)
        return self.out(h)


class Denoiser(nn.Module):
    """EDM-preconditioned denoiser with VE-time (t = sigma^2) helpers."""

    def __init__(self, num_labels=0, **unet_kw):
        super().__init__()
        self.net = UNet(num_labels=num_labels, **unet_kw)
        self.num_labels = num_labels

    def forward(self, x, sigma, label=None):
        sigma = torch.as_tensor(sigma, dtype=x.dtype, device=x.device).reshape(-1)
        sigma = sigma.expand(x.shape[0]) if sigma.numel() == 1 else sigma
        s = sigma[:, None, None, None]
        c_skip = SIGMA_DATA ** 2 / (s ** 2 + SIGMA_DATA ** 2)
        c_out = s * SIGMA_DATA / (s ** 2 + SIGMA_DATA ** 2).sqrt()
        c_in = 1 / (s ** 2 + SIGMA_DATA ** 2).sqrt()
        F_x = self.net(c_in * x, sigma.log() / 4, label)
        return c_skip * x + c_out * F_x.to(x.dtype)

    # --- VE-time interface used by gating experiments -------------------------------------------
    def denoiser(self, x, t, label=None, cfg=1.0):
        """D_t(x) at VE time t (sigma = sqrt(t)). cfg != 1 needs cond='label' and a label."""
        sigma = torch.as_tensor(t, dtype=x.dtype, device=x.device).sqrt()
        if cfg == 1.0 or label is None:
            return self(x, sigma, label)
        d_c, d_u = self(torch.cat([x, x]), torch.cat([sigma.reshape(-1).expand(x.shape[0])] * 2),
                        torch.cat([label, torch.full_like(label, self.num_labels)])).chunk(2)
        return d_u + cfg * (d_c - d_u)

    def score(self, x, t, label=None, cfg=1.0):
        t_ = torch.as_tensor(t, dtype=x.dtype, device=x.device).reshape(-1, *([1] * (x.ndim - 1)))
        return (self.denoiser(x, t, label, cfg) - x) / t_


def edm_loss(model, x0, label=None, p_mean=-1.2, p_std=1.2):
    sigma = (torch.randn(x0.shape[0], device=x0.device) * p_std + p_mean).exp()
    s = sigma[:, None, None, None]
    w = (s ** 2 + SIGMA_DATA ** 2) / (s * SIGMA_DATA) ** 2
    d = model(x0 + s * torch.randn_like(x0), sigma, label)
    return (w * (d - x0) ** 2).mean()


def sigma_schedule(steps, sigma_min=SIGMA_MIN, sigma_max=SIGMA_MAX, rho=RHO):
    """EDM schedule, `steps` noise levels from sigma_max down to sigma_min, then 0 appended."""
    i = torch.arange(steps, dtype=torch.float64)
    s = (sigma_max ** (1 / rho) + i / max(steps - 1, 1) * (sigma_min ** (1 / rho) - sigma_max ** (1 / rho))) ** rho
    return torch.cat([s, torch.zeros(1, dtype=torch.float64)])


@torch.no_grad()
def sample_ode(denoise_fn, n, steps=18, seed=0, solver="heun", shape=(1, 32, 32), device="cpu",
               sigma_max=SIGMA_MAX, sigma_min=SIGMA_MIN, return_traj=False, sigmas=None, x_init=None):
    """Deterministic probability-flow ODE sampler (no noise injection).

    denoise_fn(x, t) -> D_t(x) with t the VE time (t = sigma^2). Integrates dx/dsigma = (x - D)/sigma, which is
    dx/dt = -1/2 s_t(x), from t = sigma_max^2 to 0 with Euler or Heun (2nd order; a step ending at sigma = 0 is Euler).
    Initial noise comes from a CPU generator seeded with `seed`, so it is identical on any device.
    Heun uses 2*steps - 1 denoiser calls.
    sigmas: optional decreasing schedule (overrides steps / sigma_min / sigma_max); x_init: start state at sigmas[0]
    (e.g. a training image plus noise, or a trajectory handed over from another score).
    """
    sig = sigma_schedule(steps, sigma_min, sigma_max) if sigmas is None else torch.as_tensor(sigmas, dtype=torch.float64)
    if x_init is None:
        g = torch.Generator().manual_seed(seed)
        x = (torch.randn((n, *shape), generator=g, dtype=torch.float64) * sig[0]).float().to(device)
    else:
        x = x_init.to(device)
    traj = [x.cpu()] if return_traj else None
    for i in range(len(sig) - 1):
        s0, s1 = sig[i].item(), sig[i + 1].item()
        d0 = (x - denoise_fn(x, s0 ** 2)) / s0
        x_next = x + (s1 - s0) * d0
        if solver == "heun" and s1 > 0:
            d1 = (x_next - denoise_fn(x_next, s1 ** 2)) / s1
            x_next = x + (s1 - s0) * 0.5 * (d0 + d1)
        x = x_next
        if return_traj:
            traj.append(x.cpu())
    return (x, torch.stack(traj), sig) if return_traj else x


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
