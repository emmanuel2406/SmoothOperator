"""Empirical score function (ESF) on a FashionMNIST class subset, its S-PL smoothing, and the switched score.

Same VE convention as the rest of the repo (EXPERIMENTS.md section 1.1), with training images y_n in R^d (d = 32*32):

    exact ESF    D_t(x) = sum_n w_n(x, t) y_n,   w_n ~ exp(-|x - y_n|^2 / 2t),   s_t = (D_t - x) / t
    S-PL         Chen's smoothed piecewise-linear score, per gap (proposal 4.2): take the two nearest training images
                 y1, y2 of x, gap midpoint m = (y1 + y2)/2, half-gap e = (y1 - y2)/2, h = |e|,
                 u = <x - m, e> / h^2 (u = +1 at y1, -1 at y2), delta = kappa sqrt(t) / h (relative to the gap):
                     lam = (1 + clip(u / (1 - delta), -1, 1)) / 2,   D~_t(x) = lam y1 + (1 - lam) y2
                 i.e. exact single-point score within kappa sqrt(t) of a training image, a linear ramp across the gap
                 (D = m + e u/(1-delta), the paper's eq. 90 box average), and the exact ESF where delta >= 1 (gap not
                 yet resolvable at this noise level). In 1D this is experiments/pl_gmm_particles.py::spl.
                 A uniform-ball average of the hard score (EXPERIMENTS.md 1.2, "any dimension") would smooth each gap
                 direction only by ~w/sqrt(d) in d = 1024, so the per-gap form is the one used for images.
    switched     s^(t0)_t = s_exact for t > t0 and s_smooth for t <= t0 (proposal section 3). The smoother can be S-PL
                 or a trained (regularised) network, see score_source().

All denoisers have the signature D(x, t) -> E[x_0 | x_t = x] with x [B, 1, 32, 32] and t a scalar VE time, so they
plug into model.sample_ode directly.
"""

import math
import os

import torch

import data


class EmpiricalScore:
    """Exact ESF over a reference set Y (the training images), with nearest-neighbour helpers."""

    def __init__(self, Y, labels, k, device="cpu", chunk=8192):
        self.shape = Y.shape[1:]
        self.Y = Y.reshape(len(Y), -1).to(device).float()
        self.y2 = (self.Y ** 2).sum(1)
        self.labels = labels.to(device)
        self.k, self.N, self.chunk = k, len(Y), chunk
        self.onehot = torch.nn.functional.one_hot(self.labels, k).float()

    def sqdist(self, x):
        """|x - y_n|^2 for all n: [B, N]. fp32 matmul (TF32 off) is accurate to ~1e-5 relative here."""
        xf = x.reshape(len(x), -1).float()
        return ((xf ** 2).sum(1, keepdim=True) - 2 * xf @ self.Y.T + self.y2[None]).clamp_min_(0)

    def weights(self, x, t):
        return torch.softmax(-self.sqdist(x) / (2 * t), dim=1)

    def denoise(self, x, t):
        return (self.weights(x, t) @ self.Y).reshape(x.shape).to(x.dtype)

    def score(self, x, t):
        return (self.denoise(x, t) - x) / t

    def class_posterior(self, x, t):
        """P(class | x_t = x) under the empirical distribution: [B, k]."""
        return self.weights(x, t) @ self.onehot

    def nearest(self, x, n=2):
        d2, idx = self.sqdist(x).topk(n, dim=1, largest=False)
        return d2.sqrt(), idx

    def spl_denoise(self, x, t, kappa):
        _, idx = self.nearest(x, 2)
        y1, y2 = self.Y[idx[:, 0]], self.Y[idx[:, 1]]
        xf = x.reshape(len(x), -1).float()
        m, e = (y1 + y2) / 2, (y1 - y2) / 2
        h2 = (e ** 2).sum(1).clamp_min(1e-12)
        u = ((xf - m) * e).sum(1) / h2
        delta = kappa * math.sqrt(t) / h2.sqrt()
        lam = (1 + (u / (1 - delta).clamp_min(1e-6)).clamp(-1, 1)) / 2
        d = lam[:, None] * y1 + (1 - lam[:, None]) * y2
        unresolved = delta >= 1
        if unresolved.any():  # gap not resolvable yet: exact ESF there
            d[unresolved] = self.denoise(x[unresolved], t).reshape(int(unresolved.sum()), -1).float()
        return d.reshape(x.shape).to(x.dtype)

    def scales(self, n_probe=2000, seed=0):
        """Geometric scales in r = sigma units (VE: r(t) = sqrt(t)).

        fine half-gap   h_fine   = median over probes of |y - NN_same_class(y)| / 2
        coarse half-gap h_coarse = median over probes of |y - NN_other_class(y)| / 2
        class-mean half-gap      = median over class pairs of |mu_c - mu_c'| / 2
        """
        g = torch.Generator().manual_seed(seed)
        probe = torch.randperm(self.N, generator=g)[:min(n_probe, self.N)].to(self.Y.device)
        d = self.sqdist(self.Y[probe]).sqrt()
        d[torch.arange(len(probe)), probe] = float("inf")
        same = self.labels[probe][:, None] == self.labels[None]
        fine = torch.where(same, d, torch.full_like(d, float("inf"))).min(1).values
        coarse = torch.where(~same, d, torch.full_like(d, float("inf"))).min(1).values
        mu = torch.stack([self.Y[self.labels == c].mean(0) for c in range(self.k)])
        dm = torch.cdist(mu, mu)[torch.triu_indices(self.k, self.k, 1).unbind()]
        return {"h_fine": fine.median().item() / 2, "h_coarse": coarse.median().item() / 2,
                "h_mean": dm.median().item() / 2, "d": self.Y.shape[1]}


def switched(exact_fn, smooth_fn, t0):
    """s^(t0): exact for t > t0, smoothed for t <= t0 (t0 in VE time)."""
    return lambda x, t: exact_fn(x, t) if t > t0 else smooth_fn(x, t)


def score_source(spec, esf, device, kappa=None, net_run=None):
    """'esf' | 'spl' (needs kappa) | 'net' (the --run's EMA UNet) | 'net:<run_dir>' -> D(x, t)."""
    if spec == "esf":
        return esf.denoise
    if spec == "spl":
        return lambda x, t: esf.spl_denoise(x, t, kappa)
    if spec.startswith("net"):
        from sample import load_run
        run = spec.split(":", 1)[1] if ":" in spec else net_run
        import store
        if not run or not store.exists(run, "ema.pt"):
            raise SystemExit(f"score source {spec!r}: no trained run (ema.pt) at {run!r}")
        model, _ = load_run(run, device)
        return lambda x, t: model.denoiser(x, t)
    raise SystemExit(f"unknown score source {spec!r}")


def load_reference(class_idx, n_per_class=None, seed=0):
    """Training images of the subset (optionally n_per_class of each, fixed seed) = the ESF's point set."""
    x, y = data.load_subset(class_idx, "train")
    if n_per_class:
        g = torch.Generator().manual_seed(seed)
        keep = torch.cat([torch.nonzero(y == c).flatten()[torch.randperm(int((y == c).sum()), generator=g)[:n_per_class]]
                          for c in range(len(class_idx))])
        x, y = x[keep], y[keep]
    return x, y
