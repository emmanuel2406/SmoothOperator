"""Analytic diagonal-Gaussian mixture under the VP forward process.

Component j: z0 ~ N(m_j, diag(s2_j)). Under q(z_t|z_0) = N(sqrt(abar) z0, (1-abar) I),
    p_t(z | j) = N(sqrt(abar) m_j, diag(abar s2_j + 1 - abar)),
so component scores, eps*, posteriors gamma_j(z,t) and the mixture score are exact.
"""
from __future__ import annotations

import math

import torch


class DiagGMM:
    def __init__(self, means: torch.Tensor, variances: torch.Tensor, weights: torch.Tensor,
                 abar: torch.Tensor):
        self.m = means.double()                 # [J, d]
        self.s2 = variances.double()            # [J, d]
        self.log_lambda = (weights.double() / weights.sum()).log()   # [J]
        self.abar = abar.double()
        self.J, self.d = self.m.shape

    # ---------- noised component quantities ----------
    def _params(self, t: int):
        a = self.abar[t]
        mean = a.sqrt() * self.m                # [J, d]
        tau2 = a * self.s2 + (1 - a)            # [J, d]
        return a, mean, tau2

    def log_p_components(self, z: torch.Tensor, t: int) -> torch.Tensor:
        """log p_t(z | j), shape [B, J]."""
        _, mean, tau2 = self._params(t)
        diff = z[:, None, :] - mean[None]       # [B, J, d]
        return -0.5 * ((diff ** 2) / tau2[None]).sum(-1) - 0.5 * (tau2.log().sum(-1) + self.d * math.log(2 * math.pi))[None]

    def log_gamma(self, z: torch.Tensor, t: int) -> torch.Tensor:
        """Exact log posterior log gamma_j(z, t), shape [B, J]."""
        lp = self.log_p_components(z, t) + self.log_lambda[None]
        return lp - lp.logsumexp(dim=1, keepdim=True)

    def eps_components(self, z: torch.Tensor, t: int) -> torch.Tensor:
        """eps*(z, t, c_j) = -sbar * grad log p_t(z|j) = sbar (z - mean_j) / tau2_j, [B, J, d]."""
        a, mean, tau2 = self._params(t)
        sbar = (1 - a).sqrt()
        return sbar * (z[:, None, :] - mean[None]) / tau2[None]

    def eps_mixture_autograd(self, z: torch.Tensor, t: int) -> torch.Tensor:
        """eps*_A = -sbar * grad log p_{A,t}(z), by autograd of the log-sum-exp density.

        Independent of Theorem 1 (does not use the posterior-weighted form).
        """
        a = self.abar[t]
        sbar = (1 - a).sqrt()
        with torch.enable_grad():
            zz = z.detach().clone().requires_grad_(True)
            logp = (self.log_p_components(zz, t) + self.log_lambda[None]).logsumexp(dim=1).sum()
            (g,) = torch.autograd.grad(logp, zz)
        return -sbar * g

    # ---------- data ----------
    def sample_data(self, n: int, generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
        j = torch.multinomial(self.log_lambda.exp(), n, replacement=True, generator=generator)
        z0 = self.m[j] + self.s2[j].sqrt() * torch.randn(n, self.d, generator=generator, dtype=torch.float64)
        return z0, j
