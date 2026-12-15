"""Small, dependency-free metrics: KID (unbiased MMD^2, cubic polynomial kernel) with subset CIs."""
from __future__ import annotations

import torch


def _mmd2_unbiased(X: torch.Tensor, Y: torch.Tensor) -> float:
    d = X.shape[1]
    kxx = (X @ X.T / d + 1) ** 3
    kyy = (Y @ Y.T / d + 1) ** 3
    kxy = (X @ Y.T / d + 1) ** 3
    m, n = len(X), len(Y)
    return ((kxx.sum() - kxx.diagonal().sum()) / (m * (m - 1))
            + (kyy.sum() - kyy.diagonal().sum()) / (n * (n - 1))
            - 2 * kxy.mean()).item()


def kid(X: torch.Tensor, Y: torch.Tensor, n_subsets: int = 100, subset: int = 500, seed: int = 0) -> dict:
    """KID x 1e3 (mean, std over random subsets) between feature sets X [m, d] and Y [n, d]."""
    X, Y = X.double(), Y.double()
    s = min(subset, len(X), len(Y))
    g = torch.Generator().manual_seed(seed)
    vals = []
    for _ in range(n_subsets):
        xi = torch.randperm(len(X), generator=g)[:s]
        yi = torch.randperm(len(Y), generator=g)[:s]
        vals.append(_mmd2_unbiased(X[xi], Y[yi]))
    v = torch.tensor(vals) * 1e3
    return {"kid_x1e3": v.mean().item(), "std_x1e3": v.std().item(), "subset": s}


def bootstrap_prop(x: torch.Tensor, n: int = 2000, seed: int = 0) -> dict:
    """Mean of a 0/1 vector with a 95% bootstrap interval."""
    x = x.double()
    g = torch.Generator().manual_seed(seed)
    idx = torch.randint(0, len(x), (n, len(x)), generator=g)
    bs = x[idx].mean(1)
    return {"mean": x.mean().item(), "ci95": [bs.quantile(0.025).item(), bs.quantile(0.975).item()], "n": len(x)}
