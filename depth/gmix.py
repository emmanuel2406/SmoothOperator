"""Gaussian-mixture denoiser with bounded memory, shared by mixture_ladder.py and fmnist_wiener.py.
Components are sorted by rank, padded to the largest rank of their chunk and processed chunk by chunk; the posterior-weighted sum uses a running log-sum-exp,
so memory is O(n x chunk x d) whatever the number of components."""
import math
import torch


def kmeans(X, M, seed):
    g = torch.Generator().manual_seed(seed); C = X[torch.randperm(len(X), generator=g)[:M]].clone()
    for _ in range(25):
        a = torch.cdist(X, C).argmin(1)
        for j in range(M):
            if (a == j).any(): C[j] = X[a == j].mean(0)
    return torch.cdist(X, C).argmin(1)


class Mixture:
    """weights proportional to component size; component j is N(mu_j, Sigma_j) with Sigma_j the (biased) sample
    covariance; outside its span a component has variance 0"""
    def __init__(self, groups, device="cpu", dtype=torch.float64, budget=16_000_000):
        d = groups[0].shape[1]; self.d, self.budget, self.dev, self.dt = d, budget, device, dtype
        mus, Vs, lams, lws = [], [], [], []
        for X in groups:
            X = X.to(torch.float64); mu = X.mean(0)
            if len(X) > 1:
                _, S, Vt = torch.linalg.svd(X - mu, full_matrices=False); lam = S ** 2 / len(X); keep = lam > 1e-10 * lam.max()
                Vs.append(Vt[keep].T); lams.append(lam[keep])
            else:
                Vs.append(torch.zeros(d, 0, dtype=torch.float64)); lams.append(torch.zeros(0, dtype=torch.float64))
            mus.append(mu); lws.append(math.log(len(X)))
        C = len(groups); order = sorted(range(C), key=lambda j: Vs[j].shape[1]); self.C = C
        self.chunks = []                                  # components sorted by rank, each chunk padded to its own rank
        cap = max(1, 32_000_000 // d)                     # stored basis per chunk: at most 32M numbers (len x rank x d)
        s = 0
        while s < C:
            e = s + 1
            while e < C and (e + 1 - s) * max(1, Vs[order[e]].shape[1]) <= cap: e += 1
            idx = order[s:e]; q = max(1, max(Vs[j].shape[1] for j in idx))
            V = torch.zeros(len(idx), d, q, dtype=torch.float64); lam = torch.zeros(len(idx), q, dtype=torch.float64)
            for i, j in enumerate(idx):
                V[i, :, :Vs[j].shape[1]] = Vs[j]; lam[i, :lams[j].shape[0]] = lams[j]
            self.chunks.append((torch.stack([mus[j] for j in idx]).to(device, dtype), V.to(device, dtype), lam.to(device, dtype),
                                torch.tensor([lws[j] for j in idx], dtype=dtype, device=device), q))
            s = e

    @torch.no_grad()
    def __call__(self, x, t):
        """x [n, ...] at variance t (= r^2); returns the mixture denoiser D(x) with the shape of x"""
        t = float(t); shape = x.shape; xf = x.reshape(len(x), -1).to(self.dev, self.dt); n, d = xf.shape
        m = torch.full((n,), -float("inf"), dtype=self.dt, device=self.dev)
        tot = torch.zeros(n, dtype=self.dt, device=self.dev); acc = torch.zeros(n, d, dtype=self.dt, device=self.dev)
        for MU, VV, LAM, LW, q in self.chunks:
            ch = max(1, self.budget // (n * max(d, 4 * q)))
            for s in range(0, len(MU), ch):
                mu, V, lam, lw = MU[s:s + ch], VV[s:s + ch], LAM[s:s + ch], LW[s:s + ch]
                r = xf[:, None, :] - mu[None]                                   # n, c, d
                a = torch.einsum("ncd,cdq->ncq", r, V); den = lam + t            # n, c, q
                ll = lw - 0.5 * ((a * a / den).sum(2) + ((r * r).sum(2) - (a * a).sum(2)).clamp_min(0) / t) \
                     - 0.5 * (torch.log(den).sum(1) + (d - q) * math.log(t))    # n, c
                Dc = mu[None] + torch.einsum("ncq,cdq->ncd", a * (lam / den), V)   # n, c, d
                mc = ll.max(1).values; m2 = torch.maximum(m, mc)
                e = torch.exp(ll - m2[:, None]); old = torch.exp(m - m2)
                acc = acc * old[:, None] + torch.einsum("nc,ncd->nd", e, Dc); tot = tot * old + e.sum(1); m = m2
        return (acc / tot[:, None]).reshape(shape).to(x.dtype if x.is_floating_point() else self.dt)
