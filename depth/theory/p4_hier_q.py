"""Class window and class doubt q at 0.75 half-gaps for hierarchy configurations not yet run. Usage: p4_hier_q.py L:M:ratio ..."""
import sys, os, math, numpy as np, torch
sys.argv, args = sys.argv[:1], sys.argv[1:]
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
torch.set_num_threads(1); D, B = 32, 2
def hierarchy(L, M, R, seed):
    g = torch.Generator().manual_seed(2000 + seed); unit = lambda *s: torch.randn(*s, D, generator=g) / math.sqrt(D)
    centre = torch.zeros(*([B] * (L - 1)), D)
    for q in range(1, L):
        u = unit(*([B] * q)); centre = centre + R ** (L - q) * u.reshape(*([B] * q), *([1] * (L - 1 - q)), D)
    up = unit(*([B] * (L - 1)), M); k = B ** (L - 1)
    return (centre[..., None, :] + up).reshape(-1, D).double(), torch.arange(k).repeat_interleave(M), k
for a in args:
    L, M, R = a.split(":"); L, M, R = int(L), int(M), float(R); cws, qs = [], []
    for s in (0, 1, 2):
        Y, lab, k = hierarchy(L, M, R, s); N = len(Y); y2 = (Y ** 2).sum(1); sq = lambda x: ((x ** 2).sum(1, keepdim=True) - 2 * x @ Y.T + y2[None]).clamp_min_(0)
        g = torch.Generator().manual_seed(5 + s); pr = torch.randperm(N, generator=g)[:512]; d = sq(Y[pr]); d[torch.arange(len(pr)), pr] = float("inf")
        h = float(torch.where(lab[pr][:, None] == lab[None], d, torch.full_like(d, float("inf"))).min(1).values.sqrt().median()) / 2
        n = 512; src = torch.randint(0, N, (n,), generator=g); Z = torch.randn(n, D, generator=g, dtype=torch.float64); c0 = lab[src]
        def post(r):
            w = torch.softmax(-sq(Y[src] + r * Z) / (2 * r * r), 1); return float((w * (lab[None] == c0[:, None])).sum(1).mean())
        rg = np.geomspace(0.4 * h, 4 * h, 24); wc = [post(r) for r in rg]; lev = (1 + 1 / k) / 2
        for i in range(len(rg) - 1, 0, -1):
            if wc[i] < lev <= wc[i - 1]:
                f = (lev - wc[i]) / (wc[i - 1] - wc[i]); cws.append(math.exp(math.log(rg[i]) + f * (math.log(rg[i - 1]) - math.log(rg[i]))) / h)
        qs.append(1 - post(0.75 * h))
    print(f"L{L} M{M} R{R:g}: k {k} class window {np.mean(cws) if cws else float('nan'):.2f} h  q {np.mean(qs):.3f}", flush=True)
