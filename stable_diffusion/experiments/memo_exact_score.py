"""Pilot ($0): (a) can R1 distances say anything about training points? (b) exact empirical score over N known latents."""
import glob, sys, time, torch
sys.path.insert(0, ".")
from kmode.sampler import sd_alphas_cumprod, trailing_timesteps
L = lambda f: torch.load(f, map_location="cpu", weights_only=False)
u = lambda x: x.float() / x.float().norm(dim=1, keepdim=True)
g = torch.Generator().manual_seed(0)
# (a) split R1 references in two halves; neither was ever trained on
R = torch.cat([u(L(f"results/sets/judge/refs/{c}.pt")["cells"]["ref"]["dino"]) for c in ("cat", "dog")])
p = torch.randperm(len(R), generator=g); A, B = R[p[:1024]], R[p[1024:]]
for cell in ("trunk", "999|inf|600", "999|inf|0"):
    E = torch.cat([u(L(f"results/sets/judge/cat-dog/seed_{s:04d}.pt")["cells"][cell]["dino"]) for s in range(8)])
    a, b = (E @ A.T).topk(2).values, (E @ B.T).max(1).values
    print("a)", cell, "closer to half A than half B: %.3f" % (a[:, 0] > b).float().mean(), " median cos to nearest %.3f" % a[:, 0].median(),
          " max %.3f" % a[:, 0].max())
# (b) exact score of the empirical distribution over N latents
X = torch.cat([torch.cat([L(f)["z0"] for f in sorted(glob.glob("results/sd/r1/job_*.pt"))[k * 32:k * 32 + 8]]) for k in (0, 1)]).float().flatten(1)
print("train latents", tuple(X.shape)); abar = sd_alphas_cumprod(dtype=torch.float32); x2 = (X ** 2).sum(1)
ts = trailing_timesteps(250); n = 64
z0 = torch.randn((n, X.shape[1]), generator=g); xi = [torch.Generator().manual_seed(i + 1) for i in range(250)]
def run(tau, off):
    z = z0.clone()
    for i, t in enumerate(ts):
        a = abar[t]; ap = abar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.); al = a / ap; be = 1 - al
        lw = (a.sqrt() * z @ X.T - 0.5 * a * x2) / (1 - a)
        tt = tau(a / (1 - a)) if t > off else 1.0
        w = torch.full_like(lw, 1 / len(X)) if tt == float("inf") else (lw / tt).softmax(1)
        x0 = w @ X; eps = (z - a.sqrt() * x0) / (1 - a).sqrt()
        mu = (z - be / (1 - a).sqrt() * eps) / al.sqrt()
        z = mu if i + 1 == len(ts) else mu + (be * (1 - ap) / (1 - a)).sqrt() * torch.randn(z.shape, generator=torch.Generator().manual_seed(i + 1))
    return z
def report(name, z):
    d = torch.cdist(z, X).topk(2, largest=False); r = d.values[:, 0] / d.values[:, 1]
    print(f"b) {name:26s} on a training point (d1/d2<1/3): {(r < 1/3).float().mean():.2f}  median d1/d2 {r.median():.3f}  distinct points {len(d.indices[:,0].unique())}/{n}  same point as unsmoothed {(d.indices[:,0]==base).float().mean() if base is not None else 1:.2f}", flush=True)
    return d.indices[:, 0]
base = None; t0 = time.time()
base = report("none", run(lambda s: 1.0, 0)); print("sec", time.time() - t0)
for nm, tau, off in [("tau=8", lambda s: 8., 0), ("tau=32", lambda s: 32., 0), ("tau=128", lambda s: 128., 0), ("tau=inf", lambda s: float("inf"), 0), ("tau=inf off 600", lambda s: float("inf"), 600)]:
    report(nm, run(tau, off))
for k in (100, 300, 1000, 3000):
    report(f"tau=max(1,{k}*SNR)", run(lambda s, k=k: max(1., float(k * s)), 0))
