"""Two-digit composition with a proper U-Net (follow-up to compose_images.py, whose small conv nets only made strokes).

Same data (left digit x right digit, 50 of 100 pairs seen, 500 images). One small U-Net architecture (28x28 or
28x56 input, two downsamplings, sees its whole input), applied in three ways:
  unet_full    to the whole 28x56 image                       (can learn which pairs go together)
  unet_halves  to the left and right 28x28 halves separately   (locality aligned with the parts)
  unet_rows    to the top and bottom 14x56 halves separately   (equally local, but cutting across both digits)
Plus references exact (copies) and half_exact (ideal part-aligned denoiser). Judged as in compose_images.py.
"""
import json, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
exec(open("compose_images.py").read().split("class FiLMConv")[0])
SMAX, SMIN, STEPS, NS = 80.0, 0.002, 80, 1000


class Block(nn.Module):
    def __init__(s, cin, cout):
        super().__init__(); s.c1 = nn.Conv2d(cin, cout, 3, padding=1); s.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        s.emb = nn.Linear(32, 2 * cout); s.n1 = nn.GroupNorm(8, cout); s.n2 = nn.GroupNorm(8, cout)
        s.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
    def forward(s, x, e):
        h = F.silu(s.n1(s.c1(x))); a, b = s.emb(e).chunk(2, 1)
        h = h * (1 + a[..., None, None]) + b[..., None, None]
        return s.skip(x) + F.silu(s.n2(s.c2(h)))


class UNet(nn.Module):
    def __init__(s, ch=(32, 64, 96)):
        super().__init__()
        s.register_buffer("freq", torch.randn(16) * 2)
        s.inp = nn.Conv2d(1, ch[0], 3, padding=1)
        s.d0, s.d1, s.d2 = Block(ch[0], ch[0]), Block(ch[0], ch[1]), Block(ch[1], ch[2])
        s.mid = Block(ch[2], ch[2])
        s.u2, s.u1, s.u0 = Block(ch[2] * 2, ch[1]), Block(ch[1] * 2, ch[0]), Block(ch[0] * 2, ch[0])
        s.out = nn.Conv2d(ch[0], 1, 3, padding=1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s, x, cn):
        e = cn[:, None] * s.freq[None]; e = torch.cat([e.sin(), e.cos()], 1)
        H, W = x.shape[-2:]
        h0 = s.d0(s.inp(x), e)
        h1 = s.d1(F.avg_pool2d(h0, 2, ceil_mode=True), e)
        h2 = s.d2(F.avg_pool2d(h1, 2, ceil_mode=True), e)
        m = s.mid(h2, e)
        u = s.u2(torch.cat([m, h2], 1), e)
        u = F.interpolate(u, size=h1.shape[-2:]); u = s.u1(torch.cat([u, h1], 1), e)
        u = F.interpolate(u, size=h0.shape[-2:]); u = s.u0(torch.cat([u, h0], 1), e)
        return s.out(u)


class Split(nn.Module):
    """apply one shared U-Net to pieces of the image (pieces stacked into the batch), then reassemble"""
    def __init__(s, how):
        super().__init__(); s.net = UNet(); s.how = how
    def forward(s, x, cn):
        if s.how == "full": return s.net(x, cn)
        if s.how == "halves": a, b = x[..., :28], x[..., 28:]; cat = -1
        else: a, b = x[..., :14, :], x[..., 14:, :]; cat = -2
        y = s.net(torch.cat([a, b]), torch.cat([cn, cn])); n_ = len(x)
        return torch.cat([y[:n_], y[n_:]], cat)


def precond(model):
    def D(x, s):
        s4 = s.view(-1, 1, 1, 1); cin = 1 / torch.sqrt(s4 ** 2 + sd ** 2)
        return sd ** 2 / (s4 ** 2 + sd ** 2) * x + s4 * sd * cin * model(x * cin, torch.log(s) / 4)
    return D


def sample(D, seed=1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = T.mean(0, keepdim=True) + SMAX * torch.randn(NS, 1, 28, 56, generator=g).to(DEV)
    sig = np.exp(np.linspace(np.log(SMAX), np.log(SMIN), STEPS + 1)); xs = []
    with torch.no_grad():
        for i0 in range(0, NS, 250):
            y = x[i0:i0 + 250]
            for a, b in zip(sig[:-1], sig[1:]):
                f = lambda y, s: (y - D(y, torch.full((len(y),), s, device=DEV))) / s
                k1 = f(y, a); ye = y + (b - a) * k1; y = y + (b - a) * 0.5 * (k1 + f(ye, b))
            xs.append(y.cpu().numpy())
    return np.concatenate(xs)


res, grids = {}, {}
CKPT = [4000, 12000]
for nm in ["unet_halves", "unet_full", "unet_rows"]:
    torch.manual_seed(0); model = Split(nm.split("_")[1]).to(DEV); opt = torch.optim.Adam(model.parameters(), 2e-4); D = precond(model)
    res[nm], step, t0 = {}, 0, time.time()
    for ck in CKPT:
        model.train()
        while step < ck:
            y = T[torch.randint(0, n, (64,), device=DEV)]
            s = torch.exp(torch.randn(64, device=DEV) * 1.2 - 1.2)
            w = (s ** 2 + sd ** 2) / (s * sd) ** 2
            loss = (w.view(-1, 1, 1, 1) * (D(y + s.view(-1, 1, 1, 1) * torch.randn_like(y), s) - y) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
        model.eval(); xs = sample(D); r = judge_samples(xs); r["loss"] = float(loss.detach()); res[nm][ck] = r; grids[f"{nm}_{ck}"] = xs[:16]
        r["unseen_share_of_confident"] = r["new_pair"] / max(r["confident"], 1e-9)
        print(f"{nm:12s} step {ck:6d} ({time.time()-t0:4.0f}s): new_pair {r['new_pair']:.3f} ({r['distinct_new_pairs']}/50) "
              f"unseen share of confident {r['unseen_share_of_confident']:.2f} | confident {r['confident']:.3f} copy {r['copy']:.3f} "
              f"seen&new {r['seen_pair_not_copy']:.3f} nn/M {r['nn_over_M']:.2f} loss {r['loss']:.3f}", flush=True)
        json.dump(dict(seen=seen.tolist(), M=M, results=res), open("out/compose_unet.json", "w"), indent=1)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
keys = list(grids); fig, ax = plt.subplots(len(keys), 8, figsize=(16, 1.1 * len(keys)))
for i, k in enumerate(keys):
    for j in range(8):
        ax[i, j].imshow(np.clip(grids[k][j].reshape(28, 56), 0, 1), cmap="gray"); ax[i, j].axis("off")
    ax[i, 0].set_title(k, fontsize=7, loc="left")
plt.tight_layout(); plt.savefig("out/compose_unet.png", dpi=80)
print("DONE", flush=True)
