"""Does a global pathway stop composition on the two-digit images? (follow-up to compose_unet.py, where even the
whole-image U-Net composed at the ideal rate: its locality keeps the digits apart.)
  unet_dense   the same U-Net plus a fully connected layer over the whole 7x14 bottleneck (every output can depend
               on both digits through it)
  mlp_big      a well-trained MLP (width 1024, 4 residual layers) on the whole image
  unet_long    the plain whole-image U-Net trained 3x longer (36k steps): does it slowly learn the pairs?"""
import json, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
src = open("compose_unet.py").read()
exec(src.split("res, grids = {}, {}")[0])


class UNetDense(UNet):
    def __init__(s):
        super().__init__(); s.dense = nn.Sequential(nn.Flatten(), nn.Linear(96 * 7 * 14, 256), nn.SiLU(), nn.Linear(256, 96 * 7 * 14))
        nn.init.zeros_(s.dense[-1].weight); nn.init.zeros_(s.dense[-1].bias)
    def forward(s, x, cn):
        e = cn[:, None] * s.freq[None]; e = torch.cat([e.sin(), e.cos()], 1)
        h0 = s.d0(s.inp(x), e); h1 = s.d1(F.avg_pool2d(h0, 2, ceil_mode=True), e); h2 = s.d2(F.avg_pool2d(h1, 2, ceil_mode=True), e)
        m = s.mid(h2, e); m = m + s.dense(m).view_as(m)
        u = s.u2(torch.cat([m, h2], 1), e)
        u = F.interpolate(u, size=h1.shape[-2:]); u = s.u1(torch.cat([u, h1], 1), e)
        u = F.interpolate(u, size=h0.shape[-2:]); u = s.u0(torch.cat([u, h0], 1), e)
        return s.out(u)


class MLPBig(nn.Module):
    def __init__(s, width=1024):
        super().__init__(); d = 28 * 56
        s.register_buffer("freq", torch.randn(16) * 2); s.inp = nn.Linear(d, width); s.emb = nn.Linear(32, width)
        s.hid = nn.ModuleList([nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(), nn.Linear(width, width)) for _ in range(4)])
        s.out = nn.Linear(width, d); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
    def forward(s, x, cn):
        e = cn[:, None] * s.freq[None]; e = s.emb(torch.cat([e.sin(), e.cos()], 1))
        h = s.inp(x.flatten(1)) + e
        for l in s.hid: h = h + l(h)
        return s.out(h).view_as(x)


class Full(nn.Module):
    def __init__(s, net): super().__init__(); s.net = net
    def forward(s, x, cn): return s.net(x, cn)


import os
res = json.load(open("out/compose_global.json"))["results"] if os.path.exists("out/compose_global.json") else {}
grids = {}
for nm, mk, ckpts in [("mlp_big", lambda: Full(MLPBig()), [12000]), ("unet_long", lambda: Split("full"), [12000, 24000])]:
    torch.manual_seed(0); model = mk().to(DEV); opt = torch.optim.Adam(model.parameters(), 2e-4); D = precond(model)
    res[nm], step, t0 = {}, 0, time.time()
    for ck in ckpts:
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
        json.dump(dict(results=res), open("out/compose_global.json", "w"), indent=1)
    torch.save(model.state_dict(), f"out/compose_global_{nm}.pt")

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
keys = list(grids); fig, ax = plt.subplots(len(keys), 8, figsize=(16, 1.1 * len(keys)))
for i, k in enumerate(keys):
    for j in range(8):
        ax[i, j].imshow(np.clip(grids[k][j].reshape(28, 56), 0, 1), cmap="gray"); ax[i, j].axis("off")
    ax[i, 0].set_title(k, fontsize=7, loc="left")
plt.tight_layout(); plt.savefig("out/compose_global_part2.png", dpi=80)
print("DONE", flush=True)
