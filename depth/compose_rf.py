"""Receptive field vs composition on the two-digit images (follow-up to compose_images.py).
conv_local with L layers of 3x3 convs has receptive field 2L+1 px; a half is 28 px wide. Sweep L so the field goes
from much smaller than a half to wider than the whole image, plus dilated variants that reach far with few layers.
Prediction: new pairs stay near the half_exact level while the field is well under a half, and fall once a pixel's
field covers most of the other digit (the network can then learn the seen-pair correlation)."""
import json, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
exec(open("compose_images.py").read().split("res, grids = {}, {}")[0])


class DilConv(FiLMConv):
    def __init__(s, layers, dil=1, ch=32):
        super().__init__(ch=ch, layers=layers)
        s.convs = nn.ModuleList([nn.Conv2d(ch, ch, 3, padding=dil, dilation=dil) for _ in range(layers - 1)])


res = {}
STEPS_TRAIN = 6000
for nm, L, dil in [("L3", 3, 1), ("L6", 6, 1), ("L10", 10, 1), ("L15", 15, 1), ("L6_dil4", 6, 4), ("L8_dil8", 8, 8)]:
    rf = 3 + (L - 1) * 2 * dil
    torch.manual_seed(0); model = DilConv(L, dil).to(DEV); opt = torch.optim.Adam(model.parameters(), 2e-4); D = precond(model)
    t0 = time.time()
    for step in range(STEPS_TRAIN):
        y = T[torch.randint(0, n, (64,), device=DEV)]
        s = torch.exp(torch.randn(64, device=DEV) * 1.2 - 1.2)
        w = (s ** 2 + sd ** 2) / (s * sd) ** 2
        loss = (w.view(-1, 1, 1, 1) * (D(y + s.view(-1, 1, 1, 1) * torch.randn_like(y), s) - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval(); r = judge_samples(sample(D)); r.update(rf=rf, layers=L, dilation=dil, loss=float(loss.detach())); res[nm] = r
    print(f"{nm:8s} rf {rf:3d}px ({time.time()-t0:4.0f}s): new_pair {r['new_pair']:.3f} ({r['distinct_new_pairs']}/50) not-copy {r['new_pair_not_copy']:.3f} "
          f"seen&new {r['seen_pair_not_copy']:.3f} confident {r['confident']:.3f} copy {r['copy']:.3f} nn/M {r['nn_over_M']:.2f}", flush=True)
    json.dump(res, open("out/compose_rf.json", "w"), indent=1)
print("DONE", flush=True)
