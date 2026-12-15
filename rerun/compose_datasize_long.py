"""Does more data stop the dense U-Net from memorising, and does it then compose? Same two-digit setup, but PER images
per seen pair (default 40 -> 2000 training images; earlier runs used 10 -> 500). Trains unet_dense (memorised at 10/pair:
91% copies, 1% unseen) and the plain whole-image U-Net (control), 12k steps each, same recipe. Usage: python compose_datasize.py [PER]"""
import sys, json, time, os
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
PER = int(sys.argv[1]) if len(sys.argv) > 1 else 40
CKS = [24000, 48000]
data_src = open("compose_images.py").read().split("class FiLMConv")[0].replace("X, lab = make(np.argwhere(seen), 10)", f"X, lab = make(np.argwhere(seen), {PER})")
exec(data_src)
unet_src = open("compose_unet.py").read().split('exec(open("compose_images.py").read().split("class FiLMConv")[0])')[1].split("res, grids = {}, {}")[0]
exec(unet_src)
g2 = open("compose_global2.py").read()
exec(g2[g2.index("class UNetDense"):g2.index("import os\nres = json.load")])
OUT = f"out/compose_datasize_{PER}_long.json"
res = json.load(open(OUT)) if os.path.exists(OUT) else {}
for nm, mk in [("unet_dense", lambda: Full(UNetDense()))]:
    if nm in res: print(f"{nm} done, skipped", flush=True); continue
    torch.manual_seed(0); model = mk().to(DEV); opt = torch.optim.Adam(model.parameters(), 2e-4); D = precond(model); t0 = time.time()
    res[nm] = {}; step = 0
    for ck in CKS:
        model.train()
        while step < ck:
            y = T[torch.randint(0, n, (64,), device=DEV)]
            s = torch.exp(torch.randn(64, device=DEV) * 1.2 - 1.2)
            w = (s ** 2 + sd ** 2) / (s * sd) ** 2
            loss = (w.view(-1, 1, 1, 1) * (D(y + s.view(-1, 1, 1, 1) * torch.randn_like(y), s) - y) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
            if step % 6000 == 0: print(f"{nm} step {step} loss {float(loss.detach()):.3f} ({time.time()-t0:.0f}s)", flush=True)
        model.eval(); torch.save(model.state_dict(), f"out/compose_datasize_{PER}_{nm}_{ck}.pt")
        with torch.no_grad(): xs = sample(D)
        r = judge_samples(xs); r["unseen_share"] = r["new_pair"] / max(r["confident"], 1e-9); res[nm][ck] = r
        print(f"{nm} PER={PER} step {ck}: unseen share {r['unseen_share']:.3f} new {r['new_pair']:.3f} ({r['distinct_new_pairs']}/50) "
              f"conf {r['confident']:.2f} copy {r['copy']:.3f} seen&new {r['seen_pair_not_copy']:.2f} nn/M {r['nn_over_M']:.2f}", flush=True)
        json.dump(res, open(OUT, "w"), indent=1)
    json.dump(res, open(OUT, "w"), indent=1)
print("DONE", flush=True)
