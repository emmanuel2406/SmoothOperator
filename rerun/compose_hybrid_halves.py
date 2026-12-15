"""Causal check of the coupling explanation (compose_coupling): the plain whole-image U-Net couples the halves a little
(0.12-0.24) and the trained switch falls 0.07 below the prediction at w = 1.3-2.2. Replace it below w with a U-Net that
CANNOT couple them (Split('halves'): one U-Net applied to each half separately, 12k steps, same recipe). Prediction:
the gap closes to the exact-half level (within ~0.02)."""
import json, os, time
import numpy as np, torch
src = open("compose_global2.py").read()
exec(src.split("import os\nres = json.load")[0])
PT = "out/compose_global_unet_halves.pt"
halves = Split("halves").to(DEV); Dh = precond(halves)
if os.path.exists(PT): halves.load_state_dict(torch.load(PT, map_location=DEV))
else:
    torch.manual_seed(0); opt = torch.optim.Adam(halves.parameters(), 2e-4); t0 = time.time(); halves.train()
    for step in range(12000):
        y = T[torch.randint(0, n, (64,), device=DEV)]
        s = torch.exp(torch.randn(64, device=DEV) * 1.2 - 1.2)
        w = (s ** 2 + sd ** 2) / (s * sd) ** 2
        loss = (w.view(-1, 1, 1, 1) * (Dh(y + s.view(-1, 1, 1, 1) * torch.randn_like(y), s) - y) ** 2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 2000 == 1999: print(f"step {step+1} loss {float(loss):.3f} ({time.time()-t0:.0f}s)", flush=True)
    torch.save(halves.state_dict(), PT)
halves.eval()
dense = Full(UNetDense()).to(DEV); dense.load_state_dict(torch.load("out/compose_global_unet_dense.pt", map_location=DEV)); dense.eval()
Dd = precond(dense)
def step_(x, a, b, D):
    f = lambda y, s: (y - D(y, torch.full((len(y),), s, device=DEV))) / s
    k1 = f(x, a); xe = x + (b - a) * k1; return x + (b - a) * 0.5 * (k1 + f(xe, b))
NS_ = 600; sig = np.exp(np.linspace(np.log(SMAX), np.log(SMIN), STEPS + 1))
g = torch.Generator(device="cpu").manual_seed(1)
x = T.mean(0, keepdim=True) + SMAX * torch.randn(NS_, 1, 28, 56, generator=g).to(DEV)   # same start as compose_hybrid_trained
idxs = [0, 16, 20, 23, 25, 27, 29, 31, 33, 40, 60]; states = {}
prev = {round(r["w"], 4): r for r in json.load(open("out/compose_hybrid_trained.json"))}
half_ex = {round(r["w"], 4): r["half_exact_below"] for r in json.load(open("out/compose_hybrid_trained_half.json"))}
res = []
with torch.no_grad():
    for i, (a, b) in enumerate(zip(sig[:-1], sig[1:])):
        if i in idxs: states[i] = x.clone()
        x = step_(x, a, b, Dd)
    for i in idxs:
        w = sig[i]; y = states[i].clone()
        for a, b in zip(sig[i:-1], sig[i + 1:]): y = step_(y, a, b, Dh)
        r = judge_samples(y.cpu().numpy()); share = r["new_pair"] / max(r["confident"], 1e-9); p = prev[round(float(w), 4)]
        he = half_ex.get(round(float(w), 4))
        res.append(dict(w=float(w), predicted=p["predicted_share"], halves_unet_below=share, plain_unet_below=p["measured_share"], exact_half_below=he, **r))
        print(f"w={w:7.3f}: predicted {p['predicted_share']:.3f} | halves U-Net below {share:.3f} (conf {r['confident']:.2f}, copy {r['copy']:.2f}) "
              f"| plain U-Net below {p['measured_share']:.3f} | exact half below {he if he is None else round(he, 3)}", flush=True)
json.dump(res, open("out/compose_hybrid_halves.json", "w"), indent=1)
print("DONE", flush=True)
