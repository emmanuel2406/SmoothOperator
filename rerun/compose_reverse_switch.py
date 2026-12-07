"""Reverse switch: per-half U-Net (no coupling) ABOVE w, dense memorising U-Net BELOW w. When does coupling matter?
If the pair is decided at high noise, late coupling should keep the unseen pairs chosen above w and only (at most)
pull samples onto training images. Compare with the forward switch (dense above, per-half below: compose_hybrid_halves)."""
import json
import numpy as np, torch
src = open("compose_global2.py").read()
exec(src.split("import os\nres = json.load")[0])
def load(m, p): m = m.to(DEV); m.load_state_dict(torch.load(p, map_location=DEV)); m.eval(); return precond(m)
Dh = load(Split("halves"), "out/compose_global_unet_halves.pt"); Dd = load(Full(UNetDense()), "out/compose_global_unet_dense.pt")
def step_(x, a, b, D):
    f = lambda y, s: (y - D(y, torch.full((len(y),), s, device=DEV))) / s
    k1 = f(x, a); xe = x + (b - a) * k1; return x + (b - a) * 0.5 * (k1 + f(xe, b))
NS_ = 600; sig = np.exp(np.linspace(np.log(SMAX), np.log(SMIN), STEPS + 1))
g = torch.Generator(device="cpu").manual_seed(1)
x = T.mean(0, keepdim=True) + SMAX * torch.randn(NS_, 1, 28, 56, generator=g).to(DEV)
idxs = [16, 20, 23, 25, 27, 29, 31, 33, 40, 60, 80]; states = {}
fwd = {round(r["w"], 4): r["halves_unet_below"] for r in json.load(open("out/compose_hybrid_halves.json"))}
res = []
with torch.no_grad():
    for i, (a, b) in enumerate(zip(sig[:-1], sig[1:])):
        if i in idxs: states[i] = x.clone()
        x = step_(x, a, b, Dh)
    states[80] = x.clone()
    for i in idxs:
        w = sig[i] if i < len(sig) else SMIN; y = states[i].clone()
        for a, b in zip(sig[i:-1], sig[i + 1:]): y = step_(y, a, b, Dd)
        r = judge_samples(y.cpu().numpy()); share = r["new_pair"] / max(r["confident"], 1e-9)
        f = fwd.get(round(float(w), 4))
        res.append(dict(w=float(w), unseen_share=share, forward_share=f, **r))
        print(f"w={w:7.3f}: halves above, dense below: unseen share {share:.3f} new {r['new_pair']:.3f} ({r['distinct_new_pairs']}/50) "
              f"conf {r['confident']:.2f} copy {r['copy']:.2f} seen&new {r['seen_pair_not_copy']:.2f} | forward switch {f if f is None else round(f, 3)}", flush=True)
json.dump(res, open("out/compose_reverse_switch.json", "w"), indent=1)
print("DONE", flush=True)
