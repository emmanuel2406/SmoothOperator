"""Reverse switch with the EXACT whole-image denoiser below w (theory: x(s) = y + (x - y) s / w ends on the nearest
training image y for any w > 0, so no unseen pair should survive at any w). Also the dense net's low-noise denoising error.
Original: Reverse switch: per-half U-Net (no coupling) ABOVE w, dense memorising U-Net BELOW w. When does coupling matter?
If the pair is decided at high noise, late coupling should keep the unseen pairs chosen above w and only (at most)
pull samples onto training images. Compare with the forward switch (dense above, per-half below: compose_hybrid_halves)."""
import json
import numpy as np, torch
src = open("compose_global2.py").read()
exec(src.split("import os\nres = json.load")[0])
def load(m, p): m = m.to(DEV); m.load_state_dict(torch.load(p, map_location=DEV)); m.eval(); return precond(m)
Dh = load(Split("halves"), "out/compose_global_unet_halves.pt"); Dd = load(Full(UNetDense()), "out/compose_global_unet_dense.pt")
def D_exact(x, s):
    s = float(s[0]); xf = x.reshape(len(x), -1)
    P = torch.softmax(-((xf ** 2).sum(1, keepdim=True) - 2 * xf @ Tf.T + Tsq[None]) / (2 * s * s), 1)
    return (P @ Tf).view_as(x)
Dtrained = Dd; Dd = D_exact
def step_(x, a, b, D):
    f = lambda y, s: (y - D(y, torch.full((len(y),), s, device=DEV))) / s
    k1 = f(x, a); xe = x + (b - a) * k1; return x + (b - a) * 0.5 * (k1 + f(xe, b))
NS_ = 600; sig = np.exp(np.linspace(np.log(SMAX), np.log(SMIN), STEPS + 1))
g = torch.Generator(device="cpu").manual_seed(1)
x = T.mean(0, keepdim=True) + SMAX * torch.randn(NS_, 1, 28, 56, generator=g).to(DEV)
idxs = [25, 31, 40, 50, 60, 70, 75, 80]; states = {}
fwd = {round(r["w"], 4): r["unseen_share"] for r in json.load(open("out/compose_reverse_switch.json"))}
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
        print(f"w={w:7.3f}: halves above, EXACT below: unseen share {share:.3f} new {r['new_pair']:.3f} ({r['distinct_new_pairs']}/50) "
              f"conf {r['confident']:.2f} copy {r['copy']:.2f} seen&new {r['seen_pair_not_copy']:.2f} | trained dense below {f if f is None else round(f, 3)}", flush=True)
json.dump(res, open("out/compose_reverse_exact.json", "w"), indent=1)
# how close is the trained dense net to the exact denoiser at low noise, on the final (unseen-pair) samples?
with torch.no_grad():
    for s_ in [2.0, 1.0, 0.4, 0.2, 0.1, 0.03]:
        sv = torch.full((len(x),), s_, device=DEV); xn = x + s_ * torch.randn_like(x)
        de, dt = D_exact(xn, sv), Dtrained(xn, sv)
        frac = float(((dt - xn) * (de - xn)).sum() / ((de - xn) ** 2).sum())
        print(f"s={s_:5.2f}: trained dense moves {frac:.3f} of the way the exact denoiser moves toward the nearest training image", flush=True)
print("DONE", flush=True)
