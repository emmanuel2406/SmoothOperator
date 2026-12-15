"""Switching between two TRAINED denoisers on the two-digit images (follow-up to compose_hybrid_images.py).
Above noise w: the dense-bottleneck U-Net (memorises: 91% copies). Below w: the plain whole-image U-Net
(composes: 43% unseen pairs). Prediction as before from the state at the switch: product of each half's posterior over
digit labels (exact half posteriors at width 0.9 w, the shift fitted in compose_hybrid_images_fine), mass on unseen pairs.
Also compared with the exact -> half-exact switch at the same w."""
import json
import numpy as np, torch
src = open("compose_global.py").read()
exec(src.rsplit("res, grids = {}, {}", 1)[0])
dense = Full(UNetDense()).to(DEV); dense.load_state_dict(torch.load("out/compose_global_unet_dense.pt", map_location=DEV)); dense.eval()
plain = Split("full").to(DEV); plain.load_state_dict(torch.load("out/compose_global_unet_long.pt", map_location=DEV)); plain.eval()
Dd, Dp = precond(dense), precond(plain)
NS_ = 600
sig = np.exp(np.linspace(np.log(SMAX), np.log(SMIN), STEPS + 1))
labL, labR = torch.tensor(lab[:, 0], device=DEV), torch.tensor(lab[:, 1], device=DEV)
def post(h, TH, s):
    hf = h.reshape(len(h), -1); return torch.softmax(-((hf ** 2).sum(1, keepdim=True) - 2 * hf @ TH.T + (TH ** 2).sum(1)[None]) / (2 * s * s), 1)
onehot = lambda l: torch.nn.functional.one_hot(l, 10).float()
unseen = torch.tensor(~seen, dtype=torch.float32, device=DEV)
def step(x, a, b, D):
    f = lambda y, s: (y - D(y, torch.full((len(y),), s, device=DEV))) / s
    k1 = f(x, a); xe = x + (b - a) * k1; return x + (b - a) * 0.5 * (k1 + f(xe, b))
g = torch.Generator(device="cpu").manual_seed(1)
x = T.mean(0, keepdim=True) + SMAX * torch.randn(NS_, 1, 28, 56, generator=g).to(DEV)
idxs = [0, 16, 20, 23, 25, 27, 29, 31, 33, 40, 60]; states = {}
with torch.no_grad():
    for i, (a, b) in enumerate(zip(sig[:-1], sig[1:])):
        if i in idxs: states[i] = x.clone()
        x = step(x, a, b, Dd)
    r_all = judge_samples(x.cpu().numpy()); print(f"dense only: {r_all}", flush=True)
    res = []
    for i in idxs:
        w = sig[i]; xw = states[i]
        pL = post(xw[..., :28], TL, 0.9 * w) @ onehot(labL); pR = post(xw[..., 28:], TR, 0.9 * w) @ onehot(labR)
        pred = float(((pL @ unseen) * pR).sum(1).mean())
        y = xw.clone()
        for a, b in zip(sig[i:-1], sig[i + 1:]): y = step(y, a, b, Dp)
        r = judge_samples(y.cpu().numpy()); share = r["new_pair"] / max(r["confident"], 1e-9)
        res.append(dict(w=float(w), predicted_share=pred, measured_share=share, **r))
        print(f"w={w:7.3f}: predicted unseen share {pred:.3f} | measured {share:.3f} (new pairs {r['new_pair']:.3f}, {r['distinct_new_pairs']}/50, "
              f"confident {r['confident']:.2f}, copy {r['copy']:.2f})", flush=True)
json.dump(res, open("out/compose_hybrid_trained.json", "w"), indent=1)
print("DONE", flush=True)
