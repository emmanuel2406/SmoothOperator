"""Switching on real images (follow-up to theory_hybrid_pred.py). Two-digit data of compose_images.py.
Sampler: exact empirical denoiser above noise w, half-by-half exact denoiser below. No training needed (CPU).
Prediction at the switch, from the state x(w): each half's posterior over its digit label,
   pL(l) = sum over training left halves of digit l of softmax(-|xL - yL_j|^2 / 2w^2), same for the right half,
   predicted new-pair share of confident samples = sum over unseen (l, r) of pL(l) pR(r)   (averaged over samples).
Measured: new pairs / confident (judge as before)."""
import json
import numpy as np, torch
src = open("compose_images.py").read().replace('DEV = "mps" if torch.backends.mps.is_available() else "cpu"', 'DEV = "cpu"')
exec(src.split("class FiLMConv")[0])
torch.set_num_threads(2)
SMAX, SMIN, STEPS, NS = 80.0, 0.002, 80, 600
sig = np.exp(np.linspace(np.log(SMAX), np.log(SMIN), STEPS + 1))
labL, labR = torch.tensor(lab[:, 0]), torch.tensor(lab[:, 1])
def post(h, TH, s):
    hf = h.reshape(len(h), -1); return torch.softmax(-((hf ** 2).sum(1, keepdim=True) - 2 * hf @ TH.T + (TH ** 2).sum(1)[None]) / (2 * s * s), 1)
def D_exact(x, s):
    xf = x.reshape(len(x), -1); P = torch.softmax(-((xf ** 2).sum(1, keepdim=True) - 2 * xf @ Tf.T + Tsq[None]) / (2 * s * s), 1)
    return (P @ Tf).view_as(x)
def D_half(x, s):
    return torch.cat([(post(x[..., :28], TL, s) @ TL).view_as(x[..., :28]), (post(x[..., 28:], TR, s) @ TR).view_as(x[..., 28:])], -1)
g = torch.Generator().manual_seed(1)
x0 = T.mean(0, keepdim=True) + SMAX * torch.randn(NS, 1, 28, 56, generator=g)
def step(x, a, b, D):
    f = lambda y, s: (y - D(y, s)) / s
    k1 = f(x, a); xe = x + (b - a) * k1; return x + (b - a) * 0.5 * (k1 + f(xe, b))
onehot = lambda l: torch.nn.functional.one_hot(l, 10).double()
unseen = torch.tensor(~seen, dtype=torch.float64)
res = []
x = x0.clone(); idxs = list(range(21, 35)); states = {}
for i, (a, b) in enumerate(zip(sig[:-1], sig[1:])):
    if i in idxs: states[i] = x.clone()
    x = step(x, a, b, D_exact)
for i in idxs:
    w = sig[i]; xw = states[i]
    pL = post(xw[..., :28], TL, w).double() @ onehot(labL); pR = post(xw[..., 28:], TR, w).double() @ onehot(labR)
    pred = float(((pL @ unseen) * pR).sum(1).mean())
    y = xw.clone()
    for a, b in zip(sig[i:-1], sig[i + 1:]): y = step(y, a, b, D_half)
    r = judge_samples(y.numpy()); share = r["new_pair"] / max(r["confident"], 1e-9)
    res.append(dict(w=float(w), predicted_share=pred, measured_share=share, **r))
    print(f"w={w:7.3f}: predicted unseen share {pred:.3f} | measured {share:.3f} (new pairs {r['new_pair']:.3f}, {r['distinct_new_pairs']}/50, "
          f"confident {r['confident']:.2f}, copy {r['copy']:.2f})", flush=True)
json.dump(res, open("out/compose_hybrid_images_fine.json", "w"), indent=1)
print("DONE", flush=True)
