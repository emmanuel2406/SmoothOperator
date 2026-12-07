"""Must the blocks match the parts exactly, or only respect their boundaries? (follow-up to theory_compose.py)
Block-local exact denoiser (whole path) on the shared-parts data (a_c, a_s, a_i) = (3, 3, 1), with blocks:
  aligned        class | style | image
  merged         class+style | image                       (too coarse: no boundary between the parts)
  split_parts    class[:5] | class[5:] | style[:5] | style[5:] | image   (too fine: each part cut in two)
  split_image    class | style | image[:250] | image[250:]  (finer only inside the per-image detail)
  random_image   class | style | image cut into 2 random-direction halves
Measured as before, plus 'new image detail' = image coefficients not a copy of one training image's detail."""
import json
import numpy as np, torch
src = open("theory_compose.py").read().replace('DEV = "mps" if torch.backends.mps.is_available() else "cpu"', 'DEV = "cpu"')
exec(src.split("res = {}")[0])
ac, as_, ai = 3.0, 3.0, 1.0
Y = build(ac, as_, ai); T = torch.tensor(Y, dtype=torch.float64); I = np.eye(dim)
c, s_, im = np.arange(K), np.arange(K, K + S), np.arange(K + S, dim)
Q = np.linalg.qr(rng.standard_normal((n, n)))[0]
cfgs = {"aligned": [c, s_, im], "merged": [np.r_[c, s_], im], "split_parts": [c[:5], c[5:], s_[:5], s_[5:], im],
        "split_image": [c, s_, im[:250], im[250:]], "random_image": "special"}
smax, smin = 30 * float(np.sqrt(2 * (ac * ac + as_ * as_ + ai * ai))), 0.01
sig = np.exp(np.linspace(np.log(smax), np.log(smin), STEPS + 1))
torch.manual_seed(0); x0 = T.mean(0) + smax * torch.randn(N, dim, dtype=torch.float64)
res = {}
for nm, bl in cfgs.items():
    if nm == "random_image":
        Bs = [torch.tensor(I[:, c]), torch.tensor(I[:, s_]), torch.tensor(I[:, im] @ Q[:, :250]), torch.tensor(I[:, im] @ Q[:, 250:])]
    else:
        Bs = [torch.tensor(I[:, b]) for b in bl]
    TB = [(T @ B, ((T @ B) ** 2).sum(1)) for B in Bs]
    def D(x, s):
        o = torch.zeros_like(x)
        for B, (tb, tq) in zip(Bs, TB):
            xb = x @ B; P = torch.softmax(-((xb ** 2).sum(1, keepdim=True) - 2 * xb @ tb.T + tq[None]) / (2 * s * s), 1)
            o = o + (P @ tb) @ B.T
        return o
    x = x0.clone()
    for a, b in zip(sig[:-1], sig[1:]):
        f = lambda x, s: (x - D(x, s)) / s
        k1 = f(x, a); xe = x + (b - a) * k1; x = x + (b - a) * 0.5 * (k1 + f(xe, b))
    m = measure(x, ac, as_, ai, np.zeros(N, int), np.zeros(N, int))
    xi = x.numpy()[:, K + S:] / ai; srt = np.sort(xi, 1)
    m["image_detail_copy"] = float(((srt[:, -1] >= 0.9) & (srt[:, -2] <= 0.1)).mean())
    m["image_two_halves"] = float(((srt[:, -1] >= 0.9) & (srt[:, -2] >= 0.9)).mean())
    res[nm] = m
    print(f"{nm:13s}: class_clean {m['class_clean']:.2f} style_clean {m['style_clean']:.2f} NEW COMBO {m['new_combo']:.3f} ({m['distinct_new_combos']}/50) "
          f"| image detail: single copy {m['image_detail_copy']:.2f}, stitched from two images {m['image_two_halves']:.2f}", flush=True)
json.dump(res, open("out/theory_granularity.json", "w"), indent=1)
print("DONE", flush=True)
