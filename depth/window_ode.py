"""Where does the window law's 15-25% shortfall on real data come from? (follow-up to theory_rem.py)

For each dataset (8x8 digits, MNIST pixels, MNIST latents from latent_sweep.py) compare four estimates of the
image-commit and class-commit noise levels:
  law_mean   corrected one-level law with mean distances: img = Dw c(n), cls = sqrt(Db^2 - Dw^2) c(K)  (symmetric simplex)
  annealed   same random-energy idea with the real distances: median over sources of the r solving
             sum_j exp(-d_j^2 / (4 r^2)) = 1 over competitors (image); class: own-class mass = 1/2 with weights exp(-d^2/4r^2)
  fwd_real   exact forward posterior on the real points: x = y_src + r z, median mass on source image / class = 1/2
  ode        measured exact-sampler commit (posterior mass on the final choice first reaches 1/2), from earlier runs
law_mean -> fwd_real isolates 'real data is not a symmetric simplex'; fwd_real -> ode isolates 'ODE paths commit later
than the forward posterior'.
"""
import json, gzip, glob
import numpy as np, torch
from scipy.optimize import brentq
from sklearn.datasets import load_digits

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0); rng = np.random.default_rng(0)
rem = json.load(open("out/theory_rem.json")); kk, dd = rem["fit_rem"]["k"], rem["fit_rem"]["d"]
cfun = lambda N: 1 / (2 * np.sqrt(np.log(N - 1) - kk * np.log(np.log(N - 1)) + dd))


def idx(path):
    b = gzip.open(path).read(); nd = b[3]; shape = np.frombuffer(b, ">i4", nd, 4)
    return np.frombuffer(b, np.uint8, offset=4 + 4 * nd).reshape(shape)


def analyse(name, X, Y, ode_img, ode_cls, M=600):
    X = X.astype(np.float32); n = int(np.bincount(Y).min())
    T = torch.tensor(X, device=DEV); sq = (T ** 2).sum(1); L = torch.tensor(Y, device=DEV)
    src = torch.tensor(rng.choice(len(X), M, replace=False), device=DEV)
    D2 = ((T[src] ** 2).sum(1, keepdim=True) - 2 * T[src] @ T.T + sq[None]).clamp_min(0)       # M x n_train
    same = L[None] == L[src][:, None]
    ii = rng.choice(len(X), min(2000, len(X)), replace=False)
    Ds = np.sqrt(np.maximum(D2.cpu().numpy(), 0)); dw = float(Ds[same.cpu().numpy() & (Ds > 0)].mean()); db = float(Ds[~same.cpu().numpy()].mean())
    law_img, law_cls = dw * cfun(n), np.sqrt(max(db * db - dw * dw, 0)) * cfun(10)
    # annealed with real distances
    def ann_img(r):
        w = torch.exp(-D2 / (4 * r * r)); w[torch.arange(M), src] = 0
        return float(torch.log(w.sum(1)).median())
    def ann_cls(r):
        w = torch.exp(-D2 / (4 * r * r)); own = (w * same).sum(1); return float((own / w.sum(1)).median()) - 0.5
    scale = float(np.sqrt(D2.median().item()))
    a_img = brentq(ann_img, 1e-3 * scale, 5 * scale, xtol=1e-4 * scale)
    a_cls = brentq(ann_cls, 1e-3 * scale, 5 * scale, xtol=1e-4 * scale)
    # exact forward posterior on real points
    z = torch.randn(M, X.shape[1], device=DEV)
    def fwd(r, cls):
        x = T[src] + r * z
        P = torch.softmax(-((x ** 2).sum(1, keepdim=True) - 2 * x @ T.T + sq[None]) / (2 * r * r), 1)
        m = (P * same).sum(1) if cls else P[torch.arange(M, device=DEV), src]
        return float(m.median()) - 0.5
    f_img = brentq(lambda r: fwd(r, False), 1e-3 * scale, 5 * scale, xtol=1e-4 * scale)
    f_cls = brentq(lambda r: fwd(r, True), 1e-3 * scale, 5 * scale, xtol=1e-4 * scale)
    row = dict(name=name, n_per_class=n, Dw=dw, Db=db, Db_over_Dw=db / dw,
               img=dict(law_mean=law_img, annealed=a_img, fwd_real=f_img, ode=ode_img),
               cls=dict(law_mean=law_cls, annealed=a_cls, fwd_real=f_cls, ode=ode_cls))
    row["ratio"] = {k: row["cls"][k] / row["img"][k] for k in row["img"]}
    print(f"{name:18s} Db/Dw {db/dw:.3f} | image: law {law_img:.3f} annealed {a_img:.3f} fwd {f_img:.3f} ODE {ode_img:.3f} | "
          f"class: law {law_cls:.3f} annealed {a_cls:.3f} fwd {f_cls:.3f} ODE {ode_cls:.3f} | ratio: " +
          " ".join(f"{k} {v:.2f}" for k, v in row["ratio"].items()), flush=True)
    return row


res = []
d = load_digits(); Xd = d.data / 16.0; Yd = d.target
tr = np.concatenate([np.random.default_rng(0).permutation(np.where(Yd == k)[0])[:100] for k in range(10)])
cd = json.load(open("out/real_digits_commit.json"))
res.append(analyse("digits 8x8", Xd[tr], Yd[tr], cd["training_image"]["median"], cd["digit_class"]["median"], M=1000))
Xm = idx("data/mnist/train-images-idx3-ubyte.gz").reshape(-1, 784).astype(np.float32) / 255
Ym = idx("data/mnist/train-labels-idx1-ubyte.gz").astype(int)
r2 = np.random.default_rng(0); perm = [r2.permutation(np.where(Ym == k)[0]) for k in range(10)]
trm = np.concatenate([p[:500] for p in perm])
cm = json.load(open("out/real_mnist_results.json"))["commit"]
res.append(analyse("MNIST pixels", Xm[trm], Ym[trm], cm["training_image"]["median"], cm["digit_class"]["median"]))
sw = json.load(open("out/latent_sweep.json"))
for nm, r in sw.items():
    z = np.load(f"out/latent_codes_{nm}.npz")
    res.append(analyse("latent " + nm, z["Z"], z["Y"], r["commit"]["img"], r["commit"]["cls"]))
json.dump(res, open("out/window_ode.json", "w"), indent=1)
# summary: average ratios
for key in ["img", "cls"]:
    s = np.array([[r[key]["fwd_real"] / r[key]["law_mean"], r[key]["ode"] / r[key]["fwd_real"], r[key]["ode"] / r[key]["law_mean"]] for r in res])
    print(f"{key}: fwd_real/law_mean median {np.median(s[:,0]):.2f} | ode/fwd_real median {np.median(s[:,1]):.2f} | ode/law median {np.median(s[:,2]):.2f}", flush=True)
print("DONE", flush=True)
