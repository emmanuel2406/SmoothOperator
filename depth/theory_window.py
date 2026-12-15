"""When do the 'commit to one image' and 'commit to a class' levels separate? (explains digits vs MNIST)

Symmetric simplex model: K classes x n points, every within-class pair at distance Dw, every between-class pair
at distance Db:  y_{c,i} = alpha e_c + beta f_{c,i},  beta = Dw/sqrt(2),  alpha = sqrt((Db^2 - Dw^2)/2).

Image-level law (derivation in the report): at noise r with x = y + r z, the log-weight of a within-class competitor j
relative to the source is  -Dw^2/(2r^2) - (Dw/r) g_j,  g_j ~ N(0,1) with pairwise correlation 1/2 on the simplex.
Summing n-1 such terms is a random-energy sum; in the annealed regime it equals (n-1) exp(-Dw^2/(4r^2)) at the median,
so the source keeps half the mass when
        r_img = Dw / (2 sqrt(ln(n-1)))          (leading order; other classes are farther and ignored)
The class level is the same computation one level up; measured here, not assumed.

Measured:
  (a) exact PF-ODE sampler, commit = largest sigma where posterior mass on the FINAL choice first reaches 1/2
      (the same definition as real_digits.py / real_mnist.py), median over samples;
  (b) forward-process posterior, Monte Carlo: r at which the median posterior mass on the source is 1/2;
  (c) the formula above.
Then the class/image commit ratio vs Db/Dw and n, and a prediction for the real datasets from their mean
within- and between-class distances.
"""
import json, gzip
import numpy as np, torch
from scipy.optimize import brentq

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0); rng = np.random.default_rng(0)


def simplex(K, n, Dw, Db):
    beta = Dw / np.sqrt(2); alpha = np.sqrt((Db ** 2 - Dw ** 2) / 2)
    Y = np.zeros((K * n, K + K * n), np.float32)
    for c in range(K):
        for i in range(n):
            Y[c * n + i, c] = alpha; Y[c * n + i, K + c * n + i] = beta
    return Y, np.repeat(np.arange(K), n)


def ode_commit(Y, lab, N=600, steps=240, smax=None, smin=None):
    T = torch.tensor(Y, device=DEV); sq = (T ** 2).sum(1); L = torch.tensor(lab, device=DEV)
    dmax = float(np.sqrt(((Y[:1] - Y) ** 2).sum(1)).max())
    smax = smax or 30 * dmax; smin = smin or 0.01 * dmax
    sig = np.exp(np.linspace(np.log(smax), np.log(smin), steps + 1)).tolist()
    post = lambda x, s: torch.softmax(-((x ** 2).sum(1, keepdim=True) - 2 * x @ T.T + sq[None]) / (2 * s * s), 1)
    f = lambda x, s: (x - post(x, s) @ T) / s
    x0 = T.mean(0) + smax * torch.randn(N, T.shape[1], device=DEV)
    def run(cb=None):
        x = x0.clone()
        for s, s2 in zip(sig[:-1], sig[1:]):
            if cb: cb(x, s)
            k1 = f(x, s); xe = x + (s2 - s) * k1; x = x + (s2 - s) * 0.5 * (k1 + f(xe, s2))
        return x
    fi = post(run(), smin).argmax(1); fc = L[fi]; ar = torch.arange(N, device=DEV)
    li, lc = np.full(N, np.nan), np.full(N, np.nan)
    def cb(x, s):
        P = post(x, s); mi = P[ar, fi].cpu().numpy(); mc = (P * (L[None] == fc[:, None])).sum(1).cpu().numpy()
        li[np.isnan(li) & (mi >= .5)] = s; lc[np.isnan(lc) & (mc >= .5)] = s
    run(cb)
    return float(np.median(li)), float(np.median(lc))


def forward_commit(Y, lab, M=3000):
    """r at which the median forward posterior mass on the source image (resp. its class) equals 1/2."""
    T = torch.tensor(Y, device=DEV); sq = (T ** 2).sum(1); L = torch.tensor(lab, device=DEV)
    src = torch.randint(0, len(Y), (M,), device=DEV); z = torch.randn(M, T.shape[1], device=DEV)
    def med(r, cls):
        x = T[src] + r * z
        P = torch.softmax(-((x ** 2).sum(1, keepdim=True) - 2 * x @ T.T + sq[None]) / (2 * r * r), 1)
        m = (P * (L[None] == L[src][:, None])).sum(1) if cls else P[torch.arange(M, device=DEV), src]
        return float(m.median()) - 0.5
    dmax = float(np.sqrt(((Y[:1] - Y) ** 2).sum(1)).max())
    return tuple(brentq(lambda r: med(r, c), 1e-3 * dmax, 5 * dmax, xtol=1e-4) for c in (False, True))


res = []
K, Dw = 10, 1.0
for n in [10, 50, 200]:
    for ratio in [1.1, 1.4, 2.0, 3.0]:
        Y, lab = simplex(K, n, Dw, ratio * Dw)
        oi, oc = ode_commit(Y, lab); fi_, fc_ = forward_commit(Y, lab)
        formula = Dw / (2 * np.sqrt(np.log(n - 1)))
        res.append(dict(n=n, K=K, Db_over_Dw=ratio, ode_img=oi, ode_cls=oc, fwd_img=fi_, fwd_cls=fc_, formula_img=formula,
                        ode_ratio=oc / oi, fwd_ratio=fc_ / fi_))
        print(f"n={n:3d} Db/Dw={ratio}: image commit ODE {oi:.3f} fwd {fi_:.3f} formula {formula:.3f} | class commit ODE {oc:.3f} "
              f"fwd {fc_:.3f} | class/image ratio ODE {oc/oi:.2f} fwd {fc_/fi_:.2f}", flush=True)


# ---- real datasets: mean within/between distances -> simplex with the same n, K, Dw, Db ----
def idx(path):
    b = gzip.open(path).read(); nd = b[3]; shape = np.frombuffer(b, ">i4", nd, 4)
    return np.frombuffer(b, np.uint8, offset=4 + 4 * nd).reshape(shape)


def stats(X, Y):
    ii = rng.choice(len(X), min(len(X), 2000), replace=False); Xs, Ys = X[ii], Y[ii]
    D = np.sqrt(np.maximum((Xs ** 2).sum(1)[:, None] - 2 * Xs @ Xs.T + (Xs ** 2).sum(1)[None], 0))
    same = Ys[:, None] == Ys[None]; off = ~np.eye(len(Xs), dtype=bool)
    return float(D[same & off].mean()), float(D[~same].mean())


from sklearn.datasets import load_digits
d = load_digits(); Xd = d.data / 16.0; Yd = d.target
tr = np.concatenate([np.random.default_rng(0).permutation(np.where(Yd == k)[0])[:100] for k in range(10)])
Xm = idx("data/mnist/train-images-idx3-ubyte.gz").reshape(-1, 784).astype(np.float32) / 255
Ym = idx("data/mnist/train-labels-idx1-ubyte.gz").astype(int)
r2 = np.random.default_rng(0); trm = np.concatenate([r2.permutation(np.where(Ym == k)[0])[:500] for k in range(10)])
measured = {"digits 8x8": (0.885, 0.442), "MNIST": (2.252, 1.571)}   # (class, image) commit from real_digits / real_mnist
real = {}
for name, X, Yl, n in [("digits 8x8", Xd[tr], Yd[tr], 100), ("MNIST", Xm[trm], Ym[trm], 500)]:
    dw, db = stats(X.astype(np.float32), Yl)
    Ys, ls = simplex(10, n, dw, db)
    oi, oc = ode_commit(Ys, ls, N=400)
    mc, mi = measured[name]
    real[name] = dict(mean_within=dw, mean_between=db, Db_over_Dw=db / dw, simplex_ode_img=oi, simplex_ode_cls=oc,
                      simplex_ratio=oc / oi, measured_img=mi, measured_cls=mc, measured_ratio=mc / mi)
    print(f"{name}: mean within {dw:.3f}, between {db:.3f} (Db/Dw {db/dw:.3f}) -> simplex predicts image {oi:.3f}, "
          f"class {oc:.3f}, ratio {oc/oi:.2f} | measured image {mi:.3f}, class {mc:.3f}, ratio {mc/mi:.2f}", flush=True)

json.dump(dict(simplex=res, real=real), open("out/theory_window.json", "w"), indent=1)
print("DONE")
