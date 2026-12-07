"""Reconcile our 'temperature floor never interpolates' with Zhou, Zhang & Wright (arXiv:2601.19285), who report
interpolation from temperature smoothing.

Empirical denoiser D(x, s) = sum_j w_j y_j with weights from logits -|x - y_j|^2 / (2 s^2), then:
  exact      w ~ exp(logit)
  floor      (ours) logits at width max(s, w0): exp(-|x-y|^2 / (2 max(s,w0)^2))     -> mean shift to KDE modes
  zhou       temperature T = max(s_c / s, 1): exp(logit / T) = exp(-|x-y|^2 / (2 s s_c)) below s_c, all points
  zhou_knn   same, softmax restricted to the k nearest training points (k = 2, 3)
PF-ODE dx/ds = (x - D(x, s))/s, Heun on a log grid, from s = 20 down to s_min in {1e-2, 1e-3, 1e-4}.
Data: (A) 2 points at +-1 in 1-D; (B) the 7-point 2-D set of theory_small.py's T1 (spread cluster).
Measured: share of samples farther than 0.05 from every point ('off-data'), and their spread.
Prediction: zhou's effective width sqrt(s s_c) -> 0 as s -> 0, so its interpolants should drift back to the data
as s_min -> 0 (slowly); the floor converges to fixed KDE modes and the exact score to the points.
"""
import json
import numpy as np

rng = np.random.default_rng(0)


def D(x, s, Y, kind, w0=None, sc=None, k=None):
    d2 = ((x[:, None, :] - Y[None]) ** 2).sum(-1)
    if kind == "exact": lg = -d2 / (2 * s * s)
    elif kind == "floor": lg = -d2 / (2 * max(s, w0) ** 2)
    else:
        lg = -d2 / (2 * s * sc) if s < sc else -d2 / (2 * s * s)
        if kind == "zhou_knn":
            k = min(k, d2.shape[1]); kth = np.partition(d2, k - 1, axis=1)[:, k - 1:k]
            lg = np.where(d2 <= kth, lg, -np.inf)
    lg = lg - lg.max(1, keepdims=True); w = np.exp(lg); w /= w.sum(1, keepdims=True)
    return w @ Y


def sample(Y, kind, smin, n=4000, steps=600, **kw):
    sg = np.exp(np.linspace(np.log(20), np.log(smin), steps + 1))
    x = Y.mean(0) + 20 * rng.standard_normal((n, Y.shape[1]))
    f = lambda x, s: (x - D(x, s, Y, kind, **kw)) / s
    for s, s2 in zip(sg[:-1], sg[1:]):
        k1 = f(x, s); xe = x + (s2 - s) * k1; x = x + (s2 - s) * 0.5 * (k1 + f(xe, s2))
    return x


def stats(x, Y):
    dmin = np.sqrt(((x[:, None] - Y[None]) ** 2).sum(-1)).min(1)
    off = dmin > 0.05
    return dict(off_data=float(off.mean()), off_median_dist=float(np.median(dmin[off])) if off.any() else 0.0,
                distinct=int(len(np.unique(np.round(x[off], 2), axis=0))) if off.any() else 0)


sets = {"two_points_1d": np.array([[-1.0], [1.0]]),
        "seven_points_2d": np.array([[0, 0], [1, 0.2], [0.4, 1.1], [-0.9, 0.6], [3.0, 3.0], [3.6, 2.6], [2.8, 3.7]], float)}
res = []
for nm, Y in sets.items():
    for smin in [1e-2, 1e-3, 1e-4]:
        steps = int(200 * np.log(20 / smin) / np.log(10))
        for kind, kw in [("exact", {}), ("floor", dict(w0=0.5)), ("floor", dict(w0=1.0)), ("zhou", dict(sc=0.5)),
                         ("zhou", dict(sc=1.0)), ("zhou", dict(sc=2.0)),
                         ("zhou_knn", dict(sc=0.5, k=2)), ("zhou_knn", dict(sc=1.0, k=3))]:
            x = sample(Y, kind, smin, steps=steps, **kw); st = stats(x, Y)
            res.append(dict(data=nm, s_min=smin, kind=kind, **kw, **st))
            print(f"{nm:15s} s_min={smin:.0e} {kind:9s} {kw}: off-data {st['off_data']:.3f}  median dist of off-data {st['off_median_dist']:.3f}  "
                  f"distinct {st['distinct']}", flush=True)
json.dump(res, open("out/theory_zhou.json", "w"), indent=1)
print("DONE", flush=True)
