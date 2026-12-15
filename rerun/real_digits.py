"""Exact empirical score vs. switched (smoothed-below-onset) sampler on a real dataset:
scikit-learn's bundled 8x8 handwritten digits (1797 images, no download).

Training set: 1000 images (100 per digit). Held-out 797 images train a logistic-regression judge
and give the 'what a real unseen digit looks like' reference.

Sampler: probability-flow ODE in VE form, dx/dsigma = (x - D(x, s(sigma))) / sigma, Heun, log grid 30 -> 0.01.
  exact     : s(sigma) = sigma                  (empirical score; should copy training images)
  switched w: s(sigma) = max(sigma, w)          (exact above onset w, smoothed below: the posterior over
                                                 training images stops sharpening at width w)
D(x, s) = sum_k softmax(-|x - y_k|^2 / 2 s^2) y_k. Same initial noise for every w.

Measured per w: copy rate, distance to nearest training image, judge confidence (realism), whether the
digit class matches the exact sampler's output from the same noise, and the class-commit level of the
exact sampler (largest sigma after which the posterior's top class never changes).
"""
import json
import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from scipy.special import logsumexp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)
d = load_digits(); X = d.data / 16.0; Y = d.target
tr = np.concatenate([rng.permutation(np.where(Y == k)[0])[:100] for k in range(10)])
ho = np.setdiff1d(np.arange(len(X)), tr)
Xtr, Ytr, Xho, Yho = X[tr], Y[tr], X[ho], Y[ho]
judge = LogisticRegression(max_iter=5000, C=1.0).fit(Xho, Yho)
sq_tr = (Xtr ** 2).sum(1)


def post(x, s):
    lw = -(np.sum(x ** 2, 1)[:, None] - 2 * x @ Xtr.T + sq_tr[None]) / (2 * s * s)
    return np.exp(lw - logsumexp(lw, 1, keepdims=True))


def D(x, s):
    return post(x, s) @ Xtr


def nn_dist(a, B):
    return np.sqrt(np.maximum(((a ** 2).sum(1)[:, None] - 2 * a @ B.T + (B ** 2).sum(1)[None]), 0)).min(1)


N, SMAX, SMIN, STEPS = 2000, 30.0, 0.01, 300
sig = np.exp(np.linspace(np.log(SMAX), np.log(SMIN), STEPS + 1))
x0 = SMAX * rng.standard_normal((N, 64)) + Xtr.mean(0)


def sample(w, track=False):
    x = x0.copy(); hist = []
    f = lambda x, s: (x - D(x, max(s, w))) / s
    for s, s2 in zip(sig[:-1], sig[1:]):
        if track:
            P = post(x, s); cls = np.stack([P[:, Ytr == k].sum(1) for k in range(10)], 1)
            hist.append((s, cls.argmax(1), P.argmax(1)))
        k1 = f(x, s); xe = x + (s2 - s) * k1
        x = x + (s2 - s) * 0.5 * (k1 + f(xe, s2))
    return x, hist


# reference scales from real held-out digits
ho_nn_tr = nn_dist(Xho, Xtr)
COPY = 0.25                                         # far below any held-out digit's distance to train
print(f"held-out -> nearest train: median {np.median(ho_nn_tr):.3f}, min {ho_nn_tr.min():.3f}")
judge_conf_ho = judge.predict_proba(Xho).max(1)    # in-sample for the judge, upper reference

x_ex, hist = sample(0.0, track=True)
final_cls = judge.predict(x_ex)
cm = json.load(open("out/real_digits_commit.json"))   # from digits_commit.py (posterior mass >= 0.5)

WS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.25, 1.5, 2.0, 3.0]
res, outs = {}, {}
for w in WS:
    x = x_ex if w == 0 else sample(w)[0]
    outs[w] = x
    dn = nn_dist(x, Xtr); dho = nn_dist(x, Xho)
    pr = judge.predict_proba(x); cls = pr.argmax(1)
    novel = dn > COPY
    var = np.mean([np.sqrt(((x[cls == k][:, None] - x[cls == k][None]) ** 2).sum(-1)).mean() for k in range(10) if (cls == k).sum() > 1])
    res[w] = dict(copy=float((~novel).mean()), nn_train_median=float(np.median(dn)), nn_heldout_median=float(np.median(dho)),
                  judge_conf=float(pr.max(1).mean()), confident=float((pr.max(1) > 0.9).mean()),
                  same_class_as_exact=float((cls == final_cls).mean()),
                  novel_and_confident=float((novel & (pr.max(1) > 0.9)).mean()),
                  within_class_variety=float(var))
    print(f"w={w:4.2f}  copy {res[w]['copy']:.3f}  nn_train {res[w]['nn_train_median']:.3f}  nn_heldout {res[w]['nn_heldout_median']:.3f}"
          f"  conf {res[w]['judge_conf']:.3f}  >0.9 {res[w]['confident']:.3f}  same_class {res[w]['same_class_as_exact']:.3f}"
          f"  novel&conf {res[w]['novel_and_confident']:.3f}  variety {res[w]['within_class_variety']:.2f}", flush=True)

train_var = np.mean([np.sqrt(((Xtr[Ytr == k][:, None] - Xtr[Ytr == k][None]) ** 2).sum(-1)).mean() for k in range(10)])
json.dump(dict(widths=WS, results={str(k): v for k, v in res.items()}, copy_threshold=COPY,
               heldout_nn_train_median=float(np.median(ho_nn_tr)), heldout_judge_conf=float(judge_conf_ho.mean()),
               train_within_class_variety=float(train_var),
               commit=cm),
          open("out/real_digits_results.json", "w"), indent=1)

# figure: metrics vs w, and samples (same noise) for a few w, with nearest training image under exact
fig, ax = plt.subplots(1, 2, figsize=(13, 4.2))
wx = [max(w, 0.05) for w in WS]
for key, lab in [("copy", "copies of a training image"), ("same_class_as_exact", "same digit as exact sampler (same noise)"),
                 ("confident", "judge confidence > 0.9"), ("novel_and_confident", "new AND confident")]:
    ax[0].plot(wx, [res[w][key] for w in WS], "o-", label=lab)
for key, c, l in [("training_image", "#55a868", "exact sampler commits to one image (IQR)"),
                  ("digit_class", "#c44e52", "exact sampler commits to a digit (IQR)")]:
    lo, hi = cm[key]["q25"], cm[key]["q75"]
    ax[0].axvspan(lo, hi, color=c, alpha=.15, label=l)
ax[0].set_xscale("log"); ax[0].set_xlabel("smoothing onset / width w (w=0 plotted at 0.05 = exact)"); ax[0].legend(fontsize=8)
ax[0].set_title("Real digits: exact score copies; smoothing below the right onset makes new digits")
show = [0.0, 0.3, 0.5, 0.7, 1.0, 1.5, 3.0]; idx = np.arange(12)
ims = [Xtr[post(x_ex[idx], 1e-3).argmax(1)]] + [outs[w][idx] for w in show]
labels = ["nearest train"] + [f"w={w}" for w in show]
canvas = np.ones((len(ims) * 9, len(idx) * 9))
for r, im in enumerate(ims):
    for c in range(len(idx)): canvas[r * 9:r * 9 + 8, c * 9:c * 9 + 8] = 1 - np.clip(im[c].reshape(8, 8), 0, 1)
ax[1].imshow(canvas, cmap="gray", vmin=0, vmax=1); ax[1].set_yticks([r * 9 + 4 for r in range(len(ims))]); ax[1].set_yticklabels(labels)
ax[1].set_xticks([]); ax[1].set_title("same 12 noise seeds; top row = training image the exact sampler copies")
fig.tight_layout(); fig.savefig("out/real_digits.png", dpi=150)
