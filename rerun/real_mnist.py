"""MNIST version of real_digits.py: exact empirical score vs. switched sampler (exact above onset w,
posterior over training images stops sharpening below w).

Training set for the score: 5000 MNIST training images (500 per digit). Judge: MLP trained on 20000 other
MNIST training images. Reference 'real unseen digits': the 10000 test images.
Sampler: PF-ODE dx/dsigma = (x - D(x, max(sigma, w))) / sigma, Heun, log grid, same noise for every w.
Also measures where the exact sampler commits (posterior mass >= 0.5) to its final digit class and to its
final training image.
"""
import gzip, json, time, os, pickle
import torch
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
import numpy as np
from scipy.special import logsumexp
from sklearn.neural_network import MLPClassifier
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def idx(path):
    b = gzip.open(path).read()
    nd = b[3]; shape = np.frombuffer(b, ">i4", nd, 4)
    return np.frombuffer(b, np.uint8, offset=4 + 4 * nd).reshape(shape)


Xall = idx("data/mnist/train-images-idx3-ubyte.gz").reshape(-1, 784).astype(np.float32) / 255
Yall = idx("data/mnist/train-labels-idx1-ubyte.gz").astype(int)
Xte = idx("data/mnist/t10k-images-idx3-ubyte.gz").reshape(-1, 784).astype(np.float32) / 255
rng = np.random.default_rng(0)
perm = [rng.permutation(np.where(Yall == k)[0]) for k in range(10)]
tr = np.concatenate([p[:500] for p in perm]); jd = np.concatenate([p[500:2500] for p in perm])
Xtr, Ytr = Xall[tr], Yall[tr]
t = time.time()
if os.path.exists("out/mnist_judge.pkl"):
    judge = pickle.load(open("out/mnist_judge.pkl", "rb"))
else:
    judge = MLPClassifier(hidden_layer_sizes=(256,), max_iter=40, random_state=0).fit(Xall[jd], Yall[jd])
    pickle.dump(judge, open("out/mnist_judge.pkl", "wb"))
print(f"judge ready in {time.time()-t:.0f}s", flush=True)
Ttr = torch.tensor(Xtr, device=DEV); Tsq = (Ttr ** 2).sum(1); TY = torch.tensor(Ytr, device=DEV)


def post(x, s):   # x: torch (n,784) on DEV; softmax over training images at width s
    lw = -((x ** 2).sum(1, keepdim=True) - 2 * x @ Ttr.T + Tsq[None]) / (2 * float(s) ** 2)
    return torch.softmax(lw, 1)


def D(x, s):
    return post(x, s) @ Ttr


def nn_dist(a, B, bs=500):
    sb = (B ** 2).sum(1)
    return np.concatenate([np.sqrt(np.maximum((a[i:i + bs] ** 2).sum(1)[:, None] - 2 * a[i:i + bs] @ B.T + sb[None], 0)).min(1)
                           for i in range(0, len(a), bs)])


te_nn = nn_dist(Xte, Xtr); M = float(np.median(te_nn))
COPY = 0.23 * M                                        # same ratio to the real-digit scale as in real_digits.py
print(f"test -> nearest train: median {M:.3f}, min {te_nn.min():.3f}; copy threshold {COPY:.3f}", flush=True)
judge_te = judge.predict_proba(Xte).max(1)
blur = lambda a: ((a > 0.2) & (a < 0.8)).sum(1) / np.maximum((a > 0.2).sum(1), 1)   # share of ink pixels that are grey
BLUR_REF = float(np.percentile(blur(Xte), 95))
print(f'grey-ink share: test median {np.median(blur(Xte)):.3f}, 95th pct {BLUR_REF:.3f}', flush=True)

N, SMAX, SMIN, STEPS = 1000, 60.0, 0.02, 200
sig = np.exp(np.linspace(np.log(SMAX), np.log(SMIN), STEPS + 1)).astype(np.float32)
x0 = torch.tensor((SMAX * rng.standard_normal((N, 784)) + Xtr.mean(0)).astype(np.float32), device=DEV)


def sample(w, cb=None):
    x = x0.clone()
    f = lambda x, s: (x - D(x, max(s, w))) / s
    for s, s2 in zip(sig[:-1].tolist(), sig[1:].tolist()):
        if cb: cb(x, s)
        k1 = f(x, s); xe = x + (s2 - s) * k1
        x = x + (s2 - s) * 0.5 * (k1 + f(xe, s2))
    return x


def sample_np(w, cb=None):
    return sample(w, cb).cpu().numpy()


# exact sampler + commit levels (two passes)
t = time.time()
xt = sample(0.0)
fi_t = post(xt, SMIN).argmax(1); fc_t = TY[fi_t]; x_ex = xt.cpu().numpy(); fi = fi_t.cpu().numpy()
lc, li = np.full(N, np.nan), np.full(N, np.nan)
art = torch.arange(N, device=DEV)
def cb(x, s):
    P = post(x, s); mc = (P * (TY[None] == fc_t[:, None])).sum(1).cpu().numpy(); mi = P[art, fi_t].cpu().numpy()
    lc[np.isnan(lc) & (mc >= .5)] = s; li[np.isnan(li) & (mi >= .5)] = s
sample(0.0, cb)
cm = {n: dict(median=float(np.median(l)), q25=float(np.percentile(l, 25)), q75=float(np.percentile(l, 75)))
      for n, l in [("digit_class", lc), ("training_image", li)]}
print(f"exact sampler: {time.time()-t:.0f}s; commits to digit at {cm['digit_class']}, to one image at {cm['training_image']}", flush=True)

FR = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5, 0.6, 0.8, 1.0, 1.5]   # w as a fraction of M
WS = [round(f * M, 3) for f in FR]
final_cls = judge.predict(x_ex)
res, outs = {}, {}
for w in WS:
    x = x_ex if w == 0 else sample_np(w)
    outs[w] = x
    dn = nn_dist(x, Xtr); dte = nn_dist(x, Xte)
    pr = judge.predict_proba(x); cls = pr.argmax(1); novel = dn > COPY
    sharp = blur(x) <= BLUR_REF; good = novel & sharp & (pr.max(1) > 0.9)
    var = np.mean([np.sqrt(((x[cls == k][:, None] - x[cls == k][None]) ** 2).sum(-1)).mean() for k in range(10) if (cls == k).sum() > 1])
    res[w] = dict(copy=float((~novel).mean()), nn_train_median=float(np.median(dn)), nn_test_median=float(np.median(dte)),
                  judge_conf=float(pr.max(1).mean()), confident=float((pr.max(1) > 0.9).mean()),
                  same_class_as_exact=float((cls == final_cls).mean()),
                  novel_and_confident=float((novel & (pr.max(1) > 0.9)).mean()), within_class_variety=float(var),
                  sharp=float(sharp.mean()), new_sharp_confident=float(good.mean()),
                  new_sharp_confident_same_class=float((good & (cls == final_cls)).mean()),
                  digit_hist=np.bincount(cls[good], minlength=10).tolist())
    np.save(f'out/mnist_samples_w{w:.2f}.npy', x.astype(np.float16))
    r = res[w]
    print(f"w={w:5.2f} ({w/M:.2f}M) copy {r['copy']:.3f} nn_train {r['nn_train_median']:.2f} nn_test {r['nn_test_median']:.2f}"
          f" conf {r['judge_conf']:.3f} >0.9 {r['confident']:.3f} same_class {r['same_class_as_exact']:.3f}"
          f" sharp {r['sharp']:.3f} new&sharp&conf {r['new_sharp_confident']:.3f} (same digit {r['new_sharp_confident_same_class']:.3f})"
          f" variety {r['within_class_variety']:.2f} digits {r['digit_hist']}", flush=True)

train_var = np.mean([np.sqrt(((Xtr[Ytr == k][:200][:, None] - Xtr[Ytr == k][:200][None]) ** 2).sum(-1)).mean() for k in range(10)])
json.dump(dict(widths=WS, widths_over_M=FR, M_test_nn_median=M, copy_threshold=COPY, results={str(k): v for k, v in res.items()},
               test_judge_conf=float(judge_te.mean()), test_confident=float((judge_te > .9).mean()),
               train_within_class_variety=float(train_var), commit=cm), open("out/real_mnist_results.json", "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(14, 5), gridspec_kw=dict(width_ratios=[1, 1.15]))
wx = [max(w, 0.02 * M) for w in WS]
for key, lab in [("copy", "copies of a training image"), ("same_class_as_exact", "same digit as exact sampler (same noise)"),
                 ("sharp", "as sharp as real test digits"), ("new_sharp_confident", "new, sharp AND confident"),
                 ("new_sharp_confident_same_class", "... and same digit as exact sampler")]:
    ax[0].plot(wx, [res[w][key] for w in WS], "o-", label=lab)
for key, c, l in [("training_image", "#55a868", "exact sampler commits to one image (IQR)"),
                  ("digit_class", "#c44e52", "exact sampler commits to a digit (IQR)")]:
    ax[0].axvspan(cm[key]["q25"], cm[key]["q75"], color=c, alpha=.15, label=l)
ax[0].set_xscale("log"); ax[0].set_xlabel("smoothing onset / width w (leftmost point = exact)")
ax[0].legend(fontsize=8, loc="center left"); ax[0].set_title("MNIST (pixel space): exact score copies; smoothing gives copies, 1s or blur, with no clean window", fontsize=10)
show = [WS[i] for i in (0, 4, 6, 8, 9, 10, 12)]; sel = np.arange(12)
ims = [Xtr[fi[sel]]] + [outs[w][sel] for w in show]
labels = ["nearest train"] + [f"w={w:.2f}" for w in show]
canvas = np.ones((len(ims) * 30, len(sel) * 30))
for r, im in enumerate(ims):
    for c in range(len(sel)): canvas[r * 30:r * 30 + 28, c * 30:c * 30 + 28] = 1 - np.clip(im[c].reshape(28, 28), 0, 1)
ax[1].imshow(canvas, cmap="gray", vmin=0, vmax=1); ax[1].set_yticks([r * 30 + 14 for r in range(len(ims))]); ax[1].set_yticklabels(labels)
ax[1].set_xticks([]); ax[1].set_title("same 12 noise seeds; top row = training image the exact sampler copies", fontsize=10)
fig.tight_layout(); fig.savefig("out/real_mnist.png", dpi=150)
print("DONE", flush=True)
