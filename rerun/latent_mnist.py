"""Window law in a learned latent space for MNIST (follow-up to theory_window.py and real_mnist.py).

theory_window.py: in pixel space MNIST has Db/Dw = 1.14, so the 'commit to a digit' and 'commit to one image'
levels are too close and no smoothing width keeps the digit while forgetting the image. The law predicts a
latent space with larger Db/Dw should open that window.

Test: two learned 16-d latents, trained on 20000 MNIST images that are NOT the 5000 used for the score:
  plain  : MLP autoencoder (reconstruction only)
  sup    : same autoencoder + linear digit classifier on z (cross-entropy, weight 1) -> classes pulled apart
For each latent (standardised per dimension):
  1. mean within/between class distances -> simplex model (theory_window.py) -> predicted class/image commit ratio
  2. exact empirical PF-ODE on the 5000 latent codes: measured commit levels (posterior mass >= 1/2, two passes)
  3. switched sampler D(z, max(sigma, w)) for w in fractions of M (median test->train nearest distance in latent),
     decoded and judged as in real_mnist.py (copy, same digit as exact sampler, judge confidence, sharpness
     relative to decoded test images).
"""
import gzip, json, time, pickle
import numpy as np, torch, torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)


def idx(path):
    b = gzip.open(path).read(); nd = b[3]; shape = np.frombuffer(b, ">i4", nd, 4)
    return np.frombuffer(b, np.uint8, offset=4 + 4 * nd).reshape(shape)


Xall = idx("data/mnist/train-images-idx3-ubyte.gz").reshape(-1, 784).astype(np.float32) / 255
Yall = idx("data/mnist/train-labels-idx1-ubyte.gz").astype(int)
Xte = idx("data/mnist/t10k-images-idx3-ubyte.gz").reshape(-1, 784).astype(np.float32) / 255
Yte = idx("data/mnist/t10k-labels-idx1-ubyte.gz").astype(int)
rng = np.random.default_rng(0)
perm = [rng.permutation(np.where(Yall == k)[0]) for k in range(10)]
tr = np.concatenate([p[:500] for p in perm]); ae_set = np.concatenate([p[2500:4500] for p in perm])  # disjoint from score set and judge set
Xtr, Ytr = Xall[tr], Yall[tr]
judge = pickle.load(open("out/mnist_judge.pkl", "rb"))
blur = lambda a: ((a > 0.2) & (a < 0.8)).sum(1) / np.maximum((a > 0.2).sum(1), 1)
d = 16


class AE(nn.Module):
    def __init__(s):
        super().__init__()
        s.enc = nn.Sequential(nn.Linear(784, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, d))
        s.dec = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 784), nn.Sigmoid())
        s.head = nn.Linear(d, 10)


def train_ae(lam, epochs=30):
    torch.manual_seed(0)
    m = AE().to(DEV); opt = torch.optim.Adam(m.parameters(), 1e-3)
    X = torch.tensor(Xall[ae_set], device=DEV); Yl = torch.tensor(Yall[ae_set], device=DEV)
    for ep in range(epochs):
        for b in torch.randperm(len(X), device=DEV).split(256):
            z = m.enc(X[b]); loss = nn.functional.binary_cross_entropy(m.dec(z), X[b])
            if lam: loss = loss + lam * nn.functional.cross_entropy(m.head(z), Yl[b])
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()


# ---------- simplex prediction (same model as theory_window.py) ----------
def simplex(K, n, Dw, Db):
    beta = Dw / np.sqrt(2); alpha = np.sqrt((Db ** 2 - Dw ** 2) / 2)
    Y = np.zeros((K * n, K + K * n), np.float32)
    for c in range(K):
        for i in range(n): Y[c * n + i, c] = alpha; Y[c * n + i, K + c * n + i] = beta
    return Y, np.repeat(np.arange(K), n)


def commit_levels(Y, lab, N, smax, smin, steps=240, x0=None, return_x=False):
    T = torch.tensor(Y, device=DEV); sq = (T ** 2).sum(1); L = torch.tensor(lab, device=DEV)
    sig = np.exp(np.linspace(np.log(smax), np.log(smin), steps + 1)).tolist()
    post = lambda x, s: torch.softmax(-((x ** 2).sum(1, keepdim=True) - 2 * x @ T.T + sq[None]) / (2 * s * s), 1)
    if x0 is None: x0 = T.mean(0) + smax * torch.randn(N, T.shape[1], device=DEV)
    def run(w=0.0, cb=None):
        x = x0.clone()
        f = lambda x, s: (x - post(x, max(s, w)) @ T) / s
        for s, s2 in zip(sig[:-1], sig[1:]):
            if cb: cb(x, s)
            k1 = f(x, s); xe = x + (s2 - s) * k1; x = x + (s2 - s) * 0.5 * (k1 + f(xe, s2))
        return x
    xf = run(); fi = post(xf, smin).argmax(1); fc = L[fi]; ar = torch.arange(N, device=DEV)
    li, lc = np.full(N, np.nan), np.full(N, np.nan)
    def cb(x, s):
        P = post(x, s); mi = P[ar, fi].cpu().numpy(); mc = (P * (L[None] == fc[:, None])).sum(1).cpu().numpy()
        li[np.isnan(li) & (mi >= .5)] = s; lc[np.isnan(lc) & (mc >= .5)] = s
    run(cb=cb)
    out = dict(img=float(np.median(li)), img_q=[float(np.percentile(li, 25)), float(np.percentile(li, 75))],
               cls=float(np.median(lc)), cls_q=[float(np.percentile(lc, 25)), float(np.percentile(lc, 75))])
    return (out, run, xf, fi.cpu().numpy()) if return_x else out


def mean_dists(Z, lab, m=2000):
    ii = rng.choice(len(Z), min(len(Z), m), replace=False); Zs, ls = Z[ii], lab[ii]
    D = np.sqrt(np.maximum((Zs ** 2).sum(1)[:, None] - 2 * Zs @ Zs.T + (Zs ** 2).sum(1)[None], 0))
    same = ls[:, None] == ls[None]; off = ~np.eye(len(Zs), dtype=bool)
    return float(D[same & off].mean()), float(D[~same].mean())


def nn_dist(a, B):
    return np.sqrt(np.maximum((a ** 2).sum(1)[:, None] - 2 * a @ B.T + (B ** 2).sum(1)[None], 0)).min(1)


FR = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0]
N = 1000
res, grids = {}, {}
for name, lam in [("plain", 0.0), ("sup", 1.0)]:
    t = time.time(); m = train_ae(lam)
    with torch.no_grad():
        enc = lambda X: m.enc(torch.tensor(X, device=DEV)).cpu().numpy()
        Ztr_raw, Zte_raw = enc(Xtr), enc(Xte)
        mu, sd = Ztr_raw.mean(0), Ztr_raw.std(0)
        Ztr, Zte = (Ztr_raw - mu) / sd, (Zte_raw - mu) / sd
        dec = lambda Z: m.dec(torch.tensor(Z * sd + mu, device=DEV, dtype=torch.float32)).detach().cpu().numpy()
        rec_te = dec(Zte)
    rec_err = float(((rec_te - Xte) ** 2).sum(1).mean()); rec_acc = float((judge.predict(rec_te) == Yte).mean())
    BLUR_REF = float(np.percentile(blur(rec_te), 95))
    dw, db = mean_dists(Ztr, Ytr)
    M = float(np.median(nn_dist(Zte, Ztr))); COPY = 0.23 * M
    print(f"[{name}] AE trained {time.time()-t:.0f}s; test recon sq err {rec_err:.1f}, judge acc on recon {rec_acc:.3f}; "
          f"Dw {dw:.3f} Db {db:.3f} Db/Dw {db/dw:.3f}; M {M:.3f}", flush=True)

    # 1. prediction from the simplex with the same n, K, Dw, Db
    Ys, ls = simplex(10, 500, dw, db)
    dmax = float(np.sqrt(((Ys[:1] - Ys) ** 2).sum(1)).max())
    pred = commit_levels(Ys, ls, 400, 30 * dmax, 0.01 * dmax)
    # 2. measured commits for the real latent codes
    smax = 30 * float(np.sqrt(((Ztr - Ztr.mean(0)) ** 2).sum(1)).max()); smin = 0.005 * M
    meas, run, xf, fi = commit_levels(Ztr, Ytr, N, smax, smin, steps=300, return_x=True)
    print(f"[{name}] simplex predicts image {pred['img']:.3f} class {pred['cls']:.3f} ratio {pred['cls']/pred['img']:.2f} | "
          f"measured image {meas['img']:.3f} {meas['img_q']} class {meas['cls']:.3f} {meas['cls_q']} ratio {meas['cls']/meas['img']:.2f}", flush=True)

    # 3. switched sampler, decoded and judged
    final_cls = Ytr[fi]; rows = {}; grids[name] = {}
    for f in FR:
        w = f * M
        with torch.no_grad(): z = xf.cpu().numpy() if f == 0 else run(w).cpu().numpy()
        img = dec(z); pr = judge.predict_proba(img); cls = pr.argmax(1)
        dn = nn_dist(z, Ztr); novel = dn > COPY; sharp = blur(img) <= BLUR_REF; conf = pr.max(1) > 0.9
        good = novel & sharp & conf
        rows[f] = dict(w=w, copy=float((~novel).mean()), nn_train_over_M=float(np.median(dn) / M),
                       same_class_as_exact=float((cls == final_cls).mean()), confident=float(conf.mean()), sharp=float(sharp.mean()),
                       new_sharp_confident=float(good.mean()), new_sharp_confident_same_class=float((good & (cls == final_cls)).mean()),
                       latent_norm_median=float(np.median(np.linalg.norm(z, axis=1))), digit_hist=np.bincount(cls[good], minlength=10).tolist())
        grids[name][f] = img[:12]
        r = rows[f]
        print(f"[{name}] w={f:.2f}M copy {r['copy']:.3f} same_digit {r['same_class_as_exact']:.3f} conf {r['confident']:.3f} "
              f"sharp {r['sharp']:.3f} new&sharp&conf {r['new_sharp_confident']:.3f} (same digit {r['new_sharp_confident_same_class']:.3f}) "
              f"|z| {r['latent_norm_median']:.2f} digits {r['digit_hist']}", flush=True)
    grids[name]["nearest"] = dec(Ztr[fi[:12]])
    res[name] = dict(lam=lam, recon_sq_err=rec_err, judge_acc_on_recon=rec_acc, Dw=dw, Db=db, Db_over_Dw=db / dw, M=M,
                     commit_pred=pred, commit_measured=meas, commit_measured_over_M=dict(img=meas["img"] / M, cls=meas["cls"] / M),
                     switched=rows)

json.dump(res, open("out/latent_mnist.json", "w"), indent=1, default=float)

fig, ax = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw=dict(width_ratios=[1, 1, 1.1]))
for k, name in enumerate(["plain", "sup"]):
    r = res[name]; xs = [max(f, 0.03) for f in FR]
    for key, lab in [("copy", "copies"), ("same_class_as_exact", "same digit as exact"), ("new_sharp_confident", "new & sharp & confident"),
                     ("new_sharp_confident_same_class", "... and same digit")]:
        ax[k].plot(xs, [r["switched"][f][key] for f in FR], "o-", label=lab)
    cm = r["commit_measured"]
    ax[k].axvspan(cm["img_q"][0] / r["M"], cm["img_q"][1] / r["M"], color="#55a868", alpha=.15, label="commit to image (IQR)")
    ax[k].axvspan(cm["cls_q"][0] / r["M"], cm["cls_q"][1] / r["M"], color="#c44e52", alpha=.15, label="commit to digit (IQR)")
    ax[k].set_xscale("log"); ax[k].set_xlabel("smoothing width w / M (leftmost = exact)")
    ax[k].set_title(f"{name} latent: Db/Dw {r['Db_over_Dw']:.2f}, commit ratio measured {cm['cls']/cm['img']:.2f}, "
                    f"predicted {r['commit_pred']['cls']/r['commit_pred']['img']:.2f}", fontsize=9)
    ax[k].legend(fontsize=7)
rowsel = [("plain", "nearest"), ("plain", 0), ("plain", 0.4), ("plain", 1.0), ("sup", "nearest"), ("sup", 0), ("sup", 0.4), ("sup", 1.0)]
canvas = np.ones((len(rowsel) * 30, 12 * 30))
for i, (nm, f) in enumerate(rowsel):
    for c in range(12): canvas[i * 30:i * 30 + 28, c * 30:c * 30 + 28] = 1 - np.clip(grids[nm][f][c].reshape(28, 28), 0, 1)
ax[2].imshow(canvas, cmap="gray", vmin=0, vmax=1); ax[2].set_xticks([])
ax[2].set_yticks([i * 30 + 14 for i in range(len(rowsel))])
ax[2].set_yticklabels([f"{nm}: {'nearest train' if f == 'nearest' else f'w={f}M'}" for nm, f in rowsel], fontsize=8)
ax[2].set_title("decoded samples, same noise per column", fontsize=9)
fig.tight_layout(); fig.savefig("out/latent_mnist.png", dpi=150)
print("DONE", flush=True)
