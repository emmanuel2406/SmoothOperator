"""Composition on real images: two-digit pictures (follow-up to theory_learned.py).

Each training image is 28 x 56: a left MNIST digit (the 'class', 0-9) next to a right MNIST digit (the 'style', 0-9).
Only 50 of the 100 (left, right) pairs are ever seen; 10 images per seen pair (500 training images, every digit
instance used once, instances disjoint from the MNIST judge's training set).
Denoisers (EDM preconditioning, same Heun PF-ODE):
  exact        empirical optimal denoiser on the 500 images                      [copies]
  half_exact   each half denoised with the exact posterior over training halves   [ideal 'local' denoiser]
  mlp          one MLP on the whole image
  conv_local   5 conv layers 3x3 (receptive field 11 px): cannot see across halves except at the seam
  conv_global  same + at every layer a global-average feature broadcast back (sees the whole image)
Judged by the MNIST judge on each half: a sample is a 'new pair' if both halves are read confidently (p > 0.9) and
the pair was never seen; 'copy' if within 0.3 x M of a training image (M = median distance from held-out seen-pair
images to the training set); also the share of confident, non-copy samples of seen pairs.
"""
import gzip, json, pickle, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0); rng = np.random.default_rng(0)


def idx(path):
    b = gzip.open(path).read(); nd = b[3]; shape = np.frombuffer(b, ">i4", nd, 4)
    return np.frombuffer(b, np.uint8, offset=4 + 4 * nd).reshape(shape)


Xall = idx("data/mnist/train-images-idx3-ubyte.gz").astype(np.float32) / 255
Yall = idx("data/mnist/train-labels-idx1-ubyte.gz").astype(int)
r0 = np.random.default_rng(0); perm = [r0.permutation(np.where(Yall == k)[0]) for k in range(10)]
pool = [list(p[2500:]) for p in perm]                                       # disjoint from the judge (p[500:2500])
judge = pickle.load(open("out/mnist_judge.pkl", "rb"))

seen = np.zeros((10, 10), bool)
for c in range(10): seen[c, rng.choice(10, 5, replace=False)] = True
def make(pairs, per):
    L, Rr, lab = [], [], []
    for c, s in pairs:
        for _ in range(per):
            L.append(Xall[pool[c].pop()]); Rr.append(Xall[pool[s].pop()]); lab.append((c, s))
    return np.concatenate([np.stack(L), np.stack(Rr)], 2), np.array(lab)
X, lab = make(np.argwhere(seen), 10)                                         # 500 x 28 x 56
Xho, _ = make(np.argwhere(seen), 2)                                          # held-out seen-pair images (for M)
n = len(X); flat = X.reshape(n, -1)
mu = flat.mean(0); sd = float(flat.std())
M = float(np.median(np.sqrt(((Xho.reshape(len(Xho), -1)[:, None] - flat[None]) ** 2).sum(-1)).min(1)))
print(f"{n} training images, M = {M:.2f}, sd = {sd:.3f}", flush=True)

T = torch.tensor(X, device=DEV)[:, None]                                    # n x 1 x 28 x 56
Tf = T.reshape(n, -1); Tsq = (Tf ** 2).sum(1)
TL, TR = T[..., :28].reshape(n, -1), T[..., 28:].reshape(n, -1)


def judge_samples(x):
    x = np.clip(x.reshape(-1, 28, 56), 0, 1)
    pl = judge.predict_proba(x[:, :, :28].reshape(-1, 784)); pr = judge.predict_proba(x[:, :, 28:].reshape(-1, 784))
    cl, cr = pl.argmax(1), pr.argmax(1); conf = (pl.max(1) > 0.9) & (pr.max(1) > 0.9)
    dn = np.sqrt(np.maximum((x.reshape(len(x), -1) ** 2).sum(1)[:, None] - 2 * x.reshape(len(x), -1) @ flat.T + (flat ** 2).sum(1)[None], 0)).min(1)
    copy = dn < 0.3 * M; new = conf & ~seen[cl, cr]
    return dict(confident=float(conf.mean()), copy=float(copy.mean()), new_pair=float(new.mean()),
                new_pair_not_copy=float((new & ~copy).mean()), seen_pair_not_copy=float((conf & seen[cl, cr] & ~copy).mean()),
                distinct_new_pairs=int(len({(a, b) for a, b in zip(cl[new], cr[new])})), nn_over_M=float(np.median(dn) / M))


class FiLMConv(nn.Module):
    def __init__(s, ch=32, layers=5, glob=False):
        super().__init__()
        s.glob = glob
        s.inp = nn.Conv2d(1, ch, 3, padding=1)
        s.convs = nn.ModuleList([nn.Conv2d(ch, ch, 3, padding=1) for _ in range(layers - 1)])
        s.gl = nn.ModuleList([nn.Linear(ch, ch) for _ in range(layers - 1)]) if glob else None
        s.emb = nn.ModuleList([nn.Linear(16, 2 * ch) for _ in range(layers)])
        s.out = nn.Conv2d(ch, 1, 1); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
        s.register_buffer("freq", torch.randn(8) * 2)
    def film(s, h, e, i):
        a, b = s.emb[i](e).chunk(2, 1); return h * (1 + a[..., None, None]) + b[..., None, None]
    def forward(s, x, cn):
        e = cn[:, None] * s.freq[None]; e = torch.cat([e.sin(), e.cos()], 1)
        h = F.silu(s.film(s.inp(x), e, 0))
        for i, c in enumerate(s.convs):
            z = c(h)
            if s.glob: z = z + s.gl[i](h.mean((2, 3)))[..., None, None]
            h = h + F.silu(s.film(z, e, i + 1))
        return s.out(h)


class MLPNet(nn.Module):
    def __init__(s, width=512):
        super().__init__()
        d = 28 * 56; s.inp = nn.Linear(d, width); s.emb = nn.Linear(16, width)
        s.hid = nn.ModuleList([nn.Linear(width, width) for _ in range(3)]); s.out = nn.Linear(width, d)
        nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias); s.register_buffer("freq", torch.randn(8) * 2)
    def forward(s, x, cn):
        e = cn[:, None] * s.freq[None]; e = s.emb(torch.cat([e.sin(), e.cos()], 1))
        h = F.silu(s.inp(x.flatten(1)) + e)
        for l in s.hid: h = h + F.silu(l(h))
        return s.out(h).view_as(x)


SMAX, SMIN, STEPS, NS = 80.0, 0.002, 80, 1000
def precond(model):
    def D(x, s):
        s4 = s.view(-1, 1, 1, 1); cin = 1 / torch.sqrt(s4 ** 2 + sd ** 2)
        return sd ** 2 / (s4 ** 2 + sd ** 2) * x + s4 * sd * cin * model(x * cin, torch.log(s) / 4)
    return D


def D_exact(x, s):
    s = float(s[0]); xf = x.reshape(len(x), -1)
    P = torch.softmax(-((xf ** 2).sum(1, keepdim=True) - 2 * xf @ Tf.T + Tsq[None]) / (2 * s * s), 1)
    return (P @ Tf).view_as(x)


def D_half(x, s):
    s = float(s[0]); out = []
    for half, TH in [(x[..., :28], TL), (x[..., 28:], TR)]:
        hf = half.reshape(len(x), -1)
        P = torch.softmax(-((hf ** 2).sum(1, keepdim=True) - 2 * hf @ TH.T + (TH ** 2).sum(1)[None]) / (2 * s * s), 1)
        out.append((P @ TH).view_as(half))
    return torch.cat(out, -1)


def sample(D, seed=1):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = T.mean(0, keepdim=True) + SMAX * torch.randn(NS, 1, 28, 56, generator=g).to(DEV)
    sig = np.exp(np.linspace(np.log(SMAX), np.log(SMIN), STEPS + 1)); xs = []
    with torch.no_grad():
        for i0 in range(0, NS, 250):
            y = x[i0:i0 + 250]
            for a, b in zip(sig[:-1], sig[1:]):
                f = lambda y, s: (y - D(y, torch.full((len(y),), s, device=DEV))) / s
                k1 = f(y, a); ye = y + (b - a) * k1; y = y + (b - a) * 0.5 * (k1 + f(ye, b))
            xs.append(y.cpu().numpy())
    return np.concatenate(xs)


res, grids = {}, {}
for nm, D in [("exact", D_exact), ("half_exact", D_half)]:
    xs = sample(D); res[nm] = judge_samples(xs); grids[nm] = xs[:16]
    print(f"{nm:12s}: {res[nm]}", flush=True)

CKPT = [2000, 6000]
for nm, mk in [("conv_local", lambda: FiLMConv()), ("conv_global", lambda: FiLMConv(glob=True)), ("mlp", lambda: MLPNet())]:
    torch.manual_seed(0); model = mk().to(DEV); opt = torch.optim.Adam(model.parameters(), 2e-4); D = precond(model)
    res[nm], step, t0 = {}, 0, time.time()
    for ck in CKPT:
        model.train()
        while step < ck:
            y = T[torch.randint(0, n, (64,), device=DEV)]
            s = torch.exp(torch.randn(64, device=DEV) * 1.2 - 1.2)
            w = (s ** 2 + sd ** 2) / (s * sd) ** 2
            loss = (w.view(-1, 1, 1, 1) * (D(y + s.view(-1, 1, 1, 1) * torch.randn_like(y), s) - y) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
        model.eval(); xs = sample(D); r = judge_samples(xs); r["loss"] = float(loss.detach()); res[nm][ck] = r; grids[f"{nm}_{ck}"] = xs[:16]
        print(f"{nm:12s} step {ck:6d} ({time.time()-t0:4.0f}s): {r}", flush=True)
        json.dump(dict(seen=seen.tolist(), M=M, results=res), open("out/compose_images.json", "w"), indent=1)

import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
keys = list(grids); fig, ax = plt.subplots(len(keys), 8, figsize=(16, 1.1 * len(keys)))
for i, k in enumerate(keys):
    for j in range(8):
        ax[i, j].imshow(np.clip(grids[k][j].reshape(28, 56), 0, 1), cmap="gray"); ax[i, j].axis("off")
    ax[i, 0].set_title(k, fontsize=7, loc="left")
plt.tight_layout(); plt.savefig("out/compose_images.png", dpi=80)
print("DONE", flush=True)
