"""Can the parts be found from the data alone? (follow-up to theory_compose.py)

theory_compose.py: denoising class / style / image blocks separately makes unseen class-style pairs (46%), but only
when the blocks match the real parts; random blocks give 0. Here the training set is seen in a random rotation
(X = Y R), so the parts' directions are unknown, and the blocks are estimated from X alone:
  oracle    the true subspaces (rotated)                                          [upper reference]
  pca_gap   PCA; cut the spectrum at its two largest log-gaps into 3 blocks       [works only if parts differ in scale]
  isa       PCA; keep the directions above the largest log-gap (the 'structured' ones), FastICA on them, then group
            the ICA components into 2 blocks by dependence of their squares (|corr(s_i^2, s_j^2)|, spectral
            clustering) = independent subspace analysis; the rest is the third block
  random    random orthonormal blocks of the true sizes                           [lower reference]
Two data settings: scale-separated parts (class 4, style 2, image 1) and equal-scale parts (class 3, style 3,
image 1), where PCA alone cannot tell class from style (equal eigenvalues).
Measured: block recovery (share of each true part's subspace captured by its best block) and the samples of the
block-local sampler (whole path), judged in the original coordinates as in theory_compose.py.
"""
import json
import numpy as np, torch
from sklearn.decomposition import FastICA
from sklearn.cluster import SpectralClustering

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0); rng = np.random.default_rng(0)
K, S, PER, IMG = 10, 10, 5, 10
N, STEPS = 2000, 240
seen = np.zeros((K, S), bool)
for c in range(K): seen[c, rng.choice(S, PER, replace=False)] = True
combos = np.argwhere(seen)
labc = np.repeat(combos[:, 0], IMG); labs = np.repeat(combos[:, 1], IMG); n = len(labc)
dim = K + S + n
true_idx = [np.arange(K), np.arange(K, K + S), np.arange(K + S, dim)]


def build(ac, as_, ai):
    Y = np.zeros((n, dim))
    Y[np.arange(n), labc] = ac; Y[np.arange(n), K + labs] = as_; Y[np.arange(n), K + S + np.arange(n)] = ai
    return Y


def measure(x, ac, as_, ai):
    def clean(C):
        s = np.sort(C, 1); return C.argmax(1), (s[:, -1] >= 0.9) & (s[:, -2] <= 0.1)
    c, cc = clean(x[:, :K] / ac); s, sc = clean(x[:, K:K + S] / as_)
    copy = (x[:, K + S:] / ai).max(1) >= 0.9
    both = cc & sc; un = both & ~seen[c, s]
    return dict(class_clean=float(cc.mean()), style_clean=float(sc.mean()), copy=float(copy.mean()),
                new_combo=float(un.mean()), new_in_seen=float((both & seen[c, s] & ~copy).mean()),
                distinct_new_combos=int(len({(a, b) for a, b in zip(c[un], s[un])})))


def complete(blocks):
    """append the orthogonal complement of the given orthonormal blocks as a last block"""
    B = np.concatenate(blocks, 1); Q = np.linalg.qr(np.concatenate([B, rng.standard_normal((dim, dim - B.shape[1]))], 1))[0]
    return blocks + [Q[:, B.shape[1]:]]


def find_pca_gap(X):
    Xc = X - X.mean(0); U, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    ev = sv ** 2; m = int((ev > 1e-9 * ev[0]).sum())
    g = np.log(ev[:m - 1]) - np.log(ev[1:m]); cuts = np.sort(np.argsort(g)[-2:]) + 1
    return complete([Vt[:cuts[0]].T, Vt[cuts[0]:cuts[1]].T]), dict(cuts=cuts.tolist(), top_eigs=ev[:22].round(3).tolist())


def find_isa(X):
    Xc = X - X.mean(0); U, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    ev = sv ** 2; m = int((ev > 1e-9 * ev[0]).sum())
    g = np.log(ev[:m - 1]) - np.log(ev[1:m]); k = int(np.argmax(g)) + 1
    Z = U[:, :k] * np.sqrt(len(X))                                            # whitened structured scores
    ica = FastICA(n_components=k, whiten=False, random_state=0, max_iter=2000, tol=1e-5).fit(Z)
    W = ica.components_; u, _, vt = np.linalg.svd(W); W = u @ vt                # nearest orthogonal unmixing
    Sx = Z @ W.T
    Dm = np.abs(np.corrcoef((Sx ** 2).T)); np.fill_diagonal(Dm, 0)
    grp = SpectralClustering(2, affinity="precomputed", random_state=0).fit_predict(Dm + 1e-6)
    dirs = Vt[:k].T @ W.T                                                     # dim x k, orthonormal
    blocks = [dirs[:, grp == j] for j in range(2)]
    return complete(blocks), dict(k=k, group_sizes=[int((grp == j).sum()) for j in range(2)])


def ica_dirs(X):
    Xc = X - X.mean(0); U, sv, Vt = np.linalg.svd(Xc, full_matrices=False)
    ev = sv ** 2; m = int((ev > 1e-9 * ev[0]).sum())
    g = np.log(ev[:m - 1]) - np.log(ev[1:m]); k = int(np.argmax(g)) + 1
    Z = U[:, :k] * np.sqrt(len(X))
    W = FastICA(whiten=False, random_state=0, max_iter=2000, tol=1e-5).fit(Z).components_
    u, _, vt = np.linalg.svd(W); W = u @ vt
    Sx = Z @ W.T; sgn = np.sign(((Sx - Sx.mean(0)) ** 3).mean(0)); Sx = Sx * sgn; W = W * sgn[:, None]
    return Sx, Vt[:k].T @ W.T, k


def find_ica_exclusive(X):
    """a part = a set of features that are never active together: 2-colour the co-activation graph"""
    Sx, dirs, k = ica_dirs(X)
    lo, hi = Sx.min(0), Sx.max(0); act = Sx > (lo + hi) / 2                      # binarise each sparse source
    C = (act[:, :, None] & act[:, None, :]).mean(0); np.fill_diagonal(C, 0)
    A = np.exp(-C / max(C[C > 0].mean(), 1e-9) * 3); np.fill_diagonal(A, 0)  # affinity = how exclusive two features are
    grp = SpectralClustering(2, affinity="precomputed", random_state=0).fit_predict(A + 1e-6)
    blocks = [dirs[:, grp == j] for j in range(2)]
    return complete(blocks), dict(k=k, group_sizes=[int((grp == j).sum()) for j in range(2)],
                                  active_rate=act.mean(0).round(3).tolist())


def find_kmeans_residual(X):
    from sklearn.cluster import KMeans
    km1 = KMeans(10, n_init=20, random_state=0).fit(X); C1 = km1.cluster_centers_
    Rz = X - C1[km1.labels_]
    km2 = KMeans(10, n_init=20, random_state=0).fit(Rz); C2 = km2.cluster_centers_
    B1 = np.linalg.svd(C1 - C1.mean(0), full_matrices=False)[2][:9].T
    C2p = C2 - C2.mean(0); C2p = C2p - (C2p @ B1) @ B1.T
    B2 = np.linalg.svd(C2p, full_matrices=False)[2][:9].T
    return complete([B1, B2]), {}


def recovery(blocks, R):
    """for class and style: share of the part's (centred, 9-dim) subspace inside its best non-complement block, and
    that block's purity (share of the block that is this part)"""
    out = {}
    for nm, idx in [("class_", true_idx[0]), ("style", true_idx[1])]:
        P = R[idx]; P = P - P.mean(0); P = np.linalg.svd(P, full_matrices=False)[2][:len(idx) - 1]   # centred part
        cap = [float(((P @ B) ** 2).sum()) for B in blocks[:2]]; j = int(np.argmax(cap))
        out[nm] = cap[j] / P.shape[0]; out[nm + "purity"] = cap[j] / blocks[j].shape[1]
    out["image"] = 1.0
    return out


def _unused(blocks, R):
    """for each true part: best block's captured share of the part's subspace (1 = exact)"""
    out = []
    for idx in true_idx:
        P = R[idx]                                                            # rows: true part directions in rotated coords
        out.append(max(float(((P @ B) ** 2).sum() / len(idx)) for B in blocks))
    return dict(class_=out[0], style=out[1], image=out[2])


res = {}
for name, (ac, as_, ai) in {"scale_separated": (4.0, 2.0, 1.0), "equal_scale": (3.0, 3.0, 1.0)}.items():
    Y = build(ac, as_, ai)
    R = np.linalg.qr(rng.standard_normal((dim, dim)))[0]
    X = Y @ R
    found = {"oracle": ([R[idx].T for idx in true_idx], {}), "pca_gap": find_pca_gap(X), "isa": find_isa(X), "ica_exclusive": find_ica_exclusive(X),
             "kmeans_residual": find_kmeans_residual(X)}
    Qr = np.linalg.qr(rng.standard_normal((dim, dim)))[0]
    found["random"] = (np.split(Qr, np.cumsum([K, S]), axis=1), {})
    T = torch.tensor(X, dtype=torch.float32, device=DEV)
    smax, smin = 30 * float(np.sqrt(2 * (ac * ac + as_ * as_ + ai * ai))), 0.01
    sig = np.exp(np.linspace(np.log(smax), np.log(smin), STEPS + 1))
    x0 = T.mean(0) + smax * torch.randn(N, dim, device=DEV)
    out = {}
    for meth, (blocks, info) in found.items():
        Bs = [torch.tensor(B, dtype=torch.float32, device=DEV) for B in blocks]
        TB = [(T @ B, ((T @ B) ** 2).sum(1)) for B in Bs]
        def D(x, s):
            o = torch.zeros_like(x)
            for B, (tb, tq) in zip(Bs, TB):
                xb = x @ B
                P = torch.softmax(-((xb ** 2).sum(1, keepdim=True) - 2 * xb @ tb.T + tq[None]) / (2 * s * s), 1)
                o = o + (P @ tb) @ B.T
            return o
        x = x0.clone()
        for s, s2 in zip(sig[:-1], sig[1:]):
            f = lambda x, s: (x - D(x, s)) / s
            k1 = f(x, s); xe = x + (s2 - s) * k1; x = x + (s2 - s) * 0.5 * (k1 + f(xe, s2))
        y = x.cpu().numpy() @ R.T
        rec = recovery(blocks, R); mm = measure(y, ac, as_, ai)
        out[meth] = dict(info=info, block_sizes=[int(B.shape[1]) for B in blocks], recovery=rec, samples=mm)
        print(f"{name:15s} {meth:8s} blocks {out[meth]['block_sizes'][:3]} recovery class {rec['class_']:.2f} style {rec['style']:.2f} "
              f"(purity {rec['class_purity']:.2f} / {rec['stylepurity']:.2f}) | class_clean {mm['class_clean']:.2f} style_clean {mm['style_clean']:.2f} copy {mm['copy']:.2f} "
              f"NEW COMBO {mm['new_combo']:.3f} ({mm['distinct_new_combos']}/50) new_in_seen {mm['new_in_seen']:.2f} | {dict((a, b) for a, b in info.items() if a != 'active_rate')}", flush=True)
    res[name] = out
json.dump(res, open("out/theory_findparts.json", "w"), indent=1)
print("DONE", flush=True)
