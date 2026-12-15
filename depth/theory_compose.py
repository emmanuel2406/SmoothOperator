"""Shared parts: can smoothing make NEW COMBINATIONS? (follow-up to theory_tree_smooth.py)

theory_tree_smooth.py: in a pure tree, smoothing at a level can only average a node's members (prototypes).
Here leaves share parts across classes:
   y = a_c e_class(c) + a_s f_style(s) + a_i g_image        (orthonormal directions; 10 + 10 + 500 dims)
K = 10 classes, S = 10 styles shared by all classes, but each class is seen with only 5 styles (50 of 100 combos),
10 images per seen combo (500 training points). A sample is
   'new combination'  class and style both clean (coef >= 0.9, runner-up <= 0.1) and the combo was never seen
   'new in seen combo' class and style clean, combo seen, not a copy of one image (top image coef < 0.9)
   'copy'             top image coefficient >= 0.9
Samplers (same starting noise, exact PF-ODE above the switch width w):
   exact, floor (D(x, max(s, w))), early (output D(x, w)),
   local         denoise the class / style / image blocks separately, each with its own posterior over the
                 training set (the 'local score' / patch idea with blocks aligned to the factors), whole path
   hybrid        exact above w, local below
   local_rand    local with 3 random blocks of the same sizes after a random rotation (blocks NOT aligned to parts)
Prediction: floor / early cannot compose (weights are over whole training points); local composes about half the
time (unseen share of combos); hybrid with w between the class and style commits keeps the exact class and composes.
"""
import json
import numpy as np, torch

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0); rng = np.random.default_rng(0)
K, S, PER, IMG = 10, 10, 5, 10
N, STEPS = 2000, 240
seen = np.zeros((K, S), bool)
for c in range(K): seen[c, rng.choice(S, PER, replace=False)] = True
combos = np.argwhere(seen)
labc = np.repeat(combos[:, 0], IMG); labs = np.repeat(combos[:, 1], IMG); n = len(labc)
dim = K + S + n
blocks_aligned = [np.arange(K), np.arange(K, K + S), np.arange(K + S, dim)]


def build(ac, as_, ai):
    Y = np.zeros((n, dim), np.float32)
    Y[np.arange(n), labc] = ac; Y[np.arange(n), K + labs] = as_; Y[np.arange(n), K + S + np.arange(n)] = ai
    return Y


def measure(x, ac, as_, ai, ref_c, ref_s):
    x = x.cpu().numpy()
    def clean(C):
        s = np.sort(C, 1); return C.argmax(1), (s[:, -1] >= 0.9) & (s[:, -2] <= 0.1)
    c, cc = clean(x[:, :K] / ac); s, sc = clean(x[:, K:K + S] / as_)
    copy = (x[:, K + S:] / ai).max(1) >= 0.9
    both = cc & sc; un = both & ~seen[c, s]
    return dict(class_clean=float(cc.mean()), style_clean=float(sc.mean()), class_keep=float((c == ref_c).mean()),
                style_keep=float((s == ref_s).mean()), copy=float(copy.mean()), new_combo=float(un.mean()),
                new_in_seen=float((both & seen[c, s] & ~copy).mean()),
                distinct_new_combos=int(len({(a, b) for a, b in zip(c[un], s[un])})))


res = {}
for name, (ac, as_, ai) in {"M2": (4.0, 2.0, 1.0), "M3": (9.0, 3.0, 1.0)}.items():
    Y = build(ac, as_, ai); T = torch.tensor(Y, device=DEV); sq = (T ** 2).sum(1)
    R = torch.tensor(np.linalg.qr(rng.standard_normal((dim, dim)))[0].astype(np.float32), device=DEV)
    blocks_rand = np.split(rng.permutation(dim), np.cumsum([K, S]))
    post = lambda x, s: torch.softmax(-((x ** 2).sum(1, keepdim=True) - 2 * x @ T.T + sq[None]) / (2 * s * s), 1)
    Dn = lambda x, s: post(x, s) @ T
    def Dloc(x, s, blocks, rot=None):
        xr, Tr = (x, T) if rot is None else (x @ rot, T @ rot)
        out = torch.zeros_like(xr)
        for b in blocks:
            bb = torch.tensor(b, device=DEV); xb, Tb = xr[:, bb], Tr[:, bb]
            P = torch.softmax(-((xb ** 2).sum(1, keepdim=True) - 2 * xb @ Tb.T + (Tb ** 2).sum(1)[None]) / (2 * s * s), 1)
            out[:, bb] = P @ Tb
        return out if rot is None else out @ rot.T
    smax, smin = 30 * float(np.sqrt(2 * (ac * ac + as_ * as_ + ai * ai))), 0.01
    sig = np.exp(np.linspace(np.log(smax), np.log(smin), STEPS + 1))
    W = np.exp(np.linspace(np.log(0.2 * ai), np.log(1.5 * ac), 14))
    need = {int(np.argmax(sig <= w)) for w in W}
    def run(x, i0, Dfun):
        for s, s2 in zip(sig[i0:-1], sig[i0 + 1:]):
            f = lambda x, s: (x - Dfun(x, s)) / s
            k1 = f(x, s); xe = x + (s2 - s) * k1; x = x + (s2 - s) * 0.5 * (k1 + f(xe, s2))
        return x
    x0 = T.mean(0) + smax * torch.randn(N, dim, device=DEV)
    x, path = x0.clone(), {}
    for i, (s, s2) in enumerate(zip(sig[:-1], sig[1:])):
        if i in need: path[i] = x.clone()
        f = lambda x, s: (x - Dn(x, s)) / s
        k1 = f(x, s); xe = x + (s2 - s) * k1; x = x + (s2 - s) * 0.5 * (k1 + f(xe, s2))
    P = post(x, smin).argmax(1).cpu().numpy(); ref_c, ref_s = labc[P], labs[P]
    m = lambda y: measure(y, ac, as_, ai, ref_c, ref_s)
    out = dict(alpha=[ac, as_, ai], exact=m(x),
               local=m(run(x0.clone(), 0, lambda x, s: Dloc(x, s, blocks_aligned))),
               local_rand=m(run(x0.clone(), 0, lambda x, s: Dloc(x, s, blocks_rand, R))), sweep=[])
    for k in ("exact", "local", "local_rand"): print(f"{name} {k:10s}: {out[k]}", flush=True)
    for w in W:
        i = int(np.argmax(sig <= w)); xw = path[i]
        row = dict(w=float(w), early=m(Dn(xw, w)),
                   floor=m(run(xw.clone(), i, lambda x, s: Dn(x, max(s, w)))),
                   hybrid=m(run(xw.clone(), i, lambda x, s: Dloc(x, s, blocks_aligned))))
        out["sweep"].append(row)
        print(f"{name} w={w:6.3f} | " + " | ".join(
            f"{k}: cls {row[k]['class_clean']:.2f}/{row[k]['class_keep']:.2f} sty {row[k]['style_clean']:.2f}/{row[k]['style_keep']:.2f} "
            f"copy {row[k]['copy']:.2f} NEWCOMBO {row[k]['new_combo']:.2f} ({row[k]['distinct_new_combos']}) newInSeen {row[k]['new_in_seen']:.2f}"
            for k in ("early", "floor", "hybrid")), flush=True)
    res[name] = out
json.dump(dict(seen=seen.tolist(), results=res), open("out/theory_compose.json", "w"), indent=1)
print("DONE", flush=True)
