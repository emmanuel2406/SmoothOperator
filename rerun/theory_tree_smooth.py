"""Smoothing aimed at one level of the 10-child tree (follow-up to theory_tree.py).

Tree: depth L = 3, n = 10 children per node, leaves y = sum_l alpha_l e_node_l, alpha_l = M^(L-l), one orthonormal
direction per node (10 + 100 + 1000 = 1110 dims, 1000 leaves). Coefficient of x on node j at depth l, divided by
alpha_l, reads off how much x 'belongs' to j.

Samplers, all started from the same noise and following the exact empirical PF-ODE down to the switch width w:
  exact   continue the exact ODE to s_min (control: copies a leaf)
  early   stop at w and output the posterior mean D(x, w)  (Zhou-style / stop-early)
  floor   continue with D(x, max(s, w)) to s_min  (our temperature floor; converges to a KDE mode)
w sweeps a log grid; theory_tree.py's windows say w in [r25(d+1), r75(d)] should keep depths <= d and leave depth d+1
undecided. Measured per depth l against the exact sampler's final leaf:
  keep_l      argmax node at depth l equals the exact sampler's
  commit_l    top coefficient >= 0.9 and runner-up <= 0.1  (looks like a real node at that depth)
  eff_l       effective number of children of the reference parent that x mixes (exp entropy of positive shares):
              1 = copies one child, 2 = bridge between two (the friends' interpolation), n = blob/centroid
plus distinct outputs (rounded coefficients) and distance to the nearest leaf.
"""
import json
import numpy as np, torch

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0)
n, L, N, STEPS = 10, 3, 1000, 240
tree = {r["M"]: r for r in json.load(open("out/theory_tree.json"))["results"] if r["n"] == n}


def build(M):
    alpha = np.array([M ** (L - l) for l in range(1, L + 1)])
    off = np.cumsum([0] + [n ** l for l in range(1, L + 1)])
    leaves = np.arange(n ** L)
    T = np.zeros((n ** L, off[-1]), np.float32)
    nodes = []
    for l in range(1, L + 1):
        nd = leaves // n ** (L - l); nodes.append(nd)
        T[leaves, off[l - 1] + nd] = alpha[l - 1]
    return alpha, off, nodes, torch.tensor(T, device=DEV)


def measure(x, alpha, off, nodes, ref):
    x = x.cpu().numpy(); out = {}
    for l in range(1, L + 1):
        C = x[:, off[l - 1]:off[l]] / alpha[l - 1]
        top = C.argmax(1); srt = np.sort(C, 1)
        keep = top == nodes[l - 1][ref]
        commit = (srt[:, -1] >= 0.9) & (srt[:, -2] <= 0.1)
        if l == 1: kids = np.tile(np.arange(n), (len(x), 1))
        else: kids = nodes[l - 2][ref][:, None] * n + np.arange(n)[None]
        P = np.clip(np.take_along_axis(C, kids, 1), 0, None); P = P / np.maximum(P.sum(1, keepdims=True), 1e-12)
        H = -(P * np.log(np.maximum(P, 1e-30))).sum(1)
        out[l] = dict(keep=float(keep.mean()), commit=float(commit.mean()), eff=float(np.median(np.exp(H))))
    return out


res = {}
for M in [1.5, 2.0, 3.0, 5.0]:
    alpha, off, nodes, T = build(M)
    sq = (T ** 2).sum(1)
    post = lambda x, s: torch.softmax(-((x ** 2).sum(1, keepdim=True) - 2 * x @ T.T + sq[None]) / (2 * s * s), 1)
    Dn = lambda x, s: post(x, s) @ T
    smax, smin = 30 * float(np.sqrt(2 * (alpha ** 2).sum())), 0.01
    sig = np.exp(np.linspace(np.log(smax), np.log(smin), STEPS + 1))
    x = T.mean(0) + smax * torch.randn(N, T.shape[1], device=DEV)
    W = np.exp(np.linspace(np.log(0.25), np.log(1.3 * tree[M]["levels"][0]["r25"]), 16))
    need = {int(np.argmax(sig <= w)) for w in W}; path = {}
    def step(x, s, s2, w=0.0):
        f = lambda x, s: (x - Dn(x, max(s, w))) / s
        k1 = f(x, s); xe = x + (s2 - s) * k1; return x + (s2 - s) * 0.5 * (k1 + f(xe, s2))
    for i, (s, s2) in enumerate(zip(sig[:-1], sig[1:])):
        if i in need: path[i] = x.clone()
        x = step(x, s, s2)
    ref = post(x, smin).argmax(1).cpu().numpy()
    exact = measure(x, alpha, off, nodes, ref)
    rows = []
    for w in W:
        i = int(np.argmax(sig <= w)); xw = path[i]                     # exact path state at the first grid noise <= w
        early = Dn(xw, w)
        xf = xw.clone()
        for s, s2 in zip(sig[i:-1], sig[i + 1:]): xf = step(xf, s, s2, w)
        row = dict(w=float(w))
        for nm, y in [("early", early), ("floor", xf)]:
            m = measure(y, alpha, off, nodes, ref)
            yn = y.cpu().numpy()
            dn = np.sqrt(np.maximum((yn ** 2).sum(1)[:, None] - 2 * yn @ T.cpu().numpy().T + sq.cpu().numpy()[None], 0)).min(1)
            m["distinct"] = int(len(np.unique(np.round(yn / 0.05), axis=0)))
            m["nn_leaf_median"] = float(np.median(dn))
            row[nm] = m
        rows.append(row)
        print(f"M={M} w={w:6.3f} | " + " | ".join(
            f"{nm}: " + " ".join(f"d{l} k{row[nm][l]['keep']:.2f} c{row[nm][l]['commit']:.2f} e{row[nm][l]['eff']:.1f}" for l in (1, 2, 3))
            + f" distinct {row[nm]['distinct']} nn {row[nm]['nn_leaf_median']:.2f}" for nm in ("early", "floor")), flush=True)
    win = [dict(between=(d, d + 1), lo=tree[M]["levels"][d]["r25"], hi=tree[M]["levels"][d - 1]["r75"]) for d in (1, 2)]
    res[M] = dict(alpha=alpha.tolist(), exact=exact, windows=win, sweep=rows)
    print(f"M={M} exact: {exact} | windows {[(w['between'], round(w['lo'],3), round(w['hi'],3)) for w in win]}", flush=True)
json.dump({str(k): v for k, v in res.items()}, open("out/theory_tree_smooth.json", "w"), indent=1, default=str)
print("DONE", flush=True)
