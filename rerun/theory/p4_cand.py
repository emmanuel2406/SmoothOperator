"""Part 4 candidates: half-gap, class window and class doubt q at 0.75 half-gaps, from distances alone.
Usage: [FMNIST_ROOT=.../data/mnist] p4_cand.py name=classes ...   Appends to theory/p4_cand.jsonl."""
import json, math, os, sys, time, numpy as np, torch
torch.set_num_threads(1); HERE = os.path.dirname(os.path.abspath(__file__)); RR = os.path.dirname(HERE)
os.environ.setdefault("FMNIST_ROOT", os.path.join(RR, "data", "fashion_mnist"))
sys.path.insert(0, os.path.join(RR, "..", "SmoothOperator", "experiments", "fmnist"))
import data as fm
from esf import load_reference
for a in sys.argv[1:]:
    T0 = time.time(); name, spec = a.split("=", 1); nref = None
    if "@" in name: name, nref = name.split("@"); nref = int(nref)
    names, cidx = fm.parse_classes(spec); k = len(names); Yi, lab = load_reference(cidx, nref, 0); Y = Yi.reshape(len(Yi), -1).float(); Y = Y - Y.mean(0, keepdim=True)
    y2 = (Y ** 2).sum(1); N = len(Y); sq = lambda x: ((x ** 2).sum(1, keepdim=True) - 2 * x @ Y.T + y2[None]).clamp_min_(0)
    g = torch.Generator().manual_seed(0); fine = []
    for pc in torch.randperm(N, generator=g)[:1000].split(250):
        d = sq(Y[pc]); d[torch.arange(len(pc)), pc] = float("inf"); fine.append(torch.where(lab[pc][:, None] == lab[None], d, torch.full_like(d, float("inf"))).min(1).values.sqrt())
    h = float(torch.cat(fine).median()) / 2; n = 512; src = torch.randint(0, N, (n,), generator=g); Z = torch.randn(n, Y.shape[1], generator=g); c0 = lab[src]
    def post(r):
        out = []
        for i in range(0, n, 128):
            w = torch.softmax(-sq(Y[src[i:i + 128]] + r * Z[i:i + 128]) / (2 * r * r), 1).double(); pc = torch.zeros(len(w), k, dtype=torch.float64).index_add_(1, lab, w)
            out.append(pc[torch.arange(len(w)), c0[i:i + 128]])
        return float(torch.cat(out).mean())
    rg = np.geomspace(0.5 * h, 3.5 * h, 20); wc = [post(r) for r in rg]; lev = (1 + 1 / k) / 2; cw = None
    for i in range(len(rg) - 1, 0, -1):
        if wc[i] < lev <= wc[i - 1]:
            f = (lev - wc[i]) / (wc[i - 1] - wc[i]); cw = math.exp(math.log(rg[i]) + f * (math.log(rg[i - 1]) - math.log(rg[i]))) / h
    q = 1 - post(0.75 * h); r = dict(name=name, classes=spec, n_ref=nref, k=k, N=N, h=h, cw=cw, q=q)
    print(f"{name:16s} k {k:2d} N {N:6d} h {h:.2f} class window {cw if cw is None else round(cw, 2)} h  q {q:.3f}  ({time.time() - T0:.0f}s)", flush=True)
    open(os.path.join(HERE, "p4_cand.jsonl"), "a").write(json.dumps(r) + "\n")
