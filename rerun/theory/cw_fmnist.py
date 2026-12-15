"""Class window in half-gaps for candidate FashionMNIST class sets (QUEUE_next.md part 2). Distances only, no sampler:
h = half the median same-class nearest-neighbour distance (1,000 probes), windows as onset_lib measures them
(x = y0 + r Z, posterior share of the source image / class crossing 0.5 / (1 + 1/k)/2). Usage: cw_fmnist.py name=classes ..."""
import json, math, os, sys, time
import numpy as np, torch
torch.set_num_threads(1)
HERE = os.path.dirname(os.path.abspath(__file__)); RR = os.path.dirname(HERE)
os.environ.setdefault("FMNIST_ROOT", os.path.join(RR, "data", "fashion_mnist"))
sys.path.insert(0, os.path.join(RR, "..", "SmoothOperator", "experiments", "fmnist"))
import data as fm
from esf import load_reference


def crossing(rs, vs, level):
    for i in range(len(rs) - 1, 0, -1):
        if vs[i] < level <= vs[i - 1]:
            f = (level - vs[i]) / (vs[i - 1] - vs[i]); return float(math.exp(math.log(rs[i]) + f * (math.log(rs[i - 1]) - math.log(rs[i]))))
    return None


@torch.no_grad()
def run(name, spec):
    T0 = time.time(); names, cidx = fm.parse_classes(spec); k = len(names)
    Yi, lab = load_reference(cidx, None, 0); Y = Yi.reshape(len(Yi), -1).float(); y2 = (Y ** 2).sum(1); N = len(Y)
    sq = lambda x: ((x ** 2).sum(1, keepdim=True) - 2 * x @ Y.T + y2[None]).clamp_min_(0)
    g = torch.Generator().manual_seed(0); probe = torch.randperm(N, generator=g)[:1000]; fine, crossnn = [], []
    for pc in probe.split(250):
        d = sq(Y[pc]); d[torch.arange(len(pc)), pc] = float("inf"); same = lab[pc][:, None] == lab[None]
        fine.append(torch.where(same, d, torch.full_like(d, float("inf"))).min(1).values.sqrt()); crossnn.append((lab[d.argmin(1)] != lab[pc]).float())
    h = float(torch.cat(fine).median()) / 2; n = 384
    src = torch.randint(0, N, (n,), generator=g); Z = torch.randn(n, Y.shape[1], generator=g); y0, c0 = Y[src], lab[src]; ar = torch.arange(n)
    rg = np.geomspace(0.3 * h, 4 * h, 28); wf, wc = [], []
    for r in rg:
        w = torch.softmax(-sq(y0 + r * Z) / (2 * r * r), 1)
        wf.append(float(w[ar, src].mean())); wc.append(float((w * (lab[None] == c0[:, None])).sum(1).mean()))
    f, c = crossing(rg, wf, 0.5), crossing(rg, wc, (1 + 1 / k) / 2)
    res = dict(name=name, classes=spec, k=k, N=N, h=h, fine=f, cls=c, fine_h=f / h if f else None, cls_h=c / h if c else None, cross_nn=float(torch.cat(crossnn).mean()))
    print(f"{name}: k {k} N {N} h {h:.2f} fine {res['fine_h']} h class {res['cls_h']} h cross NN {res['cross_nn']:.3f} ({time.time() - T0:.0f}s)", flush=True)
    open(os.path.join(HERE, "cw_fmnist.jsonl"), "a").write(json.dumps(res) + "\n")


for a in sys.argv[1:]:
    nm, spec = a.split("=", 1); run(nm, spec)
print("DONE", flush=True)
