"""Proposition 12 (i) on the FashionMNIST training sets. Same 256 probes, partners and orthogonal noise as
`fmnist_net.py gain` (seed 0). At each noise level: exact gain from the posterior variance along the gap, the pair's
posterior mass, the bound (h/r)^2 (w0 + w1), and the rest of the variance. Writes out/prop12_real.json."""
import json, math, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
import data as fm
from esf import EmpiricalScore, load_reference
torch.set_num_threads(4)
names, class_idx = fm.parse_classes("Sneaker,Sandal,Shirt,Coat"); k = len(names)
P2 = {x["tag"]: x for x in json.load(open(os.path.join(HERE, "out", "phase2_table.json")))}
SIZES = [(100, "size100", "fmnist_cond_s2c2_n100"), (300, "size300", "fmnist_cond_s2c2_n300"), (1000, "size1000", "fmnist_cond_s2c2_n1000"),
         (3000, "size3000", "fmnist_cond_s2c2_n3000"), (6000, "full", "fmnist_cond_s2c2_full")]
out = []
for n, tag, ctag in SIZES:
    Y, labels = load_reference(class_idx, n if n < 6000 else None, 0)
    esf = EmpiricalScore(Y, labels, k, "cpu"); sc = esf.scales(); lab = labels.cpu(); Yf = Y.reshape(len(Y), -1).double()
    g = torch.Generator().manual_seed(0)
    probe = torch.randperm(esf.N, generator=g)[:256]; P = len(probe)
    d = torch.cdist(Yf[probe], Yf)
    d[torch.arange(P), probe] = float("inf"); d[lab[probe][:, None] != lab[None]] = float("inf")
    nb = d.argmin(1); y1, y2 = Yf[probe], Yf[nb]; m_, e_ = (y1 + y2) / 2, (y1 - y2) / 2; h = e_.norm(dim=1)
    z = torch.randn((P, Yf.shape[1]), generator=g).double()
    sigs = np.geomspace(0.1 * sc["h_fine"], 4 * sc["h_fine"], 12)
    eh = e_ / h[:, None]; z_orth = z - (z * eh).sum(1, keepdim=True) * eh
    a = (Yf @ eh.T).T - (m_ * eh).sum(1, keepdim=True)          # a[p, j] = e_p . (y_j - m_p)
    W = P2[ctag]["w_fine"]; stored = json.load(open(os.path.join(HERE, "out", f"fmnist_net_gain_{tag}.json")))["gain_orth"]["exact"]
    rows = []
    for i, s in enumerate(sigs):
        x = m_ + s * z_orth
        L = -torch.cdist(x, Yf) ** 2 / (2 * s * s); w = torch.softmax(L, dim=1)
        var = (w * a * a).sum(1) - (w * a).sum(1) ** 2
        gain = var / s ** 2
        pp = w[torch.arange(P), probe] + w[torch.arange(P), nb]
        bound = (h / s) ** 2 * pp
        extra = gain - bound
        rows.append(dict(sigma_w=float(s / W), gain_med=float(gain.median()), stored_med=stored[i]["g_med"], pair_med=float(pp.median()),
                         bound_med=float(bound.median()), extra_med=float(extra.median()), extra_share_med=float((extra / gain).median()),
                         violations=int((extra < -1e-9 * gain.abs().clamp_min(1)).sum()), w_equal_maxdiff=float((w[torch.arange(P), probe] - w[torch.arange(P), nb]).abs().max())))
        r = rows[-1]
        print(f"n {n:5d} r/w {r['sigma_w']:.2f} | gain {r['gain_med']:.3f} (stored {r['stored_med']:.3f}) | pair mass {r['pair_med']:.3f}"
              f" | bound {r['bound_med']:.3f} | rest {r['extra_med']:.3f} ({r['extra_share_med']:.2f} of gain) | violations {r['violations']}", flush=True)
    out.append(dict(n=n, rows=rows))
json.dump(out, open(os.path.join(HERE, "out", "prop12_real.json"), "w"), indent=1)
