"""Corollary 14.1 check. Per-probe gains of the k-means mixtures of mixture_ladder.py near the sign change of Gamma.
For each probe: whether its nearest pair is split across components, its gain at the 12 probe levels, and the
two-mode inputs of Proposition 14 (delta = half the gap between the two components' centres along e,
s^2 = mean spread of the two components along e, r* = sqrt(delta^2 - s^2)). Writes out/split_gain.json."""
import json, math, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
import data as fm
from esf import EmpiricalScore, load_reference
from gmix import Mixture, kmeans
torch.set_num_threads(2)
names, class_idx = fm.parse_classes("Sneaker,Sandal,Shirt,Coat"); k = len(names)
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
SETS = [(100, "fmnist_cond_s2c2_n100", [30, 40, 50, 60, 70, 80]), (300, "fmnist_cond_s2c2_n300", [64, 96, 150])]

out = {}
for n, ctag, Ms in SETS:
    Y, labels = load_reference(class_idx, n, 0)
    esf = EmpiricalScore(Y, labels, k, "cpu"); sc = esf.scales(); lab = labels.cpu(); Yf = Y.reshape(len(Y), -1).double()
    g = torch.Generator().manual_seed(0)
    probe = torch.randperm(esf.N, generator=g)[:256]; P = len(probe)
    d = torch.cdist(Yf[probe], Yf)
    d[torch.arange(P), probe] = float("inf"); d[lab[probe][:, None] != lab[None]] = float("inf")
    nb = d.argmin(1); y1, y2 = Yf[probe], Yf[nb]; m_, e_ = (y1 + y2) / 2, (y1 - y2) / 2; h = e_.norm(dim=1)
    z = torch.randn((P, Yf.shape[1]), generator=g).double()
    sigs = np.geomspace(0.1 * sc["h_fine"], 4 * sc["h_fine"], 12)
    eh = e_ / h[:, None]; z_orth = z - (z * eh).sum(1, keepdim=True) * eh
    W = P2[ctag]["w_fine"]; s_w = sigs / W
    res = dict(sigma_w=s_w.tolist(), h_over_w=(h / W).tolist(), rows=[])
    for M in Ms:
        groups, comp, base = [], torch.empty(len(Yf), dtype=torch.long), 0
        for c in range(k):
            ic = torch.nonzero(lab == c).flatten(); X = Yf[ic]
            a = torch.arange(len(X)) if M >= len(X) else kmeans(X, M, c)
            u, a = torch.unique(a, return_inverse=True); comp[ic] = a + base; base += len(u)
            groups += [X[a == j] for j in range(len(u))]
        split = (comp[probe] != comp[nb])
        mu = torch.stack([X.mean(0) for X in groups]); size = torch.tensor([len(X) for X in groups])
        ca, cb = comp[probe], comp[nb]
        def spread(ci):
            return torch.tensor([float((((groups[j] - mu[j]) @ eh[p]) ** 2).mean()) for p, j in enumerate(ci.tolist())]).double()
        sa, sb = spread(ca), spread(cb)
        delta = ((mu[ca] - mu[cb]) * eh).sum(1).abs() / 2; s2 = (sa + sb) / 2
        rstar = (delta ** 2 - s2).clamp_min(0).sqrt()
        mix = Mixture(groups, budget=8_000_000)
        G = []
        for s in sigs:
            x = m_ + s * z_orth; eta = 0.05 * s
            G.append(((mix(x + eta * eh, s * s) - mix(x - eta * eh, s * s)) / (2 * eta) * eh).sum(1))
        G = torch.stack(G, 1)  # P x levels
        sp = split.numpy(); Gn = G.numpy(); rs = rstar.numpy()
        above = Gn > 1
        pred = rs[:, None] > sigs[None, :]
        row = dict(M=M, split=float(sp.mean()), median=np.median(Gn, 0).tolist(),
                   share_above_unsplit=above[~sp].mean(0).tolist() if (~sp).any() else None,
                   share_above_split=above[sp].mean(0).tolist(), share_above_all=above.mean(0).tolist(),
                   max_unsplit=Gn[~sp].max(0).tolist() if (~sp).any() else None,
                   pred_split=pred[sp].mean(0).tolist(), agree_split=(above[sp] == pred[sp]).mean(0).tolist(),
                   singleton_pairs=float(((size[ca] == 1) & (size[cb] == 1) & split).double().mean()),
                   rstar_over_w_med_split=float(np.median(rs[sp]) / W), delta_over_h_med=float(np.median((delta / h).numpy()[sp])),
                   s_over_delta_med=float(np.median((s2.sqrt() / delta.clamp_min(1e-12)).numpy()[sp])))
        res["rows"].append(row)
        print(f"n {n} M {M:4d} split {row['split']:.2f} singleton pairs {row['singleton_pairs']:.2f} | r*/w med {row['rstar_over_w_med_split']:.2f} "
              f"s/delta med {row['s_over_delta_med']:.2f} delta/h med {row['delta_over_h_med']:.2f}", flush=True)
        print("   r/w           " + " ".join(f"{v:5.2f}" for v in s_w))
        print("   median        " + " ".join(f"{v:5.2f}" for v in row["median"]))
        if row["share_above_unsplit"] is not None:
            print("   >1 unsplit    " + " ".join(f"{v:5.2f}" for v in row["share_above_unsplit"]))
            print("   max unsplit   " + " ".join(f"{v:5.2f}" for v in row["max_unsplit"]))
        print("   >1 split      " + " ".join(f"{v:5.2f}" for v in row["share_above_split"]))
        print("   r<r* split    " + " ".join(f"{v:5.2f}" for v in row["pred_split"]))
        print("   agree split   " + " ".join(f"{v:5.2f}" for v in row["agree_split"]))
        print("   >1 all        " + " ".join(f"{v:5.2f}" for v in row["share_above_all"]), flush=True)
        out[str(n)] = res
        json.dump(out, open(os.path.join(OUT, "split_gain.json"), "w"), indent=1)
