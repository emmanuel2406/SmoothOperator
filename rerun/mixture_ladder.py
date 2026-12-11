"""PLAN.md F3, gain part. Gaussian mixtures with M k-means components per class, from the Wiener filter (M = 1) to
the exact score (M = images per class; on the full set that row is the exact gain itself and is not recomputed). Gain along the same 256 nearest same-class gaps and 12 noise levels as
`fmnist_net.py gain` (seed 0, noise orthogonal to the gap, central difference with the probe's step 0.05 r).
Gamma, gain = 1 point and onset as in d5_ladder.py, against the exact gain. Writes out/mixture_ladder.json."""
import json, math, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
import data as fm
from esf import EmpiricalScore, load_reference
torch.set_num_threads(4)
src = open(os.path.join(HERE, "d5_ladder.py")).read(); ns = {}
exec(src[src.index("def onset"):src.index("mem = {}")], {"np": np, "math": math}, ns)
onset, cross1, gamma = ns["onset"], ns["cross1"], ns["gamma"]
names, class_idx = fm.parse_classes("Sneaker,Sandal,Shirt,Coat"); k = len(names)
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
SETS = [(100, "size100", "fmnist_cond_s2c2_n100", [1, 2, 5, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100], ["gen100", "reg", "mem"]),
        (300, "size300", "fmnist_cond_s2c2_n300", [1, 4, 16, 32, 48, 64, 96, 150, 300], ["gen300"]),
        (1000, "size1000", "fmnist_cond_s2c2_n1000", [1, 4, 16, 32, 48, 64, 96, 128, 256], ["gen1000"]),
        (3000, "size3000", "fmnist_cond_s2c2_n3000", [1, 4, 16, 32, 48, 64, 96, 128, 256], ["gen3k"]),
        (6000, "full", "fmnist_cond_s2c2_full", [1, 4, 16, 32, 48, 64, 96, 128, 256, 1024], ["gen"])]
if len(sys.argv) > 1: SETS = [s for s in SETS if str(s[0]) in sys.argv[1:]]


from gmix import Mixture, kmeans


out = json.load(open(os.path.join(OUT, "mixture_ladder.json"))) if os.path.exists(os.path.join(OUT, "mixture_ladder.json")) else {}
for n, tag, ctag, Ms, nets in SETS:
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
    W = P2[ctag]["w_fine"]; s_w = sigs / W
    G = json.load(open(os.path.join(OUT, f"fmnist_net_gain_{tag}.json")))["gain_orth"]
    exact = np.array([x["g_med"] for x in G["exact"]])
    res = dict(sigma_w=s_w.tolist(), exact=exact.tolist(), nets={nm: [x["g_med"] for x in G[nm]] for nm in nets}, rows=[])
    done = {r["M"]: r for r in out.get(str(n), {}).get("rows", [])}
    print(f"n {n}: r/w     " + " ".join(f"{v:6.2f}" for v in s_w)); print("   exact    " + " ".join(f"{v:6.2f}" for v in exact))
    for nm in nets: print(f"   {nm:8s} " + " ".join(f"{v:6.2f}" for v in res["nets"][nm]))
    for M in Ms:
        groups, comp, base = [], torch.empty(len(Yf), dtype=torch.long), 0
        for c in range(k):
            ic = torch.nonzero(lab == c).flatten(); X = Yf[ic]
            a = torch.arange(len(X)) if M >= len(X) else (torch.zeros(len(X), dtype=torch.long) if M == 1 else kmeans(X, M, c))
            u, a = torch.unique(a, return_inverse=True); comp[ic] = a + base; base += len(u)
            groups += [X[a == j] for j in range(len(u))]
        split = float((comp[probe] != comp[nb]).double().mean())
        if M in done:
            row = dict(done[M]); row["split"] = split; res["rows"].append(row); out[str(n)] = res
            json.dump(out, open(os.path.join(OUT, "mixture_ladder.json"), "w"), indent=1)
            print(f"   M {M:5d}  kept from an earlier run | nearest pairs split {split:.2f}", flush=True); continue
        mix = Mixture(groups, budget=8_000_000)
        # share of probe pairs whose two images share a component
        comp = {}
        gs = []
        for s in sigs:
            x = m_ + s * z_orth; eta = 0.05 * s
            gs.append(float(((mix(x + eta * eh, s * s) - mix(x - eta * eh, s * s)) / (2 * eta) * eh).sum(1).median()))
        gs = np.array(gs); c1 = cross1(sigs, gs); on = onset(s_w, exact, gs)
        row = dict(M=M, split=split, components=len(groups), size_med=float(np.median([len(x) for x in groups])), gain=gs.tolist(), gamma=gamma(sigs, gs, W),
                   cross1_w=c1 and c1 / W, onset_w=on, ratio_to_nets={nm: float(np.median(np.array(res["nets"][nm])[s_w < 1.3] / gs[s_w < 1.3])) for nm in nets})
        res["rows"].append(row); out[str(n)] = res
        json.dump(out, open(os.path.join(OUT, "mixture_ladder.json"), "w"), indent=1)
        print(f"   M {M:5d}  " + " ".join(f"{v:6.2f}" for v in gs) + f" | Gamma {row['gamma']:+.2f} gain=1 at {row['cross1_w'] and round(row['cross1_w'], 2)} onset {on and round(on, 2)}"
              f" | split {split:.2f} | net/mixture below 1.3 w_f " + " ".join(f"{nm} {v:.2f}" for nm, v in row["ratio_to_nets"].items()), flush=True)
    out[str(n)] = res
    json.dump(out, open(os.path.join(OUT, "mixture_ladder.json"), "w"), indent=1)
