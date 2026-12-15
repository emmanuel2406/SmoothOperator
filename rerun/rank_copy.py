"""Copying through contraction inside one mode. Proposition 13 (ii) applied to the k-means component of the start's
image y: the tail from x = y + r0 z ends at mu + V diag(b) V^T (x - mu), with b_i = sqrt(lam_i / (lam_i + r0^2)) on the
component's span and 0 off it. So out - y = V((b - 1) a + r0 b zeta), with a = V^T (y - mu) and zeta standard normal.
The copy ratio is |out - y| over the distance from y to its nearest other training image. I sample 400 images y and one
zeta each, and compare the share below 1/3 and the median with the measured mixture tails and U-Net tails
(out/f4_near.json). Writes out/rank_copy.json."""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
import data as fm
from esf import EmpiricalScore, load_reference
from gmix import kmeans
torch.set_num_threads(2)
names, class_idx = fm.parse_classes("Sneaker,Sandal,Shirt,Coat"); k = len(names)
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
F = json.load(open(os.path.join(OUT, "f4_near.json"))) if os.path.exists(os.path.join(OUT, "f4_near.json")) else {}
SETS = [(100, "fmnist_cond_s2c2_n100", "d2x", [1, 3, 5, 7, 16, 20, 40, 45, 50, 51, 60, 70, 80], {1: "w_n100", 5: "w_n100M5", 20: "w_n100M20", 40: "w_n100M40", 50: "w_n100M50", 60: "w_n100M60", 70: "w_n100M70", 80: "w_n100M80"}, {50: "d3n100", 7: "d3wd3", 45: "d3wd1", 51: "d3wd03", 3: "d3c32", 16: "d3c48"}),
        (300, "fmnist_cond_s2c2_n300", "d3n300", [1, 6, 16, 64], {1: "w_n300"}, {6: "d3n300"}),
        (1000, "fmnist_cond_s2c2_n1000", "d3n1000", [1, 12, 64], {1: "w_n1000"}, {12: "d3n1000"}),
        (6000, "fmnist_cond_s2c2_full", "d3", [1, 16, 57, 64, 256, 1024], {1: "w_full", 16: "w_fullM16", 64: "w_fullM64", 256: "w_fullM256", 1024: "w_fullM1024"}, {57: "d3"})]
if len(sys.argv) > 1: SETS = [s for s in SETS if str(s[0]) in sys.argv[1:]]

out = json.load(open(os.path.join(OUT, "rank_copy.json"))) if os.path.exists(os.path.join(OUT, "rank_copy.json")) else {}
for n, ctag, grid_tag, Ms, mix_tags, net_tags in SETS:
    Y, labels = load_reference(class_idx, n if n < 6000 else None, 0)
    lab = labels.cpu(); Yf = Y.reshape(len(Y), -1).double(); N, d = Yf.shape
    W = P2[ctag]["w_fine"]
    r0s = [r["r0"] for r in json.load(open(os.path.join(OUT, f"fmnist_net_switch_{grid_tag}.json")))["rows"]][:8]
    g = torch.Generator().manual_seed(0)
    ys = torch.randperm(N, generator=g)[:400]
    D = torch.cdist(Yf[ys], Yf); D[torch.arange(len(ys)), ys] = float("inf"); gap = D.min(1).values
    zeta = torch.randn((len(ys), d), generator=g).double()
    res = dict(r0_w=[r / W for r in r0s], rows=[])
    for M in Ms:
        comp = torch.empty(N, dtype=torch.long); groups = {}
        for c in range(k):
            ic = torch.nonzero(lab == c).flatten(); X = Yf[ic]
            a = torch.zeros(len(X), dtype=torch.long) if M == 1 else kmeans(X, M, c)
            comp[ic] = a + c * M
            for j in torch.unique(a).tolist(): groups[j + c * M] = ic[a == j]
        basis = {}
        pred = {r0: [] for r0 in r0s}; rank = []
        for i, y in enumerate(ys.tolist()):
            j = int(comp[y])
            if j not in basis:
                X = Yf[groups[j]]; mu = X.mean(0)
                if len(X) > 1:
                    _, S, Vt = torch.linalg.svd(X - mu, full_matrices=False); lam = S ** 2 / len(X); keep = lam > 1e-10 * lam.max()
                    basis[j] = (mu, Vt[keep], lam[keep])
                else:
                    basis[j] = (mu, torch.zeros(0, d, dtype=torch.float64), torch.zeros(0, dtype=torch.float64))
            mu, Vt, lam = basis[j]; a = Vt @ (Yf[y] - mu); zp = Vt @ zeta[i]; rank.append(len(lam))
            for r0 in r0s:
                b = torch.sqrt(lam / (lam + r0 * r0))
                pred[r0].append(float(((b - 1) * a + r0 * b * zp).norm() / gap[i]))
        row = dict(M=M, rank_med=float(np.median(rank)), near=[float((np.array(pred[r]) < 1 / 3).mean()) for r in r0s],
                   rho_med=[float(np.median(pred[r])) for r in r0s])
        for src, tags in (("mixture", mix_tags), ("net", net_tags)):
            t = tags.get(M)
            if t and t in F:
                rr = F[t]["rows"][:len(r0s)]
                row[src] = dict(tag=t, near=[r["near"] for r in rr], rho_med=[r["rho_med"] for r in rr])
        res["rows"].append(row)
        print(f"n {n} M {M:5d} median rank {row['rank_med']:.0f}", flush=True)
        print("   onset/w        " + " ".join(f"{v:6.3f}" for v in res["r0_w"]))
        print("   near, formula  " + " ".join(f"{v:6.3f}" for v in row["near"]))
        for src in ("mixture", "net"):
            if src in row: print(f"   near, {src:7s}  " + " ".join(f"{v:6.3f}" for v in row[src]["near"]) + f"   ({row[src]['tag']})")
        print("   rho, formula   " + " ".join(f"{v:6.3f}" for v in row["rho_med"]))
        for src in ("mixture", "net"):
            if src in row: print(f"   rho, {src:7s}   " + " ".join(f"{v:6.3f}" for v in row[src]["rho_med"]))
        out[str(n)] = res
        json.dump(out, open(os.path.join(OUT, "rank_copy.json"), "w"), indent=1)
