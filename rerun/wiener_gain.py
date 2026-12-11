"""Is the generalising U-Net a Wiener filter along nearest-neighbour gaps?
Same 256 probes, partners, orthogonal noise and 12 levels as `fmnist_net.py gain` (seed 0). Gains along the gap of
  pooled   the linear denoiser of one Gaussian with the training set's mean and covariance,
  classes  the denoiser of a mixture of one Gaussian per class (posterior over classes, Wiener filter in each),
against the stored U-Net gains and the exact gain (posterior variance). Gamma and onsets as in d5_ladder.py.
Writes out/wiener_gain.json."""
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
REAL = {x["n"]: x["rows"] for x in json.load(open(os.path.join(OUT, "prop12_real.json")))}
SIZES = [(100, "size100", "fmnist_cond_s2c2_n100", ["gen100", "reg", "mem"]), (300, "size300", "fmnist_cond_s2c2_n300", ["gen300"]),
         (1000, "size1000", "fmnist_cond_s2c2_n1000", ["gen1000"]), (3000, "size3000", "fmnist_cond_s2c2_n3000", ["gen3k"]),
         (6000, "full", "fmnist_cond_s2c2_full", ["gen"])]


class Gauss:
    def __init__(self, X):
        self.mu = X.mean(0); C = (X - self.mu).T @ (X - self.mu) / len(X)
        lam, V = torch.linalg.eigh(C); self.lam, self.V = lam.clamp_min(0), V
    def parts(self, x, s):
        a = (x - self.mu) @ self.V; den = self.lam + s * s
        D = self.mu + (a * (self.lam / den)) @ self.V.T
        ll = -0.5 * (a * a / den).sum(1) - 0.5 * torch.log(den).sum()
        return D, ll


out = []
for n, tag, ctag, nets in SIZES:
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
    pooled = Gauss(Yf); cls = [Gauss(Yf[lab == c]) for c in range(k)]; logpi = torch.log(torch.tensor([(lab == c).double().mean() for c in range(k)]))

    def D_classes(x, s):
        Ds, lls = zip(*[c.parts(x, s) for c in cls]); w = torch.softmax(torch.stack(lls, 1) + logpi, 1)
        return sum(w[:, [c]] * Ds[c] for c in range(k))

    W = P2[ctag]["w_fine"]; G = json.load(open(os.path.join(OUT, f"fmnist_net_gain_{tag}.json")))["gain_orth"]
    s_w = sigs / W; exact = np.array([r["gain_med"] for r in REAL[n]])
    gp, gc = [], []
    for s in sigs:
        x = m_ + s * z_orth; eta = 1e-3 * s
        gp.append(float(((pooled.parts(x + eta * eh, s)[0] - pooled.parts(x - eta * eh, s)[0]) / (2 * eta) * eh).sum(1).median()))
        gc.append(float(((D_classes(x + eta * eh, s) - D_classes(x - eta * eh, s)) / (2 * eta) * eh).sum(1).median()))
    gp, gc = np.array(gp), np.array(gc)
    row = dict(n=n, sigma_w=s_w.tolist(), exact=exact.tolist(), pooled=gp.tolist(), classes=gc.tolist(),
               gamma_pooled=gamma(sigs, gp, W), gamma_classes=gamma(sigs, gc, W),
               onset_pooled=onset(s_w, exact, gp), onset_classes=onset(s_w, exact, gc), nets={})
    print(f"n {n}: r/w      " + " ".join(f"{v:6.2f}" for v in s_w))
    print(f"   exact     " + " ".join(f"{v:6.2f}" for v in exact))
    print(f"   pooled    " + " ".join(f"{v:6.2f}" for v in gp) + f" | Gamma {row['gamma_pooled']:+.2f} onset {row['onset_pooled']}")
    print(f"   classes   " + " ".join(f"{v:6.2f}" for v in gc) + f" | Gamma {row['gamma_classes']:+.2f} onset {row['onset_classes']}")
    for nm in nets:
        gn = np.array([x["g_med"] for x in G[nm]])
        row["nets"][nm] = dict(gain=gn.tolist(), gamma=gamma(sigs, gn, W), onset=onset(s_w, exact, gn),
                               ratio_classes=(gn / gc).tolist(), ratio_pooled=(gn / gp).tolist())
        print(f"   {nm:9s} " + " ".join(f"{v:6.2f}" for v in gn) + f" | Gamma {row['nets'][nm]['gamma']:+.2f} onset {row['nets'][nm]['onset']:.2f}")
        print(f"   net/classes " + " ".join(f"{v:5.2f}" for v in gn / gc), flush=True)
    out.append(row)
json.dump(out, open(os.path.join(OUT, "wiener_gain.json"), "w"), indent=1)
