"""Does our window law predict the team's FashionMNIST critical windows? (their run s2c2, smoothing-setup.tex)

Data exactly as theirs: FashionMNIST train, classes Sneaker, Sandal | Shirt, Coat (6000 each, N = 24000), pixels in
[-1, 1], padded to 32 x 32 with -1, loaded with their own experiments/fmnist/data.py. VE convention x = y + r z.
Their windows (forward posterior of the exact empirical distribution, 'Li et al.'), from onset.py:
  fine  : mean over starts of w_self(y0 + r z)                 crosses 1/2
  class : mean P(start class | x)        crosses (1 + 1/4)/2 = 0.625
  group : mean P(start group | x)        crosses (1 + 1/2)/2 = 0.75
Reported in their write-up: fine 2.10, class 4.22, group 9.19.

Step 1: re-measure those windows with their definitions (same r grid rule, 512 starts) -> checks the data match.
Step 2: predict them from distances alone:
  team     r = 0.75 L (their toy rule for a clean binary split, forward posterior = 'SDE' column): L = distance between
           class means within a group (class), between group means (group); fine: L = median nearest-neighbour distance
  law_mean our one-level random-energy law on a symmetric tree: r = D_eff * c(N, q), with
           D_eff^2 = (mean distance^2 of a pair split at this level) - (mean distance^2 of a pair split one level finer),
           N = competitors at the level (fine: 6000 images in the class; class: 2 sibling classes; group: 2 groups),
           q = their crossing level, c(N, q) by exact Monte Carlo of the one-level model (correlation 1/2)
  annealed same random-energy idea with each source's real distances: weights exp(-d^2 / (4 r^2)), mean over
           sources of the source / own-class / own-group share, crossed at their levels
"""
import os, sys, json, math
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
import data as fm                                          # the team's loader (read only)

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
names, cidx = fm.parse_classes("Sneaker,Sandal,Shirt,Coat")
X, lab = fm.load_subset(cidx, "train")
Y = X.reshape(len(X), -1).double(); lab = lab.numpy(); N, d = Y.shape
gid = np.array([0, 0, 1, 1])                               # Sneaker, Sandal | Shirt, Coat
grp = gid[lab]
print(f"classes {names}, N = {N}, d = {d}, per class {np.bincount(lab).tolist()}", flush=True)
Yd = Y.float().to(DEV); sq = (Yd ** 2).sum(1)

def dist2_rows(idx):
    """squared distances from training images idx to all N (float32 on DEV -> float64 numpy)"""
    out = []
    for i in range(0, len(idx), 256):
        a = Yd[idx[i:i + 256]]
        out.append(((a ** 2).sum(1, keepdim=True) - 2 * a @ Yd.T + sq[None]).clamp_min(0).cpu().double().numpy())
    return np.concatenate(out)

# ---------------------------------------------------------------- scales (their definitions, for the r grid)
g = torch.Generator().manual_seed(0)
probe = torch.randperm(N, generator=g)[:2000].numpy()
D2p = dist2_rows(probe); D2p[np.arange(len(probe)), probe] = np.inf
same = lab[probe][:, None] == lab[None]
h_fine = float(np.median(np.sqrt(np.where(same, D2p, np.inf).min(1)))) / 2
h_coarse = float(np.median(np.sqrt(np.where(~same, D2p, np.inf).min(1)))) / 2
mu = np.stack([Y[lab == c].mean(0).numpy() for c in range(4)])
gm = np.stack([mu[gid == j].mean(0) for j in range(2)])
h_mean = float(np.median([np.linalg.norm(mu[a] - mu[b]) for a in range(4) for b in range(a + 1, 4)])) / 2
h_group = float(np.linalg.norm(gm[0] - gm[1])) / 2
print(f"scales: h_fine {h_fine:.3f} h_coarse {h_coarse:.3f} h_classmean {h_mean:.3f} h_group {h_group:.3f} "
      f"(theirs: 3.54 / 4.45 / - / 9.27)", flush=True)

# ---------------------------------------------------------------- step 1: their windows, re-measured
starts = torch.cat([torch.nonzero(torch.tensor(lab) == c).flatten()[torch.randperm(int((lab == c).sum()), generator=g)][:128]
                    for c in range(4)]).numpy()
Z = torch.randn((len(starts), d), generator=g).double()
y0 = Y[starts]
r_grid = np.geomspace(0.02 * h_fine, 4 * max(h_coarse, h_mean, h_group), 48)
onehot_c = np.eye(4)[lab]; onehot_g = np.eye(2)[grp]

def crossing(rs, vs, level):
    for i in range(len(rs) - 1, 0, -1):
        if vs[i] < level <= vs[i - 1]:
            f = (level - vs[i]) / (vs[i - 1] - vs[i])
            return float(math.exp(math.log(rs[i]) + f * (math.log(rs[i - 1]) - math.log(rs[i]))))
    return None

curves = {"fine": [], "class": [], "group": []}
for r in r_grid:
    x = (y0 + r * Z).float().to(DEV); xs = (x ** 2).sum(1, keepdim=True)
    W = []
    for i in range(0, len(x), 128):
        lg = -((xs[i:i + 128] - 2 * x[i:i + 128] @ Yd.T + sq[None]).clamp_min(0)) / (2 * r * r)
        W.append(torch.softmax(lg.cpu().double(), 1).numpy())
    W = np.concatenate(W)
    curves["fine"].append(W[np.arange(len(starts)), starts].mean())
    curves["class"].append((W @ onehot_c)[np.arange(len(starts)), lab[starts]].mean())
    curves["group"].append((W @ onehot_g)[np.arange(len(starts)), grp[starts]].mean())
LEVEL = {"fine": 0.5, "class": 0.625, "group": 0.75}
measured = {k: crossing(r_grid, curves[k], LEVEL[k]) for k in curves}
print(f"step 1, measured windows (forward posterior, their definitions): " +
      "  ".join(f"{k} {v:.2f}" for k, v in measured.items()) + "   (theirs: fine 2.10, class 4.22, group 9.19)", flush=True)

# ---------------------------------------------------------------- step 2a: team's rule r = 0.75 L
sib = {0: 1, 1: 0, 2: 3, 3: 2}
L_class = float(np.mean([np.linalg.norm(mu[0] - mu[1]), np.linalg.norm(mu[2] - mu[3])]))
team = {"fine": 0.75 * 2 * h_fine, "class": 0.75 * L_class, "group": 0.75 * 2 * h_group}

# ---------------------------------------------------------------- step 2b: law_mean (symmetric tree + exact c(N, q))
D2s = dist2_rows(starts); D2s[np.arange(len(starts)), starts] = np.nan
ls, gs = lab[starts][:, None], grp[starts][:, None]
m_img = np.nanmean(np.where(ls == lab[None], D2s, np.nan))                                   # same class
m_cls = np.nanmean(np.where((gs == grp[None]) & (ls != lab[None]), D2s, np.nan))             # sibling class
m_grp = np.nanmean(np.where(gs != grp[None], D2s, np.nan))                                   # other group
Deff = {"fine": math.sqrt(m_img), "class": math.sqrt(m_cls - m_img), "group": math.sqrt(m_grp - m_cls)}
print(f"mean distances: same class {math.sqrt(m_img):.2f}, sibling class {math.sqrt(m_cls):.2f}, other group "
      f"{math.sqrt(m_grp):.2f}; effective level distances " + "  ".join(f"{k} {v:.2f}" for k, v in Deff.items()), flush=True)

rng = np.random.default_rng(1)
def c_of(Ncomp, q, M=4000):
    """one-level model: the source plus Ncomp-1 competitors at distance D = 1, log-weights relative to the source
    -1/(2c^2) - (1/c)(g0 + gj)/sqrt(2) (exact forward posterior on a simplex, correlation 1/2);
    returns c = r/D where the mean source mass equals q (bisection in log c)"""
    G0 = rng.standard_normal(M)[:, None]; GJ = rng.standard_normal((M, Ncomp - 1))
    def mass(c):
        lw = -1 / (2 * c * c) - (G0 + GJ) / (c * math.sqrt(2))
        mx = np.maximum(lw.max(1), 0)
        return float(np.mean(np.exp(-mx) / (np.exp(-mx) + np.exp(lw - mx[:, None]).sum(1))))
    lo, hi = 0.02, 20.0
    for _ in range(40):
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if mass(mid) > q else (lo, mid)
    return math.sqrt(lo * hi)

n_img = int(np.bincount(lab).mean())
cN = {"fine": c_of(n_img, 0.5, M=600), "class": c_of(2, 0.625), "group": c_of(2, 0.75)}
law = {k: Deff[k] * cN[k] for k in Deff}
print("constants c(N, q): " + "  ".join(f"{k} {v:.4f}" for k, v in cN.items()), flush=True)

# ---------------------------------------------------------------- step 2c: annealed with real distances
D2s0 = np.nan_to_num(D2s, nan=0.0)                                                            # self at distance 0
def ann_curve(r):
    lw = -D2s0 / (4 * r * r); lw -= lw.max(1, keepdims=True); w = np.exp(lw); w /= w.sum(1, keepdims=True)
    return (w[np.arange(len(starts)), starts].mean(),
            (w @ onehot_c)[np.arange(len(starts)), lab[starts]].mean(),
            (w @ onehot_g)[np.arange(len(starts)), grp[starts]].mean())
A = np.array([ann_curve(r) for r in r_grid])
annealed = {k: crossing(r_grid, A[:, j], LEVEL[k]) for j, k in enumerate(["fine", "class", "group"])}

res = dict(theirs={"fine": 2.10, "class": 4.22, "group": 9.19}, measured=measured, team_rule=team, law_mean=law,
           annealed=annealed, c=cN, D_eff=Deff, scales=dict(h_fine=h_fine, h_coarse=h_coarse, h_classmean=h_mean, h_group=h_group))
print("\n level | theirs | re-measured | team 0.75L | our law (mean dist) | our law (real dist)", flush=True)
for k in ["fine", "class", "group"]:
    m = measured[k]
    f = lambda v: f"{v:6.2f} ({v / m:4.2f}x)" if v and m else "   -   "
    print(f" {k:5s} | {res['theirs'][k]:6.2f} | {m:11.2f} | {f(team[k])} | {f(law[k])} | {f(annealed[k])}", flush=True)
json.dump(res, open(os.path.join(HERE, "out", "fmnist_window_law.json"), "w"), indent=1)
print("DONE", flush=True)
