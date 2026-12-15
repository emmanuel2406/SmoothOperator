"""PLAN.md C9: are the interpolated outputs valid images? Four metrics on saved sampler outputs.

Needs a condition run with a reduced reference set and --save_out (default tag s2c2_n3000v: 3,000 reference images per
class), so the other 3,000 training images per class are real images the sampler never saw. Those are split in two:
H1 trains a detector, H2 is the yardstick.
  1  classifier confidence of the interpolants, next to H2 real images
  2  detector score: three small CNNs trained to tell H1 real images from blends of H1 nearest-neighbour pairs
     (weight uniform in [0.05, 0.5]); reported as the share of outputs above the threshold that 90% of H2 real images
     pass ('called_real'), and as the AUC against H2 real images, next to reference-set blends at fixed depth
  3  distance to the nearest H2 image, over the same distance for H1 real images
  4  high-frequency energy (mean squared Laplacian), over the value for H2 real images: blends are averages, so they
     are smoother than real images
Interpolants are split by depth (copy ratio rho = distance to nearest reference image / distance between its two nearest).
"""
import argparse, json, os, sys
import numpy as np, torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
import data as fm
from classifier import SmallCNN
sys.path.insert(0, HERE)
from blend_detector import train_detector, Yardstick

p = argparse.ArgumentParser()
p.add_argument("--tag", default="s2c2_n3000v")
p.add_argument("--classes", default="Sneaker,Sandal,Shirt,Coat")
p.add_argument("--n_ref", type=int, default=3000)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--source", default="fmnist_cond", help="prefix of the outputs file: fmnist_cond or fmnist_net_switch")
args = p.parse_args()
DEV = torch.device(os.environ.get("ONSET_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu"))
names, class_idx = fm.parse_classes(args.classes); k = len(names)

# reference / held-out split exactly as esf.load_reference
x, y = fm.load_subset(class_idx, "train")
g = torch.Generator().manual_seed(args.seed)
keep = torch.cat([torch.nonzero(y == c).flatten()[torch.randperm(int((y == c).sum()), generator=g)[:args.n_ref]] for c in range(k)])
mask = torch.zeros(len(x), dtype=torch.bool); mask[keep] = True
R, Rl = x[keep], y[keep]; Hx, Hl = x[~mask], y[~mask]
perm = torch.randperm(len(Hx), generator=torch.Generator().manual_seed(1))
H1, H1l, H2, H2l = Hx[perm[::2]], Hl[perm[::2]], Hx[perm[1::2]], Hl[perm[1::2]]
print(f"reference {len(R)}, held-out H1 {len(H1)}, H2 {len(H2)}", flush=True)
flat = lambda t: t.reshape(len(t), -1)


@torch.no_grad()
def nn_dist(a, b, exclude_self=False, kk=1):
    """distance from each row of a to its nearest (kk-th nearest) row of b, and the index"""
    bd = flat(b).to(DEV); b2 = (bd ** 2).sum(1); outd, outi = [], []
    for i in range(0, len(a), 512):
        ad = flat(a[i:i + 512]).to(DEV).float()
        d2 = ((ad ** 2).sum(1, keepdim=True) - 2 * ad @ bd.T + b2[None]).clamp_min(0)
        v, j = d2.topk(kk + (1 if exclude_self else 0), dim=1, largest=False)
        outd.append(v[:, -1].sqrt().cpu()); outi.append(j[:, -1].cpu())
    return torch.cat(outd), torch.cat(outi)


def blends(X, Xl, lam_lo, lam_hi, seed):
    """blend of each image with its nearest same-class neighbour, weight on the neighbour in [lam_lo, lam_hi]"""
    out = []
    gg = torch.Generator().manual_seed(seed)
    for c in range(k):
        Xc = X[Xl == c]; _, j = nn_dist(Xc, Xc, exclude_self=True)
        lam = (lam_lo + (lam_hi - lam_lo) * torch.rand(len(Xc), generator=gg))[:, None, None, None]
        out.append((1 - lam) * Xc + lam * Xc[j])
    return torch.cat(out)


# detector: H1 real against H1 blends, ensemble of three, threshold calibrated on H2 (blend_detector.py)
p_real = train_detector(H1, H1l, k, DEV, SmallCNN)
yard = Yardstick(p_real(H2))


clf = SmallCNN(k).to(DEV)
ck = torch.load(os.path.join(HERE, "out", "fmnist_clf_" + "-".join(n.lower().replace("/", "").replace(" ", "_") for n in names) + ".pt"), map_location=DEV)
clf.load_state_dict(ck["state"]); clf.eval()


@torch.no_grad()
def conf(X):
    return torch.cat([torch.softmax(clf(X[i:i + 1000].clamp(-1, 1).to(DEV)), 1).max(1).values.cpu() for i in range(0, len(X), 1000)])


lap_k = torch.tensor([[0., 1, 0], [1, -4, 1], [0, 1, 0]])[None, None]
hf = lambda X: (F.conv2d(X.float(), lap_k) ** 2).mean((1, 2, 3))
d_h1, _ = nn_dist(H1, H2); base_d = float(d_h1.median()); base_hf = float(hf(H2).median())
summ = lambda X: dict(n=len(X), conf=float(conf(X).mean()), called_real=yard.passes(p_real(X)), auc=yard.auc(p_real(X)), p_real=float(p_real(X).mean()),
                      nn_dist=float(nn_dist(X, H2)[0].median()) / base_d, hf=float(hf(X).median()) / base_hf) if len(X) else dict(n=0)
res = dict(real_H2=dict(n=len(H2), conf=float(conf(H2).mean()), called_real=yard.passes(p_real(H2)), auc=0.5, p_real=float(p_real(H2).mean()),
                        nn_dist=float(nn_dist(H2, H1)[0].median()) / base_d, hf=1.0),
           reference_copies=summ(R[torch.randperm(len(R), generator=g)[:2000]]))
print("real held-out images:", res["real_H2"], flush=True)
print("reference images:", res["reference_copies"], flush=True)
res["blend_depth"] = {}
for dpt in (0.05, 0.1, 0.2, 0.3, 0.5):
    res["blend_depth"][dpt] = summ(blends(R, Rl, dpt, dpt, 3)[torch.randperm(len(R), generator=g)[:2000]])
    print(f"reference blends at depth {dpt}:", res["blend_depth"][dpt], flush=True)

Z = np.load(os.path.join(HERE, "out", f"{args.source}_{args.tag}_outputs.npz"))
cells = sorted({kk_ for kk_ in Z.files if not kk_.endswith(("_cat", "_rho", "_idx", "_conf"))}, key=lambda s: (float(s.split("_r")[0][1:]), float(s.split("_r")[1])))
res["cells"] = []
for key in cells:
    kp, r0 = float(key.split("_r")[0][1:]), float(key.split("_r")[1])
    X = torch.tensor(Z[key].astype(np.float32)).reshape(-1, 1, 32, 32); cat = torch.tensor(Z[key + "_cat"]); rho = torch.tensor(Z[key + "_rho"])
    itp = cat == 2
    row = dict(kappa=kp, r0=r0, I=float(itp.float().mean()), all=summ(X), itp=summ(X[itp]), shallow=summ(X[itp & (rho < 0.1)]),
               mid=summ(X[itp & (rho >= 0.1) & (rho < 0.25)]), deep=summ(X[itp & (rho >= 0.25)]), copies=summ(X[cat == 1]), degraded=summ(X[cat == 0]))
    res["cells"].append(row)
    f = lambda q: "-" if not q["n"] else f"n {q['n']} conf {q['conf']:.2f} real {q['called_real']:.2f} auc {q['auc']:.2f} dist {q['nn_dist']:.2f} hf {q['hf']:.2f}"
    print(f"kappa {kp:g} r0 {r0:6.2f} I {row['I']:.2f} | interpolants: {f(row['itp'])} | shallow: {f(row['shallow'])} | mid: {f(row['mid'])} | deep: {f(row['deep'])} | copies: {f(row['copies'])}", flush=True)
json.dump(res, open(os.path.join(HERE, "out", f"fmnist_validity_{args.tag}.json"), "w"), indent=1)
print("DONE", flush=True)
