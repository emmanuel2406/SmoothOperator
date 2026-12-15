"""PLAN.md T9: is a blend of two nearer neighbours a more valid image?

One fixed detector (real images against blends of nearest-neighbour pairs, trained on images outside the reference set).
Then blends at fixed depth between nearest same-class neighbours inside reference sets of growing size. A larger set has
nearer neighbours. Also all pairs of the largest set binned by pair distance.
"""
import json, os, sys
import numpy as np, torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
import data as fm
from classifier import SmallCNN

DEV = torch.device(os.environ.get("ONSET_DEVICE") or "cpu")
names, class_idx = fm.parse_classes("Sneaker,Sandal,Shirt,Coat"); k = len(names)
x, y = fm.load_subset(class_idx, "train")
g = torch.Generator().manual_seed(0)
keep = torch.cat([torch.nonzero(y == c).flatten()[torch.randperm(int((y == c).sum()), generator=g)[:3000]] for c in range(k)])
mask = torch.zeros(len(x), dtype=torch.bool); mask[keep] = True
R, Rl = x[keep], y[keep]; Hx, Hl = x[~mask], y[~mask]
perm = torch.randperm(len(Hx), generator=torch.Generator().manual_seed(1))
H1, H1l, H2, H2l = Hx[perm[::2]], Hl[perm[::2]], Hx[perm[1::2]], Hl[perm[1::2]]
flat = lambda t: t.reshape(len(t), -1).float()


sys.path.insert(0, HERE)
from blend_detector import train_detector, Yardstick, blend_pairs
blend_set = lambda X, Xl, lam: blend_pairs(X, Xl, k, lam, DEV)
score = train_detector(H1, H1l, k, DEV, SmallCNN); yard = Yardstick(score(H2))
real = lambda X: (score(X) > yard.thr)                               # above the threshold that 90% of unseen real images pass
auc = lambda X: yard.auc(score(X))


lap = torch.tensor([[0., 1, 0], [1, -4, 1], [0, 1, 0]])[None, None]
hf = lambda X: (F.conv2d(X.float(), lap) ** 2).mean((1, 2, 3)); base_hf = float(hf(H2).median())
res = dict(real_unseen=float(real(H2).float().mean()), sizes=[], bins=[])
print(f"unseen real images called real {res['real_unseen']:.3f}", flush=True)
print("images per class | nearest-neighbour distance (median) | passes at depth 0.1, 0.25, 0.5 | AUC against unseen real at depth 0.25, 0.5 | high-frequency energy at depth 0.5", flush=True)
for npc in (30, 100, 300, 1000, 3000):
    rows = []
    for rep in range(5 if npc < 3000 else 1):
        gs = torch.Generator().manual_seed(100 + rep)
        sel = torch.cat([torch.nonzero(Rl == c).flatten()[torch.randperm(3000, generator=gs)[:npc]] for c in range(k)])
        X, Xl = R[sel], Rl[sel]; row = {}
        for lam in (0.1, 0.25, 0.5):
            B, d = blend_set(X, Xl, lam); row[lam] = float(real(B).float().mean()); row["d"] = float(d.median()); row[f"auc{lam}"] = auc(B)
            if lam == 0.5: row["hf"] = float(hf(B).median()) / base_hf
        rows.append(row)
    m = {kk: float(np.mean([r[kk] for r in rows])) for kk in rows[0]}; res["sizes"].append(dict(n_per_class=npc, **{str(a): b for a, b in m.items()}))
    print(f"{npc:5d} | {m['d']:.2f} | {m[0.1]:.3f} {m[0.25]:.3f} {m[0.5]:.3f} | {m['auc0.25']:.3f} {m['auc0.5']:.3f} | {m['hf']:.3f}", flush=True)
print("largest set, pairs binned by distance (deciles): distance | called real at depth 0.25, 0.5 | high-frequency energy at depth 0.5", flush=True)
B25, d = blend_set(R, Rl, 0.25); B50, _ = blend_set(R, Rl, 0.5); r25, r50, h50 = real(B25).float(), real(B50).float(), hf(B50) / base_hf
order = d.argsort()
for q in range(10):
    ii = order[q * len(d) // 10:(q + 1) * len(d) // 10]
    res["bins"].append(dict(d=float(d[ii].median()), real25=float(r25[ii].mean()), real50=float(r50[ii].mean()), hf50=float(h50[ii].median())))
    print(f"  {res['bins'][-1]['d']:.2f} | {res['bins'][-1]['real25']:.3f} {res['bins'][-1]['real50']:.3f} | {res['bins'][-1]['hf50']:.3f}", flush=True)
json.dump(res, open(os.path.join(HERE, "out", "t9_blend_validity.json"), "w"), indent=1)
print("DONE", flush=True)
