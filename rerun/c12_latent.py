"""PLAN.md C12: the switched sampler in a learned latent of FashionMNIST.

Reference set: 3,000 images per class (the same split as fmnist_cond_s2c2_n3000 and C9). The other 3,000 per class train
two MLP autoencoders with a 16-d code: 'plain' (reconstruction only) and 'sup' (plus a linear class head on the code,
cross-entropy weight 1, which pulls classes apart). Codes are standardised with the held-out statistics. The team's
protocol (onset_lib.run_condition) runs on the reference codes; outputs are decoded and judged by the team classifier.
Then decoded outputs go through a blend detector trained in the decoded domain (decoded unseen images against decoded
blends of nearest same-class codes), calibrated so that 90% of decoded unseen images pass.

    python c12_latent.py
"""
import argparse, json, math, os, sys
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
sys.path.insert(0, HERE)
import data as fm
from classifier import SmallCNN
from esf import load_reference
from onset_lib import run_condition
from blend_detector import train_on, Yardstick, nearest_other

p = argparse.ArgumentParser()
p.add_argument("--dim", type=int, default=16)
p.add_argument("--lams", type=float, nargs="+", default=[0.0, 1.0])
p.add_argument("--epochs", type=int, default=40)
p.add_argument("--n", type=int, default=512)
p.add_argument("--n_r0", type=int, default=20)
p.add_argument("--det_epochs", type=int, default=8)
p.add_argument("--tag_prefix", default="latent_fmnist")
args = p.parse_args()
DEV = torch.device(os.environ.get("ONSET_DEVICE") or "cpu")
names, class_idx = fm.parse_classes("Sneaker,Sandal,Shirt,Coat"); k = len(names); gid = torch.tensor([0, 0, 1, 1])

x, y = fm.load_subset(class_idx, "train")
g = torch.Generator().manual_seed(0)
keep = torch.cat([torch.nonzero(y == c).flatten()[torch.randperm(int((y == c).sum()), generator=g)[:3000]] for c in range(k)])
mask = torch.zeros(len(x), dtype=torch.bool); mask[keep] = True
R, Rl, Hx, Hl = x[keep], y[keep], x[~mask], y[~mask]
R2, _ = load_reference(class_idx, 3000, 0); assert torch.equal(R, R2)
perm = torch.randperm(len(Hx), generator=torch.Generator().manual_seed(1))
H1, H1l, H2, H2l = Hx[perm[::2]], Hl[perm[::2]], Hx[perm[1::2]], Hl[perm[1::2]]
clf = SmallCNN(k).to(DEV)
ck = torch.load(os.path.join(HERE, "out", "fmnist_clf_" + "-".join(n.lower().replace("/", "").replace(" ", "_") for n in names) + ".pt"), map_location=DEV)
clf.load_state_dict(ck["state"]); clf.eval()


class AE(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.enc = nn.Sequential(nn.Flatten(), nn.Linear(1024, 512), nn.ReLU(), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, d))
        s.dec = nn.Sequential(nn.Linear(d, 256), nn.ReLU(), nn.Linear(256, 512), nn.ReLU(), nn.Linear(512, 1024), nn.Tanh())
        s.head = nn.Linear(d, k)


def train_ae(lam):
    torch.manual_seed(0); m = AE(args.dim).to(DEV); opt = torch.optim.Adam(m.parameters(), 1e-3)
    for ep in range(args.epochs):
        pm = torch.randperm(len(Hx))
        for i in range(0, len(Hx), 256):
            j = pm[i:i + 256]; xb = Hx[j].to(DEV); z = m.enc(xb)
            loss = F.mse_loss(m.dec(z), xb.reshape(len(xb), -1)) + lam * F.cross_entropy(m.head(z), Hl[j].to(DEV))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    return m.eval()


summary = {}
for lam in args.lams:
    name = f"lam{lam:g}_d{args.dim}"; tag = f"{args.tag_prefix}_{name}"
    m = train_ae(lam)
    with torch.no_grad():
        zh = torch.cat([m.enc(Hx[i:i + 2000].to(DEV)) for i in range(0, len(Hx), 2000)]).cpu(); mu, sd = zh.mean(0), zh.std(0)
        Z = (torch.cat([m.enc(R[i:i + 2000].to(DEV)) for i in range(0, len(R), 2000)]).cpu() - mu) / sd
        recon_h2 = torch.cat([m.dec(m.enc(H2[i:i + 2000].to(DEV))) for i in range(0, len(H2), 2000)]).cpu().reshape(-1, 1, 32, 32)
        mse = float(F.mse_loss(recon_h2, H2)); head_acc = float((m.head(m.enc(H2.to(DEV))).argmax(1).cpu() == H2l).float().mean())

    @torch.no_grad()
    def decode(zs):
        zs = zs.reshape(len(zs), -1).float()
        return torch.cat([m.dec((zs[i:i + 2000] * sd + mu).to(DEV)) for i in range(0, len(zs), 2000)]).cpu().reshape(-1, 1, 32, 32)

    @torch.no_grad()
    def classify(zs):
        X = decode(zs)
        return torch.cat([torch.softmax(clf(X[i:i + 1000].clamp(-1, 1).to(DEV)), 1).cpu() for i in range(0, len(X), 1000)]).max(1)

    rms = float(((Z - Z.mean(0)) ** 2).sum(1).mean().sqrt())
    print(f"[{tag}] reconstruction MSE on unseen images {mse:.4f}, class head accuracy {head_acc:.3f}, code radius {rms:.2f}", flush=True)
    run_condition(Z, Rl, names, gid, classify, tag, kappas=(0.5, 1.0), n=args.n, n_r0=args.n_r0, sigma_max=20 * rms, save_out=True,
                  extra=dict(dim=args.dim, lam=lam, recon_mse=mse, head_acc=head_acc))
    # validity of the decoded outputs: a detector trained in the decoded domain, decoded unseen images against decoded
    # blends of nearest same-class codes (weight on the neighbour uniform in [0.05, 0.5]), calibrated on decoded unseen images
    with torch.no_grad():
        z1 = (torch.cat([m.enc(H1[i:i + 2000].to(DEV)) for i in range(0, len(H1), 2000)]).cpu() - mu) / sd
    def code_blends(Zs, Zl, lam):
        out = []
        for c in range(k):
            Zc = Zs[Zl == c]; j, _ = nearest_other(Zc, DEV); w = lam(len(Zc)) if callable(lam) else torch.full((len(Zc),), float(lam))
            out.append((1 - w[:, None]) * Zc + w[:, None] * Zc[j])
        return torch.cat(out)
    score = train_on(decode(z1), lambda gg: decode(code_blends(z1, H1l, lambda n: 0.05 + 0.45 * torch.rand(n, generator=gg))), DEV, SmallCNN, epochs=args.det_epochs)
    yard = Yardstick(score(recon_h2))
    O = np.load(os.path.join(HERE, "out", f"{tag}_outputs.npz"))
    cells = sorted({c for c in O.files if not c.endswith(("_cat", "_rho", "_idx", "_conf"))}, key=lambda s: (float(s.split("_r")[0][1:]), float(s.split("_r")[1])))
    copies = decode(Z[torch.randperm(len(Z), generator=torch.Generator().manual_seed(2))[:2000]])
    res = dict(recon_mse=mse, head_acc=head_acc, decoded_unseen=yard.passes(score(recon_h2)), decoded_copies=dict(passes=yard.passes(score(copies)), auc=yard.auc(score(copies))),
               code_blends={}, cells=[])
    for dpt in (0.1, 0.25, 0.5):
        sb = score(decode(code_blends(Z, Rl, dpt))); res["code_blends"][str(dpt)] = dict(passes=yard.passes(sb), auc=yard.auc(sb))
    print(f"[{tag}] detector passes: decoded unseen images {res['decoded_unseen']:.2f}, decoded reference codes {res['decoded_copies']['passes']:.2f} (AUC {res['decoded_copies']['auc']:.2f}); "
          + ", ".join(f"code blends depth {a}: {v['passes']:.2f} (AUC {v['auc']:.2f})" for a, v in res["code_blends"].items()), flush=True)
    for key in cells:
        kp, r0 = float(key.split("_r")[0][1:]), float(key.split("_r")[1])
        X = decode(torch.tensor(O[key].astype(np.float32))); cat = torch.tensor(O[key + "_cat"]); rho = torch.tensor(O[key + "_rho"]); sc_ = score(X)
        itp, mem = cat == 2, cat == 1
        row = dict(kappa=kp, r0=r0, I=float(itp.float().mean()), itp_pass=yard.passes(sc_[itp]), itp_auc=yard.auc(sc_[itp]), mem_pass=yard.passes(sc_[mem]),
                   deep=float((itp & (rho >= 0.25)).float().mean()), deep_pass=yard.passes(sc_[itp & (rho >= 0.25)]))
        res["cells"].append(row)
        print(f"  kappa {kp:g} r0 {r0:6.2f}: I {row['I']:.3f} deep {row['deep']:.3f} | interpolants pass {row['itp_pass']:.2f} (AUC {row['itp_auc']:.2f}), deep {row['deep_pass']:.2f}, copies {row['mem_pass']:.2f}", flush=True)
    summary[name] = res
    json.dump(summary, open(os.path.join(HERE, "out", f"c12_{args.tag_prefix}_validity.json"), "w"), indent=1)
print("DONE", flush=True)
