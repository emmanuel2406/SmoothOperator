"""PLAN.md Phase 2 (C5 to C9): one FashionMNIST condition = (class set, grouping, reference size).

Protocol and outputs are in onset_lib.run_condition (the team's onset sweep with a finer onset grid, windows measured
and predicted, best onsets overall / per class / per group, predictors). The classifier is the team's SmallCNN,
trained here on 90% of the training images of the class set and cached.
"""
import argparse, os, sys
import torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
from onset_lib import run_condition, DEV
import data as fm
from esf import load_reference
from model import SIGMA_MAX
from classifier import SmallCNN

p = argparse.ArgumentParser()
p.add_argument("--classes", default="Sneaker,Sandal,Shirt,Coat")
p.add_argument("--groups", default="Sneaker,Sandal|Shirt,Coat")
p.add_argument("--n", type=int, default=512)
p.add_argument("--n_ref", type=int, default=None)
p.add_argument("--kappa", type=float, nargs="+", default=[0.5, 1.0])
p.add_argument("--n_r0", type=int, default=20)
p.add_argument("--tag", default="s2c2")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--save_out", action="store_true")
p.add_argument("--dense", type=int, default=0, help="extra onsets from 0.6 to 2.0 fine windows")
p.add_argument("--predictors", default="all", choices=["all", "events", "none"])
args = p.parse_args()

names, class_idx = fm.parse_classes(args.classes)
k = len(names)
Y, labels = load_reference(class_idx, args.n_ref, args.seed)
gid = None
if args.groups and args.groups != "none":
    lut = {n.lower(): j for j, n in enumerate(names)}
    gid = torch.full((k,), -1, dtype=torch.long)
    for gi, grp in enumerate(args.groups.split("|")):
        for nm in grp.split(","):
            gid[lut[nm.strip().lower()]] = gi

clf_path = os.path.join(HERE, "out", os.environ.get("CLF_PREFIX", "fmnist_clf_") + "-".join(n.lower().replace("/", "").replace(" ", "_") for n in names) + ".pt")
clf = SmallCNN(k).to(DEV)
if os.path.exists(clf_path):
    ck = torch.load(clf_path, map_location=DEV); clf.load_state_dict(ck["state"]); clf_acc = ck["acc"]
else:
    torch.manual_seed(0)
    xtr, ytr = fm.load_subset(class_idx, "train")
    perm = torch.randperm(len(xtr)); ho, tr = perm[:len(xtr) // 10], perm[len(xtr) // 10:]
    xa, ya = xtr[tr].to(DEV), ytr[tr].to(DEV)
    opt = torch.optim.Adam(clf.parameters(), 2e-3)
    steps = 3 * ((len(xa) + 255) // 256); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for ep in range(3):
        clf.train(); pm = torch.randperm(len(xa), device=DEV)
        for i in range(0, len(xa), 256):
            j = pm[i:i + 256]; loss = F.cross_entropy(clf(xa[j]), ya[j])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    clf.eval()
    with torch.no_grad():
        clf_acc = float((torch.cat([clf(xtr[ho][i:i + 1000].to(DEV)).argmax(1).cpu() for i in range(0, len(ho), 1000)]) == ytr[ho]).float().mean())
    torch.save({"state": clf.state_dict(), "acc": clf_acc}, clf_path)
clf.eval()
print(f"[{args.tag}] classes {names} groups {args.groups} classifier held-out accuracy {clf_acc:.4f}", flush=True)


@torch.no_grad()
def classify(x):
    prob = torch.softmax(torch.cat([clf(x[i:i + 1000].clamp(-1, 1).to(DEV)) for i in range(0, len(x), 1000)]), 1).cpu()
    return prob.max(1)


run_condition(Y, labels, names, gid, classify, f"fmnist_cond_{args.tag}", kappas=args.kappa, n=args.n, n_r0=args.n_r0, seed=args.seed,
              sigma_max=SIGMA_MAX, save_out=args.save_out, dense=args.dense, predictors=args.predictors,
              extra=dict(groups=args.groups, clf_acc=clf_acc, n_ref=args.n_ref, dense=args.dense, seed=args.seed))
print("DONE", flush=True)
