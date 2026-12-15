"""A longer-trained SmallCNN for one FashionMNIST class set, saved in the cache format the condition script reads
({"state", "acc"}), under a new prefix so the 3-epoch classifiers stay untouched. Same split and optimiser as that script:
10% held out under torch.manual_seed(0), Adam 2e-3 with OneCycle, batch 256. Only the epoch count changes (EPOCHS, 15).
Usage: [CLF_PREFIX=fmnist_clfL_] [EPOCHS=15] [OUT_DIR=out] train_clf.py "Sneaker,Sandal,Shirt,Coat" ...
Pass the prefix to the queue as CLF_PREFIX=fmnist_clfL_ ."""
import os, sys, time, torch, torch.nn.functional as F
torch.set_num_threads(int(os.environ.get("NT", "2")))
HERE = os.path.dirname(os.path.abspath(__file__)); RR = os.path.dirname(HERE)
os.environ.setdefault("FMNIST_ROOT", os.path.join(RR, "data", "fashion_mnist"))
sys.path.insert(0, os.path.join(RR, "..", "SmoothOperator", "experiments", "fmnist"))
import data as fm
from classifier import SmallCNN
EP = int(os.environ.get("EPOCHS", "15")); PRE = os.environ.get("CLF_PREFIX", "fmnist_clfL_"); OUT = os.environ.get("OUT_DIR", os.path.join(RR, "out"))
assert PRE not in ("fmnist_clf_", "mnist_clf_"), "refusing to overwrite the 3-epoch cache"
for spec in sys.argv[1:]:
    T0 = time.time(); names, cidx = fm.parse_classes(spec); k = len(names)
    path = os.path.join(OUT, PRE + "-".join(n.lower().replace("/", "").replace(" ", "_") for n in names) + ".pt")
    torch.manual_seed(0); xtr, ytr = fm.load_subset(cidx, "train")
    perm = torch.randperm(len(xtr)); ho, tr = perm[:len(xtr) // 10], perm[len(xtr) // 10:]; xa, ya = xtr[tr], ytr[tr]
    clf = SmallCNN(k); opt = torch.optim.Adam(clf.parameters(), 2e-3); steps = EP * ((len(xa) + 255) // 256)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for ep in range(EP):
        clf.train(); pm = torch.randperm(len(xa))
        for i in range(0, len(xa), 256):
            j = pm[i:i + 256]; loss = F.cross_entropy(clf(xa[j]), ya[j]); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    clf.eval()
    with torch.no_grad():
        acc_of = lambda ix: float((torch.cat([clf(xtr[ix][i:i + 1000]).argmax(1) for i in range(0, len(ix), 1000)]) == ytr[ix]).float().mean())
        acc, tacc = acc_of(ho), acc_of(tr[:6000])
    torch.save({"state": clf.state_dict(), "acc": acc, "train_acc": tacc, "epochs": EP}, path)
    print(f"{spec}: {EP} epochs, held-out accuracy {acc:.4f}, training accuracy {tacc:.4f}, saved {path} ({time.time() - T0:.0f}s)", flush=True)
