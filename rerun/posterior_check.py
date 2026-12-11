"""T4 rule 3: can early commitment be read off the onset state without running the flow?

At each onset the state x has class weights p(c | x) under the exact score. Compare
    mismatch      P(class of the nearest image != class of the exact completion)      measured, needs the flow
    not_major     P(class of the nearest image != class with the largest weight)      from the onset state alone
    doubt         E[1 - weight of the nearest image's class]                           from the onset state alone
    follows       P(exact completion's class = class with the largest weight)

    python posterior_check.py --classes Sneaker,Sandal,Shirt,Coat --tag s2c2_full
"""
import argparse, json, os, sys
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
import data as fm
from classifier import SmallCNN
from esf import EmpiricalScore, load_reference
from model import SIGMA_MIN, sample_ode, sigma_schedule

p = argparse.ArgumentParser()
p.add_argument("--classes", default="Sneaker,Sandal,Shirt,Coat")
p.add_argument("--n_ref", type=int, default=6000)
p.add_argument("--n", type=int, default=512)
p.add_argument("--n_r0", type=int, default=14)
p.add_argument("--tag", default="s2c2_full")
args = p.parse_args()
DEV = torch.device(os.environ.get("ONSET_DEVICE") or "cpu")
torch.manual_seed(0)
names, class_idx = fm.parse_classes(args.classes); k = len(names)
Y, labels = load_reference(class_idx, args.n_ref, 0)
clf = SmallCNN(k).to(DEV)
ck = torch.load(os.path.join(HERE, "out", "fmnist_clf_" + "-".join(n.lower().replace("/", "").replace(" ", "_") for n in names) + ".pt"), map_location=DEV)
clf.load_state_dict(ck["state"]); clf.eval()


@torch.no_grad()
def classify(x):
    return torch.cat([torch.softmax(clf(x[i:i + 512].clamp(-1, 1).to(DEV)), 1).cpu() for i in range(0, len(x), 512)]).max(1)


esf = EmpiricalScore(Y, labels, k, DEV); sc = esf.scales(); n = args.n; shape = tuple(Y.shape[1:])
lab_clf = classify(Y.float())[1]                                   # class the classifier gives every training image
oh = torch.nn.functional.one_hot(lab_clf, k).float()
r0s = list(np.geomspace(0.5 * sc["h_fine"], 2 * max(sc["h_coarse"], sc["h_mean"]), args.n_r0))
sig = sorted(set(sigma_schedule(32, min(r0s), 80.0)[:-1].tolist()) | set(r0s), reverse=True)
g = torch.Generator().manual_seed(0); x = torch.randn((n, *shape), generator=g) * 80.0; states = {}
for a_, b_ in zip(sig[:-1], sig[1:]):
    x = sample_ode(esf.denoise, n, sigmas=[a_, b_], x_init=x, device=DEV).cpu()
    if b_ in r0s: states[b_] = x
frac = lambda v: float(v.float().mean()); rows = []
print(f"[{args.tag}] h_fine {sc['h_fine']:.2f}", flush=True)
print("onset | mismatch | not_major doubt | follows | mismatch among: nearest is major, nearest is not major", flush=True)
for r0 in r0s:
    xs = states[r0]
    c_ref = classify(sample_ode(esf.denoise, n, sigmas=sigma_schedule(24, SIGMA_MIN, r0), x_init=xs, device=DEV).cpu())[1]
    with torch.no_grad():
        w = esf.weights(xs.to(DEV), r0 * r0).cpu(); _, idx = esf.nearest(xs.to(DEV), 1)
    post = w @ oh; c_nn = lab_clf[idx.cpu()[:, 0]]; c_maj = post.argmax(1); major = c_nn == c_maj
    row = dict(r0=float(r0), mismatch=frac(c_nn != c_ref), not_major=frac(~major), doubt=float((1 - post[torch.arange(n), c_nn]).mean()),
               follows=frac(c_ref == c_maj), mismatch_major=frac((c_nn != c_ref)[major]) if major.any() else None,
               mismatch_minor=frac((c_nn != c_ref)[~major]) if (~major).any() else None, max_weight=float(post.max(1).values.mean()))
    rows.append(row)
    f = lambda v: "  -  " if v is None else f"{v:.3f}"
    print(f"{r0:7.3f} | {row['mismatch']:.3f} | {row['not_major']:.3f} {row['doubt']:.3f} | {row['follows']:.3f} | {f(row['mismatch_major'])} {f(row['mismatch_minor'])}", flush=True)
json.dump(dict(tag=args.tag, scales=sc, rows=rows), open(os.path.join(HERE, "out", f"posterior_check_{args.tag}.json"), "w"), indent=1)
print("DONE", flush=True)
