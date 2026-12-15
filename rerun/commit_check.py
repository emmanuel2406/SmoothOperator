"""Where does coarse damage come from? Split L at each onset into two parts.

S-PL keeps the image that is nearest at the onset (fmnist_fate.py: 100% of trajectories). The exact flow run on from the
same state can still move to an image of another class. So
    L = P(output class != exact completion's class, or confidence lost)
splits into
    early commitment   the nearest image at the onset already has a different class than the exact completion
    blend              the nearest image has the right class and the output still fails (cross-class blend or low confidence)
The first part does not depend on kappa while the gap is resolved. It is a property of the exact flow alone:
    mismatch(r0) = P(class of the nearest image at r0 != class of the exact completion).

    python commit_check.py hier --ratio 2
    python commit_check.py fmnist --n_ref 6000
"""
import argparse, json, math, os, sys
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
from esf import EmpiricalScore
from model import SIGMA_MIN, sample_ode, sigma_schedule

p = argparse.ArgumentParser()
p.add_argument("kind", choices=["hier", "fmnist"])
p.add_argument("--ratio", type=float, default=2.0)
p.add_argument("--d", type=int, default=32)
p.add_argument("--C", type=int, default=2)
p.add_argument("--M", type=int, default=128)
p.add_argument("--classes", default="Sneaker,Sandal,Shirt,Coat")
p.add_argument("--groups", default="0,0,1,1")
p.add_argument("--n_ref", type=int, default=6000)
p.add_argument("--kappa", type=float, nargs="+", default=[0.1, 0.5, 1.0, 2.0])
p.add_argument("--n", type=int, default=512)
p.add_argument("--n_r0", type=int, default=14)
p.add_argument("--tag", default=None)
args = p.parse_args()
DEV = torch.device(os.environ.get("ONSET_DEVICE") or "cpu")
torch.manual_seed(0)

if args.kind == "hier":
    d, G, C, M = args.d, 2, args.C, args.M
    ap, ac = 1.0, args.ratio; ag = args.ratio * ac
    g = torch.Generator().manual_seed(1000)
    unit = lambda *s: torch.randn(*s, d, generator=g) / math.sqrt(d)
    ug, uc, up = unit(G), unit(G, C), unit(G, C, M)
    centre = ag * ug[:, None] + ac * uc
    Y = (centre[:, :, None] + ap * up).reshape(G * C * M, d)
    labels = torch.arange(G * C).repeat_interleave(M); k = G * C
    gid = torch.arange(G).repeat_interleave(C); cen = centre.reshape(k, d)

    def classify(x):
        x = x.reshape(len(x), -1).float(); d2 = ((x[:, None] - cen[None]) ** 2).sum(-1)
        return torch.softmax(-d * d2 / 2, 1).max(1)
    sigma_max, sigma_min = 20 * math.sqrt(2) * ag, 1e-4
    tag = args.tag or f"hier_ratio{args.ratio:g}_C{C}"
else:
    import data as fm
    from classifier import SmallCNN
    from esf import load_reference
    names, class_idx = fm.parse_classes(args.classes); k = len(names)
    Y, labels = load_reference(class_idx, args.n_ref, 0)
    gid = torch.tensor([int(v) for v in args.groups.split(",")])
    clf = SmallCNN(k).to(DEV)
    ck = torch.load(os.path.join(HERE, "out", "fmnist_clf_" + "-".join(n.lower().replace("/", "").replace(" ", "_") for n in names) + ".pt"), map_location=DEV)
    clf.load_state_dict(ck["state"]); clf.eval()

    @torch.no_grad()
    def classify(x):
        pr = torch.cat([torch.softmax(clf(x[i:i + 512].clamp(-1, 1).to(DEV)), 1).cpu() for i in range(0, len(x), 512)])
        return pr.max(1)
    sigma_max, sigma_min = 80.0, SIGMA_MIN
    tag = args.tag or f"fmnist_n{args.n_ref}"

esf = EmpiricalScore(Y, labels, k, DEV); sc = esf.scales(); lab = labels.cpu(); n = args.n; shape = tuple(Y.shape[1:])
top = max(sc["h_coarse"], sc["h_mean"])
r0s = list(np.geomspace(0.3 * sc["h_fine"], 2 * top, args.n_r0))
sig = sorted(set(sigma_schedule(32, min(r0s), sigma_max)[:-1].tolist()) | set(r0s), reverse=True)
g = torch.Generator().manual_seed(0); Z = torch.randn((n, *shape), generator=g)
x = Z * sigma_max; states = {}
for a_, b_ in zip(sig[:-1], sig[1:]):
    x = sample_ode(esf.denoise, n, sigmas=[a_, b_], x_init=x, device=DEV).cpu()
    if b_ in r0s: states[b_] = x
ode_from = lambda fn, x, r0: sample_ode(fn, n, sigmas=sigma_schedule(24, sigma_min, r0), x_init=x, device=DEV).cpu()
frac = lambda v: float(v.float().mean())
rows = []
print(f"[{tag}] h_fine {sc['h_fine']:.2f} h_coarse {sc['h_coarse']:.2f}", flush=True)
print("onset | mismatch (nearest image's class != exact completion's), group mismatch | per kappa: L = early commitment + blend, cross-class pair share", flush=True)
for r0 in r0s:
    xs = states[r0]
    conf_ref, c_ref = classify(ode_from(esf.denoise, xs, r0))
    with torch.no_grad():
        _, idx = esf.nearest(xs.to(DEV), 2)
    idx = idx.cpu(); c_nn, c_nn2 = classify(Y[idx[:, 0]].float())[1], classify(Y[idx[:, 1]].float())[1]   # class the classifier gives the nearest images
    row = dict(r0=float(r0), mismatch=frac(c_nn != c_ref), mismatch_group=frac(gid[c_nn] != gid[c_ref]), cross_pair=frac(c_nn != c_nn2))
    txt = []
    for kp in args.kappa:
        xo = ode_from(lambda x, t, kp=kp: esf.spl_denoise(x, t, kp), xs, r0)
        conf, pred = classify(xo)
        deg = (pred != c_ref) | ((conf < 0.8) & (conf_ref >= 0.8))
        early = deg & (c_nn != c_ref); blend = deg & (c_nn == c_ref)
        with torch.no_grad():
            _, io = esf.nearest(xo.to(DEV), 2)
        kept = frac(io.cpu()[:, 0] == idx[:, 0])
        row[f"L_{kp:g}"] = frac(deg); row[f"early_{kp:g}"] = frac(early); row[f"blend_{kp:g}"] = frac(blend)
        row[f"follows_nn_{kp:g}"] = frac(pred == c_nn); row[f"nn_kept_{kp:g}"] = kept
        txt.append(f"k {kp:g}: {frac(deg):.3f} = {frac(early):.3f} + {frac(blend):.3f} (out = nn class {frac(pred == c_nn):.2f})")
    rows.append(row)
    print(f"{r0:7.3f} | {row['mismatch']:.3f} {row['mismatch_group']:.3f} cross {row['cross_pair']:.3f} | " + " | ".join(txt), flush=True)
json.dump(dict(tag=tag, scales=sc, rows=rows, kappas=args.kappa), open(os.path.join(HERE, "out", f"commit_check_{tag}.json"), "w"), indent=1)
print("DONE", flush=True)
