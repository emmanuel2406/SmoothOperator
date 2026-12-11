"""PLAN.md C11: FashionMNIST with noise re-injected below the onset.

Exact score above the onset (team ODE, as everywhere), S-PL below it, integrated as
    x <- x + (1 + eta)/2 (s^2 - s'^2) score + sqrt(eta (s^2 - s'^2)) xi,
eta = 0 the probability-flow ODE, eta = 1 the reverse SDE (same convention as plan_toy_sde.py). Metrics as the team's:
class changed or confidence lost against the exact completion of the same onset state (L), copy ratio below 0.025
(memorised), the rest interpolants (I). Also: the share of outputs whose nearest image is the nearest image at the onset.
The eta = 0 run is checked against the team's 24-step Heun sampler.

    python c11_sde.py
"""
import argparse, json, math, os, sys, time
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
import data as fm
from classifier import SmallCNN
from esf import EmpiricalScore, load_reference
from model import SIGMA_MIN, SIGMA_MAX, sample_ode, sigma_schedule

p = argparse.ArgumentParser()
p.add_argument("--classes", default="Sneaker,Sandal,Shirt,Coat")
p.add_argument("--n_ref", type=int, default=None)
p.add_argument("--n", type=int, default=256)
p.add_argument("--kappa", type=float, nargs="+", default=[0.5, 1.0])
p.add_argument("--eta", type=float, nargs="+", default=[0.0, 0.25, 1.0])
p.add_argument("--steps", type=int, default=200)
p.add_argument("--onsets", type=float, nargs="+", default=list(np.geomspace(0.5, 12.0, 8)))
p.add_argument("--tag", default="s2c2_full")
args = p.parse_args()
DEV = torch.device(os.environ.get("ONSET_DEVICE") or "cpu")
torch.manual_seed(0); T0 = time.time()
names, class_idx = fm.parse_classes(args.classes); k = len(names)
Y, labels = load_reference(class_idx, args.n_ref, 0)
clf = SmallCNN(k).to(DEV)
ck = torch.load(os.path.join(HERE, "out", "fmnist_clf_" + "-".join(n.lower().replace("/", "").replace(" ", "_") for n in names) + ".pt"), map_location=DEV)
clf.load_state_dict(ck["state"]); clf.eval()


@torch.no_grad()
def classify(x):
    return torch.cat([torch.softmax(clf(x[i:i + 512].clamp(-1, 1).to(DEV)), 1).cpu() for i in range(0, len(x), 512)]).max(1)


esf = EmpiricalScore(Y, labels, k, DEV); sc = esf.scales(); n = args.n; shape = tuple(Y.shape[1:]); Yf = esf.Y.cpu()
r0s = sorted(args.onsets)
sig = sorted(set(sigma_schedule(32, min(r0s), SIGMA_MAX)[:-1].tolist()) | set(r0s), reverse=True)
g = torch.Generator().manual_seed(0); x = torch.randn((n, *shape), generator=g) * SIGMA_MAX; states = {}
for a_, b_ in zip(sig[:-1], sig[1:]):
    x = sample_ode(esf.denoise, n, sigmas=[a_, b_], x_init=x, device=DEV).cpu()
    if b_ in r0s: states[b_] = x


@torch.no_grad()
def em(denoise, x, r0, eta, gen):
    sg = np.geomspace(r0, SIGMA_MIN, args.steps + 1)
    for i in range(args.steps):
        s, s2 = sg[i], sg[i + 1]; dv = s * s - s2 * s2
        score = (denoise(x.to(DEV), s * s).cpu() - x) / (s * s)
        x = x + 0.5 * (1 + eta) * dv * score
        if eta > 0: x = x + math.sqrt(eta * dv) * torch.randn(x.shape, generator=gen)
    return x


@torch.no_grad()
def measure(xo, ref, idx_onset):
    conf, pred = classify(xo)
    d, idx = esf.nearest(xo.to(DEV), 2); d, idx = d.cpu(), idx.cpu()
    rho = d[:, 0] / (Yf[idx[:, 0]] - Yf[idx[:, 1]]).norm(dim=1).clamp_min(1e-8)
    deg = (pred != ref[1]) | ((conf < 0.8) & (ref[0] >= 0.8)); mem = ~deg & (rho < 0.025); itp = ~deg & ~mem
    f = lambda v: float(v.float().mean())
    return dict(I=f(itp), L=f(deg), mem=f(mem), deep=f(itp & (rho >= 0.25)), kept=f(idx[:, 0] == idx_onset), rho_med_itp=float(rho[itp].median()) if itp.any() else None)


rows = []
print(f"[{args.tag}] h_fine {sc['h_fine']:.2f}; onset | per kappa: Heun ODE I/L | eta: I L deep kept", flush=True)
for r0 in r0s:
    xs = states[r0]
    ref = classify(sample_ode(esf.denoise, n, sigmas=sigma_schedule(24, SIGMA_MIN, r0), x_init=xs, device=DEV).cpu())
    with torch.no_grad():
        _, io = esf.nearest(xs.to(DEV), 1)
    io = io.cpu()[:, 0]; txt = []
    for kp in args.kappa:
        fn = lambda x, t, kp=kp: esf.spl_denoise(x, t, kp)
        heun = measure(sample_ode(fn, n, sigmas=sigma_schedule(24, SIGMA_MIN, r0), x_init=xs, device=DEV).cpu(), ref, io)
        row = dict(r0=float(r0), kappa=kp, heun=heun)
        t = [f"k {kp:g}: Heun {heun['I']:.3f}/{heun['L']:.3f}"]
        for eta in args.eta:
            gen = torch.Generator().manual_seed(int(1000 * r0) + int(100 * eta))
            m = measure(em(fn, xs.clone(), r0, eta, gen), ref, io); row[f"eta{eta:g}"] = m
            t.append(f"eta {eta:g}: {m['I']:.3f} {m['L']:.3f} {m['deep']:.3f} {m['kept']:.2f}")
        rows.append(row); txt.append(" | ".join(t))
    print(f"{r0:6.2f} ({time.time() - T0:.0f}s) || " + " || ".join(txt), flush=True)
json.dump(dict(tag=args.tag, scales=sc, args=vars(args), rows=rows), open(os.path.join(HERE, "out", f"c11_sde_{args.tag}.json"), "w"), indent=1)
print("DONE", flush=True)
