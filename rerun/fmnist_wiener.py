"""Switched sampler with a closed-form Gaussian-mixture tail: exact score above the onset, mixture denoiser below.
--components 1 is one Gaussian per class (a Wiener filter inside each class, posterior over classes); 0 is one pooled
Gaussian; M > 1 splits each class into M k-means clusters with their own mean and covariance. No training.
Same starts, noise, onsets, prefix and metrics as `fmnist_net.py switch`, so outputs pair with D3 / D2x trajectory by
trajectory. Writes out/fmnist_net_switch_{tag}.json and _outputs.npz in the layout fmnist_validity.py reads.
With --pair TAG it also reports the distance to the outputs of out/fmnist_net_switch_TAG_outputs.npz."""
import argparse, json, math, os, sys, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
import data as fm
from esf import EmpiricalScore, load_reference
from model import SIGMA_MAX, SIGMA_MIN, sample_ode, sigma_schedule
from classifier import SmallCNN

p = argparse.ArgumentParser()
p.add_argument("--classes", default="Sneaker,Sandal,Shirt,Coat")
p.add_argument("--n_per_class", type=int, default=None)
p.add_argument("--components", type=int, default=1)
p.add_argument("--tag", default="w_full")
p.add_argument("--pair", default=None)
p.add_argument("--n", type=int, default=512)
p.add_argument("--n_r0", type=int, default=16)
p.add_argument("--r0_min", type=float, default=None)
p.add_argument("--r0_max", type=float, default=None)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
DEV = torch.device(os.environ.get("ONSET_DEVICE") or "cpu")
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
names, class_idx = fm.parse_classes(args.classes); k = len(names)
T0 = time.time()
log = lambda s: print(f"[wiener {args.tag}] {s} ({time.time() - T0:.0f}s)", flush=True)
Y, labels = load_reference(class_idx, args.n_per_class, args.seed)
esf = EmpiricalScore(Y, labels, k, DEV); sc = esf.scales(); lab_cpu = labels.cpu(); Yf = Y.reshape(len(Y), -1)


sys.path.insert(0, HERE)
from gmix import Mixture, kmeans


if args.components == 0: groups = [Yf]
elif args.components == 1: groups = [Yf[lab_cpu == c] for c in range(k)]
else:
    groups = []
    for c in range(k):
        X = Yf[lab_cpu == c]; a = kmeans(X, args.components, args.seed + c)
        groups += [X[a == j] for j in range(args.components) if (a == j).any()]
below = Mixture(groups, device=DEV, dtype=torch.float32, budget=16_000_000)
log(f"{len(groups)} Gaussian components, sizes {min(len(g) for g in groups)} to {max(len(g) for g in groups)}; reference set {esf.N} images, h_fine {sc['h_fine']:.2f}")

clf = SmallCNN(k).to(DEV)
ck = torch.load(os.path.join(HERE, "out", "fmnist_clf_" + "-".join(n.lower().replace("/", "").replace(" ", "_") for n in names) + ".pt"), map_location=DEV)
clf.load_state_dict(ck["state"]); clf.eval()


@torch.no_grad()
def classify(x):
    prob = torch.softmax(torch.cat([clf(x[i:i + 1000].clamp(-1, 1).to(DEV)) for i in range(0, len(x), 1000)]), 1).cpu()
    return prob.max(1)


@torch.no_grad()
def measure(xo, ref):
    conf, pred = classify(xo)
    d, idx = esf.nearest(xo.to(DEV), 2); d, idx = d.cpu(), idx.cpu()
    rho = d[:, 0] / (Yf[idx[:, 0]] - Yf[idx[:, 1]]).norm(dim=1).clamp_min(1e-8)
    deg = (pred != ref[1]) | ((conf < 0.8) & (ref[0] >= 0.8))
    return dict(deg=deg, mem=~deg & (rho < 0.025), itp=~deg & ~(rho < 0.025), rho=rho, conf=conf, idx=idx, d1=d[:, 0])


above = esf.denoise
g = torch.Generator().manual_seed(args.seed)
starts = torch.cat([torch.nonzero(lab_cpu == c).flatten()[torch.randperm(int((lab_cpu == c).sum()), generator=g)]
                    [: (args.n + k - 1) // k] for c in range(k)])[: args.n]
Z = torch.randn((len(starts), 1, 32, 32), generator=g); n = len(starts)
top_scale = max(sc["h_coarse"], sc["h_mean"])
r0s = list(np.geomspace(args.r0_min or 0.1 * sc["h_fine"], args.r0_max or (2 * 9.268 if args.n_per_class is None else 2 * top_scale), args.n_r0))
sig = sorted(set(sigma_schedule(32, min(r0s), SIGMA_MAX)[:-1].tolist()) | set(r0s), reverse=True)
states, x = [Z * SIGMA_MAX], Z * SIGMA_MAX
for a, b in zip(sig[:-1], sig[1:]):
    x = sample_ode(above, n, sigmas=[a, b], x_init=x, device=DEV).cpu(); states.append(x)
lev = {r: min(range(len(sig)), key=lambda j: abs(sig[j] - r)) for r in r0s + [SIGMA_MAX]}
ode_from = lambda fn, x, r0: sample_ode(fn, n, sigmas=sigma_schedule(24, SIGMA_MIN, r0), x_init=x, device=DEV).cpu()
log("exact prefix done")
pair = np.load(os.path.join(HERE, "out", f"fmnist_net_switch_{args.pair}_outputs.npz")) if args.pair else None
frac = lambda v: float(v.float().mean()); rows = []; full = {}
for r0 in r0s + [SIGMA_MAX]:
    xr = ode_from(esf.denoise, states[lev[r0]], r0); ref = classify(xr)
    xo = ode_from(below, states[lev[r0]], r0); m = measure(xo, ref)
    row = dict(r0=r0, I=frac(m["itp"]), L=frac(m["deg"]), mem=frac(m["mem"]), near=frac(m["rho"] < 1 / 3), rho_med=float(m["rho"].median()),
               rho_q10=float(m["rho"].quantile(0.1)), conf=float(m["conf"].mean()))
    key = f"k0_r{r0:.3f}"
    if pair is not None and key in pair.files:
        xp = torch.tensor(pair[key].astype(np.float32)); xf = xo.reshape(n, -1)
        dp = (xf - xp).norm(dim=1); de = (xp - xr.reshape(n, -1)).norm(dim=1)
        mp = measure(xp.reshape(n, 1, 32, 32), ref)
        row.update(pair_dist_med=float(dp.median()), pair_dist_over_nn=float((dp / mp["d1"]).median()), pair_dist_over_exact=float((dp / de.clamp_min(1e-8)).median()),
                   pair_same_class=frac(classify(xo)[1] == classify(xp.reshape(n, 1, 32, 32))[1]), pair_same_top1=frac(m["idx"][:, 0] == mp["idx"][:, 0]),
                   pair_I=frac(mp["itp"]), pair_L=frac(mp["deg"]), pair_rho_med=float(mp["rho"].median()))
    rows.append(row)
    full[key] = xo.reshape(n, -1).numpy().astype(np.float16); full[key + "_cat"] = (2 * m["itp"].int() + m["mem"].int()).numpy().astype(np.int8)
    full[key + "_rho"] = m["rho"].numpy().astype(np.float32)
    log(f"onset {r0:6.2f}: I {row['I']:.3f} L {row['L']:.3f} copies {row['mem']:.3f} near {row['near']:.3f} copy ratio median {row['rho_med']:.3f}" +
        (f" | paired net: I {row['pair_I']:.3f} L {row['pair_L']:.3f} ratio {row['pair_rho_med']:.3f}; distance to it {row['pair_dist_med']:.2f}"
         f" = {row['pair_dist_over_nn']:.2f} of its nearest-image distance, same nearest image {row['pair_same_top1']:.2f}" if "pair_I" in row else ""))
ok = [r for r in rows[:-1] if r["L"] <= 0.1]; b = max(ok, key=lambda r: r["I"]) if ok else None
out = os.path.join(HERE, "out", f"fmnist_net_switch_{args.tag}")
json.dump(dict(tag=args.tag, above="exact", below=f"mixture{args.components}", N_ref=esf.N, scales=sc, rows=rows, best=b), open(out + ".json", "w"), indent=1)
np.savez_compressed(out + "_outputs.npz", **full)
log(f"best onset {b and round(b['r0'], 2)} I {b and round(b['I'], 3)} L {b and round(b['L'], 3)}")
print("DONE", flush=True)
