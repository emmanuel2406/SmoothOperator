"""PLAN.md C2, C3, C4, C10: the team's FashionMNIST onset sweep, re-run locally, plus predictions from the onset state.

Uses the team's own code (experiments/fmnist: data, EmpiricalScore incl. spl_denoise, sample_ode, sigma_schedule, SmallCNN)
and repeats onset.py's 'switch' protocol with the same seeds: exact ESF from sigma = 80 down to the onset r0 (shared
prefix), then per-gap S-PL to 0; metrics I / L_coarse / memorised exactly as in onset.py (paired reference = the exact
completion of the same trajectory, mem_tol 0.025, conf_tol 0.8). The classifier is retrained here on 90% of the training
images (theirs lives on their Modal volume).

Added (T3 of the plan, 'fate at onset'):
  pred_snap  for each trajectory take the exact-flow state at its EFFECTIVE onset (the first prefix level at or below r0
             where the gap of its two nearest images is resolvable, kappa r < h), read off the pair (y1, y2) and
             lam = (1 + clip(u / (1 - kappa r / h), -1, 1)) / 2, and predict the output  lam y1 + (1 - lam) y2
             with NO smoothed ODE steps. The same metrics are applied to the predicted outputs.
  pred_fwd   the same, but the states are plain forward noising x = y0 + r z of training images (no sampler at all).
  fate       per trajectory: predicted vs actual category (degraded / memorised / interpolated), same nearest image,
             distance between predicted and actual output relative to the pair distance.
"""
import argparse, csv, json, math, os, sys, time
import numpy as np, torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
import data as fm
from esf import EmpiricalScore, load_reference
from model import SIGMA_MAX, SIGMA_MIN, sample_ode, sigma_schedule
from classifier import SmallCNN

p = argparse.ArgumentParser()
p.add_argument("--classes", default="Sneaker,Sandal,Shirt,Coat")
p.add_argument("--groups", default="Sneaker,Sandal|Shirt,Coat")
p.add_argument("--n", type=int, default=512)
p.add_argument("--n_ref", type=int, default=None)
p.add_argument("--kappa", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0])
p.add_argument("--n_r0", type=int, default=16)
p.add_argument("--tag", default="s2c2")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--mem_tol", type=float, default=0.025)
p.add_argument("--conf_tol", type=float, default=0.8)
p.add_argument("--eps", type=float, default=0.1)
args = p.parse_args()

DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
names, class_idx = fm.parse_classes(args.classes)
k = len(names)
Y, labels = load_reference(class_idx, args.n_ref, args.seed)
esf = EmpiricalScore(Y, labels, k, DEV)
sc = esf.scales()
lab_cpu = labels.cpu()
gid = None
if args.groups:
    lut = {n.lower(): j for j, n in enumerate(names)}
    gid = torch.full((k,), -1, dtype=torch.long)
    for gi, grp in enumerate(args.groups.split("|")):
        for nm in grp.split(","):
            gid[lut[nm.strip().lower()]] = gi
    G = int(gid.max()) + 1
    mu = torch.stack([esf.Y[esf.labels == c].mean(0) for c in range(k)]).cpu()
    gm = torch.stack([mu[gid == g].mean(0) for g in range(G)])
    sc["h_group"] = torch.pdist(gm).median().item() / 2
top_scale = max(sc["h_coarse"], sc["h_mean"], sc.get("h_group", 0))
print(f"[{args.tag}] classes {names} N_ref {esf.N} h_fine {sc['h_fine']:.3f} h_coarse {sc['h_coarse']:.3f} "
      f"h_classmean {sc['h_mean']:.3f} h_group {sc.get('h_group', float('nan')):.3f}", flush=True)

# ------------------------------------------------------------------ classifier (cached per class set)
clf_path = os.path.join(HERE, "out", "fmnist_clf_" + "-".join(n.lower().replace("/", "").replace(" ", "_") for n in names) + ".pt")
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
print(f"[{args.tag}] classifier held-out accuracy {clf_acc:.4f}", flush=True)


@torch.no_grad()
def classify(x):
    prob = torch.softmax(torch.cat([clf(x[i:i + 1000].clamp(-1, 1).to(DEV)) for i in range(0, len(x), 1000)]), 1).cpu()
    return prob.max(1)                                       # (conf, pred)


@torch.no_grad()
def measure(xo, ref):
    conf, pred = classify(xo)
    d, idx = esf.nearest(xo.to(DEV), 2); d, idx = d.cpu(), idx.cpu()
    d12 = (esf.Y[idx[:, 0].to(DEV)] - esf.Y[idx[:, 1].to(DEV)]).norm(dim=1).cpu()
    rho = d[:, 0] / d12.clamp_min(1e-8)
    deg = (pred != ref[1]) | ((conf < args.conf_tol) & (ref[0] >= args.conf_tol))
    mem = ~deg & (rho < args.mem_tol); itp = ~deg & ~(rho < args.mem_tol)
    out = dict(deg=deg, mem=mem, itp=itp, rho=rho, pred=pred, idx=idx, cat=torch.where(deg, 0, torch.where(mem, 1, 2)))
    if gid is not None: out["deg_group"] = gid[pred] != gid[ref[1]]
    return out


# ------------------------------------------------------------------ starts and noise exactly as onset.py
g = torch.Generator().manual_seed(args.seed)
starts = torch.cat([torch.nonzero(lab_cpu == c).flatten()[torch.randperm(int((lab_cpu == c).sum()), generator=g)]
                    [: (args.n + k - 1) // k] for c in range(k)])[: args.n]
Z = torch.randn((len(starts), 1, 32, 32), generator=g)
y0, c0 = Y[starts], lab_cpu[starts]
n = len(starts)

# exact-ESF critical windows, their definitions
def crossing(rs, vs, level):
    for i in range(len(rs) - 1, 0, -1):
        if vs[i] < level <= vs[i - 1]:
            f = (level - vs[i]) / (vs[i - 1] - vs[i])
            return float(math.exp(math.log(rs[i]) + f * (math.log(rs[i - 1]) - math.log(rs[i]))))
    return None
r_grid = np.geomspace(0.02 * sc["h_fine"], 4 * top_scale, 24); wr = []
with torch.no_grad():
    for r in r_grid:
        x = (y0 + r * Z).to(DEV); w = esf.weights(x, r * r).cpu(); post = w @ esf.onehot.cpu()
        row = [post[torch.arange(n), c0].mean().item(), w[torch.arange(n), starts].mean().item()]
        if gid is not None: row.append((post * (gid[None] == gid[c0][:, None]).float()).sum(1).mean().item())
        wr.append(row)
wr = np.array(wr)
windows = {"r_half_fine": crossing(r_grid, wr[:, 1], 0.5), "r_half_class": crossing(r_grid, wr[:, 0], (1 + 1 / k) / 2)}
if gid is not None: windows["r_half_group"] = crossing(r_grid, wr[:, 2], (1 + 1 / G) / 2)
print(f"[{args.tag}] windows " + "  ".join(f"{a} {b:.3f}" if b else f"{a} none" for a, b in windows.items()), flush=True)

# ------------------------------------------------------------------ exact prefix with a snapshot at every level
r0s = list(np.geomspace(0.1 * sc["h_fine"], 2 * top_scale, args.n_r0))
sig = sorted(set(sigma_schedule(32, min(r0s), SIGMA_MAX)[:-1].tolist()) | set(r0s), reverse=True)
t0 = time.time()
states, x = [Z * SIGMA_MAX], Z * SIGMA_MAX
for a, b in zip(sig[:-1], sig[1:]):
    x = sample_ode(esf.denoise, n, sigmas=[a, b], x_init=x, device=DEV).cpu(); states.append(x)
lev = {r: min(range(len(sig)), key=lambda j: abs(sig[j] - r)) for r in r0s + [SIGMA_MAX]}
print(f"[{args.tag}] exact prefix: {len(sig)} levels ({time.time() - t0:.0f}s)", flush=True)


@torch.no_grad()
def pair_info(xs):
    """for each level: indices of the two nearest training images, half-gap h, coordinate u"""
    H, U, IDX = [], [], []
    for x in xs:
        xd = x.to(DEV); _, idx = esf.nearest(xd, 2)
        y1, y2 = esf.Y[idx[:, 0]], esf.Y[idx[:, 1]]; m, e = (y1 + y2) / 2, (y1 - y2) / 2
        h2 = (e ** 2).sum(1).clamp_min(1e-12)
        U.append((((xd.reshape(n, -1) - m) * e).sum(1) / h2).cpu()); H.append(h2.sqrt().cpu()); IDX.append(idx.cpu())
    return torch.stack(H), torch.stack(U), torch.stack(IDX)


def predict(H, U, IDX, j0, kappa):
    """effective onset level per trajectory, predicted blend weight and predicted output"""
    sv = torch.tensor(sig, dtype=torch.float32)
    eff = torch.full((n,), -1, dtype=torch.long)
    for j in range(j0, len(sig)):
        eff[(eff < 0) & (kappa * sv[j] < H[j])] = j
    never = eff < 0; eff[never] = len(sig) - 1
    ar = torch.arange(n); h, u, idx = H[eff, ar], U[eff, ar], IDX[eff, ar]
    lam = (1 + (u / (1 - kappa * sv[eff] / h).clamp_min(1e-6)).clamp(-1, 1)) / 2; lam[never] = 1.0
    y1, y2 = Y.reshape(len(Y), -1)[idx[:, 0]], Y.reshape(len(Y), -1)[idx[:, 1]]
    xhat = (lam[:, None] * y1 + (1 - lam[:, None]) * y2).reshape(n, 1, 32, 32)
    return dict(eff=eff, lam=lam, h=h, idx=idx, xhat=xhat, late=(eff > j0), cross=lab_cpu[idx[:, 0]] != lab_cpu[idx[:, 1]])


Hs, Us, Is = pair_info(states)
g2 = torch.Generator().manual_seed(args.seed + 1); Z2 = torch.randn((n, 1, 32, 32), generator=g2)
Hf, Uf, If = pair_info([y0 + s * Z2 for s in sig])
print(f"[{args.tag}] pair statistics done ({time.time() - t0:.0f}s)", flush=True)

ode_from = lambda fn, x, r0: sample_ode(fn, n, sigmas=sigma_schedule(24, SIGMA_MIN, r0), x_init=x, device=DEV).cpu()
cell_r0s = r0s + [SIGMA_MAX]
ref = {}
for r0 in cell_r0s:                                          # exact completion = paired reference
    ref[r0] = classify(ode_from(esf.denoise, states[lev[r0]], r0))
print(f"[{args.tag}] exact completions done ({time.time() - t0:.0f}s)", flush=True)

rows, per_traj = [], {}
frac = lambda v: float(v.float().mean())
for kp in args.kappa:
    fn = lambda x, t, kp=kp: esf.spl_denoise(x, t, kp)
    for r0 in cell_r0s:
        j0 = lev[r0]
        xo = ode_from(fn, states[j0], r0); m = measure(xo, ref[r0])
        ps = predict(Hs, Us, Is, j0, kp); ms = measure(ps["xhat"], ref[r0])
        pf = predict(Hf, Uf, If, j0, kp); mf = measure(pf["xhat"], classify(Y[pf["idx"][:, 0]]))
        rel = ((xo - ps["xhat"]).reshape(n, -1).norm(dim=1) / (2 * ps["h"]))
        row = dict(kappa=kp, r0=r0, I=frac(m["itp"]), L=frac(m["deg"]), mem=frac(m["mem"]),
                   I_snap=frac(ms["itp"]), L_snap=frac(ms["deg"]), mem_snap=frac(ms["mem"]),
                   I_fwd=frac(mf["itp"]), L_fwd=frac(mf["deg"]), mem_fwd=frac(mf["mem"]),
                   ramp=frac(ps["lam"] < 1), late=frac(ps["late"]), depth_med=float((1 - ps["lam"]).median()),
                   cross_pair=frac(ps["cross"] & (ps["lam"] < 1)), h_med=float(ps["h"].median()),
                   r_eff_med=float(torch.tensor(sig)[ps["eff"]].median()),
                   agree_cat=frac(m["cat"] == ms["cat"]), same_top1=frac(m["idx"][:, 0] == ps["idx"][:, 0]),
                   relerr_med=float(rel.median()), relerr_q90=float(rel.quantile(0.9)))
        if gid is not None:
            row.update(L_group=frac(m["deg_group"]), L_group_snap=frac(ms["deg_group"]))
        rows.append(row)
        if kp in (0.25, 0.5, 1.0, 2.0):
            per_traj[f"k{kp:g}_r{r0:.3f}"] = np.stack([m["cat"].numpy(), ms["cat"].numpy(), ps["eff"].numpy(),
                                                        (ps["lam"].numpy() * 1000).astype(np.int64), m["rho"].mul(1000).long().numpy()])
    rr = [r for r in rows if r["kappa"] == kp]
    def best(key_I, key_L):
        ok = [r for r in rr if r[key_L] <= args.eps]
        return max(ok, key=lambda r: r[key_I]) if ok else None
    b, bs, bf = best("I", "L"), best("I_snap", "L_snap"), best("I_fwd", "L_fwd")
    fmt = lambda b, a, c: "none" if b is None else f"r0 {b['r0']:.2f} I {b[a]:.2f} L {b[c]:.2f}"
    print(f"[{args.tag}] kappa {kp:g} ({time.time() - t0:.0f}s): best measured {fmt(b, 'I', 'L')} | snapshot {fmt(bs, 'I_snap', 'L_snap')} "
          f"| forward {fmt(bf, 'I_fwd', 'L_fwd')}", flush=True)
    print("      r0: I meas/snap/fwd, L meas/snap/fwd | " + "  ".join(
        f"{r['r0']:.2f}: {r['I']:.2f}/{r['I_snap']:.2f}/{r['I_fwd']:.2f}, {r['L']:.2f}/{r['L_snap']:.2f}/{r['L_fwd']:.2f}" for r in rr), flush=True)

out = os.path.join(HERE, "out", f"fmnist_onset_{args.tag}")
with open(out + ".csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
np.savez_compressed(out + "_traj.npz", **per_traj)
R = np.array([[r[a] for a in ("I", "I_snap", "I_fwd", "L", "L_snap", "L_fwd")] for r in rows])
summary = dict(tag=args.tag, classes=names, N_ref=esf.N, n=n, scales=sc, windows=windows, clf_acc=clf_acc, r0s=cell_r0s, kappas=args.kappa,
               err_I_snap=dict(max=float(np.abs(R[:, 0] - R[:, 1]).max()), mean=float(np.abs(R[:, 0] - R[:, 1]).mean())),
               err_I_fwd=dict(max=float(np.abs(R[:, 0] - R[:, 2]).max()), mean=float(np.abs(R[:, 0] - R[:, 2]).mean())),
               err_L_snap=dict(max=float(np.abs(R[:, 3] - R[:, 4]).max()), mean=float(np.abs(R[:, 3] - R[:, 4]).mean())),
               err_L_fwd=dict(max=float(np.abs(R[:, 3] - R[:, 5]).max()), mean=float(np.abs(R[:, 3] - R[:, 5]).mean())),
               agree_cat_mean=float(np.mean([r["agree_cat"] for r in rows])), rows=rows)
json.dump(summary, open(out + ".json", "w"), indent=1)
print(f"[{args.tag}] predictor error over {len(rows)} cells: I snapshot max {summary['err_I_snap']['max']:.3f} mean {summary['err_I_snap']['mean']:.3f} | "
      f"I forward max {summary['err_I_fwd']['max']:.3f} mean {summary['err_I_fwd']['mean']:.3f} | L snapshot max {summary['err_L_snap']['max']:.3f} "
      f"mean {summary['err_L_snap']['mean']:.3f} | L forward max {summary['err_L_fwd']['max']:.3f} mean {summary['err_L_fwd']['mean']:.3f} | "
      f"category agreement {summary['agree_cat_mean']:.3f}", flush=True)
print("DONE", flush=True)
