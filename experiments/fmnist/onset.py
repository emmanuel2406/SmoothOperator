"""Find the smoothing onset t0 on a FashionMNIST class subset (proposal sections 3 and 4.1-4.2, on images).

Coarse groups = the k classes, fine modes = the individual training images. The score is switched
    s^(t0)_t = s^emp_t (exact ESF)  for t > t0,    s~_t (smoothed)  for t <= t0,
and for each smoother and onset r0 = sqrt(t0) (VE: r(t) = sigma_t / alpha_t = sqrt(t)) we measure, per output,
    coarse-degraded : the classifier's verdict changed vs a paired reference: another class, or it became unsure
                      (max prob < --conf_tol where the reference was confident)              ["central gap / other group"]
                      reference = the start image y0 (nd) or the exact-ESF completion of the same trajectory (switch),
                      so the classifier's own errors cancel and the exact ESF scores L = 0 (--coarse_ref paired).
                      --coarse_ref label uses the true label / ESF posterior instead (has a classifier-error floor;
                      always reported as L_coarse_abs).
    memorized       : not degraded and d(x, NN1) / |NN1 - NN2| < mem_tol                    ["within tol of a training point"]
    interpolated    : neither                                                                 ["valid interior"]
I(t0) = interpolated fraction, L_coarse(t0) = degraded fraction, and t0* = argmax I subject to L_coarse <= eps.

Protocols
  nd      noise-then-denoise (proposal 4.1): start at a training image y0 (stratified over classes), x = y0 + r0 z,
          integrate the PF-ODE from r0 to 0 with the smoother. Averaged over y0 this is exactly the exact-ESF prefix's
          marginal at the switch, and the coarse label is the class of y0. Paired: same y0 and z for every cell.
  switch  full trajectory: exact ESF from sigma_max = 80 down to r0 (one shared prefix for all onsets), then the
          smoother. The coarse label is argmax_c P_emp(c | x_r0). Also runs "smooth throughout" (r0 = sigma_max).

Smoothers (--smooth): spl (Chen's S-PL per gap, one cell per --kappa), net (the --run's EMA UNet, i.e. learned /
regularised smoothing, proposal 4.3), net:<run_dir>, and esf (no smoothing; reference, should memorise).

Critical windows of the exact ESF are measured too (Li et al. forward posterior): for training starts y0 noised to r,
P_emp(class(y0) | x_r) and w_{y0}(x_r). r_half_coarse / r_half_fine are where they fall halfway to chance.
The proposal's hypothesis is  h_fine <~ r(t0) << h_coarse, i.e. r_half_fine <~ r0* < r_half_coarse.

    python experiments/fmnist/onset.py --classes "Sandal,Sneaker" --protocol nd               # ESF + S-PL only, no training
    python experiments/fmnist/onset.py --run experiments/sd_out/fmnist/<run> --smooth spl net --protocol nd switch
Outputs in <out>/: onset_<protocol>.csv, windows.csv, summary.json, onset_<protocol>.png, windows.png, examples_*.png.
"""

import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch

import classifier as C
import data
from esf import EmpiricalScore, load_reference, score_source
from model import SIGMA_MAX, SIGMA_MIN, sample_ode, sigma_schedule
from sample import save_grid
import store

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

p = argparse.ArgumentParser()
p.add_argument("--run", default=None, help="trained run dir: gives the classes, the classifier and the 'net' smoother")
p.add_argument("--classes", default=None, help="comma-separated class names (if no --run)")
p.add_argument("--protocol", nargs="+", choices=["nd", "switch"], default=["nd"])
p.add_argument("--smooth", nargs="+", default=["spl"], help="spl | net | net:<run_dir> | esf (esf is always added)")
p.add_argument("--kappa", type=float, nargs="+", default=[0.25, 0.5, 1.0, 2.0])
p.add_argument("--r0", type=float, nargs="+", default=None, help="onsets in r = sqrt(t) units (default: log grid from the data scales)")
p.add_argument("--n_r0", type=int, default=12)
p.add_argument("--n", type=int, default=256, help="trials per cell")
p.add_argument("--n_ref", type=int, default=None, help="training images per class in the ESF point set (default all)")
p.add_argument("--ode_steps", type=int, default=24, help="Heun steps from r0 to 0 (EDM rho=7 schedule)")
p.add_argument("--prefix_steps", type=int, default=32, help="switch protocol: Heun steps for the exact prefix")
p.add_argument("--mem_tol", type=float, nargs="+", default=[0.025, 0.05, 0.1],
               help="memorised if d(x,NN1)/|NN1-NN2| < tol; first value is primary (0.025 = proposal's 0.05 on a gap of 2)")
p.add_argument("--conf_tol", type=float, default=0.8)
p.add_argument("--coarse_ref", choices=["paired", "label"], default="paired",
               help="paired: degraded = classifier verdict changed vs the start image (nd) / exact completion (switch)")
p.add_argument("--retrain_clf", action="store_true", help="train a fresh classifier (--clf_epochs) into <out>/")
p.add_argument("--eps", type=float, default=0.1, help="coarse-loss budget for t0*")
p.add_argument("--groups", default=None,
               help="two-level test: superclasses as 'A,B|C,D' (e.g. 'Sneaker,Sandal|Shirt,Coat'); adds the window "
                    "r_half_group and L_group = fraction whose classifier group changed vs the paired reference")
p.add_argument("--n_windows", type=int, default=24)
p.add_argument("--clf_epochs", type=int, default=3)
p.add_argument("--batch", type=int, default=512, help="max trajectories per ESF call")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--out", default=None)
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
args = p.parse_args()

dev = torch.device(args.device)
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False  # ESF distances need full fp32
if args.run:
    cfg = store.load_json(args.run, "config.json")
    names, class_idx = cfg["classes"], cfg["class_idx"]
else:
    if not args.classes:
        raise SystemExit("pass --run or --classes")
    names, class_idx = data.parse_classes(args.classes)
    if any(s.split(":")[0] == "net" and ":" not in s for s in args.smooth):
        raise SystemExit("--smooth net needs --run (or use net:<run_dir>)")
k = len(names)
tag = "-".join(n.lower().replace("/", "").replace(" ", "_") for n in names)
out = args.out or os.path.join(args.run or os.path.join(_REPO, "experiments", "sd_out", "fmnist", f"esf_{tag}"), "onset")
os.makedirs(out, exist_ok=True)

Y, labels = load_reference(class_idx, args.n_ref, args.seed)
esf = EmpiricalScore(Y, labels, k, dev)
sc = esf.scales()
print(f"[onset] classes={names} N_ref={esf.N} d={sc['d']}  h_fine={sc['h_fine']:.3f}  h_coarse={sc['h_coarse']:.3f}  "
      f"h_classmean={sc['h_mean']:.3f}  (r = sqrt(t) units)", flush=True)

clf_dir = args.run if args.run and store.exists(args.run, "classifier.pt") else out
if not args.retrain_clf and store.exists(clf_dir, "classifier.pt"):
    clf, clf_acc = C.load_classifier(clf_dir, dev)
else:
    clf, clf_acc = C.train_classifier(class_idx, dev, epochs=args.clf_epochs)
    C.save_classifier(clf, clf_acc, out, k)

g = torch.Generator().manual_seed(args.seed)
# stratified starts (nd protocol and windows): n per cell, classes balanced
starts = torch.cat([torch.nonzero(labels.cpu() == c).flatten()[torch.randperm(int((labels == c).sum()), generator=g)]
                    [: (args.n + k - 1) // k] for c in range(k)])[: args.n]
Z = torch.randn((len(starts), 1, 32, 32), generator=g)
y0, c0 = Y[starts], labels.cpu()[starts]
ex_idx = torch.linspace(0, len(starts) - 1, 8).long()  # example columns span all classes


def batched(fn, x, *a):
    return torch.cat([fn(x[i:i + args.batch], *a) for i in range(0, len(x), args.batch)])


gid = None
if args.groups:  # class index (0..k-1) -> group index
    lut = {n.lower(): j for j, n in enumerate(names)}
    gid = torch.full((k,), -1, dtype=torch.long)
    for gi, grp in enumerate(args.groups.split("|")):
        for n in grp.split(","):
            if n.strip().lower() not in lut:
                raise SystemExit(f"--groups: {n!r} is not one of {names}")
            gid[lut[n.strip().lower()]] = gi
    if (gid < 0).any():
        raise SystemExit(f"--groups must cover every class {names}")
    G = int(gid.max()) + 1
    mu = torch.stack([esf.Y[esf.labels == c].mean(0) for c in range(k)]).cpu()
    gm = torch.stack([mu[gid == g].mean(0) for g in range(G)])
    sc["h_group"] = torch.pdist(gm).median().item() / 2
    sc["groups"] = [[names[c] for c in range(k) if gid[c] == g] for g in range(G)]
    print(f"[onset] groups={sc['groups']}  h_group(group-mean half-gap)={sc['h_group']:.3f}", flush=True)
top_scale = max(sc["h_coarse"], sc["h_mean"], sc.get("h_group", 0))

# ------------------------------------------------------------------ critical windows of the exact ESF
r_grid = np.geomspace(0.02 * sc["h_fine"], 4 * top_scale, args.n_windows)
wrows = []
for r in r_grid:
    x = (y0 + r * Z).to(dev)
    post = batched(lambda xx: esf.class_posterior(xx, r * r), x).cpu()
    w = batched(lambda xx: esf.weights(xx, r * r), x).cpu()
    wrows.append({"r": r, "p_class": post[torch.arange(len(c0)), c0].mean().item(),
                  "w_self": w[torch.arange(len(c0)), starts].mean().item()})
    if gid is not None:  # P(start's group | x_r)
        wrows[-1]["p_group"] = (post * (gid[None] == gid[c0][:, None]).float()).sum(1).mean().item()


def crossing(rs, vs, level):
    """Largest-r-first: first r (descending) where the curve rises above level; log-interpolated."""
    for i in range(len(rs) - 1, 0, -1):
        if vs[i] < level <= vs[i - 1]:
            f = (level - vs[i]) / (vs[i - 1] - vs[i])
            return float(math.exp(math.log(rs[i]) + f * (math.log(rs[i - 1]) - math.log(rs[i]))))
    return None


rs = [w["r"] for w in wrows]
windows = {"r_half_coarse": crossing(rs, [w["p_class"] for w in wrows], (1 + 1 / k) / 2),
           "r_half_fine": crossing(rs, [w["w_self"] for w in wrows], 0.5)}
if gid is not None:
    windows["r_half_group"] = crossing(rs, [w["p_group"] for w in wrows], (1 + 1 / G) / 2)
print("[onset] exact-ESF windows: " + "  ".join(f"{key}={v}" for key, v in windows.items()), flush=True)
with open(os.path.join(out, "windows.csv"), "w", newline="") as f:
    wr = csv.DictWriter(f, fieldnames=list(wrows[0]))
    wr.writeheader()
    wr.writerows(wrows)

r0s = sorted(args.r0) if args.r0 else list(np.geomspace(0.1 * sc["h_fine"], 2 * top_scale, args.n_r0))

# ------------------------------------------------------------------ smoothers
cells = [("esf", None)]
for s in args.smooth:
    if s == "spl":
        cells += [("spl", kp) for kp in args.kappa]
    elif s != "esf":
        cells.append((s, None))
fns = {(s, kp): score_source(s, esf, dev, kp, args.run) for s, kp in cells}
cell_name = lambda s, kp: s if kp is None else f"{s}_k{kp:g}"


@torch.no_grad()
def classify(x):
    prob = torch.softmax(torch.cat([clf(x[i:i + 1000].clamp(-1, 1).to(dev)) for i in range(0, len(x), 1000)]), 1).cpu()
    return prob.max(1)  # conf, pred


@torch.no_grad()
def measure(xo, coarse, ref, start_idx=None):
    """Per-output statistics -> dict of tensors. ref = (conf, pred) of the paired reference."""
    conf, pred = classify(xo)
    d, idx = batched(lambda xx: torch.cat([v.float() for v in [*esf.nearest(xx, 2)]], 1), xo.to(dev)).cpu().split(2, 1)
    idx = idx.long()
    d12 = (esf.Y[idx[:, 0].to(dev)] - esf.Y[idx[:, 1].to(dev)]).norm(dim=1).cpu()
    rho = d[:, 0] / d12.clamp_min(1e-8)
    deg_abs = (pred != coarse) | (conf < args.conf_tol)
    deg_rel = (pred != ref[1]) | ((conf < args.conf_tol) & (ref[0] >= args.conf_tol))
    deg = deg_rel if args.coarse_ref == "paired" else deg_abs
    res = {"deg": deg, "deg_abs": deg_abs, "rho": rho, "pred": pred, "d1": d[:, 0]}
    if gid is not None:
        res["deg_group"] = gid[pred] != gid[ref[1]]
    if start_idx is not None:
        res["returned"] = idx[:, 0] == start_idx.to(idx.device)
        res["dist_start"] = (xo.reshape(len(xo), -1) - esf.Y[start_idx.to(dev)].cpu()).norm(dim=1)
    return res


def row(proto, name, s, kp, r0, m, coarse):
    out_rows = []
    for tol in args.mem_tol:
        mem = ~m["deg"] & (m["rho"] < tol)
        itp = ~m["deg"] & ~(m["rho"] < tol)
        rho_i = m["rho"][itp]
        r = {"protocol": proto, "smoother": name, "source": s, "kappa": "" if kp is None else kp, "r0": r0,
             "t0": r0 * r0, "r0_over_hfine": r0 / sc["h_fine"], "mem_tol": tol,
             "I": itp.float().mean().item(), "L_coarse": m["deg"].float().mean().item(),
             "L_coarse_abs": m["deg_abs"].float().mean().item(),
             **({"L_group": m["deg_group"].float().mean().item()} if "deg_group" in m else {}),
             "memorized": mem.float().mean().item(),
             "other_class": (m["pred"] != coarse).float().mean().item(),
             "rho_med_interp": rho_i.median().item() if len(rho_i) else float("nan"),
             "rho_q90_interp": rho_i.quantile(0.9).item() if len(rho_i) else float("nan"),
             "class_hist": " ".join(str(v) for v in torch.bincount(m["pred"], minlength=k).tolist())}
        if "returned" in m:
            r["returned_to_start"] = m["returned"].float().mean().item()
            r["dist_start_med"] = m["dist_start"].median().item()
        out_rows.append(r)
    return out_rows


def ode_from(fn, x, r0):
    return batched(lambda xx: sample_ode(fn, len(xx), sigmas=sigma_schedule(args.ode_steps, SIGMA_MIN, r0),
                                         x_init=xx, device=dev).cpu(), x)


summary = {"classes": names, "class_idx": class_idx, "N_ref": esf.N, "scales": sc, "windows": windows,
           "classifier_test_acc": clf_acc, "coarse_ref": args.coarse_ref, "args": vars(args), "best": {}}
for proto in args.protocol:
    t_start, rows, examples, ref_sw = time.time(), [], {}, {}
    if proto == "nd":
        coarse, ref = c0, classify(y0)
        x_r0 = {r0: (y0 + r0 * Z) for r0 in r0s}
        cell_r0s = r0s
    else:  # exact prefix from sigma_max, snapshot at every onset
        cell_r0s = r0s + [SIGMA_MAX]
        sig = sorted(set(sigma_schedule(args.prefix_steps, min(r0s), SIGMA_MAX)[:-1].tolist()) | set(r0s), reverse=True)
        snaps, x = {SIGMA_MAX: Z * SIGMA_MAX}, Z * SIGMA_MAX
        for a, b in zip(sig[:-1], sig[1:]):
            x = batched(lambda xx: sample_ode(esf.denoise, len(xx), sigmas=[a, b], x_init=xx, device=dev).cpu(), x)
            if any(abs(b - r) < 1e-9 for r in r0s):
                snaps[min(r0s, key=lambda r: abs(r - b))] = x
        x_r0 = snaps
        post = {r0: batched(lambda xx: esf.class_posterior(xx, r0 * r0), snaps[r0].to(dev)).cpu() for r0 in cell_r0s}
    for (s, kp), fn in fns.items():
        name = cell_name(s, kp)
        for r0 in cell_r0s:
            xo = ode_from(fn, x_r0[r0], r0)
            if proto == "switch":
                coarse = post[r0].argmax(1)
                if s == "esf":  # the exact completion of each trajectory is its paired reference (esf runs first)
                    ref_sw[r0] = classify(xo)
                ref = ref_sw[r0]
            m = measure(xo, coarse, ref, starts if proto == "nd" else None)
            rows += row(proto, name, s, kp, r0, m, coarse)
            examples.setdefault(name, []).append(xo[ex_idx])
        print(f"[onset] {proto} {name:10s} done ({time.time() - t_start:.0f}s)", flush=True)
    with open(os.path.join(out, f"onset_{proto}.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    for name, xs in examples.items():  # rows = onsets (small -> large), 8 fixed starts per row
        save_grid(torch.cat(xs), os.path.join(out, f"examples_{proto}_{name}.png"), nrow=8)

    # t0* = argmax I s.t. L_coarse <= eps, per smoother at the primary tolerance
    best = {}
    prim = [r for r in rows if r["mem_tol"] == args.mem_tol[0]]
    print(f"[onset] {proto}: t0* = argmax I(t0) s.t. L_coarse <= {args.eps}  (mem_tol {args.mem_tol[0]})")
    for name in dict.fromkeys(r["smoother"] for r in prim):
        rr = [r for r in prim if r["smoother"] == name]
        ok = [r for r in rr if r["L_coarse"] <= args.eps]
        b = max(ok, key=lambda r: r["I"]) if ok else None
        best[name] = None if b is None else {k_: b[k_] for k_ in ["r0", "t0", "r0_over_hfine", "I", "L_coarse", "memorized", "L_group"] if k_ in b}
        line = "  ".join(f"{r['r0']:.2f}:{r['I']:.2f}/{r['L_coarse']:.2f}" for r in rr)
        bs = "none" if b is None else "r0={:.3f} (t0={:.3f}) I={:.3f} L={:.3f}".format(b["r0"], b["t0"], b["I"], b["L_coarse"])
        print(f"[onset]   {name:10s} best {bs}\n[onset]     r0:I/L  {line}", flush=True)
    summary["best"][proto] = best

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        names_ = list(dict.fromkeys(r["smoother"] for r in prim))
        npan = 3 if gid is not None else 2
        fig, ax = plt.subplots(1, npan, figsize=(5.5 * npan, 4), sharex=True)
        for i, name in enumerate(names_):
            rr = [r for r in prim if r["smoother"] == name and r["r0"] < SIGMA_MAX]
            col = plt.cm.viridis(i / max(len(names_) - 1, 1)) if name != "esf" else "k"
            ax[0].plot([r["r0"] for r in rr], [r["I"] for r in rr], "o-", color=col, label=name, ms=3)
            ax[1].plot([r["r0"] for r in rr], [r["L_coarse"] for r in rr], "o-", color=col, label=name, ms=3)
            if gid is not None:
                ax[2].plot([r["r0"] for r in rr], [r["L_group"] for r in rr], "o-", color=col, label=name, ms=3)
        for a, ttl in zip(ax, ["interpolation rate I(t0)", "coarse (class) loss L_coarse(t0)", "group loss L_group(t0)"]):
            for key, ls in [("r_half_fine", ":"), ("r_half_coarse", "--"), ("r_half_group", "-.")]:
                if windows.get(key):
                    a.axvline(windows[key], color="gray", ls=ls, lw=1, label=key)
            a.axvline(sc["h_fine"], color="tab:red", ls=":", lw=1, label="h_fine")
            a.set_xscale("log"), a.set_xlabel("onset r0 = sqrt(t0)"), a.set_title(ttl)
        ax[1].axhline(args.eps, color="tab:red", lw=0.8)
        ax[1].legend(fontsize=7)
        fig.suptitle(f"{'/'.join(names)}  protocol={proto}  N_ref={esf.N}  mem_tol={args.mem_tol[0]}")
        fig.tight_layout()
        fig.savefig(os.path.join(out, f"onset_{proto}.png"), dpi=120)
        plt.close(fig)
    except ImportError:
        pass

try:
    import matplotlib.pyplot as plt
    fig, a = plt.subplots(figsize=(5.5, 3.6))
    a.plot(rs, [w["p_class"] for w in wrows], "o-", ms=3, label="P(start class | x_r)")
    a.plot(rs, [w["w_self"] for w in wrows], "o-", ms=3, label="w_start(x_r)")
    if gid is not None:
        a.plot(rs, [w["p_group"] for w in wrows], "o-", ms=3, label="P(start group | x_r)")
    a.axhline(1 / k, color="gray", lw=0.8)
    a.set_xscale("log"), a.set_xlabel("r = sqrt(t)"), a.legend(fontsize=8), a.set_title("exact-ESF critical windows")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "windows.png"), dpi=120)
    plt.close(fig)
except ImportError:
    pass
store.save_json(summary, out, "summary.json", sync=True)
print(f"[onset] outputs in {out}")
