"""PLAN.md Phase 3 on this Mac (reduced D2, D3, D4): a trained U-Net as the smoother.

Uses the team's Denoiser / edm_loss / sampler (experiments/fmnist/model.py) and their training recipe (AdamW, lr 2e-4,
warm-up 500, EMA 0.999, gradient clip 1), on the s2c2 class set. Nothing is written into the team's repo.

  train   --name NAME [--n_per_class N] [--steps S] [--wd W] [--dropout P] [--ch 64,128,128]     -> out/fmnist_net_NAME.pt (EMA weights)
  switch  --above exact|NAME --below NAME [--n_per_class N] --tag TAG
          above the onset: the exact empirical score of the reference set, or network NAME; below: network NAME.
          Same 512 starts, noise, onset grid and metrics as fmnist_onset.py (I, L, memorised against the exact
          completion of the same trajectory; copy ratio against the reference set), plus 'smoothing throughout'.
  gain    --nets NAME ... [--n_per_class N]
          Gain of each denoiser along nearest-neighbour gaps: g = e^T J e / |e|^2 at x = midpoint + sigma z, by central
          differences, 256 same-class nearest pairs x 12 noise levels; also for the exact score and for S-PL.
          kappa_eff = (h / sigma)(1 - 1/g): the S-PL strength with the same gain (T7).
"""
import argparse, copy, csv, json, math, os, sys, time
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
import data as fm
from esf import EmpiricalScore, load_reference
from model import SIGMA_MAX, SIGMA_MIN, Denoiser, edm_loss, sample_ode, sigma_schedule, count_params
from classifier import SmallCNN

p = argparse.ArgumentParser()
p.add_argument("mode", choices=["train", "switch", "gain"])
p.add_argument("--classes", default="Sneaker,Sandal,Shirt,Coat")
p.add_argument("--name", default="gen")
p.add_argument("--n_per_class", type=int, default=None)
p.add_argument("--steps", type=int, default=12000)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--wd", type=float, default=0.0)
p.add_argument("--dropout", type=float, default=0.1)
p.add_argument("--ch", default="64,128,128")
p.add_argument("--above", default="exact")
p.add_argument("--below", default="gen")
p.add_argument("--nets", nargs="+", default=["gen"])
p.add_argument("--tag", default="d3")
p.add_argument("--n", type=int, default=512)
p.add_argument("--n_r0", type=int, default=16)
p.add_argument("--r0_min", type=float, default=None)
p.add_argument("--r0_max", type=float, default=None)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--init_seed", type=int, default=None)
args = p.parse_args()

DEV = torch.device(os.environ.get("ONSET_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu"))
names, class_idx = fm.parse_classes(args.classes); k = len(names)
ckpt = lambda nm: os.path.join(HERE, "out", f"fmnist_net_{nm}.pt")
T0 = time.time()
log = lambda s: print(f"[{args.mode} {args.tag if args.mode != 'train' else args.name}] {s} ({time.time() - T0:.0f}s)", flush=True)


def load_net(nm):
    ck = torch.load(ckpt(nm), map_location=DEV)
    net = Denoiser(num_labels=0, ch=tuple(ck.get("ch", (64, 128, 128))), blocks=1, dropout=ck["dropout"]).to(DEV)
    net.load_state_dict(ck["ema"]); net.eval().requires_grad_(False)
    @torch.no_grad()
    def fn(x, t):
        return torch.cat([net.denoiser(x[i:i + 256], t) for i in range(0, len(x), 256)])
    return fn, ck


if args.mode == "train":
    torch.manual_seed(args.seed if args.init_seed is None else args.init_seed)
    xtr, _ = load_reference(class_idx, args.n_per_class, args.seed); xtr = xtr.to(DEV)
    CH = tuple(int(c) for c in args.ch.split(","))
    model = Denoiser(num_labels=0, ch=CH, blocks=1, dropout=args.dropout).to(DEV)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=args.wd)
    log(f"{len(xtr)} images, {count_params(model) / 1e6:.2f}M parameters, {args.steps} steps, wd {args.wd}, dropout {args.dropout}")
    run, hist = 0.0, []
    model.train()
    for step in range(1, args.steps + 1):
        x0 = xtr[torch.randint(0, len(xtr), (args.batch,), device=DEV)]
        for g in opt.param_groups: g["lr"] = 2e-4 * min(1.0, step / 500)
        loss = edm_loss(model, x0)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        decay = min(0.999, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()): pe.lerp_(pm, 1 - decay)
            for be, bm in zip(ema.buffers(), model.buffers()): be.copy_(bm)
        run += loss.item()
        if step % 500 == 0 or step == args.steps:
            hist.append((step, run / (500 if step % 500 == 0 else step % 500))); run = 0.0
            log(f"step {step}/{args.steps} loss {hist[-1][1]:.4f}")
            torch.save(dict(ema=ema.state_dict(), dropout=args.dropout, n_per_class=args.n_per_class, steps=step, wd=args.wd, hist=hist,
                            classes=names, ch=list(CH), init_seed=args.init_seed), ckpt(args.name))
    print("DONE", flush=True); sys.exit(0)

# ------------------------------------------------------------------ shared setup for switch / gain
Y, labels = load_reference(class_idx, args.n_per_class, args.seed)
esf = EmpiricalScore(Y, labels, k, DEV); sc = esf.scales(); lab_cpu = labels.cpu(); Yf = Y.reshape(len(Y), -1)

if args.mode == "switch":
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
        return dict(deg=deg, mem=~deg & (rho < 0.025), itp=~deg & ~(rho < 0.025), rho=rho, conf=conf, idx=idx)

    below, ckb = load_net(args.below)
    above = esf.denoise if args.above == "exact" else load_net(args.above)[0]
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
    log(f"prefix with '{args.above}' done; reference set {esf.N} images, h_fine {sc['h_fine']:.2f}; network '{args.below}' trained {ckb['steps']} steps")
    frac = lambda v: float(v.float().mean()); rows = []; keep = {}; full = {}
    for r0 in r0s + [SIGMA_MAX]:
        xr = ode_from(esf.denoise, states[lev[r0]], r0); ref = classify(xr)     # exact completion of the same state
        xa = xr if args.above == "exact" else ode_from(above, states[lev[r0]], r0); ma = measure(xa, ref)   # 'above' all the way (no switch)
        xo = ode_from(below, states[lev[r0]], r0); m = measure(xo, ref)
        rows.append(dict(r0=r0, I=frac(m["itp"]), L=frac(m["deg"]), mem=frac(m["mem"]), rho_med=float(m["rho"].median()),
                         rho_q10=float(m["rho"].quantile(0.1)), conf=float(m["conf"].mean()),
                         I_noswitch=frac(ma["itp"]), L_noswitch=frac(ma["deg"]), mem_noswitch=frac(ma["mem"]),
                         same_top1=frac(m["idx"][:, 0] == ma["idx"][:, 0])))
        keep[f"r{r0:.3f}"] = xo[:32].reshape(32, -1).numpy().astype(np.float16)
        key = f"k0_r{r0:.3f}"                                               # same layout as fmnist_cond.py --save_out, read by fmnist_validity.py
        full[key] = xo.reshape(n, -1).numpy().astype(np.float16); full[key + "_cat"] = (2 * m["itp"].int() + m["mem"].int()).numpy().astype(np.int8)
        full[key + "_rho"] = m["rho"].numpy().astype(np.float32)
        log(f"onset {r0:6.2f}: I {rows[-1]['I']:.3f} L {rows[-1]['L']:.3f} memorised {rows[-1]['mem']:.3f} copy ratio median {rows[-1]['rho_med']:.3f} | "
            f"no switch: I {rows[-1]['I_noswitch']:.3f} memorised {rows[-1]['mem_noswitch']:.3f} | same nearest image {rows[-1]['same_top1']:.2f}")
    ok = [r for r in rows[:-1] if r["L"] <= 0.1]; b = max(ok, key=lambda r: r["I"]) if ok else None
    out = os.path.join(HERE, "out", f"fmnist_net_switch_{args.tag}")
    json.dump(dict(tag=args.tag, above=args.above, below=args.below, N_ref=esf.N, scales=sc, rows=rows, best=b), open(out + ".json", "w"), indent=1)
    np.savez_compressed(out + "_samples.npz", **keep)
    np.savez_compressed(out + "_outputs.npz", **full)
    log(f"best onset {b and round(b['r0'], 2)} I {b and round(b['I'], 3)} L {b and round(b['L'], 3)}; throughout I {rows[-1]['I']:.3f} L {rows[-1]['L']:.3f} memorised {rows[-1]['mem']:.3f}")
    print("DONE", flush=True)

if args.mode == "gain":
    g = torch.Generator().manual_seed(args.seed)
    probe = torch.randperm(esf.N, generator=g)[:256]; P = len(probe)
    with torch.no_grad():
        d = esf.sqdist(Yf[probe].to(DEV)).sqrt().cpu()
    d[torch.arange(P), probe] = float("inf"); d[lab_cpu[probe][:, None] != lab_cpu[None]] = float("inf")
    nb = d.argmin(1); y1, y2 = Yf[probe], Yf[nb]; m_, e_ = (y1 + y2) / 2, (y1 - y2) / 2; h = e_.norm(dim=1)
    z = torch.randn((P, Yf.shape[1]), generator=g)
    sigs = np.geomspace(0.1 * sc["h_fine"], 4 * sc["h_fine"], 12)
    fns = {"exact": esf.denoise}
    for kp in (0.5, 1.0, 2.0): fns[f"spl_{kp:g}"] = (lambda x, t, kp=kp: esf.spl_denoise(x, t, kp))
    for nm in args.nets: fns[nm] = load_net(nm)[0]
    eh = e_ / h[:, None]; z_orth = z - (z * eh).sum(1, keepdim=True) * eh     # probe 'orth': noise orthogonal to the gap (as in B5)
    res = {nm: [] for nm in fns}; res_orth = {nm: [] for nm in fns}
    for s in sigs:
        eta = 0.05 * s; ed = eh.reshape(P, 1, 32, 32).to(DEV)
        for zz, store in ((z, res), (z_orth, res_orth)):
            x = (m_ + s * zz).reshape(P, 1, 32, 32).to(DEV)
            for nm, fn in fns.items():
                with torch.no_grad():
                    jv = (fn(x + eta * ed, s * s) - fn(x - eta * ed, s * s)) / (2 * eta)
                gval = (jv * ed).reshape(P, -1).sum(1).cpu()
                keff = (h / s) * (1 - 1 / gval.clamp_min(1e-6))
                store[nm].append(dict(sigma=float(s), g_med=float(gval.median()), g_q25=float(gval.quantile(0.25)), g_q75=float(gval.quantile(0.75)),
                                      keff_med=float(keff[gval > 1].median()) if (gval > 1).any() else float("nan"), share_g_above_1=float((gval > 1).float().mean())))
        for lab, store in (("full", res), ("orth", res_orth)):
            log(f"sigma {s:5.2f} (median h {float(h.median()):.2f}) {lab}: gain " + "  ".join(f"{nm} {store[nm][-1]['g_med']:.2f}" for nm in fns) +
                " | kappa_eff " + "  ".join(f"{nm} {store[nm][-1]['keff_med']:.2f}" for nm in fns))
    json.dump(dict(h_med=float(h.median()), sigmas=sigs.tolist(), gain=res, gain_orth=res_orth),
              open(os.path.join(HERE, "out", f"fmnist_net_gain_{args.tag}.json"), "w"), indent=1)
    print("DONE", flush=True)
