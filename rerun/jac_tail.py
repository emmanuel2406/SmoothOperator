"""Does the denoiser's Jacobian trace at the onset set where a U-Net tail ends? Start the net's ODE tail at a training
image plus noise, x = y + r0 z, and run it to 0 with the 24-step schedule of `fmnist_net.py switch`. For a Gaussian
mode centred at y with covariance S the tail ends at y + S^(1/2) (S + r0^2)^(-1/2) r0 z, so |out - y|^2 has mean
r0^2 tr J(r0), with J(r0) = S (S + r0^2)^(-1) the denoiser's Jacobian (Prop 15 with a = 0; by Tweedie r0^2 tr J is the
posterior variance at the onset). Here tr J is a Hutchinson estimate at x with central differences, 4 probes per image.
200 training images per net (the first 200 draws of floor_check.py), CPU. Writes out/jac_tail.json.
JAC_R0W sets the onsets in fine windows and JAC_OUT the output name, for the fine grid of the copy onset (jac_fine)."""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
import data as fm
from esf import load_reference
from model import SIGMA_MIN, Denoiser, sample_ode, sigma_schedule
torch.set_num_threads(3)
DEV = torch.device("cpu")
names, class_idx = fm.parse_classes("Sneaker,Sandal,Shirt,Coat")
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
C = {100: "fmnist_cond_s2c2_n100", 300: "fmnist_cond_s2c2_n300", 1000: "fmnist_cond_s2c2_n1000", 3000: "fmnist_cond_s2c2_n3000", None: "fmnist_cond_s2c2_full"}
NETS = sys.argv[1:] or ["gen100", "gen", "gen300", "gen1000", "reg", "mem12000", "mem3000", "gen3k"]
R0W = [float(v) for v in os.environ.get("JAC_R0W", "0.003,0.03,0.15,0.39").split(",")]
N, K = 200, 4

path = os.path.join(OUT, os.environ.get("JAC_OUT", "jac_tail") + ".json")
out = json.load(open(path)) if os.path.exists(path) else {}
refs = {}
for nm in NETS:
    if nm in out: print(nm, "kept", flush=True); continue
    ck = torch.load(os.path.join(OUT, f"fmnist_net_{nm}.pt"), map_location=DEV)
    net = Denoiser(num_labels=0, ch=tuple(ck.get("ch", (64, 128, 128))), blocks=1, dropout=ck["dropout"]).to(DEV)
    net.load_state_dict(ck["ema"]); net.eval().requires_grad_(False)
    fn = lambda x, t: torch.cat([net.denoiser(x[i:i + 200], t) for i in range(0, len(x), 200)])
    n = ck["n_per_class"]
    if n not in refs:
        Y, _ = load_reference(class_idx, n, 0); refs[n] = Y.float()
    Y = refs[n]; Yf = Y.reshape(len(Y), -1); W = P2[C[n]]["w_fine"]
    g = torch.Generator().manual_seed(0)
    ys = torch.randperm(len(Y), generator=g)[:400]; z = torch.randn((400, 1, 32, 32), generator=g)
    ys, z = ys[:N], z[:N]
    gp = torch.Generator().manual_seed(1)
    row = dict(n=n, wd=ck.get("wd"), rows=[])
    with torch.no_grad():
        for rw in R0W:
            r0 = rw * W; x0 = Y[ys] + r0 * z
            tr = torch.zeros(N); err = None
            for _ in range(K):
                v = torch.randn(x0.shape, generator=gp); e = 1e-2 * r0
                fp, fm_ = fn(x0 + e * v, r0 * r0), fn(x0 - e * v, r0 * r0)
                Jv = (fp - fm_) / (2 * e)
                tr += (v * Jv).flatten(1).sum(1) / K
                if err is None: err = (0.5 * (fp + fm_) - Y[ys]).flatten(1).norm(dim=1)
            xo = sample_ode(fn, N, sigmas=sigma_schedule(24, SIGMA_MIN, r0), x_init=x0, device=DEV)
            d = torch.cdist(xo.reshape(N, -1), Yf); dd, idx = d.topk(2, largest=False)
            gap = (Yf[idx[:, 0]] - Yf[idx[:, 1]]).norm(dim=1).clamp_min(1e-8)
            D = (xo - Y[ys]).flatten(1).norm(dim=1); D0 = (r0 * z).flatten(1).norm(dim=1)
            Dp = r0 * tr.clamp_min(0).sqrt()
            rho, rhop = D / gap, Dp / gap
            lr = torch.log(D / Dp.clamp_min(1e-8))
            r = dict(r0_w=rw, r0=r0, trJ_med=float(tr.median()), D_med=float(D.median()), Dpred_med=float(Dp.median()),
                     Dstart_med=float(D0.median()), ratio_med=float(lr.exp().median()),
                     corr_log=float(np.corrcoef(np.log(D.numpy()), np.log(Dp.clamp_min(1e-8).numpy()))[0, 1]),
                     rho_med=float(rho.median()), rhopred_med=float(rhop.median()),
                     near=float((rho < 1 / 3).float().mean()), near_pred=float((rhop < 1 / 3).float().mean()),
                     copies=float((rho < 0.025).float().mean()), copies_pred=float((rhop < 0.025).float().mean()),
                     same_image=float((idx[:, 0] == ys).float().mean()),
                     err_med=float(err.median()), rho_err_med=float((err / gap).median()),
                     tail_over_err_med=float((D / err.clamp_min(1e-8)).median()),
                     tail_ge_err=float((D >= err).float().mean()))
            row["rows"].append(r)
            print(f"{nm:9s} r0 {rw} w_f ({r0:.3f}): trJ {r['trJ_med']:.1f} | D {r['D_med']:.3f} pred {r['Dpred_med']:.3f} "
                  f"start {r['Dstart_med']:.3f} ratio {r['ratio_med']:.2f} corr {r['corr_log']:.2f} | rho {r['rho_med']:.3f} "
                  f"pred {r['rhopred_med']:.3f} | near {r['near']:.2f} pred {r['near_pred']:.2f} | copies {r['copies']:.2f} "
                  f"pred {r['copies_pred']:.2f} | onset error {r['err_med']:.3f} (rho {r['rho_err_med']:.3f}), "
                  f"tail/error {r['tail_over_err_med']:.2f}, tail >= error {r['tail_ge_err']:.2f}", flush=True)
    out[nm] = row
    json.dump(out, open(path, "w"), indent=1)
