"""Is the copy onset a property of the image or of the draw (T15)? At each net's measured copy onset (copy share 0.5 on
the fine grid of jac_fine.json and jac_tail.json, log-linear between onsets), start the tail at y + r0 z for the same 200
training images as jac_tail.py and 4 noise draws z, the first being jac_tail.py's. Records per image and draw the tail
distance D, the Hutchinson tr J at the start (4 probes) and the gap to the output's second neighbour. Summaries: copy share
per draw, share of images copied in all or none of the 4 draws against p^4 + (1-p)^4 for draws independent of the image,
coefficient of variation of D across draws against the bound 1/sqrt(2 tr J), share of log copy ratio variance between
images. CPU. Writes out/copy_onset.json."""
import json, math, os, sys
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
NETS = sys.argv[1:] or ["gen100", "mem12000", "reg", "gen"]
N, K, NZ, CUT = 200, 4, 4, 0.025

A = json.load(open(os.path.join(OUT, "jac_tail.json"))); B = json.load(open(os.path.join(OUT, "jac_fine.json")))


def onset(nm):
    rows = sorted([r for r in A[nm]["rows"] if r["r0_w"] in (0.003, 0.03)] + B[nm]["rows"], key=lambda r: r["r0_w"])
    for r1, r2 in zip(rows, rows[1:]):
        if r1["copies"] >= 0.5 > r2["copies"]:
            t = (r1["copies"] - 0.5) / (r1["copies"] - r2["copies"])
            return math.exp(math.log(r1["r0_w"]) + t * (math.log(r2["r0_w"]) - math.log(r1["r0_w"])))


path = os.path.join(OUT, "copy_onset.json")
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
    ys = torch.randperm(len(Y), generator=g)[:400]; z0 = torch.randn((400, 1, 32, 32), generator=g)
    ys = ys[:N]; zs = [z0[:N]] + [torch.randn((N, 1, 32, 32), generator=torch.Generator().manual_seed(100 + k)) for k in range(1, NZ)]
    rw = onset(nm); r0 = rw * W
    gp = torch.Generator().manual_seed(1)
    D, TR, GAP, SAME = (np.zeros((NZ, N)) for _ in range(4))
    with torch.no_grad():
        for k, z in enumerate(zs):
            x0 = Y[ys] + r0 * z; tr = torch.zeros(N)
            for _ in range(K):
                v = torch.randn(x0.shape, generator=gp); e = 1e-2 * r0
                Jv = (fn(x0 + e * v, r0 * r0) - fn(x0 - e * v, r0 * r0)) / (2 * e)
                tr += (v * Jv).flatten(1).sum(1) / K
            xo = sample_ode(fn, N, sigmas=sigma_schedule(24, SIGMA_MIN, r0), x_init=x0, device=DEV)
            dd, idx = torch.cdist(xo.reshape(N, -1), Yf).topk(2, largest=False)
            GAP[k] = (Yf[idx[:, 0]] - Yf[idx[:, 1]]).norm(dim=1).clamp_min(1e-8).numpy()
            D[k] = (xo - Y[ys]).flatten(1).norm(dim=1).numpy(); TR[k] = tr.clamp_min(1e-8).numpy()
            SAME[k] = (idx[:, 0] == ys).float().numpy()
            print(f"{nm:9s} draw {k}: r0 {rw:.4f} w_f, copies {float((D[k] / GAP[k] < CUT).mean()):.2f}", flush=True)
    rho = D / GAP; cp = rho < CUT; p = float(cp.mean())
    lr = np.log(rho); within = float(lr.var(axis=0, ddof=1).mean()); total = float(lr.var(ddof=1))
    cv = D.std(axis=0, ddof=1) / D.mean(axis=0); bound = 1 / np.sqrt(2 * TR.mean(axis=0))
    Dp = r0 * np.sqrt(TR); rhop = Dp / GAP; kappa = float(np.median(D / Dp))
    res = dict(n=n, wd=ck.get("wd"), r0_w=rw, r0=r0, copies_by_draw=[float(c) for c in cp.mean(axis=1)], copies=p,
               agree_all=float((cp.all(axis=0) | (~cp).all(axis=0)).mean()), agree_indep=p ** 4 + (1 - p) ** 4,
               agree_pair=float((cp[0] == cp[1]).mean()), agree_pair_indep=p ** 2 + (1 - p) ** 2,
               cv_med=float(np.median(cv)), bound_med=float(np.median(bound)), cv_le_bound=float((cv <= bound).mean()),
               cv_over_bound_med=float(np.median(cv / bound)), trJ_med=float(np.median(TR)),
               var_within=within, var_total=total, between_share=1 - within / total,
               corr_draw01=float(np.corrcoef(lr[0], lr[1])[0, 1]), same_image=float(SAME.mean()),
               kappa=kappa, copies_pred=float((rhop < CUT).mean()), copies_pred_kappa=float((kappa * rhop < CUT).mean()),
               rule_agree=float(((rhop < CUT) == cp).mean()), rule_kappa_agree=float(((kappa * rhop < CUT) == cp).mean()),
               D=D.round(5).tolist(), trJ=TR.round(2).tolist(), gap=GAP.round(5).tolist())
    print(f"{nm:9s} r0 {rw:.4f} w_f: copies {p:.2f} | all-or-none {res['agree_all']:.2f} vs independent {res['agree_indep']:.2f} | "
          f"CV {res['cv_med']:.3f} bound {res['bound_med']:.3f} (CV <= bound {res['cv_le_bound']:.2f}) | between-image share "
          f"{res['between_share']:.3f}, corr {res['corr_draw01']:.2f} | rule {res['copies_pred']:.2f} (agree {res['rule_agree']:.2f}), "
          f"kappa {kappa:.3f} rule {res['copies_pred_kappa']:.2f} (agree {res['rule_kappa_agree']:.2f})", flush=True)
    out[nm] = res
    json.dump(out, open(path, "w"))
