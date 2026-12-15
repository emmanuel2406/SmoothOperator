"""The copy-ratio floor of a trained U-Net. Start the net's own ODE tail at a training image plus a little noise,
x = y + r0 z, and run it to 0 with the 24-step schedule of `fmnist_net.py switch`. The copy ratio of the output
(distance to its nearest training image over the gap between its two nearest) at r0 -> 0 is the floor a U-Net tail
cannot go below. Also the one-step error |D(y + s z, s^2) - y| over the gap at s = SIGMA_MIN. 400 training images
per net, CPU. Writes out/floor_check.json."""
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
NETS = sys.argv[1:] or ["gen100", "reg", "mem3000", "mem4000", "mem5000", "mem6000", "mem8000", "mem10000", "mem12000", "gen300", "gen1000", "gen3k", "gen"]
R0W = [0.003, 0.03, 0.15]

out = json.load(open(os.path.join(OUT, "floor_check.json"))) if os.path.exists(os.path.join(OUT, "floor_check.json")) else {}
refs = {}
for nm in NETS:
    if nm in out: print(nm, "kept", out[nm]); continue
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

    def ratio(xo):
        d = torch.cdist(xo.reshape(len(xo), -1), Yf); dd, idx = d.topk(2, largest=False)
        return dd[:, 0] / (Yf[idx[:, 0]] - Yf[idx[:, 1]]).norm(dim=1).clamp_min(1e-8), idx[:, 0] == ys

    with torch.no_grad():
        s = SIGMA_MIN; one, same1 = ratio(fn(Y[ys] + s * z, s * s))
        row = dict(n=n, steps=ck["steps"], wd=ck.get("wd"), one_step_rho_med=float(one.median()), rows=[])
        for rw in R0W:
            r0 = rw * W
            xo = sample_ode(fn, 400, sigmas=sigma_schedule(24, SIGMA_MIN, r0), x_init=Y[ys] + r0 * z, device=DEV)
            rho, same = ratio(xo)
            row["rows"].append(dict(r0_w=rw, rho_med=float(rho.median()), copies=float((rho < 0.025).float().mean()),
                                    near=float((rho < 1 / 3).float().mean()), same_image=float(same.float().mean())))
    out[nm] = row
    json.dump(out, open(os.path.join(OUT, "floor_check.json"), "w"), indent=1)
    print(f"{nm:9s} n {n} | one step at sigma_min: rho_med {row['one_step_rho_med']:.3f} | " +
          " | ".join(f"r0 {r['r0_w']} w_f: rho_med {r['rho_med']:.3f} copies {r['copies']:.2f} near {r['near']:.2f} same {r['same_image']:.2f}" for r in row["rows"]), flush=True)
