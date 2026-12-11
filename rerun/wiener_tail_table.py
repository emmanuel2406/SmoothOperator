"""Tables for PLAN.md F2 and F3. For each mixture-tail run (fmnist_wiener.py) and its paired U-Net run: I, L, copies,
near copies and median copy ratio per onset, and the copy ratio predicted from the class covariance spectra,
sqrt(mean_c sum_i [lam_i (1 - b_i)^2 + r0^2 b_i^2]) / (2 h), b_i^2 = lam_i / (lam_i + r0^2). Writes out/wiener_tail_table.json."""
import json, math, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
import data as fm
from esf import load_reference
torch.set_num_threads(4)
names, class_idx = fm.parse_classes("Sneaker,Sandal,Shirt,Coat"); k = len(names)
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
SETS = {100: "fmnist_cond_s2c2_n100", 300: "fmnist_cond_s2c2_n300", 1000: "fmnist_cond_s2c2_n1000", 3000: "fmnist_cond_s2c2_n3000", 6000: "fmnist_cond_s2c2_full"}
RUNS = [(100, "w_n100"), (100, "w_n100M5"), (100, "w_n100M20"), (100, "w_n100M50"), (300, "w_n300"), (1000, "w_n1000"), (3000, "w_n3000"),
        (6000, "w_fulllo"), (6000, "w_full"), (6000, "w_fullM4"), (6000, "w_fullM16"), (6000, "w_fullM64"), (6000, "w_fullM256"), (6000, "w_fullM1024")]
spec = {}
out = []
for n, tag in RUNS:
    f = os.path.join(OUT, f"fmnist_net_switch_{tag}.json")
    if not os.path.exists(f): continue
    if n not in spec:
        Y, labels = load_reference(class_idx, n if n < 6000 else None, 0); Yf = Y.reshape(len(Y), -1).double(); lab = labels.cpu()
        spec[n] = [torch.linalg.eigvalsh(torch.cov(Yf[lab == c].T, correction=0)).clamp_min(0).numpy() for c in range(k)]
    W, h = P2[SETS[n]]["w_fine"], P2[SETS[n]]["h_fine"]; J = json.load(open(f)); rows = []
    for r in J["rows"][:-1]:
        r0 = r["r0"]; D2 = []; de = []
        for lam in spec[n]:
            b2 = lam / (lam + r0 * r0); b = np.sqrt(b2); D2.append(float((lam * (1 - b) ** 2 + r0 * r0 * b2).sum())); de.append(float(b2.sum()))
        rows.append(dict(onset_w=r0 / W, I=r["I"], L=r["L"], copies=r["mem"], near=r["near"], rho=r["rho_med"], rho_pred=math.sqrt(np.mean(D2)) / (2 * h), d_eff=float(np.mean(de)),
                         net_I=r.get("pair_I"), net_L=r.get("pair_L"), net_rho=r.get("pair_rho_med"), same_nearest=r.get("pair_same_top1"), dist_over_nn=r.get("pair_dist_over_nn")))
    P = [x for x in rows if x["net_I"] is not None]
    summ = dict(n=n, tag=tag, below=J["below"], rows=rows,
                max_dI=max(abs(x["I"] - x["net_I"]) for x in P) if P else None, max_dL=max(abs(x["L"] - x["net_L"]) for x in P) if P else None,
                max_drho=max(abs(x["rho"] - x["net_rho"]) for x in P) if P else None)
    out.append(summ)
    print(f"{tag} ({J['below']}, {n} per class): max |dI| {summ['max_dI']}, max |dL| {summ['max_dL']}, max |d rho| {summ['max_drho']}")
    for x in rows:
        print(f"  onset {x['onset_w']:6.3f} w_f | mixture I {x['I']:.3f} L {x['L']:.3f} near {x['near']:.3f} rho {x['rho']:.3f} (formula {x['rho_pred']:.3f}, d_eff {x['d_eff']:.0f})" +
              (f" | net I {x['net_I']:.3f} L {x['net_L']:.3f} rho {x['net_rho']:.3f}" if x["net_I"] is not None else ""))
json.dump(out, open(os.path.join(OUT, "wiener_tail_table.json"), "w"), indent=1)
