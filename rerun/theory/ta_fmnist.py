"""T-A on FashionMNIST for QUEUE_next.md: forward-noised onset states x = y0 + r0 Z, S-PL finish by 16 geometric DDIM
steps (exact while the nearest pair holds), cached SmallCNN classifier, reference = the classifier on the source image.
Onsets 0.45 to 1.2 stored half-gaps (step 1.085). Reports the peak of I (5-point parabola in log r), L at the peak and
its split, per kappa. Usage: ta_fmnist.py TAG [TAG ...]. Appends to theory/ta_fmnist.jsonl.
"""
import json, math, os, sys, time
import numpy as np, torch
torch.set_num_threads(int(os.environ.get("NT", "1")))
HERE = os.path.dirname(os.path.abspath(__file__)); RR = os.path.dirname(HERE)
os.environ.setdefault("FMNIST_ROOT", os.path.join(RR, "data", "fashion_mnist"))
sys.path.insert(0, os.path.join(RR, "..", "SmoothOperator", "experiments", "fmnist"))
import data as fm
from esf import load_reference
from classifier import SmallCNN
SETS = dict(s2c2_full=("Sneaker,Sandal,Shirt,Coat", None), s2c2_n100=("Sneaker,Sandal,Shirt,Coat", 100), s2c2_n300=("Sneaker,Sandal,Shirt,Coat", 300),
            s2c2_n1000=("Sneaker,Sandal,Shirt,Coat", 1000), s2c2_n3000=("Sneaker,Sandal,Shirt,Coat", 3000),
            boots_tops=("Sneaker,Ankle boot,T-shirt/top,Pullover", None), bag_dress=("Sandal,Bag,Trouser,Dress", None),
            knit_shoes=("Pullover,Coat,Sneaker,Ankle boot", None), tops_legs=("T-shirt/top,Shirt,Trouser,Dress", None),
            shoes3=("Sneaker,Sandal,Ankle boot", None), tops3=("Shirt,Coat,Pullover", None))
N_TRAJ, N_R0 = int(os.environ.get("N_TRAJ", "768")), int(os.environ.get("N_R0", "13"))


@torch.no_grad()
def run(tag):
    T0 = time.time(); J = json.load(open(os.path.join(RR, "out", f"fmnist_cond_{tag}.json")))
    h, fw, cw = J["scales"]["h_fine"], J["windows"]["fine"], J["windows"]["class"]
    names, cidx = fm.parse_classes(SETS[tag][0]); k = len(names)
    Yi, lab = load_reference(cidx, SETS[tag][1], 0); Y = Yi.reshape(len(Yi), -1).float(); y2 = (Y ** 2).sum(1); N = len(Y)
    clf = SmallCNN(k); ck = torch.load(os.path.join(RR, "out", "fmnist_clf_" + "-".join(n.lower().replace("/", "").replace(" ", "_") for n in names) + ".pt"), map_location="cpu")
    clf.load_state_dict(ck["state"]); clf.eval()
    classify = lambda x: torch.softmax(torch.cat([clf(x[i:i + 256].reshape(-1, *Yi.shape[1:]).clamp(-1, 1)) for i in range(0, len(x), 256)]), 1).max(1)
    sq = lambda x: ((x ** 2).sum(1, keepdim=True) - 2 * x @ Y.T + y2[None]).clamp_min_(0)
    g = torch.Generator().manual_seed(123); n = N_TRAJ
    src = torch.randint(0, N, (n,), generator=g); Z = torch.randn(n, Y.shape[1], generator=g); y0 = Y[src]
    rc, rp = classify(y0)

    def spl(x, s, kp):
        d2 = sq(x); idx = d2.topk(2, dim=1, largest=False).indices
        y1, yb = Y[idx[:, 0]], Y[idx[:, 1]]; m, e = (y1 + yb) / 2, (y1 - yb) / 2
        h2 = (e ** 2).sum(1).clamp_min(1e-12); u = ((x - m) * e).sum(1) / h2; delta = kp * s / h2.sqrt()
        lam = (1 + (u / (1 - delta).clamp_min(1e-6)).clamp(-1, 1)) / 2
        out = lam[:, None] * y1 + (1 - lam[:, None]) * yb; un = delta >= 1
        if un.any(): out[un] = torch.softmax(-d2[un] / (2 * s * s), 1) @ Y
        return out

    rows = []
    for r0 in np.geomspace(0.45 * h, 1.2 * h, N_R0):
        x0 = y0 + r0 * Z; idx0 = sq(x0).topk(2, dim=1, largest=False).indices; cross_on = float((lab[idx0[:, 0]] != lab[idx0[:, 1]]).float().mean())
        for kp in (0.5, 1.0):
            x = x0.clone(); sg = np.geomspace(r0, r0 * 1e-3, 17)
            for a, b in zip(sg[:-1], sg[1:]):
                Dn = spl(x, float(a), kp); x = Dn + (b / a) * (x - Dn)
            xo = spl(x, float(sg[-1]), kp); conf, pred = classify(xo)
            dd, idx = sq(xo).topk(2, dim=1, largest=False); rho = dd[:, 0].sqrt() / (Y[idx[:, 0]] - Y[idx[:, 1]]).norm(dim=1).clamp_min(1e-8)
            flip = pred != rp; low = ~flip & (conf < 0.8) & (rc >= 0.8); deg = flip | low
            rows.append(dict(kappa=kp, r0=float(r0), I=float((~deg & ~(rho < 0.025)).float().mean()), L=float(deg.float().mean()),
                             L_flip=float(flip.float().mean()), L_low=float(low.float().mean()), cross_onset=cross_on, noncopy=float((rho >= 0.025).float().mean())))
    res = dict(tag=tag, n=n, h=h, fine=fw, cls=cw, rows=rows, peak={}); msg = f"{tag}: fw/h {fw / h:.3f} cw/fw {cw / fw:.2f}"
    for kp in (0.5, 1.0):
        rr = [r for r in rows if r["kappa"] == kp]; I = np.array([r["I"] for r in rr]); lr = np.log([r["r0"] for r in rr]); j = int(I.argmax())
        a, b = max(0, j - 2), min(len(rr), j + 3); c = np.polyfit(lr[a:b], I[a:b], 2)
        lp = float(np.clip(-c[1] / (2 * c[0]) if c[0] < 0 else lr[j], lr[a], lr[b - 1])); rp_ = math.exp(lp)
        itp = lambda key: float(np.interp(lp, lr, [r[key] for r in rr]))
        rL = next((math.exp(np.interp(0.1, [u["L"], v["L"]], [math.log(u["r0"]), math.log(v["r0"])])) for u, v in zip(rr[:-1], rr[1:]) if u["L"] <= 0.1 < v["L"]), None)
        p = res["peak"][f"{kp:g}"] = dict(r=rp_, half_gaps=rp_ / h, fine_windows=rp_ / fw, r_L_fw=rL / fw if rL else None, edge=bool(j in (0, len(rr) - 1)),
                                          **{key: itp(key) for key in ("I", "L", "L_flip", "L_low", "cross_onset")})
        msg += (f" | k{kp:g} peak {p['half_gaps']:.3f} h = {p['fine_windows']:.3f} fw I {p['I']:.3f} L {p['L']:.3f} (flip {p['L_flip']:.3f} low {p['L_low']:.3f}) "
                f"cross_on {p['cross_onset']:.3f} L=0.1 at {('%.2f' % p['r_L_fw']) if rL else 'none'} fw{' EDGE' if p['edge'] else ''}")
    print(msg + f" ({time.time() - T0:.0f}s)", flush=True)
    open(os.path.join(HERE, "ta_fmnist.jsonl"), "a").write(json.dumps(res) + "\n")


for t in sys.argv[1:]: run(t)
print("DONE", flush=True)
