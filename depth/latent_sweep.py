"""Sweep the latent's class separation Db/Dw and measure the creativity window (headline figure for the window law).

Same pipeline as latent_mnist.py (functions reused from it): autoencoder on 20000 MNIST images disjoint from the
5000 score images; classifier weight lambda in {0, 0.1, 0.3, 1, 3} (d = 16), plus d = 8 and 32 at lambda = 1.
For each latent: Db/Dw, exact-sampler commit levels (ODE, posterior mass 1/2), corrected-law prediction of the
class/image ratio (theory_rem.py constants), and the switched sampler over w/M: best 'new & sharp & confident &
same digit' share and the width (in log w) of the plateau where that share is >= 0.5.
Saves the standardised latent codes for window_ode.py.
"""
import json, time
import numpy as np, torch
src = open("latent_mnist.py").read().split("FR = [")[0]
exec(src)                                   # data, judge, AE, train_ae, commit_levels, mean_dists, nn_dist, blur, d

rem = json.load(open("out/theory_rem.json"))
kk, dd = rem["fit_rem"]["k"], rem["fit_rem"]["d"]
cfun = lambda N: 1 / (2 * np.sqrt(np.log(N - 1) - kk * np.log(np.log(N - 1)) + dd))
FR = [0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.25, 1.5, 2.0]
N = 800
res = {}
configs = [(lam, 16) for lam in [0.0, 0.1, 0.3, 1.0, 3.0]] + [(1.0, 8), (1.0, 32)]
for lam, dim in configs:
    d = dim; name = f"lam{lam}_d{dim}"
    t = time.time(); m = train_ae(lam)
    with torch.no_grad():
        enc = lambda X: m.enc(torch.tensor(X, device=DEV)).cpu().numpy()
        Ztr_raw, Zte_raw = enc(Xtr), enc(Xte); mu, sd = Ztr_raw.mean(0), Ztr_raw.std(0)
        Ztr, Zte = (Ztr_raw - mu) / sd, (Zte_raw - mu) / sd
        dec = lambda Z: m.dec(torch.tensor(Z * sd + mu, device=DEV, dtype=torch.float32)).detach().cpu().numpy()
        rec_te = dec(Zte)
    BLUR_REF = float(np.percentile(blur(rec_te), 95)); rec_acc = float((judge.predict(rec_te) == Yte).mean())
    dw, db = mean_dists(Ztr, Ytr); M = float(np.median(nn_dist(Zte, Ztr))); COPY = 0.23 * M
    smax = 30 * float(np.sqrt(((Ztr - Ztr.mean(0)) ** 2).sum(1)).max()); smin = 0.005 * M
    meas, run, xf, fi = commit_levels(Ztr, Ytr, N, smax, smin, steps=300, return_x=True)
    law_ratio = float(np.sqrt(max(db * db - dw * dw, 0)) * cfun(10) / (dw * cfun(500)))
    final_cls = Ytr[fi]; rows = {}
    for f in FR:
        with torch.no_grad(): z = xf.cpu().numpy() if f == 0 else run(f * M).cpu().numpy()
        img = dec(z); pr = judge.predict_proba(img); cls = pr.argmax(1)
        novel = nn_dist(z, Ztr) > COPY; sharp = blur(img) <= BLUR_REF; conf = pr.max(1) > 0.9
        good = novel & sharp & conf & (cls == final_cls)
        rows[f] = dict(copy=float((~novel).mean()), same=float((cls == final_cls).mean()), good=float(good.mean()))
    good = np.array([rows[f]["good"] for f in FR]); fr = np.array(FR[1:])
    above = fr[good[1:] >= 0.5]
    plateau = float(np.log(above.max() / above.min())) if len(above) >= 2 else 0.0
    res[name] = dict(lam=lam, dim=dim, judge_acc_recon=rec_acc, Dw=dw, Db=db, Db_over_Dw=db / dw, M=M,
                     commit=meas, measured_ratio=meas["cls"] / meas["img"], law_ratio=law_ratio,
                     best_good=float(good.max()), best_w_over_M=float(FR[int(good.argmax())]), plateau_log_width=plateau,
                     switched={str(f): v for f, v in rows.items()})
    np.savez(f"out/latent_codes_{name}.npz", Z=Ztr, Y=Ytr)
    print(f"{name}: {time.time()-t:.0f}s Db/Dw {db/dw:.3f} | commit img {meas['img']:.3f} cls {meas['cls']:.3f} ratio {meas['cls']/meas['img']:.2f} "
          f"(law {law_ratio:.2f}) | best new&sharp&conf&same {good.max():.3f} at w={FR[int(good.argmax())]}M, plateau log-width {plateau:.2f} "
          f"| recon judge acc {rec_acc:.3f} | " + " ".join(f"{f}:{rows[f]['good']:.2f}" for f in FR), flush=True)
json.dump(res, open("out/latent_sweep.json", "w"), indent=1, default=float)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
q = np.array([r["Db_over_Dw"] for r in res.values()])
ax[0].plot(q, [r["measured_ratio"] for r in res.values()], "o", label="measured (ODE commit)")
ax[0].plot(q, [r["law_ratio"] for r in res.values()], "s", mfc="none", label="window law (forward posterior)")
ax[0].set_xlabel("Db/Dw of the latent"); ax[0].set_ylabel("class commit / image commit"); ax[0].legend()
ax[1].plot(q, [r["best_good"] for r in res.values()], "o", label="best new & sharp & same-digit share")
ax[1].plot(q, [r["plateau_log_width"] for r in res.values()], "s", label="plateau width (log w) where share >= 0.5")
for r in res.values(): ax[1].annotate(f"lam={r['lam']},d={r['dim']}", (r["Db_over_Dw"], r["best_good"]), fontsize=6)
ax[1].set_xlabel("Db/Dw of the latent"); ax[1].legend(fontsize=8)
fig.suptitle("MNIST latents: class separation sets the creativity window"); fig.tight_layout(); fig.savefig("out/latent_sweep.png", dpi=150)
print("DONE", flush=True)
