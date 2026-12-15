"""PLAN.md C4: is a trajectory's fate fixed at the onset? Per-trajectory check on the team's FashionMNIST setup.

Reuses the setup of fmnist_onset.py (same data, starts, noise, exact prefix, classifier, metrics).
For kappa in FATE_KAPPA and every onset it runs the smoothed completion again with the whole path recorded, and reports
  pair kept     share of trajectories whose two nearest images at the end are the two nearest at the (effective) onset
  top-1 kept    same for the nearest image
  switches      mean number of changes of the nearest pair along the smoothed path
and scores three predictors that use NO smoothed ODE steps, with the same metrics as the real outputs:
  snapshot  blend lam y1 + (1 - lam) y2 read off the onset state (T3 as first written)
  relaxed   the snapshot blend, then repeatedly projected onto the segment between ITS OWN two nearest images until
            that pair stops changing (a self-consistent blend: an output of S-PL at sigma -> 0 must lie on the segment
            between its own two nearest images)
  relaxed_fwd  the same from plain forward noising y0 + r z of training images (no sampler at all)
"""
import os, sys, json, csv
HERE = os.path.dirname(os.path.abspath(__file__))
FATE_KAPPA = [float(v) for v in os.environ.get("FATE_KAPPA", "0.25,0.5,1,1.5,2").split(",")]
exec(open(os.path.join(HERE, "fmnist_onset.py")).read().split("rows, per_traj = [], {}")[0])

Yf = Y.reshape(len(Y), -1)


@torch.no_grad()
def nn2(x):
    _, idx = esf.nearest(x.to(DEV), 2); return idx.cpu()


def project(B):
    """project each point onto the segment between its own two nearest training images"""
    idx = nn2(B); y1, y2 = Yf[idx[:, 0]], Yf[idx[:, 1]]; m, e = (y1 + y2) / 2, (y1 - y2) / 2
    u = ((B.reshape(n, -1) - m) * e).sum(1) / (e ** 2).sum(1).clamp_min(1e-12)
    lam = (1 + u.clamp(-1, 1)) / 2
    return (lam[:, None] * y1 + (1 - lam[:, None]) * y2).reshape(B.shape), idx


def relax(B, iters=30):
    nsw = torch.zeros(n)
    for _ in range(iters):
        Bn, idx = project(B); moved = (Bn - B).reshape(n, -1).norm(dim=1) > 1e-4
        nsw += moved.float(); B = Bn
        if not moved.any(): break
    return B, nsw


frac = lambda v: float(v.float().mean())
same_set = lambda a, b: (a.sort(1).values == b.sort(1).values).all(1)
rows = []
for kp in FATE_KAPPA:
    fn = lambda x, t, kp=kp: esf.spl_denoise(x, t, kp)
    for r0 in cell_r0s:
        j0 = lev[r0]
        xo, traj, _ = sample_ode(fn, n, sigmas=sigma_schedule(24, SIGMA_MIN, r0), x_init=states[j0], device=DEV, return_traj=True)
        xo = xo.cpu(); m = measure(xo, ref[r0])
        pairs = torch.stack([nn2(traj[i]) for i in range(len(traj))])            # [steps + 1, n, 2]
        nchg = sum((~same_set(pairs[i], pairs[i + 1])).float() for i in range(len(pairs) - 1))
        ps = predict(Hs, Us, Is, j0, kp); ms = measure(ps["xhat"], ref[r0])
        xr, nsw = relax(ps["xhat"]); mr = measure(xr, ref[r0])
        pf = predict(Hf, Uf, If, j0, kp); xrf, _ = relax(pf["xhat"]); mrf = measure(xrf, classify(Y[pf["idx"][:, 0]]))
        ramp = ps["lam"] < 1
        rel = lambda xh: float(((xo - xh).reshape(n, -1).norm(dim=1) / (2 * ps["h"])).median())
        row = dict(kappa=kp, r0=r0, I=frac(m["itp"]), L=frac(m["deg"]), mem=frac(m["mem"]),
                   I_snap=frac(ms["itp"]), L_snap=frac(ms["deg"]), I_relax=frac(mr["itp"]), L_relax=frac(mr["deg"]),
                   I_relax_fwd=frac(mrf["itp"]), L_relax_fwd=frac(mrf["deg"]),
                   pair_kept=frac(same_set(m["idx"], ps["idx"])), top1_kept=frac(m["idx"][:, 0] == ps["idx"][:, 0]),
                   pair_kept_ramp=frac(same_set(m["idx"], ps["idx"])[ramp]) if ramp.any() else float("nan"),
                   switches=float(nchg.mean()), relax_steps=float(nsw.mean()),
                   agree_snap=frac(m["cat"] == ms["cat"]), agree_relax=frac(m["cat"] == mr["cat"]),
                   snap_itp_real_itp=frac(m["itp"][ms["itp"]]) if ms["itp"].any() else float("nan"),
                   snap_itp_real_mem=frac(m["mem"][ms["itp"]]) if ms["itp"].any() else float("nan"),
                   relax_itp_real_itp=frac(m["itp"][mr["itp"]]) if mr["itp"].any() else float("nan"),
                   relerr_snap=rel(ps["xhat"]), relerr_relax=rel(xr),
                   same_top1_relax=frac(m["idx"][:, 0] == mr["idx"][:, 0]), same_pair_relax=frac(same_set(m["idx"], mr["idx"])))
        rows.append(row)
        print(f"[fate] kappa {kp:g} r0 {r0:6.2f}: I real {row['I']:.2f} snap {row['I_snap']:.2f} relaxed {row['I_relax']:.2f} fwd {row['I_relax_fwd']:.2f} | "
              f"L real {row['L']:.2f} snap {row['L_snap']:.2f} relaxed {row['L_relax']:.2f} fwd {row['L_relax_fwd']:.2f} | pair kept {row['pair_kept']:.2f} "
              f"(ramp {row['pair_kept_ramp']:.2f}) top-1 kept {row['top1_kept']:.2f} switches {row['switches']:.1f} | category agreement snap {row['agree_snap']:.2f} "
              f"relaxed {row['agree_relax']:.2f} | same pair as relaxed {row['same_pair_relax']:.2f} | rel. error snap {row['relerr_snap']:.3f} relaxed {row['relerr_relax']:.3f}", flush=True)

R = np.array([[r[a_] for a_ in ("I", "I_snap", "I_relax", "I_relax_fwd", "L", "L_snap", "L_relax", "L_relax_fwd")] for r in rows])
err = lambda i, j: dict(max=float(np.abs(R[:, i] - R[:, j]).max()), mean=float(np.abs(R[:, i] - R[:, j]).mean()))
summary = dict(err_I_snap=err(0, 1), err_I_relax=err(0, 2), err_I_relax_fwd=err(0, 3), err_L_snap=err(4, 5), err_L_relax=err(4, 6), err_L_relax_fwd=err(4, 7), rows=rows)
json.dump(summary, open(os.path.join(HERE, "out", f"fmnist_fate_{args.tag}.json"), "w"), indent=1)
print("[fate] errors over cells (max, mean): " + "  ".join(f"{k_[4:]} {v['max']:.3f}, {v['mean']:.3f}" for k_, v in summary.items() if k_.startswith("err")), flush=True)
print("DONE", flush=True)
