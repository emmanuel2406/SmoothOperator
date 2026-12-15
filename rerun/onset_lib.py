"""Shared protocol for PLAN.md Phase 2: one condition = one training set with class (and group) labels.

The switched sampler and the metrics are the team's (experiments/fmnist: EmpiricalScore incl. spl_denoise, sample_ode,
sigma_schedule; onset.py's 'switch' protocol and its I / L / memorised definitions). run_condition() adds:
  windows       measured with the team's definitions (fine / class / group, and the fine window of each class), and
                predicted from distances alone by the window law (weights exp(-d^2 / (4 r^2)) on real distances)
  best onset    largest I with L <= eps on the grid; the onset where L crosses eps (log-interpolated);
                the same per class of the exact completion
  predictors    snapshot and relaxed (see fmnist_fate.py), from the exact prefix and from plain forward noising
  two levels    L against the class and against the group of the exact completion
"""
import json, math, os, sys, time
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
from esf import EmpiricalScore
from model import SIGMA_MIN, sample_ode, sigma_schedule

DEV = torch.device(os.environ.get("ONSET_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu"))
STEPS = int(os.environ.get("ONSET_STEPS", "24"))    # sampler steps below the onset (the team's protocol uses 24)


def crossing(rs, vs, level):
    for i in range(len(rs) - 1, 0, -1):
        if vs[i] < level <= vs[i - 1]:
            f = (level - vs[i]) / (vs[i - 1] - vs[i])
            return float(math.exp(math.log(rs[i]) + f * (math.log(rs[i - 1]) - math.log(rs[i]))))
    return None


class EmpiricalScore64(EmpiricalScore):
    """The team's EmpiricalScore with squared distances in float64. The fp32 expansion |x|^2 - 2 x.y + |y|^2 loses the
    fine level once |y|^2 is large (deep hierarchies: |y|^2 ~ 1e8 against fine squared gaps ~ 1)."""

    def __init__(self, Y, labels, k, device="cpu", chunk=8192):
        # the parent's attributes, set here so the N x k one-hot is never built past 1,024 classes (only class_posterior
        # reads it; run_condition uses index_add at that size). Calling the parent would build it, briefly ~6 GB at 14 levels.
        self.shape = Y.shape[1:]
        self.Y = Y.reshape(len(Y), -1).to(device).double(); self.y2 = (self.Y ** 2).sum(1)
        self.labels = labels.to(device)
        self.k, self.N, self.chunk = k, len(Y), chunk
        self.onehot = torch.nn.functional.one_hot(self.labels, k).float() if k <= 1024 else None

    def sqdist(self, x):
        xf = x.reshape(len(x), -1).double()
        return ((xf ** 2).sum(1, keepdim=True) - 2 * xf @ self.Y.T + self.y2[None]).clamp_min_(0)

    def spl_denoise(self, x, t, kappa):
        """esf.spl_denoise line for line, in float64 (the parent writes a float32 fallback into a float64 tensor)."""
        _, idx = self.nearest(x, 2)
        y1, y2 = self.Y[idx[:, 0]], self.Y[idx[:, 1]]
        xf = x.reshape(len(x), -1).double()
        m, e = (y1 + y2) / 2, (y1 - y2) / 2
        h2 = (e ** 2).sum(1).clamp_min(1e-12)
        u = ((xf - m) * e).sum(1) / h2
        delta = kappa * math.sqrt(t) / h2.sqrt()
        lam = (1 + (u / (1 - delta).clamp_min(1e-6)).clamp(-1, 1)) / 2
        d = lam[:, None] * y1 + (1 - lam[:, None]) * y2
        unresolved = delta >= 1
        if unresolved.any():
            d[unresolved] = (self.weights(x[unresolved], t) @ self.Y).reshape(int(unresolved.sum()), -1)
        return d.reshape(x.shape).to(x.dtype)


def run_condition(Y, labels, names, gid, classify, tag, kappas=(0.5, 1.0), n=512, n_r0=20, seed=0, eps=0.1, mem_tol=0.025,
                  conf_tol=0.8, sigma_max=80.0, sigma_min=SIGMA_MIN, save_out=False, extra=None, device=DEV, sgid=None,
                  levels=None, fp64=False, predictors="all", n_grid=40, dense=0):
    """Y [N, ...] training set, labels [N] in 0..k-1, gid [k] group of each class or None,
    classify(x) -> (confidence, predicted class) on CPU tensors.
    sgid [k] super-group of each class (a fourth level above the groups) or None; adds window 'super', L_super and best 'super'.
    levels: optional list of (name, anc) with anc [k] the ancestor of each class at a coarser level, any number of levels;
    each adds window name, h_name, L_name and best name, computed exactly like 'group'.
    fp64: squared distances in float64 (EmpiricalScore64). predictors: 'all' (default), 'events' (exact S-PL solution from
    the exact-prefix state only) or 'none'; skipped predictors are NaN."""
    k = len(names); shape = tuple(Y.shape[1:]); lvls = [(nm, torch.as_tensor(a).long().cpu()) for nm, a in (levels or [])]
    esf = (EmpiricalScore64 if fp64 else EmpiricalScore)(Y, labels, k, device)
    sc = esf.scales(); lab_cpu = labels.cpu(); Yf = Y.reshape(len(Y), -1).float()
    G = 0
    if gid is not None:
        G = int(gid.max()) + 1
        mu = torch.stack([esf.Y[esf.labels == c].mean(0) for c in range(k)]).cpu()
        gm = torch.stack([mu[gid == g].mean(0) for g in range(G)])
        sc["h_group"] = torch.pdist(gm).median().item() / 2
    SG = 0
    if sgid is not None:
        SG = int(sgid.max()) + 1
        sgm = torch.stack([mu[sgid == q].mean(0) for q in range(SG)])
        sc["h_super"] = torch.pdist(sgm).median().item() / 2
    if lvls:
        muc = torch.stack([esf.Y[esf.labels == c].mean(0) for c in range(k)]).cpu()
        for nm, anc in lvls:
            am = torch.stack([muc[anc == q].mean(0) for q in range(int(anc.max()) + 1)])
            sc[f"h_{nm}"] = torch.pdist(am).median().item() / 2
    top_scale = max([sc["h_coarse"], sc["h_mean"], sc.get("h_group", 0), sc.get("h_super", 0)] + [sc[f"h_{nm}"] for nm, _ in lvls])
    T0 = time.time()
    log = lambda s: print(f"[{tag}] {s} ({time.time() - T0:.0f}s)", flush=True)
    log(f"classes {k} groups {G} N {esf.N} h_fine {sc['h_fine']:.3f} h_coarse {sc['h_coarse']:.3f} h_classmean {sc['h_mean']:.3f} "
        f"h_group {sc.get('h_group', float('nan')):.3f}")

    @torch.no_grad()
    def nn2(x):
        _, idx = esf.nearest(x.to(device), 2); return idx.cpu()

    @torch.no_grad()
    def measure(xo, ref):
        conf, pred = classify(xo)
        d, idx = esf.nearest(xo.to(device), 2); d, idx = d.cpu(), idx.cpu()
        d12 = (Yf[idx[:, 0]] - Yf[idx[:, 1]]).norm(dim=1)
        rho = d[:, 0] / d12.clamp_min(1e-8)
        deg = (pred != ref[1]) | ((conf < conf_tol) & (ref[0] >= conf_tol))
        out = dict(deg=deg, mem=~deg & (rho < mem_tol), itp=~deg & ~(rho < mem_tol), rho=rho, pred=pred, conf=conf, idx=idx)
        out["flip"] = pred != ref[1]                          # R1: damage as a class change only, no confidence clause
        if gid is not None: out["deg_group"] = gid[pred] != gid[ref[1]]
        if sgid is not None: out["deg_super"] = sgid[pred] != sgid[ref[1]]
        for nm, anc in lvls: out[f"deg_{nm}"] = anc[pred] != anc[ref[1]]
        return out

    # starts and noise exactly as the team's onset.py
    g = torch.Generator().manual_seed(seed)
    cls = range(k) if k <= n else torch.randperm(k, generator=g)[:n].sort().values.tolist()  # more classes than samples: n random classes
    starts = torch.cat([torch.nonzero(lab_cpu == c).flatten()[torch.randperm(int((lab_cpu == c).sum()), generator=g)]
                        [: (n + k - 1) // k] for c in cls])[:n]
    Z = torch.randn((len(starts), *shape), generator=g)
    y0, c0 = Y[starts].float(), lab_cpu[starts]
    n = len(starts); ar = torch.arange(n)

    # windows: measured and predicted from distances
    r_grid = np.geomspace(0.02 * sc["h_fine"], 4 * top_scale, n_grid)
    oh = esf.onehot.cpu().float() if k <= 1024 else None; same_g = (gid[None] == gid[c0][:, None]).float() if gid is not None else None
    same_s = (sgid[None] == sgid[c0][:, None]).float() if sgid is not None else None
    same_l = [(anc[None] == anc[c0][:, None]).float() for _, anc in lvls]
    with torch.no_grad():
        D2 = esf.sqdist(y0.to(device)).cpu().double()
    meas, pred = [], []
    with torch.no_grad():
        for r in r_grid:
            w = esf.weights((y0 + r * Z).to(device), r * r).cpu().float()
            wa = torch.softmax(-D2 / (4 * r * r), 1).float()
            for W, acc in ((w, meas), (wa, pred)):
                post = W @ oh if oh is not None else torch.zeros(n, k).index_add_(1, lab_cpu, W); row = [W[ar, starts].mean().item(), post[ar, c0].mean().item()]
                row.append((post * same_g).sum(1).mean().item() if gid is not None else float("nan"))
                row += [W[ar, starts][c0 == c].mean().item() for c in range(k)]
                if sgid is not None: row.append((post * same_s).sum(1).mean().item())
                row += [(post * sl).sum(1).mean().item() for sl in same_l]
                acc.append(row)
    meas, pred = np.array(meas), np.array(pred)
    levels = [0.5, (1 + 1 / k) / 2, (1 + 1 / G) / 2 if G else 2.0] + [0.5] * k
    wnames = ["fine", "class", "group"] + [f"fine_{names[c]}" for c in range(k)]
    if sgid is not None: levels.append((1 + 1 / SG) / 2); wnames.append("super")
    for nm, anc in lvls: levels.append((1 + 1 / (int(anc.max()) + 1)) / 2); wnames.append(nm)
    windows = {nm: crossing(r_grid, meas[:, j], levels[j]) for j, nm in enumerate(wnames)}
    windows_pred = {nm: crossing(r_grid, pred[:, j], levels[j]) for j, nm in enumerate(wnames)}
    fmt = lambda v: "none" if v is None else f"{v:.2f}"
    log("windows measured " + " ".join(f"{a} {fmt(b)}" for a, b in windows.items()))
    log("windows from the law " + " ".join(f"{a} {fmt(b)}" for a, b in windows_pred.items()))

    # exact prefix with a snapshot at every level
    r0s = list(np.geomspace(0.1 * sc["h_fine"], 2 * top_scale, n_r0))
    if dense:  # extra onsets from 0.6 to 2.0 measured fine windows (step ~1.08 at 17), to place the peak finer than the main grid
        wf = windows["fine"] or 0.64 * sc["h_fine"]
        r0s = sorted(set(r0s) | set(np.geomspace(0.6 * wf, 2.0 * wf, dense).tolist()))
    sig = sorted(set(sigma_schedule(32, min(r0s), sigma_max)[:-1].tolist()) | set(r0s), reverse=True)
    states, x = [Z * sigma_max], Z * sigma_max
    for a, b in zip(sig[:-1], sig[1:]):
        x = sample_ode(esf.denoise, n, sigmas=[a, b], x_init=x, device=device).cpu(); states.append(x)
    lev = {r: min(range(len(sig)), key=lambda j: abs(sig[j] - r)) for r in r0s + [sigma_max]}
    sv = torch.tensor(sig, dtype=torch.float32)

    @torch.no_grad()
    def pair_info(xs):
        H, U, IDX = [], [], []
        for x in xs:
            idx = nn2(x); y1, y2 = Yf[idx[:, 0]], Yf[idx[:, 1]]; m, e = (y1 + y2) / 2, (y1 - y2) / 2
            h2 = (e ** 2).sum(1).clamp_min(1e-12)
            U.append(((x.reshape(n, -1) - m) * e).sum(1) / h2); H.append(h2.sqrt()); IDX.append(idx)
        return torch.stack(H), torch.stack(U), torch.stack(IDX)

    def predict(H, U, IDX, j0, kappa):
        eff = torch.full((n,), -1, dtype=torch.long)
        for j in range(j0, len(sig)):
            eff[(eff < 0) & (kappa * sv[j] < H[j])] = j
        never = eff < 0; eff[never] = len(sig) - 1
        h, u, idx = H[eff, ar], U[eff, ar], IDX[eff, ar]
        lam = (1 + (u / (1 - kappa * sv[eff] / h).clamp_min(1e-6)).clamp(-1, 1)) / 2; lam[never] = 1.0
        xhat = (lam[:, None] * Yf[idx[:, 0]] + (1 - lam[:, None]) * Yf[idx[:, 1]]).reshape(n, *shape)
        return dict(lam=lam, h=h, idx=idx, xhat=xhat)

    def relax(B, iters=30):
        for _ in range(iters):
            idx = nn2(B); y1, y2 = Yf[idx[:, 0]], Yf[idx[:, 1]]; m, e = (y1 + y2) / 2, (y1 - y2) / 2
            u = ((B.reshape(n, -1) - m) * e).sum(1) / (e ** 2).sum(1).clamp_min(1e-12)
            lam = (1 + u.clamp(-1, 1)) / 2
            Bn = (lam[:, None] * y1 + (1 - lam[:, None]) * y2).reshape(B.shape)
            moved = (Bn - B).reshape(n, -1).norm(dim=1) > 1e-4; B = Bn
            if not moved.any(): break
        return B

    Yd, y2n = esf.Y, esf.y2

    @torch.no_grad()
    def events(x0, s0, kappa, rounds=10):
        """Exact solution of the S-PL flow from state x0 [n, ...] at noise s0 [n]. While the two nearest images stay the
        same the target D = m + e clip(u / (1 - kappa s / h)) is constant and x(s) = D + (s / s0)(x0 - D), a straight line.
        Squared distances along it are a_j + t b_j + t^2 c, so the moment a third image overtakes one of the pair is a
        ratio of two numbers. Jump there, read off the new pair, repeat. An unresolved gap counts as the nearest image."""
        x = x0.reshape(n, -1).to(device).to(Yd.dtype); sg = s0.to(device).to(Yd.dtype).clone()
        out = torch.empty_like(x); active = torch.ones(n, dtype=torch.bool, device=device); nev = torch.zeros(n, device=device)
        for _ in range(rounds):
            if not active.any(): break
            ia = active.nonzero().flatten(); xa = x[ia]
            d2 = (xa ** 2).sum(1, keepdim=True) - 2 * xa @ Yd.T + y2n[None]
            idx = d2.topk(2, dim=1, largest=False).indices
            y1, y2 = Yd[idx[:, 0]], Yd[idx[:, 1]]; m, e = (y1 + y2) / 2, (y1 - y2) / 2
            h2 = (e ** 2).sum(1).clamp_min(1e-12)
            u = ((xa - m) * e).sum(1) / h2; delta = kappa * sg[ia] / h2.sqrt()
            v = (u / (1 - delta).clamp_min(1e-6)).clamp(-1, 1)
            v = torch.where(delta >= 1, torch.ones_like(v), v)
            D = m + e * v[:, None]; w = xa - D; out[ia] = D
            A = (D ** 2).sum(1, keepdim=True) - 2 * D @ Yd.T + y2n[None]
            Bm = 2 * ((w * D).sum(1, keepdim=True) - w @ Yd.T)
            s_best = torch.zeros(len(ia), device=device)
            for col in (0, 1):
                t = (A - A.gather(1, idx[:, col:col + 1])) / (Bm.gather(1, idx[:, col:col + 1]) - Bm)
                t = torch.where(torch.isfinite(t) & (t > 0) & (t < 1), t, torch.zeros_like(t))
                t.scatter_(1, idx, 0.0)
                s_best = torch.maximum(s_best, t.max(1).values)
            go = s_best > 1e-6; sb = s_best[go] * (1 - 1e-4)
            x[ia[go]] = D[go] + sb[:, None] * w[go]; sg[ia[go]] = sg[ia[go]] * sb; nev[ia[go]] += 1
            active[ia[~go]] = False
        return out.reshape(x0.shape).cpu().float(), nev.cpu()

    def onset_states(S, H, j0, kappa):
        """state and noise level of each trajectory at its effective onset (first level at or below j0 with kappa r < h)"""
        eff = torch.full((n,), -1, dtype=torch.long)
        for j in range(j0, len(sig)):
            eff[(eff < 0) & (kappa * sv[j] < H[j])] = j
        eff[eff < 0] = len(sig) - 1
        return S[eff, ar], sv[eff]

    Hs, Us, Is = pair_info(states)
    Ss = torch.stack(states)
    full, ev = predictors == "all", predictors in ("all", "events")
    if full:
        g2 = torch.Generator().manual_seed(seed + 1); Z2 = torch.randn((n, *shape), generator=g2)
        Sf = torch.stack([y0 + s * Z2 for s in sig]); Hf, Uf, If = pair_info(list(Sf))

    class _NA(dict):                                          # stands in for a skipped predictor: every fraction is NaN
        def __missing__(self, key): return torch.zeros(0, dtype=torch.bool)
    NA = _NA()
    ode_from = lambda fn, x, r0: sample_ode(fn, n, sigmas=sigma_schedule(STEPS, sigma_min, r0), x_init=x, device=device).cpu()
    cell_r0s = r0s + [sigma_max]
    ref, saved = {}, {}
    for r0 in cell_r0s:
        xr = ode_from(esf.denoise, states[lev[r0]], r0); ref[r0] = classify(xr)
        if save_out:                                         # exact finish and its class, for rescoring under other damage rules
            saved[f"ref_r{r0:.3f}"] = xr.reshape(n, -1).numpy().astype(np.float16)
            saved[f"ref_r{r0:.3f}_conf"] = ref[r0][0].numpy().astype(np.float32)
            saved[f"ref_r{r0:.3f}_pred"] = ref[r0][1].numpy().astype(np.int16)
    cnn = {}                                                 # class the classifier gives the two nearest images at each onset
    for r0 in cell_r0s:
        ii = Is[lev[r0]]; cnn[r0] = (classify(Y[ii[:, 0]].float())[1], classify(Y[ii[:, 1]].float())[1])
    log(f"exact prefix ({len(sig)} levels), pair statistics and exact completions done")

    frac = lambda v: float(v.float().mean()) if v.numel() else float("nan")
    rows = []
    for kp in kappas:
        fn = lambda x, t, kp=kp: esf.spl_denoise(x, t, kp)
        for r0 in cell_r0s:
            j0 = lev[r0]
            xo = ode_from(fn, states[j0], r0); m = measure(xo, ref[r0])
            ps = predict(Hs, Us, Is, j0, kp); ms = measure(ps["xhat"], ref[r0])
            mr, mf, mrf, mef, me = NA, NA, NA, NA, NA
            if full:
                mr = measure(relax(ps["xhat"]), ref[r0])
                pf = predict(Hf, Uf, If, j0, kp); reff = classify(Y[pf["idx"][:, 0]].float())
                mf = measure(pf["xhat"], reff); mrf = measure(relax(pf["xhat"]), reff)
                xef, _ = events(*onset_states(Sf, Hf, j0, kp), kp); mef = measure(xef, reff)
            cat = lambda q: torch.where(q["deg"], 0, torch.where(q["mem"], 1, 2))
            if ev:
                xe, nev = events(*onset_states(Ss, Hs, j0, kp), kp); me = measure(xe, ref[r0])
                dev = (xo - xe).reshape(n, -1).norm(dim=1) / (Yf[m["idx"][:, 0]] - Yf[m["idx"][:, 1]]).norm(dim=1).clamp_min(1e-8)
            else:
                nev = dev = torch.full((1,), float("nan"))
            row = dict(kappa=kp, r0=r0, I=frac(m["itp"]), L=frac(m["deg"]), mem=frac(m["mem"]),
                       I_snap=frac(ms["itp"]), L_snap=frac(ms["deg"]), I_relax=frac(mr["itp"]), L_relax=frac(mr["deg"]),
                       I_fwd=frac(mf["itp"]), L_fwd=frac(mf["deg"]), I_relax_fwd=frac(mrf["itp"]), L_relax_fwd=frac(mrf["deg"]),
                       I_event=frac(me["itp"]), L_event=frac(me["deg"]), I_event_fwd=frac(mef["itp"]), L_event_fwd=frac(mef["deg"]),
                       agree_event=frac(cat(m) == cat(me)) if ev else float("nan"), agree_snap=frac(cat(m) == cat(ms)), events=float(nev.mean()),
                       dev_event_med=float(dev.median()), dev_event_q90=float(dev.quantile(0.9)),
                       top1_kept=frac(m["idx"][:, 0] == ps["idx"][:, 0]),
                       conf_itp=float(m["conf"][m["itp"]].mean()) if m["itp"].any() else float("nan"),
                       rho_med_itp=float(m["rho"][m["itp"]].median()) if m["itp"].any() else float("nan"),
                       cross_pair=frac(lab_cpu[m["idx"][:, 0]] != lab_cpu[m["idx"][:, 1]]))
            row.update(L_flip=frac(m["flip"]), I_flip=frac(~m["flip"] & ~(m["rho"] < mem_tol)))
            c1, c2 = cnn[r0]; early = m["deg"] & (c1 != ref[r0][1])     # damage split: nearest image at onset already off-class, or not
            row.update(mismatch=frac(c1 != ref[r0][1]), cross_onset=frac(c1 != c2), L_early=frac(early), L_blend=frac(m["deg"] & ~early))
            if gid is not None: row.update(L_group=frac(m["deg_group"]), L_group_relax=frac(mr["deg_group"]))
            if sgid is not None: row.update(L_super=frac(m["deg_super"]), L_super_relax=frac(mr["deg_super"]))
            for nm, _ in lvls: row[f"L_{nm}"] = frac(m[f"deg_{nm}"])
            for c in range(k):
                sel = ref[r0][1] == c
                row[f"I_{names[c]}"] = frac(m["itp"][sel]); row[f"L_{names[c]}"] = frac(m["deg"][sel])
            rows.append(row)
            if save_out:
                key = f"k{kp:g}_r{r0:.3f}"; saved[key] = xo.reshape(n, -1).numpy().astype(np.float16)
                saved[key + "_cat"] = cat(m).numpy().astype(np.int8); saved[key + "_rho"] = m["rho"].numpy().astype(np.float32)
                saved[key + "_idx"] = m["idx"].numpy().astype(np.int32); saved[key + "_conf"] = m["conf"].numpy().astype(np.float32)
                saved[key + "_pred"] = m["pred"].numpy().astype(np.int16)
        rr = [r for r in rows if r["kappa"] == kp]
        log(f"kappa {kp:g} done: " + "  ".join(f"{r['r0']:.2f}: I {r['I']:.2f}/{r['I_event']:.2f} L {r['L']:.2f}/{r['L_event']:.2f}" for r in rr))

    def best(rr, Ik="I", Lk="L"):
        rr = [r for r in rr if r["r0"] < sigma_max and not math.isnan(r[Ik]) and not math.isnan(r[Lk])]
        if not rr: return dict(r0=None, I=None, L=None, r_L=None, r_peak=None, I_peak=None)
        ok = [r for r in rr if r[Lk] <= eps]
        b = max(ok, key=lambda r: r[Ik]) if ok else None
        rL = None
        for u, v in zip(rr[:-1], rr[1:]):
            if u[Lk] <= eps < v[Lk]:
                f = (eps - u[Lk]) / (v[Lk] - u[Lk]); rL = float(math.exp(math.log(u["r0"]) + f * (math.log(v["r0"]) - math.log(u["r0"])))); break
        pk = max(rr, key=lambda r: r[Ik])
        return dict(r0=b["r0"] if b else None, I=b[Ik] if b else None, L=b[Lk] if b else None, r_L=rL, r_peak=pk["r0"], I_peak=pk[Ik])

    summary = dict(tag=tag, classes=list(names), N_ref=esf.N, n=n, scales=sc, windows=windows, windows_pred=windows_pred,
                   r0s=cell_r0s, kappas=list(kappas), best={}, rows=rows, level_names=[nm for nm, _ in lvls], **(extra or {}))
    f2 = lambda v: "none" if v is None else f"{v:.2f}"
    for kp in kappas:
        rr = [r for r in rows if r["kappa"] == kp]
        b = dict(measured=best(rr), snapshot=best(rr, "I_snap", "L_snap"), relaxed=best(rr, "I_relax", "L_relax"),
                 events=best(rr, "I_event", "L_event"), events_forward=best(rr, "I_event_fwd", "L_event_fwd"),
                 forward=best(rr, "I_fwd", "L_fwd"), relaxed_forward=best(rr, "I_relax_fwd", "L_relax_fwd"))
        if gid is not None: b["group"] = best(rr, "I", "L_group")
        if sgid is not None: b["super"] = best(rr, "I", "L_super")
        for nm, _ in lvls: b[nm] = best(rr, "I", f"L_{nm}")
        for c in range(k): b[f"class_{names[c]}"] = best(rr, f"I_{names[c]}", f"L_{names[c]}")
        summary["best"][f"{kp:g}"] = b
        log(f"kappa {kp:g} best onset: " + " | ".join(f"{nm} r0 {f2(v['r0'])} I {f2(v['I'])} L=eps at {f2(v['r_L'])} peak at {f2(v['r_peak'])}" for nm, v in b.items()))
    summary["err"] = {}
    for base in ("I", "L"):
        for suf in ("snap", "relax", "event", "fwd", "relax_fwd", "event_fwd"):
            dlt = np.abs(np.array([r[base] - r[f"{base}_{suf}"] for r in rows]))
            summary["err"][f"{base}_{suf}"] = dict(max=float(dlt.max()), mean=float(dlt.mean()))
    summary["agree_event"] = float(np.mean([r["agree_event"] for r in rows])); summary["agree_snap"] = float(np.mean([r["agree_snap"] for r in rows]))
    log("predictor errors (max, mean): " + "  ".join(f"{a_} {v['max']:.3f}, {v['mean']:.3f}" for a_, v in summary["err"].items()))
    out = os.path.join(HERE, "out", tag)
    json.dump(summary, open(out + ".json", "w"), indent=1)
    if save_out: np.savez_compressed(out + "_outputs.npz", **saved)
    return summary
