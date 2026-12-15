"""Numerical checks for the second part of THEORY_extension.md (Theorems 7 to 9, Propositions 10 and 11).

rem      Theorem 7. Simplex model: source plus K competitors at mutual distance D, onset x = y0 + r z. Mean posterior
         share of the source E w0 against the annealed law A = 1 / (1 + K exp(-D^2 / 4r^2)); crossings at the team's
         levels q and their ratio c(K, q) = r_true / r_annealed.
cloud    Corollary 7.1. 128 i.i.d. N(0, I_d) points: the team's fine window (mean w_self crosses 1/2) over the
         nearest-neighbour half-gap, for d = 4 to 4,096, against the simplex value.
ramp     Theorem 8. Ramp share P(kappa < G* < s - kappa), G* = max of K correlated gap draws. One K_eff per onset from
         the kappa = 0.5 share of run C2 predicts the kappa = 1 share.
peak     Theorem 9. S-PL on the two nearest images in the simplex model: the peak onset over the fine window, and the
         plateau limit I(theta r*) -> 1 for theta > tau.
sde      Proposition 10. The reverse SDE with the exact score ends at training point j with probability w_j(x).
kramers  Proposition 11. Escape rate of the core-ramp diffusion of T8: principal eigenvalue, mean first-passage time, Kramers.
probe    Proposition 12. Exact gain at the midpoint of the source and one competitor, noise orthogonal to their gap,
         in the simplex model with K read off each set's fine window. Against the measured exact gain of D4 and D5,
         and the onset where each measured U-Net gain leaves the model gain by a factor 2.

mix      Proposition 13. A random Gaussian mixture in 12 dimensions: the Jacobian of its denoiser against
         sum_j w_j A_j + Cov_w(D_j) / t, and the ODE of one Gaussian against mu + S^(1/2) (S + r0^2)^(-1/2) (x - mu).

twomode  Proposition 14. Two Gaussian modes N(m +- delta e, Sigma) with Sigma e = s^2 e: gain at the midpoint with
         noise orthogonal to e against s^2/(s^2+r^2) + delta^2 r^2/(s^2+r^2)^2, and Gamma against its closed form.

Usage: python theory_ext2_check.py [rem|cloud|ramp|peak|sde|kramers|probe|mix|twomode|all]
"""
import json, math, os, sys
import numpy as np
from scipy.special import logsumexp, ndtr
from scipy.optimize import brentq
from scipy import integrate

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out", "theory_ext2_check.json")
SQ2 = math.sqrt(2)


# ---------------------------------------------------------------- Theorem 7
def mean_share(s, K, n, seed=1):
    """E w0 in the simplex model, log-odds_j = -s^2/2 + s (G0 + Gj) / sqrt 2 (K = 1: -s^2/2 + s G)."""
    rng = np.random.default_rng(seed); tot = 0.0; done = 0
    while done < n:
        m = min(n - done, max(1, 4_000_000 // max(K, 1)))
        G0 = rng.standard_normal(m)
        if K == 1:
            L = (-s * s / 2 + s * G0)[:, None]
        else:
            L = -s * s / 2 + s * (G0[:, None] + rng.standard_normal((m, K), dtype=np.float32)) / SQ2
        lse = np.logaddexp(0.0, logsumexp(L, axis=1))
        tot += float(np.exp(-lse).sum()); done += m
    return tot / n


def crossing_true(K, q, n):
    lo, hi = 0.01, 14.0
    for _ in range(32):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if mean_share(mid, K, n) < q else (lo, mid)
    return (lo + hi) / 2


def part_rem():
    rows = []
    for K, q in [(1, 0.625), (1, 0.75), (3, 0.625), (3, 0.75), (7, 0.625), (99, 0.5), (127, 0.5), (299, 0.5),
                 (999, 0.5), (2999, 0.5), (5999, 0.5)]:
        n = 400_000 if K <= 7 else (40_000 if K < 1000 else 8_000)
        st = crossing_true(K, q, n)
        sa = brentq(lambda s: 1 / (1 + K * math.exp(-s * s / 4)) - q, 1e-4, 40)
        rows.append({"K": K, "q": q, "s_true": st, "s_annealed": sa, "ratio": sa / st,
                     "s_asymptote": 2 * math.sqrt(math.log(K)) if K > 1 else None})
        print(f"K {K:5d} q {q}: s_true {st:.3f} s_annealed {sa:.3f} ratio r_true / r_annealed {sa / st:.3f}", flush=True)
    # threshold sharpening: E w0 at r = theta * r*, r* = D / (2 sqrt(ln K))
    sharp = []
    for K in (10, 100, 1000, 10000):
        for th in (0.8, 0.9, 1.0, 1.1, 1.25):
            s = 2 * math.sqrt(math.log(K)) / th          # r = th r*  <=>  s = s* / th
            sharp.append({"K": K, "r_over_rstar": th, "E_w0": mean_share(s, K, 20_000 if K < 5000 else 4_000)})
    for K in (10, 100, 1000, 10000):
        print(f"K {K:6d}: E w0 at r / r* = 0.8 .. 1.25:", [round(x["E_w0"], 3) for x in sharp if x["K"] == K], flush=True)
    return {"crossings": rows, "sharpening": sharp}


# ---------------------------------------------------------------- Corollary 7.1
def part_cloud(N=128, n_src=128, n_z=16, seed=0):
    import torch
    rows = []
    for d in (2, 4, 8, 16, 32, 64, 256, 1024, 4096):
        g = torch.Generator().manual_seed(seed + d)
        Y = torch.randn(N, d, generator=g, dtype=torch.float64)
        D2 = torch.cdist(Y, Y) ** 2
        nn = torch.sqrt(D2 + torch.eye(N, dtype=torch.float64) * 1e18).min(1).values
        h_nn = float(nn.median()) / 2
        D_typ = float(torch.sqrt(D2[~torch.eye(N, dtype=bool)]).median())
        src = torch.arange(n_src) % N
        Z = torch.randn(n_src * n_z, d, generator=g, dtype=torch.float64)
        Y0 = Y[src.repeat_interleave(n_z)]

        def share(r):
            X = Y0 + r * Z
            lw = -torch.cdist(X, Y) ** 2 / (2 * r * r)
            w = torch.softmax(lw, 1)
            return float(w[torch.arange(len(X)), src.repeat_interleave(n_z)].mean())
        lo, hi = 1e-3 * h_nn, 20 * h_nn
        for _ in range(40):
            mid = math.sqrt(lo * hi)
            lo, hi = (lo, mid) if share(mid) < 0.5 else (mid, hi)
        fw = math.sqrt(lo * hi)
        rows.append({"d": d, "fine_window": fw, "h_nn": h_nn, "D_typ": D_typ, "fw_over_hnn": fw / h_nn,
                     "fw_over_halfD": fw / (D_typ / 2), "hnn_over_halfD": h_nn / (D_typ / 2)})
        print(f"d {d:5d}: fine window / NN half-gap {fw / h_nn:.3f}; / typical half-distance {fw / (D_typ / 2):.3f};"
              f" NN / typical {h_nn / (D_typ / 2):.3f}", flush=True)
    return rows


# ---------------------------------------------------------------- Theorem 8
def ramp_share(K, kappa, s=None, n=200_000, seed=2):
    rng = np.random.default_rng(seed)
    G0 = rng.standard_normal(n)
    M = np.full(n, -np.inf)
    for k in range(0, K, 256):
        M = np.maximum(M, rng.standard_normal((n, min(256, K - k))).max(1))
    Gs = (G0 + M) / SQ2
    ok = Gs > kappa if s is None else (Gs > kappa) & (Gs < s - kappa)
    return float(ok.mean())


def part_ramp():
    onsets = [0.35, 0.78, 1.32, 1.72, 2.24, 2.92]
    meas05 = [0.46, 0.67, 0.82, 0.90, 0.95, 0.97]
    meas1 = [0.32, 0.51, 0.69, 0.78, 0.85, 0.87]
    Ks = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96, 128, 192, 256, 512, 1024]
    tab05 = [ramp_share(K, 0.5) for K in Ks]; tab1 = [ramp_share(K, 1.0) for K in Ks]
    lk = np.log(Ks); rows = []
    for r0, m05, m1 in zip(onsets, meas05, meas1):
        # K_eff from the kappa = 0.5 share by interpolation in ln K
        if m05 <= tab05[0]:
            ke = 1.0
        else:
            i = int(np.searchsorted(tab05, m05)); i = min(max(i, 1), len(Ks) - 1)
            f = (m05 - tab05[i - 1]) / (tab05[i] - tab05[i - 1]); ke = float(np.exp(lk[i - 1] + f * (lk[i] - lk[i - 1])))
        Kr = max(1, int(round(ke)))
        pred1 = ramp_share(Kr, 1.0)
        rows.append({"onset": r0, "ramp_k05": m05, "K_eff": ke, "pred_k1": pred1, "ramp_k1": m1})
        print(f"onset {r0:4.2f}: kappa 0.5 share {m05:.2f} -> K_eff {ke:7.1f}; kappa 1 predicted {pred1:.2f}, measured {m1:.2f}", flush=True)
    return {"one_neighbour": {"k05": float(ndtr(-0.5)), "k1": float(ndtr(-1.0))},
            "table": {"K": Ks, "k05": tab05, "k1": tab1}, "rows": rows}


# ---------------------------------------------------------------- Theorem 9
def top_two(K, n, rng):
    """G0 and the two largest of K standard normals, drawn exactly: Phi(M1) = U^(1/K), Phi(M2) = Phi(M1) V^(1/(K-1))."""
    from scipy.special import ndtri
    G0 = rng.standard_normal(n)
    p1 = -np.expm1(np.log(rng.random(n)) / K); M1 = -ndtri(p1)
    lP2 = np.log1p(-p1) + np.log(rng.random(n)) / max(K - 1, 1)
    M2 = -ndtri(-np.expm1(lP2)) if K > 1 else np.full(n, -np.inf)
    return G0, M1, M2


def I_top2(G0, M1, M2, kappa, tau, x):
    """S-PL on the two nearest images at onset r0 = x h, simplex with D = 2h. Score of competitor j against the source,
    (|x - y0|^2 - |x - yj|^2) / 2h^2 = sqrt2 x (G0 + Gj) - 2; the source scores 0. The onset sits at t = -(top - second) / 2
    half-gaps from the pair's midpoint, S-PL sends it to clip(t / (1 - kappa x), -1, 1), and it is an interpolant when it
    ends more than tau half-gaps from both images (copy ratio 0.025 <=> tau = 0.05)."""
    out = []
    for xx in np.atleast_1d(x):
        if kappa * xx >= 1:
            out.append(0.0); continue
        S1 = SQ2 * xx * (G0 + M1) - 2; S2 = SQ2 * xx * (G0 + M2) - 2
        top = np.maximum(S1, 0); sec = np.where(S2 >= 0, S2, np.where(S1 >= 0, 0, S1))
        out.append(float(((top - sec) / 2 < (1 - tau) * (1 - kappa * xx)).mean()))
    return np.array(out)


def part_peak(tau=0.05):
    rng = np.random.default_rng(5)
    x = np.exp(np.linspace(np.log(0.02), np.log(3.0), 1200))
    rows = []
    for K in (2, 3, 7, 15, 31, 63, 127, 255, 1023, 5999):
        sD = crossing_true(K, 0.5, 40_000 if K <= 255 else 8_000)
        fw = 2 / sD                                            # fine window over half-gap
        G0, M1, M2 = top_two(K, 400_000, rng)
        for kappa in (0.5, 1.0):
            I = I_top2(G0, M1, M2, kappa, tau, x); i = int(I.argmax())
            at = np.interp([fw, 1.25 * fw, 1.5 * fw], x, I)
            src = float((SQ2 * x[i] * (G0 + M1) - 2 < 0).mean())
            rows.append({"K": K, "kappa": kappa, "fw_over_h": fw, "peak_over_h": float(x[i]), "peak_over_fw": float(x[i] / fw),
                         "I_peak": float(I[i]), "I_at_1_1.25_1.5_fw": at.tolist(), "source_in_pair_at_peak": src})
            print(f"K {K:5d} kappa {kappa}: fine window {fw:.3f} h; peak {x[i]:.3f} h = {x[i] / fw:.2f} fine windows;"
                  f" I peak {I[i]:.3f}; I at 1, 1.25, 1.5 fw {at.round(3)}; source in the pair at the peak {src:.2f}", flush=True)
    # the plateau limit: I at theta r*, r* = h / sqrt(ln K)
    lim = []
    th = np.array([0.02, 0.04, 0.06, 0.1, 0.5, 1.0, 2.0, 4.0])
    for K in (1e2, 1e4, 1e8, 1e16, 1e32):
        G0, M1, M2 = top_two(K, 400_000, rng); rs = 1 / math.sqrt(math.log(K))
        for kappa in (0.5, 1.0):
            I = I_top2(G0, M1, M2, kappa, tau, th * rs)
            lim.append({"K": K, "kappa": kappa, "theta": th.tolist(), "I": I.tolist()})
            print(f"K 1e{int(round(math.log10(K)))} kappa {kappa}: I at theta =", dict(zip(th.tolist(), I.round(3).tolist())), flush=True)
    return {"tau": tau, "rows": rows, "limit": lim}


# ---------------------------------------------------------------- Proposition 10
def part_sde(d=8, N=6, M=20_000, steps=3000, seed=4):
    """Reverse SDE with the exact empirical score from one state x at variance t0: end-point frequencies against w(x)."""
    rng = np.random.default_rng(seed)
    Y = rng.standard_normal((N, d)) * 1.2
    rows = []
    for t0, src in ((2.5, 0), (4.0, 1), (6.0, 2)):
        x0 = Y[src] + math.sqrt(t0) * rng.standard_normal(d)
        lw = -((x0 - Y) ** 2).sum(1) / (2 * t0); w = np.exp(lw - lw.max()); w /= w.sum()
        ts = np.exp(np.linspace(np.log(t0), np.log(1e-4), steps + 1))
        X = np.tile(x0, (M, 1))
        for k in range(steps):
            t, dt = ts[k], ts[k] - ts[k + 1]
            L = -((X[:, None, :] - Y[None]) ** 2).sum(2) / (2 * t)
            P = np.exp(L - L.max(1, keepdims=True)); P /= P.sum(1, keepdims=True)
            X = X + dt * (P @ Y - X) / t + math.sqrt(dt) * rng.standard_normal(X.shape)
        end = ((X[:, None, :] - Y[None]) ** 2).sum(2).argmin(1)
        f = np.bincount(end, minlength=N) / M
        rows.append({"t0": t0, "w": w.tolist(), "freq": f.tolist(), "max_abs_diff": float(np.abs(f - w).max())})
        print(f"t0 {t0}: w {np.round(w, 3)}  SDE end frequency {np.round(f, 3)}  max diff {np.abs(f - w).max():.4f}", flush=True)
    return rows


# ---------------------------------------------------------------- Proposition 11
def escape_rate(U, k, A, n, R=8.0):
    """Principal eigenvalue of -(f'' - U' f') = -e^U (e^-U f')', absorbing at v = -2k - A, reflecting at v = R.
    Conservative finite differences, symmetric in the weight e^-U."""
    from scipy.linalg import eigh_tridiagonal
    x = np.linspace(-2 * k - A, R, n + 1); h = x[1] - x[0]
    Uv = np.array([U(v) for v in x]); Um = np.array([U(v) for v in x[:-1] + h / 2]); u0 = Uv.min()
    a = np.exp(-(Um - u0)); w = np.exp(-(Uv[1:] - u0)); w[-1] *= 0.5
    diag = np.array([(a[j - 1] + (a[j] if j < n else 0.0)) / h ** 2 for j in range(1, n + 1)])
    off = -a[1:n] / h ** 2
    return float(eigh_tridiagonal(diag / w, off / np.sqrt(w[:-1] * w[1:]), select="i", select_range=(0, 0))[0][0])


def part_kramers():
    """dv = -U'(v) dtau + sqrt2 dB, U = v^2/2 on v >= -k, U = k^2 - (v + 2k)^2 / 2 on v < -k. Mean first-passage time
    from 0 to the barrier top -2k (reflecting at +inf): T = int_{-2k}^0 e^{U(y)} int_y^inf e^{-U(z)} dz dy."""
    meas = {0.25: 0.134, 0.5: 0.106, 1.0: 0.054, 2.0: 0.005}
    I05 = {0.25: 0.558, 0.5: 0.419, 1.0: 0.191, 2.0: 0.018}      # SDE I at tolerance 0.05a (T8 table)
    I20 = {0.25: 0.372, 0.5: 0.272, 1.0: 0.116, 2.0: 0.011}      # SDE I at tolerance 0.2a
    rows = []
    for k in (0.25, 0.5, 1.0, 2.0):
        U = lambda v: v * v / 2 if v >= -k else k * k - (v + 2 * k) ** 2 / 2
        inner = lambda y: integrate.quad(lambda z: math.exp(-U(z)), y, 40, points=[-k] if y < -k else None, limit=200)[0]
        T = integrate.quad(lambda y: math.exp(U(y)) * inner(y), -2 * k, 0, points=[-k], limit=200)[0]
        rate_passage = 1 / (2 * T)                     # equals the escape rate only for a high barrier
        rate_kramers = math.exp(-k * k) / (2 * math.pi)
        lam = [escape_rate(U, k, A, n) for A, n in ((8.0, 6000), (12.0, 9000))]
        # core mass empties at the escape rate: I(tau) = 1 - (1 - I_0) e^(-lam tau), finite difference over ln 4
        fall = (1 - I20[k]) * (1 - 4 ** (-lam[0])) / math.log(4)
        rows.append({"kappa": k, "T_to_top": T, "rate_passage": rate_passage, "rate_escape": lam[0],
                     "rate_escape_wider_wall": lam[1], "rate_kramers": rate_kramers, "fall_pred": fall, "measured": meas[k]})
        print(f"kappa {k}: escape rate {lam[0]:.4f} (wider wall {lam[1]:.4f})  1/(2T) {rate_passage:.3f}  Kramers "
              f"{rate_kramers:.3f}  predicted fall {fall:.3f}  measured fall per factor e {meas[k]:.3f}", flush=True)
    return rows


# ---------------------------------------------------------------- Proposition 12
def probe_gain(s, K, n=20_000, seed=3):
    """Median exact gain at the probe. s = D / r. With s' = s / 2 = h / r the other K - 1 competitors have
    log-odds -s'^2 + sqrt2 s' Z_k - s' G0 against each probe image, and the gain is s'^2 (w0 + w1)."""
    rng = np.random.default_rng(seed); sp = s / 2
    G0 = rng.standard_normal(n)
    lse = logsumexp(-sp * sp + SQ2 * sp * rng.standard_normal((n, K - 1)) - sp * G0[:, None], axis=1) if K > 1 else np.full(n, -np.inf)
    return float(np.median(sp * sp * 2 / (2 + np.exp(lse))))


def part_probe():
    here = os.path.join(HERE, "out")
    src = open(os.path.join(HERE, "d5_ladder.py")).read(); ns = {}
    exec(src[src.index("def onset"):src.index("mem = {}")], {"np": np, "math": math}, ns)
    onset, cross1 = ns["onset"], ns["cross1"]
    P2 = {x["tag"]: x for x in json.load(open(os.path.join(here, "phase2_table.json")))}
    Ks = [7, 11, 15, 19, 23, 31, 39, 47, 63]
    sK = [crossing_true(K, 0.5, 100_000) for K in Ks]
    nets = [(100, "size100", "gen100"), (100, "size100", "reg"), (100, "size100", "mem"), (300, "size300", "gen300"),
            (1000, "size1000", "gen1000"), (3000, "size3000", "gen3k"), (6000, "full", "gen")]
    nets += [(100, f"ladder{st}", f"mem{st}") for st in range(3000, 13000, 1000)]
    ctag = {100: "fmnist_cond_s2c2_n100", 300: "fmnist_cond_s2c2_n300", 1000: "fmnist_cond_s2c2_n1000",
            3000: "fmnist_cond_s2c2_n3000", 6000: "fmnist_cond_s2c2_full"}
    rows, cache = [], {}
    for n, tag, net in nets:
        f = os.path.join(here, f"fmnist_net_gain_{tag}.json")
        if not os.path.exists(f): continue
        G = json.load(open(f))["gain_orth"]
        W, h = P2[ctag[n]]["w_fine"], P2[ctag[n]]["h_fine"]
        K = int(round(math.exp(np.interp(2 * h / W, sK, np.log(Ks)))))
        s = np.array([x["sigma"] for x in G["exact"]]) / W
        ge = np.array([x["g_med"] for x in G["exact"]]); gn = np.array([x["g_med"] for x in G[net]])
        if K not in cache:
            st = crossing_true(K, 0.5, 100_000); cache[K] = np.array([probe_gain(st / x, K) for x in s])
        gm = cache[K]
        r = {"n": n, "net": net, "w_over_h": W / h, "K": K, "sigma_w": s.tolist(), "exact": ge.tolist(), "model": gm.tolist(),
             "net_gain": gn.tolist(), "gain1_exact": cross1(s, ge), "gain1_model": cross1(s, gm),
             "onset_measured": onset(s, ge, gn), "onset_model": onset(s, gm, gn),
             "onset_model_half": onset(s, gm, gn / 2), "onset_model_double": onset(s, gm, gn * 2)}
        rows.append(r)
        print(f"{n:5d} {net:9s} K {K:3d} | gain = 1 at {r['gain1_exact']:.2f} measured, {r['gain1_model']:.2f} model"
              f" | onset {r['onset_measured']:.2f} measured, {r['onset_model']:.2f} model"
              f" (net gain x0.5 {r['onset_model_half']:.2f}, x2 {r['onset_model_double']:.2f})", flush=True)
    lo = [r for r in rows if r["n"] == 6000][0]; i = [j for j, x in enumerate(lo["sigma_w"]) if x < 0.5]
    print("model / measured exact gain below 0.5 fine windows, all sets:",
          [round(r["model"][j] / r["exact"][j], 2) for r in rows if r["net"].startswith("gen") for j in i])
    return rows


# ---------------------------------------------------------------- Proposition 13
def part_mix(d=12, J=5, seed=5):
    import torch
    torch.manual_seed(seed); torch.set_default_dtype(torch.float64)
    mus = 2 * torch.randn(J, d); Ls = [torch.randn(d, d) / math.sqrt(d) for _ in range(J)]; Ss = [L @ L.T for L in Ls]
    Ss[1] = Ss[1][:, :3] @ Ss[1][:, :3].T                       # one rank-3 component
    logw = torch.log_softmax(torch.randn(J), 0)

    def parts(x, t):
        Ds, ll, As = [], [], []
        for j in range(J):
            C = Ss[j] + t * torch.eye(d); Ci = torch.linalg.inv(C); r = x - mus[j]
            As.append(Ss[j] @ Ci); Ds.append(mus[j] + Ss[j] @ Ci @ r)
            ll.append(logw[j] - 0.5 * r @ Ci @ r - 0.5 * torch.logdet(C))
        return torch.stack(Ds), torch.softmax(torch.stack(ll), 0), As

    D = lambda x, t: (parts(x, t)[1][:, None] * parts(x, t)[0]).sum(0)
    worst, max_within = 0.0, 0.0
    for trial in range(40):
        t = float(torch.empty(1).uniform_(0.05, 4)); x = mus[trial % J] + math.sqrt(t) * torch.randn(d) + 0.5 * torch.randn(d)
        Jac = torch.autograd.functional.jacobian(lambda y: D(y, t), x)
        Ds, w, As = parts(x, t); Dbar = (w[:, None] * Ds).sum(0)
        formula = sum(w[j] * As[j] for j in range(J)) + sum(w[j] * torch.outer(Ds[j] - Dbar, Ds[j] - Dbar) for j in range(J)) / t
        worst = max(worst, float((Jac - formula).abs().max()))
        max_within = max(max_within, max(float(torch.linalg.eigvalsh((A + A.T) / 2).max()) for A in As))
    # one Gaussian: ODE dx/dr = (x - D)/r from r0 to 0 against the closed form
    S = Ss[0]; mu = mus[0]; r0 = 1.7; x0 = mu + torch.randn(d) * 2
    lam, V = torch.linalg.eigh(S); rs = torch.linspace(r0, 1e-6, 40001); x = x0.clone()
    for a, b in zip(rs[:-1], rs[1:]):
        f = lambda y, r: (y - (mu + S @ torch.linalg.solve(S + r * r * torch.eye(d), y - mu))) / r
        k1 = f(x, a); k2 = f(x + (b - a) * k1, b); x = x + (b - a) * (k1 + k2) / 2
    closed = mu + V @ (torch.sqrt(lam / (lam + r0 * r0)) * (V.T @ (x0 - mu)))
    res = {"jacobian_max_error": worst, "largest_within_component_gain": max_within, "ode_max_error": float((x - closed).abs().max())}
    print(f"Jacobian identity: max error {worst:.2e} over 40 states; largest within-component gain {max_within:.4f}")
    print(f"one-Gaussian ODE against the closed form: max error {res['ode_max_error']:.2e}")
    return res


# ---------------------------------------------------------------- Proposition 14
def part_twomode(d=16, seed=7):
    import torch
    sys.path.insert(0, HERE); from gmix import Mixture
    torch.manual_seed(seed); torch.set_default_dtype(torch.float64)
    e = torch.zeros(d); e[0] = 1.0
    rows, worst = [], 0.0
    for delta, s in [(1.0, 0.0), (1.0, 0.5), (1.0, 0.9), (1.0, 1.0), (1.0, 1.5), (2.0, 0.7)]:
        # a cloud of 400 points per mode, rescaled so its covariance is exactly s^2 on e and B B^T off it
        B = torch.randn(d - 1, d - 1) / math.sqrt(d)
        def cloud(sign):
            Z = torch.randn(400, d); Z = Z - Z.mean(0)
            L = torch.linalg.cholesky(Z.T @ Z / 400); Z = Z @ torch.linalg.inv(L).T   # exactly whitened
            X = torch.zeros(400, d); X[:, 0] = s * Z[:, 0]; X[:, 1:] = Z[:, 1:] @ B.T
            return X + sign * delta * e
        mix = Mixture([cloud(1), cloud(-1)], budget=10**7)
        z = torch.randn(64, d); z[:, 0] = 0
        for r in (0.05, 0.2, 0.5, 1.0, 2.0):
            x = r * z; eta = 1e-4 * r
            g = ((mix(x + eta * e, r * r) - mix(x - eta * e, r * r)) / (2 * eta) * e).sum(1)
            form = s * s / (s * s + r * r) + delta ** 2 * r * r / (s * s + r * r) ** 2
            worst = max(worst, float((g - form).abs().max() / form))
            rows.append({"delta": delta, "s": s, "r": r, "gain_numeric_med": float(g.median()), "gain_formula": form})
        u_lo, u_hi = 0.15 ** 2, 1.0
        gam = math.log((s * s + u_lo) / (s * s + u_hi)) + delta ** 2 * (1 / (s * s + u_lo) - 1 / (s * s + u_hi))
        rs = np.geomspace(0.15, 1.0, 4001); gg = s * s / (s * s + rs ** 2) + delta ** 2 * rs ** 2 / (s * s + rs ** 2) ** 2
        gam_num = float(2 * np.trapz(gg - 1, np.log(rs)))
        rows.append({"delta": delta, "s": s, "gamma_formula": gam, "gamma_numeric": gam_num})
        print(f"delta {delta} s {s}: stretch below r* = {math.sqrt(max(delta ** 2 - s * s, 0)):.3f}; Gamma over [0.15, 1] {gam:+.3f} (quadrature {gam_num:+.3f})", flush=True)
    print(f"gain against the formula: max relative error {worst:.1e} over 64 states x 5 levels x 6 cases")
    return {"rows": rows, "max_rel_error": worst}


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for name, fn in {"rem": part_rem, "cloud": part_cloud, "ramp": part_ramp, "peak": part_peak, "sde": part_sde, "kramers": part_kramers, "probe": part_probe, "mix": part_mix, "twomode": part_twomode}.items():
        if which in (name, "all"):
            res = fn()
            cur = json.load(open(OUT)) if os.path.exists(OUT) else {}
            cur[name] = res; json.dump(cur, open(OUT, "w"), indent=1)
