"""Corollary 7.1.  N i.i.d. N(0, I_d) points.  Fine window = r at which mean_I E_z w_I(y_I + r z) = 1/2.
Projections z.y_j are drawn exactly as N(0, Y Y^T) through a Cholesky factor (no d-dimensional z needed).
Reports fine window / (median NN distance / 2), and the same over the mean NN half-gap, over several clouds."""
import sys, math, time
import numpy as np

N = 128
n_per_src = 64
dims = [int(x) for x in sys.argv[1].split(",")]
n_clouds = int(sys.argv[2])
for d in dims:
    t0 = time.time()
    out = []
    for c in range(n_clouds):
        rng = np.random.default_rng(90000 + 1000 * c + d)
        Y = rng.standard_normal((N, d))
        Gm = Y @ Y.T
        sq = np.diag(Gm)
        D2 = sq[:, None] + sq[None, :] - 2 * Gm
        np.fill_diagonal(D2, 0.0)
        Dm = np.sqrt(np.maximum(D2, 0))
        nn = np.where(np.eye(N, dtype=bool), np.inf, Dm).min(1)
        h_med = np.median(nn) / 2; h_mean = nn.mean() / 2
        typ = np.median(Dm[~np.eye(N, dtype=bool)])
        # projections: rows of P are z.y_j, j = 1..N, exact law N(0, Gm)
        if d >= N:
            Lc = np.linalg.cholesky(Gm + 1e-9 * np.eye(N))
            P = rng.standard_normal((N * n_per_src, N)) @ Lc.T
        else:
            P = rng.standard_normal((N * n_per_src, d)) @ Y.T
        src = np.repeat(np.arange(N), n_per_src)
        dP = P - P[np.arange(len(src)), src][:, None]       # z.(y_j - y_I)
        D2s = D2[src]                                       # |y_j - y_I|^2

        def share(r):
            L = -D2s / (2 * r * r) + dP / r                 # log w_j / w_I
            mx = L.max(1)
            return float(np.exp(-(mx + np.log(np.exp(L - mx[:, None]).sum(1)))).mean())
        lo, hi = 1e-3 * h_med, 50 * h_med
        for _ in range(45):
            mid = math.sqrt(lo * hi)
            if share(mid) < 0.5: hi = mid
            else: lo = mid
        fw = math.sqrt(lo * hi)
        out.append((fw / h_med, fw / h_mean, h_med / (typ / 2), fw / (typ / 2)))
    o = np.array(out)
    m = o.mean(0); sd = o.std(0, ddof=1) if n_clouds > 1 else np.zeros(4)
    print(f"d {d:6d}: fw/NN-half-gap(median) {m[0]:.3f} (sd over clouds {sd[0]:.3f}, min {o[:,0].min():.3f}, max {o[:,0].max():.3f});"
          f" fw/NN-half-gap(mean) {m[1]:.3f}; NN/typ {m[2]:.3f} (sd {sd[2]:.3f}); fw/typical half-dist {m[3]:.3f} (sd {sd[3]:.3f})"
          f"  [{time.time()-t0:.0f}s, {n_clouds} clouds]", flush=True)
