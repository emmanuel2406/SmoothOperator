"""2-D projections fitted on (a subset of) the training images, then applied to trajectory frames.

    pca    top-2 principal components of the training subset.
    means  the plane through the class means: k = 2 -> (mean-difference axis, top PC of what is left);
           k = 3 -> exactly the plane of the three means; k > 3 -> top-2 PCs of the k means.
           Best for "which class / which interpolation is this particle heading to".
    umap   UMAP (umap-learn, optional) on a 50-PC reduction. Nonlinear: out-of-sample transform of noisy x_t is not
           faithful (it snaps to training neighbours), so read the D(x_t) panel, not the x_t panel.

Linear methods (pca, means) are exact maps x -> W^T (x - mu), so a trajectory's 2-D path is the true path of x
seen along two fixed directions.
"""

import torch


def _top_pcs(xc, q):
    """Top-q right singular vectors of a centered [M, d] matrix -> [d, q].

    Via the eigendecomposition of the smaller Gram / covariance matrix (float64): a full SVD of a 1000 x 12288 matrix
    takes ~50 s on CPU, this takes well under a second and gives the same top-q directions."""
    m, d = xc.shape
    if min(m, d) <= 8192:
        x = xc.double()
        if m <= d:
            evals, u = torch.linalg.eigh(x @ x.T)                     # ascending
            u = u[:, -q:].flip(1)
            v = x.T @ u
            v = v / v.norm(dim=0, keepdim=True).clamp_min(1e-12)
        else:
            _, v = torch.linalg.eigh(x.T @ x)
            v = v[:, -q:].flip(1)
        return v.float()
    g = torch.random.get_rng_state()
    torch.manual_seed(0)
    _, _, v = torch.pca_lowrank(xc, q=q + 8, center=False, niter=6)
    torch.random.set_rng_state(g)
    return v[:, :q]


def _orient(w, xc, y):
    """Fix sign ambiguity so plots are stable across runs: class 0's mean has a negative coordinate on each axis."""
    if y is None:
        return w
    m0 = xc[y == 0].mean(0) @ w
    return w * torch.where(m0 > 0, -1.0, 1.0)


class Projector:
    def __init__(self, method="pca"):
        if method not in ("pca", "means", "umap"):
            raise ValueError(f"unknown projection {method!r}")
        self.method = method
        self.linear = method != "umap"

    def fit(self, x, y=None):
        """x: [M, d] float32 training subset, y: [M] labels 0..k-1 (needed for `means`)."""
        x = x.float()
        self.mu = x.mean(0)
        xc = x - self.mu
        if self.method == "pca":
            self.w = _top_pcs(xc, 2)
            var = (xc @ self.w).var(0)
            tot = xc.var(0).sum()
            self.axis_labels = [f"PC{i + 1} ({100 * float(v / tot):.1f}% var)" for i, v in enumerate(var)]
        elif self.method == "means":
            if y is None:
                raise ValueError("projection 'means' needs class labels")
            k = int(y.max()) + 1
            means = torch.stack([xc[y == c].mean(0) for c in range(k)])
            if k == 2:
                a1 = means[1] - means[0]
                a1 = a1 / a1.norm()
                r = xc - (xc @ a1)[:, None] * a1[None]
                a2 = _top_pcs(r, 1)[:, 0]
                self.w = torch.stack([a1, a2], 1)
                self.axis_labels = ["class-mean difference", "top PC orthogonal to it"]
            else:
                self.w = _top_pcs(means - means.mean(0), 2)
                self.axis_labels = ["class-mean plane, axis 1", "class-mean plane, axis 2"]
        else:
            try:
                import umap
            except ImportError as e:
                raise SystemExit("projection 'umap' needs umap-learn:  pip install umap-learn") from e
            self.w50 = _top_pcs(xc, min(50, xc.shape[0] - 1))
            self.umap = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.3, random_state=0)
            self.umap.fit((xc @ self.w50).numpy())
            self.axis_labels = ["UMAP 1", "UMAP 2"]
        if self.linear:
            self.w = _orient(self.w, xc, y)
        return self

    def transform(self, x, chunk=4096):
        """x: [n, d] -> [n, 2]"""
        out = []
        for i in range(0, x.shape[0], chunk):
            xc = x[i:i + chunk].float() - self.mu
            if self.linear:
                out.append(xc @ self.w)
            else:
                out.append(torch.from_numpy(self.umap.transform((xc @ self.w50).numpy())).float())
        return torch.cat(out)
