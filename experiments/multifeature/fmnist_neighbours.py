"""How often do the two nearest FashionMNIST training images differ in class?

The image counterpart of the straddle share in S1. Nearest-pair S-PL (experiments/fmnist/esf.py::spl_denoise) blends
a noisy point's two nearest training images. In the multi-feature toy on sparse lists, 94-100% of those pairs differ
in a coarse feature from k = 16 up, and the blend then leaves the data. Here the coarse level is the class.

For each class subset and reference-set size: take training images y, add noise x = y + sigma * eps (pixels in
[-1, 1], as in the pipeline), find the two nearest reference images to x, and record
  straddle   the two differ in class
  both_src   both are in y's class
  self       the nearest is y itself
and, where groups are declared, the same at group level. Numpy only; reads the IDX files that
experiments/fmnist/data.py caches. Writes out/fmnist_neighbours.txt.

  python3 experiments/multifeature/fmnist_neighbours.py
"""
import gzip
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
ROOT = os.environ.get("FMNIST_ROOT") or os.path.join(REPO, ".cache", "datasets", "fashion_mnist")
CLASSES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
SUBSETS = [("s3: Sandal, Sneaker, Ankle boot", [[5], [7], [9]]),
           ("s2c2: Sneaker, Sandal | Shirt, Coat", [[7, 5], [6, 4]]),
           ("Sandal, Sneaker", [[5], [7]]),
           ("Trouser, Bag", [[1], [8]]),
           ("all ten classes", [[c] for c in range(10)])]
N_PER_CLASS = [100, 1000, 6000]
SIGMAS = [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]
N_QUERY = 2000


def read_idx(name):
    raw = gzip.open(os.path.join(ROOT, name), "rb").read()
    ndim = raw[3]
    shape = tuple(int.from_bytes(raw[4 + 4 * i: 8 + 4 * i], "big") for i in range(ndim))
    return np.frombuffer(raw, dtype=np.uint8, offset=4 + 4 * ndim).reshape(shape)


def top2(x, Y, Y2, chunk=250):
    """Indices of the two nearest rows of Y to each row of x (float64 distances, in chunks)."""
    out = np.empty((len(x), 2), np.int64)
    for i in range(0, len(x), chunk):
        xs = x[i:i + chunk].astype(np.float64)
        d2 = (xs * xs).sum(1)[:, None] - 2 * xs @ Y.T + Y2[None]
        j = np.argpartition(d2, 1, axis=1)[:, :2]
        o = np.argsort(np.take_along_axis(d2, j, 1), axis=1)
        out[i:i + chunk] = np.take_along_axis(j, o, 1)
    return out


def main():
    X = read_idx("train-images-idx3-ubyte.gz").reshape(60000, -1).astype(np.float64) / 127.5 - 1.0
    lab = read_idx("train-labels-idx1-ubyte.gz").astype(np.int64)
    L = ["Share of nearest pairs that differ in class, FashionMNIST training set (pixels in [-1, 1], 784 dimensions).",
         f"Query: a reference image plus sigma * standard normal noise; {N_QUERY} queries per row (SE at most 0.011).",
         "h_fine / h_coarse: half the median distance to the nearest image of the same / another class (esf.py::scales).",
         "straddle = the two nearest differ in class; both_src = both in the query's own class; self = the nearest is the",
         "query's own image. [group] = the same at group level where groups are declared.", ""]
    for name, groups in SUBSETS:
        cls = [c for g in groups for c in g]
        grp_of = {c: gi for gi, g in enumerate(groups) for c in g}
        has_groups = any(len(g) > 1 for g in groups)
        for npc in N_PER_CLASS:
            rng = np.random.default_rng([7, npc] + cls)
            keep = np.concatenate([rng.permutation(np.nonzero(lab == c)[0])[:npc] for c in cls])
            Y, y = X[keep], lab[keep]
            g = np.array([grp_of[c] for c in y])
            Y2 = (Y * Y).sum(1)
            q = rng.permutation(len(Y))[:N_QUERY]
            d = np.sqrt(np.maximum((Y[q] * Y[q]).sum(1)[:, None] - 2 * Y[q] @ Y.T + Y2[None], 0))
            d[np.arange(len(q)), q] = np.inf
            same = y[q][:, None] == y[None]
            h_fine = np.median(np.where(same, d, np.inf).min(1)) / 2
            h_coarse = np.median(np.where(~same, d, np.inf).min(1)) / 2
            del d, same
            L.append(f"{name}; {npc} per class ({len(Y)} images); h_fine {h_fine:.2f}, h_coarse {h_coarse:.2f}")
            L.append("    sigma   straddle  both_src  self" + ("     [group] straddle  both_src" if has_groups else ""))
            eps = rng.standard_normal((len(q), Y.shape[1]))
            for s in SIGMAS:
                i2 = top2(Y[q] + s * eps, Y, Y2)
                c1, c2 = y[i2[:, 0]], y[i2[:, 1]]
                row = (f"    {s:<7g} {np.mean(c1 != c2):<9.3f} {np.mean((c1 == y[q]) & (c2 == y[q])):<9.3f} "
                       f"{np.mean(i2[:, 0] == q):<8.3f}")
                if has_groups:
                    g1, g2 = g[i2[:, 0]], g[i2[:, 1]]
                    row += f"         {np.mean(g1 != g2):<9.3f} {np.mean((g1 == g[q]) & (g2 == g[q])):.3f}"
                L.append(row)
            L.append("")
    txt = "\n".join(L)
    os.makedirs(os.path.join(HERE, "out"), exist_ok=True)
    open(os.path.join(HERE, "out", "fmnist_neighbours.txt"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
