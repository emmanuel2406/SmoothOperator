"""PLAN.md B1 (unequal and anisotropic modes) and B2 (2D hierarchy), same protocol as hier_cond.py.

B1, d = 32, 2 groups x 2 classes, separation ratio 3 (as hier_G2C2_ratio3_d32):
  aniso_shared16   within-class covariance with eigenvalues spanning a factor 16, same axes for every class
  aniso_rot16      same spectrum, each class rotated at random
  aniso_rot64      eigenvalues spanning a factor 64, each class rotated at random
  sizes            isotropic, 32 / 64 / 128 / 256 points in the four classes
  The total within-class variance is the same as in the isotropic runs.
B2, d = 2: 2 clusters of 3 modes. Modes sit at radius R around their cluster centre, cluster centres at +-R^2 on the
  first axis, points N(mode, 1/2 I) (E|u|^2 = 1 as above), 64 points per mode. R = 3 and 5.
Class of an output = Bayes rule of the generating model (Gaussian classes with their own covariance and weight).

    python b1b2_hier.py aniso_shared16 aniso_rot16 aniso_rot64 sizes b2_R3 b2_R5
"""
import math, sys
import torch
from onset_lib import run_condition


def rand_rot(d, g):
    q, r = torch.linalg.qr(torch.randn(d, d, generator=g)); return q * torch.sign(torch.diagonal(r))[None]


def build(name):
    g = torch.Generator().manual_seed(2000)
    if name.startswith("b2"):
        R = float(name.split("_R")[1]); d, G, C, M = 2, 2, 3, 64
        cg = torch.tensor([[-R * R, 0.0], [R * R, 0.0]])
        ang = torch.tensor([0.0, 2 * math.pi / 3, 4 * math.pi / 3]) + 0.3
        mode = torch.stack([cg[gi] + R * torch.stack([torch.cos(ang), torch.sin(ang)], 1) for gi in range(G)]).reshape(G * C, d)
        cov = torch.eye(d)[None].repeat(G * C, 1, 1) / d; sizes = [M] * (G * C)
    else:
        d, G, C, ratio = 32, 2, 2, 3.0; ac, ag = ratio, ratio * ratio
        unit = lambda *s: torch.randn(*s, d, generator=g) / math.sqrt(d)
        mode = (ag * unit(G)[:, None] + ac * unit(G, C)).reshape(G * C, d)
        if name == "sizes":
            cov = torch.eye(d)[None].repeat(G * C, 1, 1) / d; sizes = [32, 64, 128, 256]
        else:
            span = 16.0 if name.endswith("16") else 64.0
            ev = torch.logspace(-0.5 * math.log10(span), 0.5 * math.log10(span), d); ev = ev / ev.mean() / d     # mean eigenvalue 1/d
            rots = [torch.eye(d)] * (G * C) if "shared" in name else [rand_rot(d, g) for _ in range(G * C)]
            cov = torch.stack([Q @ torch.diag(ev) @ Q.T for Q in rots]); sizes = [128] * (G * C)
    L = torch.linalg.cholesky(cov)
    Y = torch.cat([mode[c] + torch.randn(sizes[c], d, generator=g) @ L[c].T for c in range(G * C)])
    labels = torch.cat([torch.full((sizes[c],), c) for c in range(G * C)])
    gid = torch.arange(G).repeat_interleave(C)
    names = [f"g{a}c{b}" for a in range(G) for b in range(C)]
    prec = torch.linalg.inv(cov); logdet = torch.logdet(cov); logw = torch.log(torch.tensor(sizes, dtype=torch.float) / sum(sizes))

    def classify(x):
        x = x.reshape(len(x), -1).float(); dx = x[:, None] - mode[None]
        lp = -0.5 * torch.einsum("nci,cij,ncj->nc", dx, prec, dx) - 0.5 * logdet[None] + logw[None]
        return torch.softmax(lp, 1).max(1)
    scale = float(torch.pdist(mode).max())
    return Y, labels, names, gid, classify, scale, dict(name=name, d=d, G=G, C=C, sizes=sizes)


for name in sys.argv[1:]:
    Y, labels, names, gid, classify, scale, extra = build(name)
    run_condition(Y, labels, names, gid, classify, f"b1b2_{name}", kappas=(0.5, 1.0), n=512, n_r0=24, sigma_max=20 * scale, sigma_min=1e-4, extra=extra)
print("DONE", flush=True)
