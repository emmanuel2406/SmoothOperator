"""PLAN.md B3 and B4: Gaussian hierarchies with controlled separations, same protocol as FashionMNIST.

Training set in dimension d: G groups x C classes per group x M points per class,
    y = a_g u_group + a_c u_class + s_class a_p u_point,   every u a fresh Gaussian vector with E|u|^2 = 1,
so a same-class pair sits at about sqrt(2) a_p, sibling classes add sqrt(2) a_c, groups add sqrt(2) a_g.
--ratio sets a_c / a_p = a_g / a_c (the separation ratio between adjacent levels), a_p = 1.
--spread r multiplies the within-class spread of the classes in the last group by r (unequal gaps, B4).
Class of an output = the class with the nearest centre in units of its own spread (the Bayes rule of the generating
model), confidence = that posterior. Everything else is onset_lib.run_condition (the team's sampler and metrics).
"""
import argparse, math
import torch
from onset_lib import run_condition

p = argparse.ArgumentParser()
p.add_argument("--d", type=int, default=32)
p.add_argument("--G", type=int, default=2)
p.add_argument("--C", type=int, default=2)
p.add_argument("--M", type=int, default=128)
p.add_argument("--ratio", type=float, default=3.0)
p.add_argument("--spread", type=float, default=1.0)
p.add_argument("--kappa", type=float, nargs="+", default=[0.5, 1.0])
p.add_argument("--n", type=int, default=512)
p.add_argument("--n_r0", type=int, default=24)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tag", default=None)
args = p.parse_args()

d, G, C, M = args.d, args.G, args.C, args.M
ap, ac = 1.0, args.ratio; ag = args.ratio * ac
g = torch.Generator().manual_seed(1000 + args.seed)
unit = lambda *s: torch.randn(*s, d, generator=g) / math.sqrt(d)
ug, uc, up = unit(G), unit(G, C), unit(G, C, M)
spread = torch.ones(G, C); spread[-1] = args.spread
centre = ag * ug[:, None] + ac * uc                                                 # [G, C, d]
Y = (centre[:, :, None] + (spread[:, :, None, None] * ap) * up).reshape(G * C * M, d)
labels = torch.arange(G * C).repeat_interleave(M)
gid = torch.arange(G).repeat_interleave(C)
names = [f"g{a}c{b}" for a in range(G) for b in range(C)]
cen, sp = centre.reshape(G * C, d), spread.reshape(G * C) * ap


def classify(x):
    x = x.reshape(len(x), -1).float()
    d2 = ((x[:, None] - cen[None]) ** 2).sum(-1)
    prob = torch.softmax(-d * d2 / (2 * sp[None] ** 2) - d * torch.log(sp[None]), 1)
    return prob.max(1)


tag = args.tag or f"hier_G{G}C{C}M{M}_ratio{args.ratio:g}_spread{args.spread:g}_d{d}"
scale = math.sqrt(2) * ag
run_condition(Y, labels, names, gid, classify, tag, kappas=args.kappa, n=args.n, n_r0=args.n_r0, seed=args.seed,
              sigma_max=20 * scale, sigma_min=1e-4,
              extra=dict(d=d, G=G, C=C, M=M, ratio=args.ratio, spread=args.spread, a_p=ap, a_c=ac, a_g=ag))
print("DONE", flush=True)
