"""Four-level Gaussian hierarchy: hier_cond.py with one more level on top (PLAN.md gap: deeper hierarchies).

Training set in dimension d: S super-groups x G groups x C classes x M points,
    y = a_s u_super + a_g u_group + a_c u_class + a_p u_point,   every u a fresh Gaussian vector with E|u|^2 = 1,
with a_p = 1 and a_c / a_p = a_g / a_c = a_s / a_g = --ratio. Damage is measured at three levels against the exact
completion: class (L), group (L_group) and super-group (L_super); windows fine / class / group / super are measured
with the team's definitions. Same sampler and metrics as hier_cond.py (onset_lib.run_condition).
"""
import argparse, math
import torch
from onset_lib import run_condition

p = argparse.ArgumentParser()
p.add_argument("--d", type=int, default=32)
p.add_argument("--S", type=int, default=2)
p.add_argument("--G", type=int, default=2)
p.add_argument("--C", type=int, default=2)
p.add_argument("--M", type=int, default=128)
p.add_argument("--ratio", type=float, default=3.0)
p.add_argument("--kappa", type=float, nargs="+", default=[0.5, 1.0])
p.add_argument("--n", type=int, default=512)
p.add_argument("--n_r0", type=int, default=30)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tag", default=None)
args = p.parse_args()

d, S, G, C, M, R = args.d, args.S, args.G, args.C, args.M, args.ratio
ap, ac, ag, asg = 1.0, R, R * R, R ** 3
g = torch.Generator().manual_seed(2000 + args.seed)
unit = lambda *s: torch.randn(*s, d, generator=g) / math.sqrt(d)
us, ug, uc, up = unit(S), unit(S, G), unit(S, G, C), unit(S, G, C, M)
centre = asg * us[:, None, None] + ag * ug[:, :, None] + ac * uc                    # [S, G, C, d]
Y = (centre[:, :, :, None] + ap * up).reshape(S * G * C * M, d)
k = S * G * C
labels = torch.arange(k).repeat_interleave(M)
gid = torch.arange(S * G).repeat_interleave(C)                                     # group of each class
sgid = torch.arange(S).repeat_interleave(G * C)                                    # super-group of each class
names = [f"s{a}g{b}c{c}" for a in range(S) for b in range(G) for c in range(C)]
cen = centre.reshape(k, d)


def classify(x):
    x = x.reshape(len(x), -1).float()
    d2 = ((x[:, None] - cen[None]) ** 2).sum(-1)
    prob = torch.softmax(-d * d2 / (2 * ap ** 2), 1)
    return prob.max(1)


tag = args.tag or f"hier4_S{S}G{G}C{C}M{M}_ratio{R:g}_d{d}_s{args.seed}"
scale = math.sqrt(2) * asg
run_condition(Y, labels, names, gid, classify, tag, kappas=args.kappa, n=args.n, n_r0=args.n_r0, seed=args.seed,
              sigma_max=20 * scale, sigma_min=1e-4, sgid=sgid,
              extra=dict(d=d, S=S, G=G, C=C, M=M, ratio=R, a_p=ap, a_c=ac, a_g=ag, a_s=asg, seed=args.seed))
print("DONE", flush=True)
