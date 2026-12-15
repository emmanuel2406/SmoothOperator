"""Gaussian hierarchy with any number of levels: hier4_cond.py generalised (PLAN.md gap: deeper hierarchies).

--levels L counts the points as a level, so L = 4 is hier4_cond.py (points, classes, groups, supergroups) and draws the
same training set for the same seed. Every level above the points branches --branch ways:
    y = sum_{q=1}^{L-1} R^(L-q) u_q + u_point,   every u a fresh Gaussian vector with E|u|^2 = 1, R = --ratio,
so the gaps are 1 : R : R^2 : ... : R^(L-1). Classes are the lowest labelled level; level l >= 2 is reported as lv{l}
(lv2 = group, lv3 = supergroup, ...), each with its window, its change rate L_lv{l} against the exact completion and
its best onset. --fp64 computes squared distances in float64, which deep hierarchies need: |y|^2 grows like R^(2(L-1)).
Same sampler and metrics as hier4_cond.py (onset_lib.run_condition).
"""
import argparse, math
import torch
from onset_lib import run_condition

p = argparse.ArgumentParser()
p.add_argument("--levels", type=int, default=4)
p.add_argument("--branch", type=int, default=2)
p.add_argument("--d", type=int, default=32)
p.add_argument("--M", type=int, default=128)
p.add_argument("--ratio", type=float, default=3.0)
p.add_argument("--kappa", type=float, nargs="+", default=[0.5, 1.0])
p.add_argument("--n", type=int, default=512)
p.add_argument("--n_r0", type=int, default=None, help="default: 30 at 4 levels plus 10 per decade of extra scale range")
p.add_argument("--n_grid", type=int, default=None, help="window grid; default 40 at 4 levels plus 10 per extra decade")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--fp64", action="store_true")
p.add_argument("--predictors", default="all", choices=["all", "events", "none"])
p.add_argument("--dense", type=int, default=0, help="extra onsets from 0.6 to 2.0 fine windows")
p.add_argument("--tag", default=None)
args = p.parse_args()

L, b, d, M, R = args.levels, args.branch, args.d, args.M, args.ratio
assert L >= 3, "need points, classes and at least one level above the classes"
extra_dec = max(0.0, (L - 4) * math.log10(R))
n_r0 = args.n_r0 or 30 + round(10 * extra_dec)
n_grid = args.n_grid or 40 + round(10 * extra_dec)

g = torch.Generator().manual_seed(2000 + args.seed)
unit = lambda *s: torch.randn(*s, d, generator=g) / math.sqrt(d)
centre = torch.zeros(*([b] * (L - 1)), d)
for q in range(1, L):                                    # top level first, the order hier4_cond.py draws in
    u = unit(*([b] * q))
    centre = centre + R ** (L - q) * u.reshape(*([b] * q), *([1] * (L - 1 - q)), d)
up = unit(*([b] * (L - 1)), M)
Y = (centre[..., None, :] + up).reshape(-1, d)
k = b ** (L - 1)
labels = torch.arange(k).repeat_interleave(M)
names = [f"c{c}" for c in range(k)]
cen = centre.reshape(k, d)
levels = [(f"lv{l}", torch.arange(k) // b ** (l - 1)) for l in range(2, L)]
dt = torch.float64 if args.fp64 else torch.float32
cen_t = cen.to(dt)


def classify(x):
    x = x.reshape(len(x), -1).to(dt)
    d2 = torch.cat([((xc[:, None] - cen_t[None]) ** 2).sum(-1) for xc in x.split(64)])  # chunks keep n x k x d small at depth
    prob = torch.softmax(-d * d2 / 2, 1).float()
    return prob.max(1)


tag = args.tag or f"hierL{L}_b{b}M{M}_ratio{R:g}_d{d}_s{args.seed}"
scale = math.sqrt(2) * R ** (L - 1)
print(f"[{tag}] levels {L} classes {k} N {len(Y)} n_r0 {n_r0} n_grid {n_grid} fp64 {args.fp64} predictors {args.predictors} "
      f"max |y|^2 {float((Y.double() ** 2).sum(1).max()):.3g}", flush=True)
run_condition(Y, labels, names, None, classify, tag, kappas=args.kappa, n=args.n, n_r0=n_r0, seed=args.seed,
              sigma_max=20 * scale, sigma_min=1e-4, levels=levels, fp64=args.fp64, predictors=args.predictors, n_grid=n_grid, dense=args.dense,
              extra=dict(L=L, branch=b, d=d, M=M, ratio=R, seed=args.seed, fp64=args.fp64, predictors=args.predictors, dense=args.dense))
print("DONE", flush=True)
