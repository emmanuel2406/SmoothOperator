"""Experiment A, two cheap checks on Section 3 of REPORT_experiment_A.md (features of different sizes).

The report had two open points there: no size ratio between 1 and 1.1 was counted, and "blending is then valid down
to the level the list resolves" was argued from the proof with no sampler run. Both are cheap.

Part 1, the count at more ratios. ladder_count.py's own functions and lists (24 two-way features, sizes falling by
a fixed ratio q, 4096 random examples, 5 list seeds), at q = 1, 1.02, 1.05, 1.1, 1.2.
  pi_i = share of examples whose nearest neighbour differs from them at feature i.

Part 2, the sampler. Nearest-pair blending (image_run.integrate_track, kappa = 0.5, weights tracked) on one such
list, started from noised list examples, at q = 1, 1.05, 1.1. Onsets are in units of h, the median half-distance
to the nearest neighbour. Per feature:
  moved    share of samples that end more than 5% of the way to the feature's other value
  weight   mean tracked weight on examples that differ from the start at that feature (the proof says a feature
           moves by exactly this)
If the argument holds, at q = 1.1 the largest features are not moved and the smallest are, as pi says; at q = 1
every feature is moved alike.

  .venv/bin/python experiments/multifeature/ladder_sampler_check.py
"""
import os, sys
import numpy as np, torch

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D); os.chdir(os.path.dirname(os.path.dirname(D)))
import ladder_count as lc
import image_run as ir

K, N, A = lc.K, lc.N, lc.A
N_START, DRAWS, REL = 400, 2, (0.5, 0.7, 1.0)
L = []


def say(s=""):
    print(s, flush=True); L.append(s)


def band(v):
    return f"{v[:8].mean():.3f}   {v[8:16].mean():.3f}   {v[16:].mean():.3f}"


say("Part 1. pi_i, mean over 5 lists; and L = the number of top features on which the nearest neighbour agrees for")
say("at least 0.95 of examples.")
say("   ratio q   features 1-8   9-16    17-24     L")
for q in (1.0, 1.02, 1.05, 1.1, 1.2):
    pis, agrees = [], []
    for seed in range(lc.SEEDS):
        codes = lc.make_list(seed)
        pi, agree, _ = lc.profile(codes, lc.nearest_float(codes, q))
        pis.append(pi); agrees.append(agree)
    pi, agree = np.mean(pis, 0), np.mean(agrees, 0)
    Ltop = int(np.max(np.flatnonzero(agree >= 0.95)))
    say(f"   {q:<7}   {band(pi)}     {Ltop}")
    if q == 1.05:
        say("             per feature at q = 1.05: " + " ".join(f"{p:.2f}" for p in pi))

say()
say(f"Part 2. Nearest-pair blending on one list (seed 0), {N_START} starts x {DRAWS} noise draws.")
for q in (1.0, 1.05, 1.1):
    codes = lc.make_list(0)
    sign = 2.0 * lc.bits(codes) - 1
    size = A * q ** -np.arange(K)
    Y = torch.tensor(sign * size, dtype=torch.float32)
    E = ir.esf.EmpiricalScore(Y, torch.zeros(N, dtype=torch.long), 1)
    d = torch.cdist(Y.double(), Y.double()); d.fill_diagonal_(float("inf"))
    h = float(d.min(1).values.median()) / 2
    pi, _, _ = lc.profile(codes, lc.nearest_float(codes, q))
    g = torch.Generator().manual_seed(7)
    s_pos = torch.randperm(N, generator=g)[:N_START].repeat_interleave(DRAWS)
    z = torch.randn(len(s_pos), K, generator=g)
    differs = torch.tensor(sign[None, :, :] != sign[s_pos.numpy()][:, None, :])          # [B, N, K]
    say(f"   q = {q}: h = {h:.2f}; sizes {size[0]:.1f} down to {size[-1]:.2f}; count pi (features 1-8, 9-16, 17-24): {band(pi)}")
    say("      onset     blending   moved: 1-8    9-16    17-24      weight: 1-8    9-16    17-24     largest identity error")
    for rel in REL:
        r0 = rel * h
        x0 = Y[s_pos] + r0 * z
        x, W, a0, _, _ = ir.integrate_track(E, x0, r0)
        err = float((a0[:, None] * x0 + W @ Y - x).abs().max())
        We = W.clone(); We[torch.arange(len(W)), s_pos] += a0
        beta = float((1 - We.max(1).values).mean())
        weight = torch.einsum("bn,bnk->bk", We.double(), differs.double()).mean(0).numpy()
        frac = ((x - Y[s_pos]).abs() / (2 * torch.tensor(size, dtype=torch.float32))).numpy()
        moved = (frac > 0.05).mean(0)
        say(f"      {rel:.1f} h = {r0:4.2f}   {beta:.3f}      {band(moved)}       {band(weight)}     {err:.1e}")

open(os.path.join(D, "out", "ladder_sampler_check.txt"), "w").write("\n".join(L) + "\n")
