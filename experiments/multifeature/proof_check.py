"""Experiment A: a test of PROOF_whole_example.md from the sampler's own weights.

report_reframe.py computes movement from the final blend weight, for samples whose pair never changed. For a start
without a sibling that makes "kept movement = (A / a) x target movement" an identity, so it cannot test Corollary 1.
This script runs nearest-pair blending (kappa = 0.5, exact score where the gap is unresolved) on test-data lists with
the weight on every list point tracked through every Heun step (image_run.integrate_track, the same update applied to
the weights). Every sample is covered, including those whose pair changed or that used the exact score.

Per sample, from the time-averaged weights w (Lemma 1): eps_i, theta_i (Lemma 2), W_sib, W_non, mu = the share of the
non-sibling weight on its heaviest example, dbar = the weighted mean number of kept signs in which non-siblings differ.
  identities   the tracked weights reproduce the output; Lemma 2; both statements of the theorem (must hold everywhere)
  Corollary 1  on starts with no sibling in the list: how often its premise holds, and how often its conclusion holds
               where the premise does and does not
  with siblings  how much weight goes to siblings, and how often the target level moves with the kept level still

  uv run --no-project --with torch --with numpy --with scipy python experiments/multifeature/proof_check.py
Writes out/proof_check.txt and out/proof_check.json. About 3 minutes.
"""
import json
import os
import sys
import time

import numpy as np
import torch

import image_run as ir          # also puts experiments/fmnist on the path
import esf
import report_reframe as rr
import simulator as sim

a = sim.a
SETTINGS = ("k16_A10_N4000_rep0", "k16_A3_N4000_rep0", "k8_A10_N1000_rep0", "k16_A10_N4000_G64")
N_SAMPLES = 1000
DLT = 0.2                        # "moved": by at least 0.2a
TOL = 2e-4
SEED = 20261209


def movement(w, S, F, s_idx):
    """eps, theta [B, k] from normalised weights w [B, N], list signs S, F [N, k] and the start's list index."""
    eps = (1 - (w @ S) * S[s_idx]) / 2
    theta = (1 - (w @ F) * F[s_idx]) / 2
    return eps, theta


def check(say):
    ok = True
    S = torch.tensor([[1.0, 1], [1, 1], [-1, 1], [-1, -1]])
    F = torch.tensor([[1.0, 1], [-1, 1], [1, 1], [1, -1]])
    w = torch.tensor([[0.5, 0.2, 0.2, 0.1]])
    eps, theta = movement(w, S, F, torch.tensor([0]))
    for name, got, want in (("eps of a hand-built average", eps[0].tolist(), [0.3, 0.1]), ("theta", theta[0].tolist(), [0.2, 0.1])):
        good = np.allclose(got, want, atol=1e-6)
        ok &= good
        say(f"   {'ok  ' if good else 'FAIL'} {name}: got {[round(float(v), 6) for v in got]}, want {want}")
    return ok


def run_setting(s, say):
    k, A = s["k"], s["A"]
    L = np.load(os.path.join(rr.raw_dir(s["stage"]), f"list_{s['name']}.npz"))["L"]
    st = rr.list_stats(L, A)
    Ynp = sim.means(A)[L]
    Snp, Fnp = np.where(L >= 2, 1.0, -1.0), np.where(L % 2 == 1, 1.0, -1.0)
    assert np.abs(Ynp - (A * Snp + a * Fnp)).max() < 1e-12, "list positions are not A sigma + a tau"
    Y, S, F = (torch.tensor(v, dtype=torch.float32) for v in (Ynp, Snp, Fnp))
    ck = torch.tensor(np.unique(rr.cell_keys(L), return_inverse=True)[1])
    E = esf.EmpiricalScore(Y, torch.zeros(len(Y), dtype=torch.long), 1)
    keys = sim.row_keys(L)
    order = np.argsort(keys)
    rows = []
    for ir0, r0 in list(enumerate(sim.R0_GRID[A]))[1::2]:
        t0 = time.time()
        rng = np.random.default_rng([SEED, k, int(10 * A), len(L), ir0])
        x0, src = sim.start(L, k, A, r0, N_SAMPLES, rng)
        s_idx = torch.tensor(order[np.searchsorted(keys[order], sim.row_keys(src))])
        x0 = torch.tensor(x0, dtype=torch.float32)
        x, W, a0, nsw, steps = ir.integrate_track(E, x0, r0)
        B = len(x)
        ar = torch.arange(B)
        w = W / (1 - a0)[:, None]
        e_track = float((a0[:, None] * x0 + W @ Y - x).abs().max())
        e_sum = float((w.sum(1) - 1).abs().max())
        eps, theta = movement(w, S, F, s_idx)
        ybar = w @ Y
        e_l2 = float((ybar - (A * S[s_idx] * (1 - 2 * eps) + a * F[s_idx] * (1 - 2 * theta))).abs().max())
        sib = ck[None, :] == ck[s_idx][:, None]
        sib[ar, s_idx] = False
        non = ck[None, :] != ck[s_idx][:, None]
        w_start, W_sib, W_non = w[ar, s_idx], (w * sib).sum(1), (w * non).sum(1)
        moved = W_non > 1e-6
        mu = torch.where(moved, (w * non).max(1).values / W_non.clamp_min(1e-12), torch.ones(B))
        dbar = torch.where(moved, eps.sum(1) / W_non.clamp_min(1e-12), torch.full((B,), float(k)))
        # the theorem, which must hold for every sample
        dA = (k - S[s_idx] @ S.T) / 2
        da = (k - F[s_idx] @ F.T) / 2
        max_sib_da = torch.where(sib, da, torch.zeros_like(da)).max(1).values
        rho = torch.tensor(np.nan_to_num(st["rho"], nan=0.0, posinf=float(k)), dtype=torch.float32)[s_idx]
        v1 = float((theta.mean(1) - (W_sib * max_sib_da / k + rho * eps.mean(1))).max())
        v2a = float((theta.max(1).values - (W_non + W_sib)).max())
        v2b = float((W_non * torch.maximum(mu, dbar / k) - eps.max(1).values).max())
        e_d = float(((w * dA).sum(1) - eps.sum(1)).abs().max())
        T, K = 2 * a * theta.max(1).values, 2 * A * eps.max(1).values
        m = torch.tensor(st["m"])[s_idx]
        out = dict(r0=r0, steps=steps, secs=round(time.time() - t0, 1), e_track=e_track, e_sum=e_sum, e_l2=e_l2, e_d=e_d,
                   v1=v1, v2a=v2a, v2b=v2b, switched=float((nsw > 0).float().mean()))
        f = lambda t: float(t.float().mean()) if len(t) else None
        ns = m == 1
        prem1, prem2 = mu > a / A, dbar / k > a / A
        prem = prem1 | prem2
        tm = T >= DLT * a
        out["nosib"] = dict(
            n=int(ns.sum()), W_sib_max=float(W_sib[ns].max()) if ns.any() else None, moved=f(moved[ns]),
            premise=f(prem[ns & moved]), premise_mu=f(prem1[ns & moved]), premise_d=f(prem2[ns & moved]),
            target_moved=f(tm[ns]), n_target_moved=int((ns & tm).sum()),
            premise_given_target_moved=f(prem[ns & tm]),
            conclusion_where_premise=f((K > T)[ns & tm & prem]), conclusion_where_no_premise=f((K > T)[ns & tm & ~prem]),
            corner=f((tm & (K <= DLT * a))[ns]), mu_median_target_moved=float(mu[ns & tm].median()) if (ns & tm).any() else None,
            mu_min_target_moved=float(mu[ns & tm].min()) if (ns & tm).any() else None,
            ratio_min=float((K / T.clamp_min(1e-9))[ns & tm].min()) if (ns & tm).any() else None,
            switched_given_target_moved=f((nsw > 0)[ns & tm]))
        hs = m > 1
        out["sib"] = dict(n=int(hs.sum()), W_sib=f(W_sib[hs]), W_non=f(W_non[hs]), target_moved=f(tm[hs]),
                          corner=f((tm & (K <= DLT * a))[hs]),
                          W_non_in_corner=float(W_non[hs & tm & (K <= DLT * a)].max()) if (hs & tm & (K <= DLT * a)).any() else None,
                          kept_moved=f((K > DLT * a)[hs]))
        rows.append(out)
        say(f"   {s['name']} r0 {r0:.3f}: {steps} steps, {out['secs']:.0f} s")
    return dict(setting=s["name"], k=k, A=A, N=len(L), rows=rows)


def main():
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say(f"Experiment A, test of the proof from tracked weights ({ir.stamp()}). Nearest-pair blending, kappa = {ir.KAPPA}, "
        f"{N_SAMPLES} samples per onset.")
    if not check(say):
        sys.exit("checks failed")
    by = {s["name"]: s for s in rr.settings()}
    res = [run_setting(by[n], say) for n in SETTINGS]
    fm = lambda v, w=6, d=3: f"{'n/a':>{w}s}" if v is None else f"{v:{w}.{d}f}"
    say("\n== 1. Identities, largest over all samples and onsets (each should be zero up to float32 rounding; the three")
    say("      theorem columns are 'left side minus right side', so they should not be positive)")
    say("   list                    tracked weights  weights sum  Lemma 2   sum eps = W_non dbar   means (1)   max theta   max eps")
    for r in res:
        mx = lambda f: max(x[f] for x in r["rows"])
        say(f"   {r['setting']:22s}    {mx('e_track'):.1e}       {mx('e_sum'):.1e}    {mx('e_l2'):.1e}        {mx('e_d'):.1e}          "
            f"{mx('v1'):+.1e}   {mx('v2a'):+.1e}   {mx('v2b'):+.1e}")
    say(f"\n== 2. Corollary 1 on starts with no sibling in the list (target moved = some target split moved {DLT}a or more)")
    say("   list                    r0      n   W_sib   premise holds (any / mu / dbar)  target   of those: premise  kept moved more    corner  smallest     mu     pair")
    say("                                         max    among samples that moved         moved              holds  where it holds /         kept/target  median  changed")
    say("                                                                                                                       where not             ratio  (min)")
    for r in res:
        for x in r["rows"]:
            g = x["nosib"]
            if g["n"] < 30:
                continue
            say(f"   {r['setting']:22s} {x['r0']:6.3f} {g['n']:5d}  {fm(g['W_sib_max'], 5, 3)}   {fm(g['premise'])} / {fm(g['premise_mu'])} / {fm(g['premise_d'])}"
                f"         {fm(g['target_moved'])}             {fm(g['premise_given_target_moved'])}   {fm(g['conclusion_where_premise'])} / {fm(g['conclusion_where_no_premise'])}"
                f"   {fm(g['corner'])}   {fm(g['ratio_min'], 8, 2)}  {fm(g['mu_median_target_moved'])} ({fm(g['mu_min_target_moved'], 5, 3)})  {fm(g['switched_given_target_moved'])}")
    say(f"\n== 3. Starts with a sibling (corner = a target split moved {DLT}a or more and no kept split moved more than {DLT}a)")
    say("   list                    r0      n   W_sib   W_non   target moved   corner   largest W_non in the corner   a kept split moved")
    for r in res:
        for x in r["rows"]:
            g = x["sib"]
            if g["n"] < 30:
                continue
            say(f"   {r['setting']:22s} {x['r0']:6.3f} {g['n']:5d}  {fm(g['W_sib'])}  {fm(g['W_non'])}     {fm(g['target_moved'])}      {fm(g['corner'])}        "
                f"{fm(g['W_non_in_corner'], 8, 4)}                {fm(g['kept_moved'])}")
    with open(os.path.join(sim.OUT, "proof_check.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    ir.atomic_json(dict(n_samples=N_SAMPLES, dlt=DLT, results=res), os.path.join(sim.OUT, "proof_check.json"))


if __name__ == "__main__":
    main()
