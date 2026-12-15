"""Two-scale (Lemma 1) particle GIF: pure Gaussian noise flowing to one of four points, smoothed vs. unsmoothed.

Data  D = {-A-a, -A+a, A-a, A+a}: two coarse groups 2A apart, each a fine pair 2a apart (point masses).
Sampler  EDM / VE probability-flow ODE (FuzeViz.sample_ode_cb, Heun), x_T ~ N(0, sigma_max^2), same seeds for
every configuration.

  baseline  the exact denoiser D_t(x) = E[x0 | x_t = x] (softmax-weighted mean of the four points): every particle
            lands on one of the four points.
  box       (default) the box smoother of theory/Lemma1.pdf and the team theory report (not Chen's S-PL, which keeps a
            core of width kappa around each point): for sigma <= onset, D is replaced by its
            average over the box [x - w, x + w] with half-width w = Delta - kappa sigma (Delta = a, the fine half-gap;
            if w <= 0 D is left unchanged). The average of D over the box has the closed form
            x + sigma^2 (log p(x + w) - log p(x - w)) / (2 w), which is what is evaluated. Lemma 1: kappa = 1/24,
            onset in [5a, 6a].
  spl       Chen's S-PL on the two within-pair gaps (rerun/plan_toy.py "spl_aware", the rule behind Davin's T1 closed
            form): for sigma <= onset and kappa sigma < a, a particle inside its pair (|x - C A| < a, C = sign x) gets
            D = C A + a clip((x - C A) / (a - kappa sigma), -1, 1) (a copy core of width kappa sigma at each point, a
            linear ramp between); the exact D everywhere else.
  gaincap   experiments/fmnist/gaincap.py (the data-free gain cap: same knobs kappa, onset = sqrt(t0)), which only
            calls D and its Jacobian.

Each configuration is recorded with FuzeViz.TrajectoryRecorder and drawn with FuzeViz.compare: one lane per
configuration, colour = kappa on a heat scale, marker shape = onset, grey = unsmoothed baseline. The note at the end
of each lane is the fraction of samples that end inside their fine bridge, |x - C A| < 0.95 a (C = the coarse group),
measured on --n_stats particles.

    .venv/bin/python experiments/lemma1_twoscale_gif.py                       # A/a = 10, box smoother
    .venv/bin/python experiments/lemma1_twoscale_gif.py --A 30                # the lemma's A >= 30a
    .venv/bin/python experiments/lemma1_twoscale_gif.py --smoother gaincap    # the learned-cap analogue

Writes to --out (default experiments/lemma1/twoscale_<smoother>_A<A>): traj_*.pt (small: 1-D), ref.pt, stats.json,
twoscale.gif, twoscale_final.png. Re-render without resampling:
    python -m FuzeViz.compare --traj <out>/traj_k*.pt --baseline <out>/traj_base.pt --ref <out>/ref.pt \\
        --color_by kappa --marker_by onset --active_by onset --marker_unit a --sigma_stop 0.03 --zoom 8.4,11.6 --out <out>
"""

import argparse
import json
import math
import os
import sys
from fractions import Fraction

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import FuzeViz as F  # noqa: E402

torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)


def four_points(A, a):
    mu = torch.tensor([-A - a, -A + a, A - a, A + a])

    def logp(x, t):  # log p_t up to a constant, x [B, 1]
        return torch.logsumexp(-(x - mu) ** 2 / (2 * t), -1, keepdim=True)

    def D(x, t):
        return (torch.softmax(-(x - mu) ** 2 / (2 * t), -1) * mu).sum(-1, keepdim=True)

    return mu, D, logp


def box_smoother(D, logp, delta, kappa, onset):
    def Dt(x, t):
        s = math.sqrt(t)
        w = delta - kappa * s
        if s > onset or w <= 0:
            return D(x, t)
        return x + t * (logp(x + w, t) - logp(x - w, t)) / (2 * w)
    return Dt


def spl_smoother(D, A, a, kappa, onset):
    def Dt(x, t):
        s = math.sqrt(t)
        h = a - kappa * s
        if s > onset or h <= 0:
            return D(x, t)
        m = torch.sign(x) * A
        z = x - m
        return torch.where(z.abs() < a, m + a * (z / h).clamp(-1, 1), D(x, t))
    return Dt


def smoother(kind, D, logp, a, kappa, onset, A=None):
    if kappa is None:
        return D
    if kind == "box":
        return box_smoother(D, logp, a, kappa, onset)
    if kind == "spl":
        return spl_smoother(D, A, a, kappa, onset)
    sys.path.insert(0, os.path.join(ROOT, "experiments", "fmnist"))
    from gaincap import GainCap
    return GainCap(D, t0=onset ** 2, kappa=kappa)


def sample(f, x0, sig, record):
    if not record:
        return F.sample_ode_cb(f, len(x0), sigmas=sig, x_init=x0.clone())[0], None
    rec = F.TrajectoryRecorder(keys=("latents", "denoised"), dtype=torch.float32)
    x, _ = F.sample_ode_cb(f, len(x0), sigmas=sig, x_init=x0.clone(), callback=rec)
    st = rec.state()
    return x, {"latents": st["latents"], "denoised": st["denoised"], "sigmas": sig}


def kappa_label(k):
    fr = Fraction(k).limit_denominator(64)
    return f"{fr.numerator}/{fr.denominator}" if fr.denominator > 1 and abs(float(fr) - k) < 1e-9 else f"{k:g}"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--A", type=float, default=10.0, help="coarse half-separation, in units of a")
    p.add_argument("--a", type=float, default=1.0, help="fine half-gap")
    p.add_argument("--sigma_max", type=float, default=3.0, help="initial noise std, in units of A (x_T ~ N(0, s^2))")
    p.add_argument("--sigma_min", type=float, default=1e-3, help="final noise level, in units of a")
    p.add_argument("--steps", type=int, default=240, help="Heun steps (EDM schedule)")
    p.add_argument("--kappas", default="1/24,0.25,0.5,1")
    p.add_argument("--onsets", default="0.25,0.5,5", help="onset sigma, in units of a")
    p.add_argument("--smoother", choices=["box", "spl", "gaincap"], default="box")
    p.add_argument("--n", type=int, default=40, help="particles drawn per lane")
    p.add_argument("--n_stats", type=int, default=4000, help="particles for the per-lane bridge fraction")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--zoom", default="auto", help="'auto' = right group [A - 1.6a, A + 1.6a]; '' = no zoom panel")
    p.add_argument("--n_frames", type=int, default=110)
    p.add_argument("--sigma_stop", type=float, default=0.03, help="GIF timeline ends here (units of a), then the samples")
    p.add_argument("--fps", type=int, default=14)
    p.add_argument("--gif_dpi", type=int, default=80)
    p.add_argument("--no_anim", action="store_true")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    a, A = args.a, args.A * args.a
    smax = args.sigma_max * A
    out = args.out or os.path.join(ROOT, "experiments", "lemma1", f"twoscale_{args.smoother}_A{args.A:g}")
    os.makedirs(out, exist_ok=True)
    kappas = [float(Fraction(k)) for k in args.kappas.split(",")]
    onsets = [float(o) * a for o in args.onsets.split(",")]
    mu, D, logp = four_points(A, a)
    sig = F.edm_sigmas(args.steps, sigma_min=args.sigma_min * a, sigma_max=smax)
    g = torch.Generator().manual_seed(args.seed)
    x_show = torch.randn(args.n, 1, generator=g) * smax
    x_stat = torch.randn(args.n_stats, 1, generator=g) * smax

    def bridge(x, x_ref):
        C = torch.sign(x_ref[:, 0])                                      # coarse group (sign is kept by the flow)
        return float(((x[:, 0] - C * A).abs() < 0.95 * a).double().mean())

    base_stat = sample(D, x_stat, sig, False)[0]
    stats = {"A_over_a": args.A, "a": a, "sigma_max": smax, "steps": args.steps, "smoother": args.smoother,
             "n_stats": args.n_stats, "configs": []}
    _, tb = sample(D, x_show, sig, True)
    I0 = bridge(base_stat, base_stat)
    tb["meta"] = {"label": "unsmoothed  (exact D)", "note": f"bridge {I0:.0%}"}
    F.storage.save(tb, os.path.join(out, "traj_base.pt"), local=True)
    stats["baseline_bridge"] = I0
    print(f"[twoscale] baseline: bridge {I0:.3f}", flush=True)
    trajs = []
    for on in onsets:
        for k in kappas:
            f = smoother(args.smoother, D, logp, a, k, on, A)
            xs = sample(f, x_stat, sig, False)[0]
            I = bridge(xs, base_stat)
            f = smoother(args.smoother, D, logp, a, k, on, A)                 # fresh state (gain cap is stateful)
            _, tr = sample(f, x_show, sig, True)
            tr["meta"] = {"kappa": k, "onset": on,                     # sigma units (= a units for a = 1)
                          "label": f"onset {on / a:g}a  ·  κ = {kappa_label(k)}", "note": f"bridge {I:.0%}"}
            F.storage.save(tr, os.path.join(out, f"traj_k{k:.4g}_r{on / a:g}.pt"), local=True)
            trajs.append(tr)
            stats["configs"].append({"kappa": k, "onset_over_a": on / a, "bridge": I})
            print(f"[twoscale] onset {on / a:g}a kappa {k:.4g}: bridge {I:.3f}", flush=True)
    torch.save({"x": mu[:, None].float(), "y": torch.tensor([0, 0, 1, 1]), "classes": ["group -A", "group +A"]},
               os.path.join(out, "ref.pt"))
    with open(os.path.join(out, "stats.json"), "w") as fh:
        json.dump(stats, fh, indent=1)

    zoom = (A - 1.6 * a, A + 1.6 * a) if args.zoom == "auto" else (tuple(map(float, args.zoom.split(","))) if args.zoom else None)
    name = {"box": "box smoother (score averaged over [x − w, x + w]), w = a − κσ", "spl": "Chen's S-PL (copy core κσ at each point, linear ramp between), within-pair gaps",
            "gaincap": "gain cap (data-free)"}[args.smoother]
    title = (f"Two-scale data D = {{±A ± a}}, A/a = {args.A:g}:  {args.n} pure-noise particles, x_T ~ N(0, ({smax:g})²), "
             f"same seeds in every lane\n{name}, switched on at σ = onset;  colour = κ,  shape = onset,  "
             f"grey = unsmoothed;  dashed lines = the four data points")
    F.compare(trajs, out, baseline=tb, color_by="kappa", marker_by="onset", active_by="onset", ref_x=mu[:, None],
              zoom=zoom, n_show=args.n, n_frames=args.n_frames, fps=args.fps, gif_dpi=args.gif_dpi, title=title,
              name="twoscale", anim=not args.no_anim, marker_unit="a" if a == 1 else "",
              sigma_stop=args.sigma_stop * a)


if __name__ == "__main__":
    main()
