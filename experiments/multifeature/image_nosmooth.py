"""Experiment A, the control for the third image run: the same lists, starts, noise and onsets, sampled with the
exact score of the list and NO smoothing.

Why. The report (REPORT_experiment_A.md, Section 4, finding 4) splits the other-class weight of the third run into
what the starting noise does alone and a remainder, using a stand-in: the share of noised starts whose nearest list
image is already of another class (image_noise_baseline.py). This run replaces the stand-in by the thing itself.
Every sample here is paired with a sample of the third run: same start image, same noise draw, same onset.

Sampler: image_run.integrate_track's Heun loop, with the denoiser softmax(-|x - y_n|^2 / 2t) @ Y in place of the
nearest-pair blend. The weights are tracked the same way, so chi0 (the weight on other-class images) is exact.

Stages:
  predict   write out/image3ns_predictions.txt (commit it before --stage all)
  smoke     three cells of one pair at 100 per class -> out/image3ns_smoke_*
  all       the 132 cells of the third run -> out/image3ns_raw/, out/image3ns_runs.json; then the report
  report    out/image3ns_report.txt from the saved cells

Run from the repo root:
  .venv/bin/python experiments/multifeature/image_nosmooth.py --stage smoke
  caffeinate -i .venv/bin/python experiments/multifeature/image_nosmooth.py --stage all --resume
"""
import argparse, json, math, os, sys, time
import numpy as np, torch

D = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, D); os.chdir(os.path.dirname(os.path.dirname(D)))
import image_judge_check as jc
ir = jc.ir
esf = ir.esf

SRC = "image3_"                      # the smoothed run this one is paired with
PAIRS = ("bag_boot", "trouser_dress", "sandal_sneaker", "coat_shirt")
FAR, CLOSE = ("bag_boot", "trouser_dress"), ("sandal_sneaker", "coat_shirt")
B_AT = 0.20
BOOT = 1000

PREDICTIONS = """\
Experiment A, control for the third image run: no smoothing. Predictions, written before the run.

Quantities, per cell (pair, list size, onset), all on the third run's own starts, noise and onsets:
  chi     other-class weight of the smoothed run (saved, out/image3_raw)
  chi0    other-class weight of this run: exact score of the list, no smoothing
  count   share of noised starts whose nearest list image is already of another class (the stand-in used so far)
"At blending 0.20" means at the onset where the smoothed run's blending reaches 0.20, as in the third run.

N1. The stand-in was fair. Over the cells where chi0 or count is at least 0.02, |chi0 - count| is at most 0.02 in
    at least 80% of them.
N2. The gain from a longer list is in the noise part. At blending 0.20, the fall of chi0 from 100 to 1000 per class
    is at least half of the fall of chi, in at least three of the four pairs.
N3. For close classes blending adds a part that a longer list does not remove. For Sandal/Sneaker and Coat/Shirt,
    chi - chi0 at blending 0.20 is positive at all three list sizes, and at 1000 per class it is between 0.5 and 2
    times its value at 100 per class.
N4. At the latest onset blending adds nothing. At 1000 per class, chi0 is at least 0.9 of chi in all four pairs.

If N2 fails, the report's reading (a longer list is safer at equal blending because it reaches that blending at a
lower noise level) is wrong or incomplete. If N1 fails, the table in Section 4 of the report has to be replaced by
this run's numbers whatever the other verdicts are.
"""


# ------------------------------------------------------------------ the sampler
def exact_track(E, x, t):
    Wd = torch.softmax(-E.sqdist(x) / (2 * t), dim=1)
    return Wd @ E.Y, Wd


def integrate_exact(E, x0, r0, rho=ir.RHO, spe=ir.SPE):
    """image_run.integrate_track with the exact score: x = a0 x0 + W @ Y throughout."""
    x = x0.clone()
    W = torch.zeros(len(x0), E.N, dtype=x.dtype)
    a0 = torch.ones(len(x0), dtype=x.dtype)
    sg = ir.sigma_grid(r0, rho, spe)
    for s1, s2 in zip(sg[:-1], sg[1:]):
        s1, s2 = float(s1), float(s2)
        ds = s2 - s1
        D1, Wd1 = exact_track(E, x, s1 * s1)
        k1, Wk1, ak1 = (x - D1) / s1, (W - Wd1) / s1, a0 / s1
        xe, We, ae = x + ds * k1, W + ds * Wk1, a0 + ds * ak1
        D2, Wd2 = exact_track(E, xe, s2 * s2)
        x = x + 0.5 * ds * (k1 + (xe - D2) / s2)
        W = W + 0.5 * ds * (Wk1 + (We - Wd2) / s2)
        a0 = a0 + 0.5 * ds * (ak1 + ae / s2)
    return x, W, a0, len(sg) - 1


def run_cell(S, clf, n, r0, starts, z):
    Y, lab = S["lists"][n]
    E = esf.EmpiricalScore(Y, lab, S["k"])
    s_cls = starts[:, 0]
    s_pos = ir.list_pos(n, s_cls, starts[:, 1], ir.SIZES[0])
    y0 = Y[s_pos]
    x0 = y0 + r0 * z
    rec = {k: [] for k in ("chi0", "beta0", "top", "a0", "err_id")}
    xs, steps = [], 0
    for i in range(0, len(x0), ir.BATCH):
        sl = slice(i, i + ir.BATCH)
        x, W, a0, steps = integrate_exact(E, x0[sl], r0)
        chi, beta = ir.summarize_exact(W, a0, lab, s_pos[sl], s_cls[sl])
        We = W.clone(); We[torch.arange(len(W)), s_pos[sl]] += a0
        rec["chi0"].append(chi); rec["beta0"].append(beta); rec["top"].append(We.argmax(1)); rec["a0"].append(a0)
        rec["err_id"].append((a0[:, None] * x0[sl] + W @ Y - x).abs().max(1).values)
        xs.append(x)
    x = torch.cat(xs)
    sc, st = ir.judge(clf, y0)
    oc, ot = ir.judge(clf, x)
    src, val = ir.invalid_rule(sc, st, oc, ot)
    rec = {k: torch.cat(v).numpy() for k, v in rec.items()}
    rec.update(src=src.numpy(), val=val.numpy(), start_cls=s_cls.numpy(), start_j=starts[:, 1].numpy(),
               top_other=(lab[torch.from_numpy(rec["top"])] != s_cls).numpy())
    return rec, steps


def stage_sample(prefix, cells, say, resume):
    """cells: the smoothed run's cell summaries to repeat (set, size, onset_i, r0)."""
    path, raw = ir.out("runs.json", prefix), ir.out("raw", prefix)
    os.makedirs(raw, exist_ok=True)
    state = dict(config=dict(paired_with=SRC, rho=ir.RHO, spe=ir.SPE, score="exact, no smoothing"), cells={})
    if os.path.exists(path):
        if not resume:
            raise SystemExit(f"{path} exists: pass --resume to continue it, or move it away")
        state = json.load(open(path))
    src_cfg = json.load(open(ir.out("runs.json", SRC)))["config"]
    t_all, S, name0 = time.time(), None, None
    for c in cells:
        name, n, i, r0 = c["set"], c["size"], c["onset_i"], c["r0"]
        key = ir.cell_key(name, n, i)
        if key in state["cells"] and os.path.exists(os.path.join(raw, key + ".npz")):
            continue
        if name != name0:
            S = ir.load_set(name)
            clf, _ = ir.get_judge(name, S, SRC, say)
            starts, z = ir.starts_and_noise(src_cfg["n_starts"], src_cfg["draws"], S["k"], ir.SEED + ir.CLASS_SETS_ORDER(name))
            name0 = name
        t0 = time.time()
        rec, steps = run_cell(S, clf, n, r0, starts, z)
        old = np.load(os.path.join(ir.out("raw", SRC), key + ".npz"))
        if not (np.array_equal(old["start_cls"], rec["start_cls"]) and np.array_equal(old["start_j"], rec["start_j"])):
            raise SystemExit(f"{key}: the starts do not match the smoothed run's")
        ir.atomic_npz(os.path.join(raw, key + ".npz"), **rec)
        m = lambda a: float(np.mean(a))
        state["cells"][key] = dict(set=name, size=n, onset_i=i, r0=r0, steps=steps, secs=round(time.time() - t0, 1),
                                   chi0=m(rec["chi0"]), beta0=m(rec["beta0"]), copy=m(rec["beta0"] < 0.01),
                                   top_other=m(rec["top_other"]), inv=m(rec["src"] | rec["val"]),
                                   err_id_max=float(np.max(rec["err_id"])), chi_smoothed=c["chi"], beta_smoothed=c["beta"])
        ir.atomic_json(state, path)
        s = state["cells"][key]
        say(f"   {key}: r0 {r0:.3f}, no smoothing: chi0 {s['chi0']:.3f}, copies {s['copy']:.3f}, invalid {s['inv']:.3f} | smoothed: "
            f"chi {c['chi']:.3f}, blending {c['beta']:.3f} | {s['secs']:.0f} s (total {time.time() - t_all:.0f} s)")
    return state


# ------------------------------------------------------------------ the report
def per_start(a, draws):
    return np.asarray(a, float).reshape(-1, draws).mean(1)


def load_pair(prefix, name, cells, draws):
    """Per list size: r0 [onsets] and per-start arrays [onsets, starts] of beta, chi (smoothed), chi0, count."""
    S = ir.load_set(name)
    out = {}
    for n in sorted({c["size"] for c in cells if c["set"] == name}):
        cs = sorted((c for c in cells if c["set"] == name and c["size"] == n), key=lambda c: c["onset_i"])
        Y, lab = S["lists"][n]
        A = dict(r0=np.array([c["r0"] for c in cs]), beta=[], chi=[], chi0=[], count=[], inv=[], inv0=[])
        for c in cs:
            key = ir.cell_key(name, n, c["onset_i"])
            old = dict(np.load(os.path.join(ir.out("raw", SRC), key + ".npz")))
            new = dict(np.load(os.path.join(ir.out("raw", prefix), key + ".npz")))
            s_pos = ir.list_pos(n, torch.from_numpy(old["start_cls"]), torch.from_numpy(old["start_j"]), ir.SIZES[0])
            near_other = (lab[torch.from_numpy(old["i1"])] != lab[s_pos]).numpy()
            for k, v in (("beta", old["beta"]), ("chi", old["chi"]), ("chi0", new["chi0"]), ("count", near_other),
                         ("inv", old["src"] | old["val"]), ("inv0", new["src"] | new["val"])):
                A[k].append(per_start(v, draws))
        out[n] = {k: np.array(v) for k, v in A.items()}
    return out


def at_blend(beta, y, level=B_AT):
    top = int(np.argmax(beta))
    for i in range(top):
        if beta[i] <= level <= beta[i + 1]:
            t = (level - beta[i]) / (beta[i + 1] - beta[i])
            return y[i] + t * (y[i + 1] - y[i])
    return float("nan")


def at_level(A, idx=None):
    """chi, chi0, count and the onset at blending B_AT, from per-start arrays (optionally a resample of starts)."""
    f = (lambda a: a.mean(1)) if idx is None else (lambda a: a[:, idx].mean(1))
    beta = f(A["beta"])
    return {k: at_blend(beta, A["r0"] if k == "r0" else f(A[k])) for k in ("r0", "chi", "chi0", "count")}


def boot(A, fn, n_class, seed=0):
    """95% interval of fn(at_level) over starts resampled within each class."""
    rng = np.random.default_rng(seed)
    n = A["beta"].shape[1] // n_class
    v = []
    for _ in range(BOOT):
        idx = np.concatenate([c * n + rng.integers(0, n, n) for c in range(n_class)])
        v.append(fn(at_level(A, idx)))
    v = np.array(v, float)
    ok = np.isfinite(v)
    return (float("nan"), float("nan")) if ok.sum() < BOOT / 2 else tuple(np.percentile(v[ok], [2.5, 97.5]))


def report(prefix, path, say):
    state = json.load(open(ir.out("runs.json", prefix)))
    src = json.load(open(ir.out("runs.json", SRC)))
    draws = src["config"]["draws"]
    cells = list(state["cells"].values())
    names = [p for p in PAIRS if any(c["set"] == p for c in cells)]
    L = []
    w = L.append
    w(f"Experiment A, control for the third image run: exact score, no smoothing. Report written {time.strftime('%Y-%m-%d %H:%M:%S')}.")
    w(f"Paired with {SRC}: same lists, starts, noise and onsets. {len(cells)} cells. Largest identity error {max(c['err_id_max'] for c in cells):.1e}.")
    w(f"Share of no-smoothing outputs that are copies (weight off the largest image below 0.01): {min(c['copy'] for c in cells):.3f} to {max(c['copy'] for c in cells):.3f} over cells.")
    w("chi = other-class weight of the smoothed run; chi0 = of this run; count = noised starts whose nearest list image is")
    w("already of another class; invalid = judged invalid (smoothed / no smoothing).\n")
    P, n1 = {}, []
    for name in names:
        jc.use_run(SRC)
        P[name] = load_pair(prefix, name, cells, draws)
        for n, A in P[name].items():
            w(f"{name}, {n} per class:   onset   blending    chi     chi0    count   chi-chi0   invalid     invalid, no smoothing")
            m = {k: A[k].mean(1) for k in ("beta", "chi", "chi0", "count", "inv", "inv0")}
            for i, r0 in enumerate(A["r0"]):
                w(f"      {r0:6.2f}   {m['beta'][i]:.3f}     {m['chi'][i]:.3f}   {m['chi0'][i]:.3f}   {m['count'][i]:.3f}   {m['chi'][i] - m['chi0'][i]:+.3f}     "
                  f"{m['inv'][i]:.3f}       {m['inv0'][i]:.3f}")
                if max(m["chi0"][i], m["count"][i]) >= 0.02:
                    n1.append(abs(m["chi0"][i] - m["count"][i]))
    w(f"\nAt blending {B_AT:.2f} (95% intervals resample starts within each class, {BOOT} times):")
    w("   pair              per class   onset    chi     chi0    count   chi-chi0 (interval)")
    T = {}
    for name in names:
        k = 2
        for n, A in P[name].items():
            v = at_level(A)
            lo, hi = boot(A, lambda q: q["chi"] - q["chi0"], k)
            T[name, n] = v
            w(f"   {name:16s}  {n:5d}      {v['r0']:5.2f}   {v['chi']:.3f}   {v['chi0']:.3f}   {v['count']:.3f}   {v['chi'] - v['chi0']:+.3f} ({lo:+.3f} to {hi:+.3f})")
    w("\nVerdicts on out/image3ns_predictions.txt:")
    if n1:
        share = float(np.mean(np.array(n1) <= 0.02))
        w(f"   (N1) {'HOLDS' if share >= 0.8 else 'FAILS'}: |chi0 - count| <= 0.02 in {share:.2f} of {len(n1)} cells (median {np.median(n1):.3f}, largest {max(n1):.3f})")
    full = all((name, n) in T for name in PAIRS for n in ir.SIZES)
    if full:
        fr = {name: (T[name, 100]["chi0"] - T[name, 1000]["chi0"]) / (T[name, 100]["chi"] - T[name, 1000]["chi"]) for name in PAIRS}
        ok = sum(v >= 0.5 for v in fr.values())
        w(f"   (N2) {'HOLDS' if ok >= 3 else 'FAILS'}: share of the fall of chi from 100 to 1000 per class that is a fall of chi0: "
          + ", ".join(f"{k} {v:.2f}" for k, v in fr.items()))
        d = {name: [T[name, n]["chi"] - T[name, n]["chi0"] for n in ir.SIZES] for name in CLOSE}
        ok = all(min(v) > 0 and 0.5 <= v[1] / v[0] <= 2 for v in d.values())
        w(f"   (N3) {'HOLDS' if ok else 'FAILS'}: chi - chi0 at 100, 1000, 3000 per class: "
          + "; ".join(f"{k} " + ", ".join(f"{x:+.3f}" for x in v) for k, v in d.items()))
        last = {name: P[name][1000]["chi0"][-1].mean() / P[name][1000]["chi"][-1].mean() for name in PAIRS}
        w(f"   (N4) {'HOLDS' if min(last.values()) >= 0.9 else 'FAILS'}: chi0 / chi at the latest onset, 1000 per class: "
          + ", ".join(f"{k} {v:.2f}" for k, v in last.items()))
    else:
        w("   (N2 to N4) not evaluated: not every pair and list size is present.")
    open(path, "w").write("\n".join(L) + "\n")
    say(f"   report written to {path}")
    for line in L[-6:]:
        say(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="smoke", choices=("predict", "smoke", "all", "report"))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    say = lambda s: print(s, flush=True)
    jc.use_run(SRC)
    pred = ir.out("predictions.txt", "image3ns_")
    if args.stage == "predict":
        open(pred, "w").write(PREDICTIONS)
        say(f"   predictions written to {pred}; commit it before launching --stage all")
        return
    src = json.load(open(ir.out("runs.json", SRC)))
    order = {p: i for i, p in enumerate(PAIRS)}
    cells = sorted(src["cells"].values(), key=lambda c: (order[c["set"]], c["size"], c["onset_i"]))
    if args.stage == "smoke":
        prefix = "image3ns_smoke_"
        sub = [c for c in cells if c["set"] == "sandal_sneaker" and c["size"] == 100 and c["onset_i"] in (0, 5, 10)]
        stage_sample(prefix, sub, say, resume=True)
        report(prefix, ir.out("report.txt", prefix), say)
        return
    prefix = "image3ns_"
    if args.stage == "all":
        if not os.path.exists(pred):
            sys.exit(f"{pred} is missing: run --stage predict and commit it first")
        stage_sample(prefix, cells, say, args.resume)
    report(prefix, ir.out("report.txt", prefix), say)


if __name__ == "__main__":
    main()
