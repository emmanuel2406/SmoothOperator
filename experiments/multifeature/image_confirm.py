"""Experiment A, the image confirmation run. The first image run (image_run.py, out/image_report.txt) failed two of
its four predictions for reasons found afterwards (REFRAME_3_alignment.md, Section 10): its blend curves used the
nearest other-class image, which is a look-alike, and its test took a median over cells in which nothing happens.
The readings that replaced them were chosen after the results. This run tests those readings on class pairs the first
run never used, with the predictor and every pass mark fixed in out/image2_predictions.txt before any result exists.

Class pairs: Sandal/Dress, T-shirt/Dress, T-shirt/Shirt (the four FashionMNIST classes the first run left out). Lists,
judge, sampler, onsets and sample counts are image_run.py's, called unchanged, with another seed.

The predictor. For each sample, before the sampler runs: take the two list images nearest the noised start; the
sampler's blend of that pair, held fixed, puts a known weight on each (image_run.predict_t). chi_hat is the weight
that falls on an image of another class than the start. The predicted invalid share of a cell is the mean of chi_hat
over its samples. Nothing is fitted and no blend curve is used.

Stages:
  check      image_run's checks and this file's (verdict logic on hand-built cells)
  smoke      one class pair OF THE FIRST RUN, tiny, end to end -> out/image2_smoke_*   (no confirmation pair is touched)
  calibrate  this file's report applied to the first run's saved cells -> out/image2_calibration.txt
             (shows what the pass marks were set from; the first run is not evidence for them)
  all        predictions, blends, sampler (checkpoint after every cell), report -> out/image2_*
  report     the report again from the saved cells

  uv run --no-project --with torch --with numpy --with scipy python experiments/multifeature/image_confirm.py --stage check
  caffeinate -i uv run --no-project --with torch --with numpy --with scipy python experiments/multifeature/image_confirm.py --stage all --resume
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

import image_run as ir

RUN1_SETS = dict(ir.CLASS_SETS)
CONFIRM_SETS = {"sandal_dress": ("Sandal", "Dress"), "tshirt_dress": ("T-shirt/top", "Dress"),
                "tshirt_shirt": ("T-shirt/top", "Shirt")}
CONFIRM_SEED = ir.SEED + 1
W = (0.25, 0.5, 0.75, 1.0)
ACTIVE, MIN_ACTIVE = 0.02, 15        # a cell is active when its invalid share is at least ACTIVE
C2_MEDIAN = 0.05
C3_NEAR, C3_SHARE, C3_MAX = 0.03, 0.9, 0.06
C4_SLACK = 0.02
LAST = (ir.N_ONSETS - 2, ir.N_ONSETS - 1)

PREDICTIONS = f"""\
PREDICTIONS for the image confirmation run (fixed before any result of this run existed; pass marks set from the
first run, out/image2_calibration.txt; class pairs Sandal/Dress, T-shirt/Dress, T-shirt/Shirt, none used before)
 (C1) Blends. At 1000 per class, a half blend of an image with a RANDOM other-class image is invalid in at least 0.5
      of cases, and at least twice as often as a half blend with its nearest same-class image, in every class pair.
      Against: under 0.5, or under twice the same-class share, in any pair.
 (C2) The predictor. Predicted invalid share of a cell = mean over its samples of chi_hat, the weight on other-class
      images of the nearest pair at the noised start, held fixed. No fitted number. Over the active cells (invalid
      share at least {ACTIVE}) its median absolute error is at most {C2_MEDIAN} and below that of each baseline on the same
      cells. Baselines, both fitted on this run's own cells: the share of onset pairs that contain another class
      times a fitted scale; the onset alone through a fitted monotone curve.
      Against: median error above {C2_MEDIAN}, or not below either baseline's. Undecided under {MIN_ACTIVE} active cells.
 (C3) Class changes are the other-class weight. Over all cells, the share of outputs whose judged class changed is
      within {C3_NEAR} of mean chi_hat in at least {C3_SHARE} of the cells, and within {C3_MAX} in every cell.
      Against: either fails.
 (C4) More examples do not make blending safer. At each of the last two onsets and in every class pair, the invalid
      share at 3000 per class is not more than {C4_SLACK} below the invalid share at 100 per class.
      Against: lower by more than {C4_SLACK} in any pair at either onset.
 (C5) Closeness of the classes orders the pairs. Closeness = median distance to the nearest other-class image over
      median distance to the nearest same-class image, at 1000 per class. At each of the last two onsets (1000 per
      class) the pair with the smaller ratio has the larger invalid share, for all three pairs.
      Against: the order is broken at either onset.
"""


# ------------------------------------------------------------------ blends
def blend_set(name, judge_prefix, say, n=1000, n_per=ir.N_BLEND, seed=0):
    """Invalid share of blends with the nearest same-class, the nearest other-class and a random other-class image."""
    S = ir.load_set(name)
    clf, acc = ir.get_judge(name, S, judge_prefix, say)
    Y, lab = S["lists"][n]
    rows = ir.blend_rows(S, n, n_per)
    i_same, i_near = ir.nearest_split(Y, lab, rows)
    g = torch.Generator().manual_seed(seed)
    i_rand = torch.empty(len(rows), dtype=torch.long)
    for c in range(S["k"]):
        m = lab[rows] == c
        pool = torch.nonzero(lab != c).flatten()
        i_rand[m] = pool[torch.randint(len(pool), (int(m.sum()),), generator=g)]
    jc, jt = ir.judge(clf, Y)
    y = Y[rows]
    res = dict(judge_acc=acc, n=n, starts=len(rows),
               d_same=float((Y[i_same] - y).norm(dim=1).median()), d_other=float((Y[i_near] - y).norm(dim=1).median()),
               judge_right_list=float((jc == lab).float().mean()), judge_right_near=float((jc[i_near] == lab[i_near]).float().mean()),
               top5_share=float(torch.unique(i_near, return_counts=True)[1].sort(descending=True).values[:5].sum() / len(rows)))
    for kind, idx in (("same", i_same), ("near", i_near), ("rand", i_rand)):
        cur = {}
        for w in W:
            oc, ot = ir.judge(clf, ir.blend(y, Y[idx], w))
            s, v = ir.invalid_rule(jc[rows], jt[rows], oc, ot)
            cur[str(w)] = float((s | v).float().mean())
        res[kind] = cur
    return res


def stage_blend(sets, prefix, judge_prefix, say, resume, **kw):
    path = ir.out("blend.json", prefix)
    done = {}
    if os.path.exists(path):
        if not resume:
            raise SystemExit(f"{path} exists: pass --resume to continue it, or move it away")
        done = json.load(open(path))
    for name in sets:
        if name in done:
            continue
        t0 = time.time()
        done[name] = blend_set(name, judge_prefix, say, **kw)
        ir.atomic_json(done, path)
        b = done[name]
        say(f"   blends {name}: half blend invalid, same {b['same']['0.5']:.3f}, nearest other {b['near']['0.5']:.3f}, "
            f"random other {b['rand']['0.5']:.3f} ({time.time() - t0:.0f} s)")
    return done


# ------------------------------------------------------------------ verdicts
def verdicts(cells, blends):
    """The five predictions on a list of cell summaries and the blend results. Each value: (holds, text); holds is
    True, False or None (undecided)."""
    V = {}
    inv, src, chat = (np.array([c[f] for c in cells]) for f in ("inv", "src", "chi_hat"))
    r0, cross = (np.array([c[f] for c in cells]) for f in ("r0", "cross_hat"))
    # C1
    bad, parts = [], []
    for name, b in blends.items():
        rnd, same = b["rand"]["0.5"], b["same"]["0.5"]
        parts.append(f"{name}: random other {rnd:.3f}, same {same:.3f}")
        if rnd < 0.5 or rnd < 2 * same:
            bad.append(name)
    V["C1"] = ((not bad) if blends else None, "; ".join(parts) + (f"; fails in {', '.join(bad)}" if bad else ""))
    # C2
    err = {"predictor (mean chi_hat, nothing fitted)": np.abs(chat - inv)}
    if len(cells) >= 2:
        err["crossing share x fitted scale"] = np.abs(np.asarray(ir.scale_fit(cross, inv)[1]) - inv)
        err["onset alone, fitted monotone curve"] = np.abs(np.asarray(ir.isotonic(r0, inv)) - inv)
    act = inv >= ACTIVE
    med = {k: (float(np.median(e[act])) if act.any() else float("nan")) for k, e in err.items()}
    names = list(err)
    if act.sum() < MIN_ACTIVE or len(names) < 3:
        ok = None
    else:
        ok = bool(med[names[0]] <= C2_MEDIAN and all(med[names[0]] < med[k] for k in names[1:]))
    V["C2"] = (ok, f"{int(act.sum())} active cells; median error " + ", ".join(f"{k} {med[k]:.4f}" for k in names))
    # C3
    d = np.abs(src - chat)
    V["C3"] = (bool((d <= C3_NEAR).mean() >= C3_SHARE and d.max() <= C3_MAX),
               f"within {C3_NEAR} in {(d <= C3_NEAR).mean():.3f} of {len(d)} cells; largest {d.max():.4f}")
    # C4
    at = {(c["set"], c["size"], c["onset_i"]): c["inv"] for c in cells}
    sets = list(dict.fromkeys(c["set"] for c in cells))
    lo, hi = min(ir.SIZES), max(ir.SIZES)
    diffs = [(s, i, at[(s, hi, i)] - at[(s, lo, i)]) for s in sets for i in LAST if (s, hi, i) in at and (s, lo, i) in at]
    V["C4"] = ((min(x[2] for x in diffs) >= -C4_SLACK) if diffs else None,
               "invalid at 3000 minus at 100 per class: " + ", ".join(f"{s} onset {i}: {x:+.3f}" for s, i, x in diffs))
    # C5
    ratio = {s: blends[s]["d_other"] / blends[s]["d_same"] for s in sets if s in blends}
    order = sorted(ratio, key=lambda s: -ratio[s])
    seqs = {i: [at.get((s, 1000, i)) for s in order] for i in LAST}
    if len(order) < 3 or any(v is None for q in seqs.values() for v in q):
        ok = None
    else:
        ok = all(q[j] < q[j + 1] for q in seqs.values() for j in range(len(q) - 1))
    V["C5"] = (ok, "pairs from far to close: " + ", ".join(f"{s} (ratio {ratio[s]:.2f})" for s in order) + "; invalid share "
               + "; ".join(f"onset {i}: " + ", ".join("n/a" if v is None else f"{v:.3f}" for v in q) for i, q in seqs.items()))
    return V, err


def report(cells, blends, sets_info, path, head, say):
    lines = [head, ""]
    out = lambda s="": lines.append(s)
    out("== Blends at 1000 per class (or the list given): invalid share by partner and partner weight")
    for name, b in blends.items():
        out(f"   {name}: judge held-out accuracy {b['judge_acc']:.4f}; median distance to nearest same-class {b['d_same']:.2f}, "
            f"other-class {b['d_other']:.2f} (ratio {b['d_other'] / b['d_same']:.2f})")
        for kind, lab in (("same", "nearest same-class"), ("near", "nearest other-class"), ("rand", "random other-class")):
            out(f"      {lab:20s} " + "  ".join(f"{w}: {b[kind][str(w)]:.3f}" for w in W))
        out(f"      nearest other-class partners: 5 images serve {b['top5_share']:.2f} of the starts; the judge puts "
            f"{b['judge_right_near']:.3f} of them in their labelled class ({b['judge_right_list']:.3f} over the list)")
    out("\n== Cells (h = median nearest-neighbour half-distance of the 1000-per-class list)")
    out("   set            n/class  r0/h    r0   invalid   src    val   chi_hat   chi    beta  |chi_hat - invalid|")
    for c in cells:
        h = sets_info[c["set"]]["h_med"]
        out(f"   {c['set']:14s} {c['size']:5d}  {c['r0'] / h:.3f} {c['r0']:6.3f}  {c['inv']:.3f}  {c['src']:.3f}  {c['val']:.3f}   "
            f"{c['chi_hat']:.3f}  {c['chi']:.3f}  {c['beta']:.3f}   {abs(c['chi_hat'] - c['inv']):.3f}")
    V, err = verdicts(cells, blends)
    word = {True: "HOLDS", False: "FAILS", None: "UNDECIDED"}
    out("\n== The predictions")
    for k, (ok, text) in V.items():
        out(f"   ({k}) {word[ok]}: {text}")
    inv = np.array([c["inv"] for c in cells])
    out("\n== Absolute error of the predicted invalid share, all cells / active cells")
    for k, e in err.items():
        a = e[inv >= ACTIVE]
        out(f"   {k:42s} median {np.median(e):.4f}, largest {e.max():.4f}  /  "
            + (f"median {np.median(a):.4f}, mean {a.mean():.4f}, largest {a.max():.4f}" if len(a) else "none"))
    text = "\n".join(lines) + "\n"
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)
    for s in lines[-(len(V) + len(err) + 4):]:
        say(s)
    return {k: dict(holds=ok, text=t) for k, (ok, t) in V.items()}


def load_cells(prefix, order):
    st = json.load(open(ir.out("runs.json", prefix)))
    cells = sorted(st["cells"].values(), key=lambda c: (order.index(c["set"]), c["size"], c["onset_i"]))
    return cells, st["sets"]


# ------------------------------------------------------------------ checks
def check(say):
    ok = True

    def expect(name, got, want):
        nonlocal ok
        good = got == want
        ok &= good
        say(f"   {'ok  ' if good else 'FAIL'} {name}: got {got}, want {want}")

    say("== check: the verdict logic on hand-built cells")
    def cells(invs, shift=0.0, src_off=0.0):
        out = []
        for s, base in (("a", 0.0), ("b", 0.1), ("c", 0.2)):
            for n in ir.SIZES:
                for i in range(ir.N_ONSETS):
                    v = invs(s, n, i, base)
                    out.append(dict(set=s, size=n, onset_i=i, r0=0.1 * 2 ** i, inv=v, src=max(v - src_off, 0.0),
                                    chi_hat=max(v - shift, 0.0), cross_hat=0.5 * v + 0.01 * ((i * 7 + n) % 5)))
        return out
    blends = {s: dict(d_same=1.0, d_other=d, rand={"0.5": 0.6}, same={"0.5": 0.1})
              for s, d in (("a", 3.0), ("b", 2.0), ("c", 1.2))}
    f = lambda s, n, i, base: (base + 0.05) * i / 7 + 0.004 * (n == 3000) + 0.01 * ((i * 3) % 4)
    V, _ = verdicts(cells(f, shift=0.004), blends)
    expect("a well-behaved run: every prediction holds", [V[k][0] for k in ("C1", "C2", "C3", "C4", "C5")], [True] * 5)
    V, _ = verdicts(cells(f, shift=0.004), {**blends, "b": dict(blends["b"], rand={"0.5": 0.45})})
    expect("a random half blend under 0.5 fails C1 only", [V[k][0] for k in ("C1", "C2", "C3", "C4", "C5")], [False, True, True, True, True])
    V, _ = verdicts(cells(f, shift=0.004), {**blends, "b": dict(blends["b"], same={"0.5": 0.35})})
    expect("under twice the same-class share fails C1", V["C1"][0], False)
    V, _ = verdicts(cells(f, shift=0.2), blends)
    expect("a predictor 0.2 too low fails C2 and C3", [V["C2"][0], V["C3"][0]], [False, False])
    V, _ = verdicts(cells(f, shift=0.004)[:10], blends)
    expect("under 15 active cells: C2 undecided", V["C2"][0], None)
    g = lambda s, n, i, base: f(s, n, i, base) - 0.05 * (n == 3000 and i == 7 and s == "b")
    expect("3000 per class 0.05 safer at the last onset fails C4", verdicts(cells(g, shift=0.004), blends)[0]["C4"][0], False)
    V, _ = verdicts(cells(f, shift=0.004), {**blends, "c": dict(blends["c"], d_other=2.5)})
    expect("closeness order broken fails C5 only", [V[k][0] for k in ("C1", "C4", "C5")], [True, True, False])
    V, _ = verdicts([c for c in cells(f, shift=0.004) if c["set"] == "a" and c["size"] == 100], {"a": blends["a"]})
    expect("one pair, one size: C4 and C5 undecided", [V["C4"][0], V["C5"][0]], [None, None])
    return ok


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="check", choices=("check", "smoke", "calibrate", "all", "report"))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()
    os.makedirs(ir.OUT, exist_ok=True)
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say(f"Experiment A, image confirmation run, stage {args.stage} ({ir.stamp()}, {torch.get_num_threads()} threads)")
    t0 = time.time()
    if not (ir.check(say) and check(say)):
        sys.exit("checks failed: nothing run")
    say(f"   checks passed, {time.time() - t0:.0f} s")
    if args.stage == "check":
        return
    if args.stage == "calibrate":                           # the first run's cells through this file's report
        prefix = "image2_calib_"
        if os.path.exists(ir.out("blend.json", prefix)):
            os.remove(ir.out("blend.json", prefix))
        blends = stage_blend(list(RUN1_SETS), prefix, "image_", say, False)
        cells, info = load_cells("image_", list(RUN1_SETS))
        report(cells, blends, info, ir.out("calibration.txt", "image2_"),
               f"Calibration: image_confirm.py's report on the FIRST image run's cells ({ir.stamp()}). The pass marks of "
               "out/image2_predictions.txt were set from this; it is not evidence for them.", say)
        return
    if args.stage == "smoke":                               # a first-run pair, so no confirmation pair is touched
        prefix = "image2_smoke_"
        for f in ("blend.json", "runs.json"):
            if os.path.exists(ir.out(f, prefix)):
                os.remove(ir.out(f, prefix))
        sets = ["sneaker_boot"]
        blends = stage_blend(sets, prefix, prefix, say, False, n=100, n_per=100)
        ir.stage_sample(sets, prefix, say, False, sizes=(ir.SIZES[0],), onset_idx=(5, 7), n_starts=12, draws=2)
        cells, info = load_cells(prefix, sets)
        report(cells, blends, info, ir.out("report.txt", prefix), f"Smoke test of image_confirm.py ({ir.stamp()}).", say)
        return
    pred_path = ir.out("predictions.txt", "image2_")
    if not os.path.exists(pred_path):
        if os.path.exists(ir.out("runs.json", "image2_")) or os.path.exists(ir.out("blend.json", "image2_")):
            sys.exit(f"results exist without {pred_path}: the predictions must be written first")
        with open(pred_path, "w") as f:
            f.write(f"Written {ir.stamp()}, before any result of the confirmation run existed.\n\n{PREDICTIONS}")
        say(f"   predictions written to {pred_path}")
    ir.CLASS_SETS, ir.SEED = dict(CONFIRM_SETS), CONFIRM_SEED       # image_run reads both at call time
    sets, prefix = list(CONFIRM_SETS), "image2_"
    if args.stage == "all":
        stage_blend(sets, prefix, prefix, say, args.resume, seed=CONFIRM_SEED)
        ir.stage_sample(sets, prefix, say, args.resume)
    blends = json.load(open(ir.out("blend.json", prefix)))
    cells, info = load_cells(prefix, sets)
    head = (f"Experiment A, image confirmation run. Report written {ir.stamp()}.\n\n" + open(pred_path).read())
    V = report(cells, blends, info, ir.out("report.txt", prefix), head, say)
    ir.atomic_json(dict(verdicts=V, cells={c["key"] if "key" in c else ir.cell_key(c["set"], c["size"], c["onset_i"]): c for c in cells},
                        sets=info, blends=blends), ir.out("summary.json", prefix))
    with open(ir.out(f"log_{args.stage}.txt", prefix), "a") as f:
        f.write("\n".join(lines) + "\n")
    say(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
