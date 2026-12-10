"""From saved files only: how often the noised start's nearest list image is already of another class,
beside the tracked other-class weight chi of the smoothed run. No sampler.

Without smoothing an output is a copy of a list image, nearly always the one nearest the noised start
(image_nosmooth.py --stage smoke checks this on three cells). So the count here is what the starting noise does
alone, and chi minus the count is what the blending leaves on top.

Part 1: per onset, every pair and list size of the third image run.
Part 2: both quantities at blending 0.20 (linear in blending between the two onsets that bracket it, on the rising
part of the blending curve), per list size, with 95% intervals.
Part 3: from 100 to 1000 per class at blending 0.20: how much of the fall of chi is a fall of the count, and whether
the remainder changes, with 95% intervals.

Intervals: the 200 start images of a pair (100 per class, the same images at every list size) are resampled within
each class, 2000 times; each start carries its 8 noise draws. Samples are paired: the count and chi of a sample come
from the same start and the same noise."""
import os, sys
import numpy as np, torch
D = "/Users/cdwan/SmoothOperator/experiments/multifeature"
sys.path.insert(0, D); os.chdir("/Users/cdwan/SmoothOperator")
import image_judge_check as jc
ir = jc.ir
B, BOOT, PREFIX = 0.20, 2000, "image3_"
PAIRS = ("bag_boot", "trouser_dress", "sandal_sneaker", "coat_shirt")      # the four pairs of the third run


def at_blend(beta, y):
    """y at blending B, on the rising part of the blending curve; nan if B is not reached."""
    top = int(np.argmax(beta))
    for i in range(top):
        if beta[i] <= B <= beta[i + 1]:
            t = (B - beta[i]) / (beta[i + 1] - beta[i])
            return y[i] + t * (y[i + 1] - y[i])
    return float("nan")


def level(A, idx=None):
    """onset, chi, count and remainder at blending B from per-start arrays [onsets, starts]."""
    f = (lambda a: a.mean(1)) if idx is None else (lambda a: a[:, idx].mean(1))
    beta = f(A["beta"])
    v = dict(r0=at_blend(beta, A["r0"]), chi=at_blend(beta, f(A["chi"])), count=at_blend(beta, f(A["count"])))
    v["rem"] = v["chi"] - v["count"]
    return v


def interval(v):
    v = np.asarray(v, float); ok = np.isfinite(v)
    return (float("nan"), float("nan")) if ok.sum() < len(v) / 2 else tuple(np.percentile(v[ok], [2.5, 97.5]))


jc.use_run(PREFIX)
draws = jc.cells_of(PREFIX, PAIRS[0])[0]["config"]["draws"]
per_start = lambda a: np.asarray(a, float).reshape(-1, draws).mean(1)
data = {}
for name in PAIRS:
    S = ir.load_set(name)
    runs, cs = jc.cells_of(PREFIX, name)
    for n in sorted({c["size"] for c in cs}):
        print(f"{name} ({PREFIX}), {n} per class:  onset   blending   chi (smoothed run)   nearest list image at the onset is other-class   both of the nearest two")
        A = dict(r0=[], beta=[], chi=[], count=[])
        for c in sorted((c for c in cs if c["size"] == n), key=lambda c: c["onset_i"]):
            rec = dict(np.load(os.path.join(ir.out("raw", PREFIX), ir.cell_key(name, n, c["onset_i"]) + ".npz")))
            Y, lab = S["lists"][n]
            s_pos = ir.list_pos(n, torch.from_numpy(rec["start_cls"]), torch.from_numpy(rec["start_j"]), ir.SIZES[0])
            sl = lab[s_pos].numpy(); l1 = lab[torch.from_numpy(rec["i1"])].numpy(); l2 = lab[torch.from_numpy(rec["i2"])].numpy()
            A["r0"].append(c["r0"]); A["beta"].append(per_start(rec["beta"])); A["chi"].append(per_start(rec["chi"]))
            A["count"].append(per_start(l1 != sl))
            print(f"      {c['r0']:6.2f}   {rec['beta'].mean():.3f}      {rec['chi'].mean():.3f}                {np.mean(l1 != sl):.3f}                                    {np.mean((l1 != sl) & (l2 != sl)):.3f}")
        data[name, n] = {k: np.array(v) for k, v in A.items()}

rng = np.random.default_rng(0)
n_start = data[PAIRS[0], 100]["beta"].shape[1] // 2
resamples = [np.concatenate([c * n_start + rng.integers(0, n_start, n_start) for c in range(2)]) for _ in range(BOOT)]
fmt = lambda x, lo, hi: f"{x:.3f} ({lo:.3f} to {hi:.3f})"
fms = lambda x, lo, hi: f"{x:+.3f} ({lo:+.3f} to {hi:+.3f})"

print(f"\nAt blending {B:.2f}, with 95% intervals over starts:")
print("   pair              per class   onset    chi                      count                    chi minus count (the remainder)")
boots = {}
for (name, n), A in data.items():
    v = level(A); bs = [level(A, idx) for idx in resamples]; boots[name, n] = bs
    iv = {k: interval([b[k] for b in bs]) for k in ("chi", "count", "rem")}
    print(f"   {name:16s}  {n:5d}      {v['r0']:5.2f}   {fmt(v['chi'], *iv['chi'])}   {fmt(v['count'], *iv['count'])}   {fms(v['rem'], *iv['rem'])}")

print(f"\nFrom 100 to 1000 per class at blending {B:.2f} (the same resampled starts at both list sizes):")
print("   pair              fall of chi              fall of the count        share of chi's fall that is the count's   remainder at 1000 minus at 100")
for name in PAIRS:
    a, b = level(data[name, 100]), level(data[name, 1000])
    ba, bb = boots[name, 100], boots[name, 1000]
    dchi = [x["chi"] - y["chi"] for x, y in zip(ba, bb)]; dcnt = [x["count"] - y["count"] for x, y in zip(ba, bb)]
    share = [c / d if d > 0 else np.nan for c, d in zip(dcnt, dchi)]; drem = [y["rem"] - x["rem"] for x, y in zip(ba, bb)]
    print(f"   {name:16s}  {fmt(a['chi'] - b['chi'], *interval(dchi))}   {fmt(a['count'] - b['count'], *interval(dcnt))}   "
          f"{(a['count'] - b['count']) / (a['chi'] - b['chi']):.2f} ({interval(share)[0]:.2f} to {interval(share)[1]:.2f})                       "
          f"{fms(b['rem'] - a['rem'], *interval(drem))}")
