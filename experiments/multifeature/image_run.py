"""Experiment A, the image run (REFRAME_3_alignment.md, Section 7, item 5; design in REFRAME_2_ideal_plan.md Section 6,
with the changes REFRAME_3 makes to it).

Data. FashionMNIST training set (.cache/datasets/fashion_mnist), pixels in [-1, 1], 784 dimensions (no padding). Per
class the last 1500 training images (file order) are reserved for the judge and never enter a list. The kept level is
the class; partners are images of the same class. Lists of 100, 1000 and 3000 images per class are nested subsets of
the remaining 4500 (one fixed permutation per class).

Judge. experiments/fmnist/classifier.py::SmallCNN, trained here on the reserved images of the class set (1200 per class;
the last 300 per class are held out for its accuracy). classifier.train_classifier is not called because it trains on
the whole training subset and needs the test files, which are not cached. An output is judged against its start image:
  source loss    predicted class differs from the start image's predicted class
  validity loss  same class, top probability under 0.8 where the start image's was at least 0.8
  invalid        either (the two are disjoint)

5a, blend curves (no sampler). 500 images per class of the 1000-per-class list, each blended with its nearest
same-class image of that list at partner weights 0.05 ... 0.5, and with its nearest other-class image at the same
weights and on up to 1. g_same(w) and g_cross(w) are the invalid shares; g(0) = 0 by the rule. The headline curves are
at 1000 per class; the same is done at 100 and 3000 per class as a sensitivity (partners are farther in small lists).

5b, the sampler. Nearest-pair S-PL at kappa = 0.5 (experiments/fmnist/esf.py::spl_denoise, exact ESF where the gap is
unresolved), integrated as experiments/multifeature/simulator.py does: x0 = y_start + r0 z, Heun on a log-sigma grid
from sigma = r0 to RHO = 0.01, max(100, ceil(100 ln(r0 / RHO))) steps. Three class sets x three list sizes x 8 onsets,
log-spaced from 0.02 to 2 times the median nearest-neighbour half-distance of the 1000-per-class list. Starts: every
image of the 100-per-class list, 8 noise draws each, the same starts and noise for every list size and onset.
Per sample:
  predictor   from the list and the onset only (report_reframe.predict, in torch): the nearest pair at x0, held fixed,
              lam from u / (1 - kappa r0 / h) (the nearer image where the gap is unresolved). chi_hat = predicted
              weight on images of another class than the start; beta_hat = predicted partner weight (the other pair
              member's weight when the start image is in the pair, else the smaller of the two).
  exact       the sampler's own update applied to the weights on list images (and on x0) during the run: the output
              is a0 x0 + W @ Y. chi = weight on other-class images, beta = 1 - the largest weight on one image
              (x0's weight counted on the start image). Whether the nearest pair changed during the run.
  outcome     the judge on the output.

The test, per cell. Predicted invalid share = mean over samples of g_cross(chi_hat) where the onset pair contains an
image of another class, else g_same(beta_hat). Exact version: g_cross(chi) where chi >= 0.01, else g_same(beta).
Baselines on the same cells: the crossing share of the onset pairs times a fitted scale (least squares), and the onset
alone through a fitted monotone curve (isotonic regression on r0). Both are fitted in-sample; the predictor is not.

Stages (each runs the checks first; --resume skips finished class sets / cells and also serves the first launch):
  check    hand-built checks only
  blend    5a                                       -> out/image_blend.json, judges in out/image_judge_<set>.pt
  sample   5b, checkpoint after every cell           -> out/image_runs.json, out/image_raw/<cell>.npz
  report   the test and the four predictions          -> out/image_report.txt, out/image_summary.json
  all      blend, sample, report
  smoke    one class set, the smallest list, two onsets, 48 samples, end to end, plus a timing probe at the full
           batch and the largest list                 -> out/image_smoke_*

  uv run --no-project --with torch --with numpy --with scipy python experiments/multifeature/image_run.py --stage check
  caffeinate -i uv run --no-project --with torch --with numpy --with scipy python experiments/multifeature/image_run.py --stage all --resume
(--with numpy and --with scipy are needed: otherwise the system numpy / scipy are picked up next to torch and the
process aborts on a second OpenMP runtime. scipy is used only by the check's numpy reference, report_reframe.predict.)
"""
import argparse
import datetime
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "fmnist"))
import classifier  # noqa: E402  experiments/fmnist
import data  # noqa: E402
import esf  # noqa: E402

OUT = os.environ.get("MULTIFEATURE_OUT", os.path.join(HERE, "out"))
CLASS_SETS = {"trouser_bag": ("Trouser", "Bag"), "sneaker_boot": ("Sneaker", "Ankle boot"),
              "pullover_coat": ("Pullover", "Coat")}
FAR = ("trouser_bag",)
SIZES = (100, 1000, 3000)
N_RES, N_HOLD = 1500, 300           # reserved per class; of those, held out for the judge's accuracy
KAPPA, RHO, SPE = 0.5, 0.01, 100
N_ONSETS, ONSET_LO, ONSET_HI = 8, 0.02, 2.0
DRAWS = 8
THR = 0.8
W_SAME = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5)
W_CROSS = W_SAME + (0.6, 0.7, 0.8, 0.9, 1.0)
N_BLEND = 500                       # per class
CHI_MIN = 0.01                      # exact rule: below this the run's other-class weight is counted as none
BATCH = 400
SEED = 20261209
N_EXAMPLES = 16                     # outputs kept per cell (float16) for figures

PREDICTIONS = """\
PREDICTIONS (fixed before any result of this run existed; each with what would count against it)
 (1) Same-class blends at partner weight 0.5 are invalid in at most 0.1 of cases, and other-class blends in at least
     0.5 (5a, 1000 per class, every class set).
     Against: g_same(0.5) > 0.1, or g_cross(0.5) < 0.5, in any class set; g_same as high as g_cross (validity at the
     class level would not be about partners); g_cross flat for a close class set (that boundary has no gap).
 (2) Per cell, predicted and judged invalid shares agree with median absolute error at most 0.03, and under half the
     median absolute error of each baseline (crossing share x fitted scale; onset alone, fitted monotone curve).
     Against: median error above 0.03, or at least half of either baseline's.
 (3) At equal exact other-class weight chi the invalid share differs by less than a factor of 2 between list sizes
     (same class set, samples pooled over onsets, chi bins with at least 30 samples and an invalid share of at least
     0.05 in both lists).
     Against: a ratio of 2 or more in any such bin.
 (4) With 3000 per class and far-apart classes (Trouser/Bag) the mean exact chi is at most 0.05 at every useful onset
     (an onset where at least 0.1 of outputs put weight 0.05 or more off their largest image). Shrinking the list or
     choosing close classes raises chi and the invalid share together.
     Against: mean chi above 0.05 at a useful onset for Trouser/Bag at 3000 per class; or, across the nine lists, a
     rank correlation between mean chi and invalid share of zero or below at most useful onsets.
"""


def stamp():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M")


# ------------------------------------------------------------------ io
def atomic_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def atomic_npz(path, **arrs):
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        np.savez_compressed(f, **arrs)
    os.replace(tmp, path)


def out(name, prefix="image_"):
    return os.path.join(OUT, prefix + name)


# ------------------------------------------------------------------ data
def load_set(set_name):
    """Lists (nested) and reserved images of a class set. Returns a dict of tensors, flat [n, 784] in [-1, 1]."""
    names, idx = data.parse_classes(",".join(CLASS_SETS[set_name]))
    x, y = data.load_subset(idx, "train", pad=0)
    x = x.reshape(len(x), -1)
    pools, res = [], []
    for c in range(len(idx)):
        ic = torch.nonzero(y == c).flatten()
        res.append(ic[-N_RES:])
        pool = ic[:-N_RES]
        g = torch.Generator().manual_seed(SEED + 1000 * idx[c])
        pools.append(pool[torch.randperm(len(pool), generator=g)])
    lists = {}
    for n in SIZES:
        sel = torch.cat([p[:n] for p in pools])
        lists[n] = (x[sel], y[sel])
    return dict(names=names, idx=idx, lists=lists, k=len(idx),
                res_x=torch.cat([x[r] for r in res]), res_y=torch.cat([y[r] for r in res]))


def list_pos(n, cls, j, n_small):
    """Position in the n-per-class list of the j-th image of class cls of the smallest list (nested, class blocks)."""
    return cls * n + j


def nn_half_median(Y):
    """Median over list images of half the distance to the nearest other list image (any class)."""
    d = torch.cdist(Y, Y)
    d.fill_diagonal_(float("inf"))
    return d.min(1).values.median().item() / 2


def nearest_split(Y, lab, rows):
    """For list rows `rows`: index of the nearest same-class image (not itself) and the nearest other-class image."""
    d = torch.cdist(Y[rows], Y)
    d[torch.arange(len(rows)), rows] = float("inf")
    same = lab[rows][:, None] == lab[None]
    inf = torch.full_like(d, float("inf"))
    return torch.where(same, d, inf).argmin(1), torch.where(~same, d, inf).argmin(1)


def blend(y, p, w):
    """Partner weight w on p: (1 - w) y + w p."""
    return (1 - w) * y + w * p


# ------------------------------------------------------------------ judge
def train_judge(S, epochs=10, batch=128, seed=0):
    torch.manual_seed(seed)
    k = S["k"]
    xr, yr = S["res_x"].reshape(-1, 1, 28, 28), S["res_y"]
    per = N_RES
    tr = torch.cat([torch.arange(c * per, c * per + per - N_HOLD) for c in range(k)])
    ho = torch.cat([torch.arange(c * per + per - N_HOLD, (c + 1) * per) for c in range(k)])
    clf = classifier.SmallCNN(k)
    opt = torch.optim.Adam(clf.parameters(), 2e-3)
    steps = epochs * ((len(tr) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for _ in range(epochs):
        clf.train()
        perm = tr[torch.randperm(len(tr))]
        for i in range(0, len(perm), batch):
            j = perm[i:i + batch]
            loss = F.cross_entropy(clf(xr[j]), yr[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    clf.eval()
    cls, top = judge(clf, S["res_x"][ho])
    return clf, float((cls == yr[ho]).float().mean())


def get_judge(set_name, S, prefix, say):
    path = out(f"judge_{set_name}.pt", prefix)
    if os.path.exists(path):
        ck = torch.load(path, map_location="cpu")
        clf = classifier.SmallCNN(ck["k"])
        clf.load_state_dict(ck["state"])
        return clf.eval(), ck["acc"]
    t0 = time.time()
    clf, acc = train_judge(S)
    tmp = path + ".tmp"
    torch.save(dict(state=clf.state_dict(), k=S["k"], acc=acc), tmp)
    os.replace(tmp, path)
    say(f"   judge {set_name}: held-out accuracy {acc:.4f} on {S['k'] * N_HOLD} reserved images ({time.time() - t0:.0f} s)")
    return clf, acc


@torch.no_grad()
def judge(clf, x, batch=2000):
    """Predicted class and top probability of flat [n, 784] images (clamped to [-1, 1])."""
    cls, top = [], []
    for i in range(0, len(x), batch):
        p = torch.softmax(clf(x[i:i + batch].clamp(-1, 1).reshape(-1, 1, 28, 28)), 1)
        t, c = p.max(1)
        cls.append(c)
        top.append(t)
    return torch.cat(cls), torch.cat(top)


def invalid_rule(start_cls, start_top, out_cls, out_top, thr=THR):
    """(source loss, validity loss), disjoint, judged against the start image."""
    src = out_cls != start_cls
    val = ~src & (out_top < thr) & (start_top >= thr)
    return src, val


# ------------------------------------------------------------------ 5a
def blend_curves(S, clf, n, rows):
    Y, lab = S["lists"][n]
    i_same, i_other = nearest_split(Y, lab, rows)
    y = Y[rows]
    sc, st = judge(clf, y)
    res = {}
    for kind, idx, ws in (("same", i_same, W_SAME), ("cross", i_other, W_CROSS)):
        cur = dict(w=[0.0], inv=[0.0], src=[0.0], val=[0.0])
        for w in ws:
            oc, ot = judge(clf, blend(y, Y[idx], w))
            s, v = invalid_rule(sc, st, oc, ot)
            cur["w"].append(w)
            cur["src"].append(float(s.float().mean()))
            cur["val"].append(float(v.float().mean()))
            cur["inv"].append(cur["src"][-1] + cur["val"][-1])
        cur["dist_median"] = float((Y[idx] - y).norm(dim=1).median())
        res[kind] = cur
    res["n_images"] = len(rows)
    res["start_top_below_thr"] = float((st < THR).float().mean())
    return res


def blend_rows(S, n, n_per):
    return torch.cat([torch.arange(c * n, c * n + min(n_per, n)) for c in range(S["k"])])


def stage_blend(sets, prefix, say, resume, n_per=N_BLEND):
    path = out("blend.json", prefix)
    done = {}
    if os.path.exists(path):
        if not resume:
            raise SystemExit(f"{path} exists: pass --resume to continue it, or move it away")
        done = json.load(open(path))
    for name in sets:
        if name in done:
            continue
        t0 = time.time()
        S = load_set(name)
        clf, acc = get_judge(name, S, prefix, say)
        r = dict(judge_acc=acc, curves={str(n): blend_curves(S, clf, n, blend_rows(S, n, n_per)) for n in SIZES})
        done[name] = r
        atomic_json(done, path)
        c = r["curves"]["1000"]
        say(f"   5a {name}: g_same(0.5) {c['same']['inv'][-1]:.3f}, g_cross(0.5) {c['cross']['inv'][W_CROSS.index(0.5) + 1]:.3f} "
            f"({time.time() - t0:.0f} s)")
    return done


def g_of(curve, w):
    return np.interp(np.asarray(w, float), curve["w"], curve["inv"])


# ------------------------------------------------------------------ 5b: sampler with weight tracking
def spl_track(E, x, t, kappa):
    """esf.spl_denoise with its weights: returns D [B, d], the dense weights Wd [B, N] with D = Wd @ Y, and the pair."""
    d2 = E.sqdist(x)
    _, idx = d2.topk(2, dim=1, largest=False)
    y1, y2 = E.Y[idx[:, 0]], E.Y[idx[:, 1]]
    m, e = (y1 + y2) / 2, (y1 - y2) / 2
    h2 = (e ** 2).sum(1).clamp_min(1e-12)
    u = ((x - m) * e).sum(1) / h2
    delta = kappa * math.sqrt(t) / h2.sqrt()
    lam = (1 + (u / (1 - delta).clamp_min(1e-6)).clamp(-1, 1)) / 2
    D = lam[:, None] * y1 + (1 - lam[:, None]) * y2
    Wd = torch.zeros_like(d2)
    Wd.scatter_(1, idx[:, :1], lam[:, None])
    Wd.scatter_add_(1, idx[:, 1:], (1 - lam)[:, None])
    unres = delta >= 1
    if unres.any():
        Wd[unres] = torch.softmax(-d2[unres] / (2 * t), dim=1)
        D[unres] = Wd[unres] @ E.Y
    return D, Wd, idx


def sigma_grid(r0, rho=RHO, spe=SPE):
    steps = max(100, int(math.ceil(spe * math.log(r0 / rho))))
    return np.exp(np.linspace(math.log(r0), math.log(rho), steps + 1))


def integrate_track(E, x0, r0, kappa=KAPPA, rho=RHO, spe=SPE):
    """simulator.integrate's Heun loop with S-PL, the same linear update applied to the weights: x = a0 x0 + W @ Y.
    Returns x, W, a0, the number of steps at which the nearest pair (unordered, at the first Heun evaluation) changed."""
    B, N = len(x0), E.N
    x = x0.clone()
    W = torch.zeros(B, N, dtype=x.dtype)
    a0 = torch.ones(B, dtype=x.dtype)
    prev, nswitch = None, torch.zeros(B, dtype=torch.long)
    sg = sigma_grid(r0, rho, spe)
    for s1, s2 in zip(sg[:-1], sg[1:]):
        s1, s2 = float(s1), float(s2)
        ds = s2 - s1
        D1, Wd1, idx = spl_track(E, x, s1 * s1, kappa)
        p = idx.sort(1).values
        if prev is not None:
            nswitch += (p != prev).any(1).long()
        prev = p
        k1, Wk1, ak1 = (x - D1) / s1, (W - Wd1) / s1, a0 / s1
        xe, We, ae = x + ds * k1, W + ds * Wk1, a0 + ds * ak1
        D2, Wd2, _ = spl_track(E, xe, s2 * s2, kappa)
        x = x + 0.5 * ds * (k1 + (xe - D2) / s2)
        W = W + 0.5 * ds * (Wk1 + (We - Wd2) / s2)
        a0 = a0 + 0.5 * ds * (ak1 + ae / s2)
    return x, W, a0, nswitch, len(sg) - 1


def predict_t(E, x0, r0, kappa=KAPPA):
    """report_reframe.predict in torch, with the pair's indices: the nearest pair at x0, held fixed."""
    _, idx = E.sqdist(x0).topk(2, dim=1, largest=False)
    y1, y2 = E.Y[idx[:, 0]], E.Y[idx[:, 1]]
    m, e = (y1 + y2) / 2, (y1 - y2) / 2
    h2 = (e ** 2).sum(1)
    u = ((x0 - m) * e).sum(1) / h2
    dl = kappa * r0 / h2.sqrt()
    lam = torch.where(dl >= 1, torch.ones_like(u), (1 + (u / (1 - dl).clamp_min(1e-6)).clamp(-1, 1)) / 2)
    return lam[:, None] * y1 + (1 - lam[:, None]) * y2, idx, lam, dl >= 1


def summarize_pred(idx, lam, lab, s_pos, s_cls):
    """chi_hat (weight on other-class pair members), beta_hat (partner weight), whether the pair crosses class."""
    c1, c2 = lab[idx[:, 0]], lab[idx[:, 1]]
    chi = lam * (c1 != s_cls) + (1 - lam) * (c2 != s_cls)
    beta = torch.where(idx[:, 0] == s_pos, 1 - lam, torch.where(idx[:, 1] == s_pos, lam, torch.minimum(lam, 1 - lam)))
    return chi, beta, (c1 != s_cls) | (c2 != s_cls)


def summarize_exact(W, a0, lab, s_pos, s_cls):
    We = W.clone()
    We[torch.arange(len(W)), s_pos] += a0
    other = lab[None] != s_cls[:, None]
    chi = (We * other).sum(1)
    beta = 1 - We.max(1).values
    return chi, beta


def run_cell(S, clf, n, r0, starts, z, kappa=KAPPA):
    """One cell. starts: (cls, j) of the smallest list per sample, z: noise [B, 784]."""
    Y, lab = S["lists"][n]
    E = esf.EmpiricalScore(Y, lab, S["k"])
    s_cls = starts[:, 0]
    s_pos = list_pos(n, s_cls, starts[:, 1], SIZES[0])
    y0 = Y[s_pos]
    x0 = y0 + r0 * z
    rec = {k: [] for k in ("i1", "i2", "lam_hat", "unres_hat", "chi_hat", "beta_hat", "cross_hat", "chi", "beta", "a0",
                           "nswitch", "fin_cross", "src", "val", "out_top", "err_id")}
    xs = []
    steps = 0
    for i in range(0, len(x0), BATCH):
        sl = slice(i, i + BATCH)
        _, idx, lam, unres = predict_t(E, x0[sl], r0, kappa)
        chi_h, beta_h, cross_h = summarize_pred(idx, lam, lab, s_pos[sl], s_cls[sl])
        x, W, a0, nsw, steps = integrate_track(E, x0[sl], r0, kappa)
        chi, beta = summarize_exact(W, a0, lab, s_pos[sl], s_cls[sl])
        _, _, fidx = spl_track(E, x, RHO * RHO, kappa)
        fin_cross = (lab[fidx[:, 0]] != s_cls[sl]) | (lab[fidx[:, 1]] != s_cls[sl])
        err = (a0[:, None] * x0[sl] + W @ Y - x).abs().max(1).values
        rec["i1"].append(idx[:, 0]); rec["i2"].append(idx[:, 1]); rec["lam_hat"].append(lam); rec["unres_hat"].append(unres)
        rec["chi_hat"].append(chi_h); rec["beta_hat"].append(beta_h); rec["cross_hat"].append(cross_h)
        rec["chi"].append(chi); rec["beta"].append(beta); rec["a0"].append(a0); rec["nswitch"].append(nsw)
        rec["fin_cross"].append(fin_cross); rec["err_id"].append(err)
        xs.append(x)
    x = torch.cat(xs)
    sc, st = judge(clf, y0)
    oc, ot = judge(clf, x)
    src, val = invalid_rule(sc, st, oc, ot)
    rec = {k: torch.cat(v).numpy() for k, v in rec.items() if v}
    rec.update(src=src.numpy(), val=val.numpy(), out_top=ot.numpy(), start_top=st.numpy(), start_cls=s_cls.numpy(),
               start_j=starts[:, 1].numpy(), examples=x[:N_EXAMPLES].numpy().astype(np.float16))
    return rec, steps


def cell_summary(rec, r0, steps, secs):
    m = lambda a: float(np.mean(a))
    return dict(r0=r0, n=len(rec["src"]), steps=steps, secs=round(secs, 1), src=m(rec["src"]), val=m(rec["val"]),
                inv=m(rec["src"] | rec["val"]), cross_hat=m(rec["cross_hat"]), chi_hat=m(rec["chi_hat"]),
                chi=m(rec["chi"]), beta=m(rec["beta"]), switched=m(rec["nswitch"] > 0), fin_cross=m(rec["fin_cross"]),
                unres_hat=m(rec["unres_hat"]), copy=m(rec["beta"] < 0.01), off05=m(rec["beta"] >= 0.05),
                err_id_max=float(np.max(rec["err_id"])))


def starts_and_noise(n_starts_per_class, draws, k, seed):
    st = torch.tensor([(c, j) for c in range(k) for j in range(n_starts_per_class) for _ in range(draws)], dtype=torch.long)
    g = torch.Generator().manual_seed(seed)
    return st, torch.randn(len(st), 784, generator=g)


def cell_key(name, n, i):
    return f"{name}_n{n}_o{i}"


def stage_sample(sets, prefix, say, resume, sizes=SIZES, onset_idx=None, n_starts=SIZES[0], draws=DRAWS):
    path = out("runs.json", prefix)
    raw = out("raw", prefix)
    os.makedirs(raw, exist_ok=True)
    cfg = dict(kappa=KAPPA, rho=RHO, spe=SPE, draws=draws, n_starts=n_starts, sizes=list(sizes), thr=THR,
               onsets=[N_ONSETS, ONSET_LO, ONSET_HI], seed=SEED)
    state = dict(config=cfg, sets={}, cells={})
    if os.path.exists(path):
        if not resume:
            raise SystemExit(f"{path} exists: pass --resume to continue it, or move it away")
        state = json.load(open(path))
        if state["config"] != cfg:
            raise SystemExit(f"{path} was made with another configuration: {state['config']}; move it away")
    t_all = time.time()
    for name in sets:
        S = load_set(name)
        clf, acc = get_judge(name, S, prefix, say)
        if name not in state["sets"]:
            h = nn_half_median(S["lists"][1000][0])
            state["sets"][name] = dict(h_med=h, onsets=(h * np.geomspace(ONSET_LO, ONSET_HI, N_ONSETS)).tolist(),
                                       judge_acc=acc)
        onsets = state["sets"][name]["onsets"]
        starts, z = starts_and_noise(n_starts, draws, S["k"], SEED + CLASS_SETS_ORDER(name))
        for n in sizes:
            for i in (onset_idx if onset_idx is not None else range(N_ONSETS)):
                key = cell_key(name, n, i)
                if key in state["cells"] and os.path.exists(os.path.join(raw, key + ".npz")):
                    continue
                t0 = time.time()
                rec, steps = run_cell(S, clf, n, onsets[i], starts, z)
                atomic_npz(os.path.join(raw, key + ".npz"), **rec)
                summ = cell_summary(rec, onsets[i], steps, time.time() - t0)
                summ.update(set=name, size=n, onset_i=i)
                state["cells"][key] = summ
                atomic_json(state, path)
                say(f"   {key}: r0 {onsets[i]:.3f}, invalid {summ['inv']:.3f} (src {summ['src']:.3f}, val {summ['val']:.3f}), "
                    f"cross {summ['cross_hat']:.2f}, chi_hat {summ['chi_hat']:.3f}, chi {summ['chi']:.3f}, "
                    f"switched {summ['switched']:.2f}, {summ['secs']:.0f} s (total {time.time() - t_all:.0f} s)")
    return state


def CLASS_SETS_ORDER(name):
    return list(CLASS_SETS).index(name)


# ------------------------------------------------------------------ the test
def isotonic(x, y):
    """Least-squares non-decreasing fit of y on x (pool adjacent violators); returns fitted values in input order."""
    o = np.argsort(x, kind="stable")
    v, w, blocks = [], [], []
    for i in o:
        v.append(float(y[i])); w.append(1.0); blocks.append([i])
        while len(v) > 1 and v[-2] > v[-1]:
            tw = w[-2] + w[-1]
            v[-2] = (v[-2] * w[-2] + v[-1] * w[-1]) / tw
            w[-2] = tw
            blocks[-2] += blocks[-1]
            v.pop(); w.pop(); blocks.pop()
    fit = np.empty(len(y))
    for val, b in zip(v, blocks):
        fit[b] = val
    return fit


def predicted_share(rec, curves, exact=False):
    gs, gc = curves["same"], curves["cross"]
    if exact:
        cross = rec["chi"] >= CHI_MIN
        p = np.where(cross, g_of(gc, rec["chi"]), g_of(gs, np.minimum(rec["beta"], 0.5)))
    else:
        b = np.minimum(rec["beta_hat"], 1 - rec["beta_hat"])
        p = np.where(rec["cross_hat"], g_of(gc, rec["chi_hat"]), g_of(gs, b))
    return float(p.mean())


def scale_fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    s = float((x * y).sum() / max((x * x).sum(), 1e-12))
    return s, np.clip(s * x, 0, 1)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    if ra.std() == 0 or rb.std() == 0:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


CHI_BINS = ((0.01, 0.05), (0.05, 0.15), (0.15, 0.3), (0.3, 0.5), (0.5, 0.8), (0.8, 1.01))


def stage_report(prefix, say_file, pred_path):
    runs = json.load(open(out("runs.json", prefix)))
    blends = json.load(open(out("blend.json", prefix)))
    raw = out("raw", prefix)
    L = []
    w = L.append
    w(f"Experiment A, image run (REFRAME_3_alignment.md, Section 7, item 5). Report written {stamp()}.")
    w("")
    w(open(pred_path).read().rstrip())
    w("")
    w(f"Settings: kappa {KAPPA}, RHO {RHO}, {SPE} steps per e-fold, judge threshold {THR}, {runs['config']['draws']} noise "
      f"draws per start, starts = the {runs['config']['n_starts']}-per-class list. Exact rule: g_cross(chi) where chi >= {CHI_MIN}.")
    w("")
    # 5a
    w("== 5a. Blend curves: invalid share (source + validity) against partner weight; headline list 1000 per class")
    ok1 = True
    for name, r in blends.items():
        w(f"   {name}: judge held-out accuracy {r['judge_acc']:.4f}")
        for n, c in r["curves"].items():
            for kind in ("same", "cross"):
                cur = c[kind]
                w(f"     n={n:>4} {kind:>5} (median partner distance {cur['dist_median']:.2f}): "
                  + " ".join(f"{wt:.2f}:{v:.3f}" for wt, v in zip(cur["w"][1:], cur["inv"][1:])))
            w(f"            source / validity at 0.5: same {c['same']['src'][-1]:.3f} / {c['same']['val'][-1]:.3f}, "
              f"cross {c['cross']['src'][W_CROSS.index(0.5) + 1]:.3f} / {c['cross']['val'][W_CROSS.index(0.5) + 1]:.3f}")
        c = r["curves"]["1000"]
        gs5, gc5 = c["same"]["inv"][-1], c["cross"]["inv"][W_CROSS.index(0.5) + 1]
        ok1 &= gs5 <= 0.1 and gc5 >= 0.5
        w(f"     prediction (1) at 1000 per class: g_same(0.5) = {gs5:.3f} (<= 0.1?), g_cross(0.5) = {gc5:.3f} (>= 0.5?)")
    w(f"   (1) {'holds' if ok1 else 'FAILS'}")
    w("")
    # 5b per cell
    cells = runs["cells"]
    rows = []
    for key, c in sorted(cells.items(), key=lambda kv: (list(CLASS_SETS).index(kv[1]["set"]), kv[1]["size"], kv[1]["onset_i"])):
        if c["set"] not in blends:
            continue
        rec = dict(np.load(os.path.join(raw, key + ".npz")))
        curves = blends[c["set"]]["curves"]["1000"]
        rows.append(dict(c, key=key, pred=predicted_share(rec, curves), pred_exact=predicted_share(rec, curves, True), rec=rec))
    w("== 5b. Per cell (h = median nearest-neighbour half-distance of the 1000-per-class list)")
    for name, s in runs["sets"].items():
        w(f"   {name}: h = {s['h_med']:.3f}, onsets r0 = " + ", ".join(f"{o:.3f}" for o in s["onsets"]))
    w("   set            n/class  r0/h    r0   invalid   src   val  cross  chi_hat   chi  beta  copy  switched  "
      "pred  pred_exact")
    for r in rows:
        h = runs["sets"][r["set"]]["h_med"]
        w(f"   {r['set']:<14} {r['size']:>6} {r['r0'] / h:6.3f} {r['r0']:6.3f}  {r['inv']:.3f}  {r['src']:.3f} {r['val']:.3f}  "
          f"{r['cross_hat']:.2f}  {r['chi_hat']:.3f}  {r['chi']:.3f} {r['beta']:.3f} {r['copy']:.2f}   {r['switched']:.2f}   "
          f"{r['pred']:.3f}  {r['pred_exact']:.3f}")
    if not rows:
        w("   no cells")
        open(say_file, "w").write("\n".join(L) + "\n")
        return
    inv = np.array([r["inv"] for r in rows])
    pred = np.array([r["pred"] for r in rows])
    prex = np.array([r["pred_exact"] for r in rows])
    cross = np.array([r["cross_hat"] for r in rows])
    r0 = np.array([r["r0"] for r in rows])
    s, b_cross = scale_fit(cross, inv)
    b_onset = isotonic(r0, inv)
    err = lambda p: (float(np.median(np.abs(p - inv))), float(np.max(np.abs(p - inv))))
    w("")
    w(f"== The test over {len(rows)} cells: absolute error of the predicted invalid share")
    res = {}
    for nm, p in (("predictor (onset pair, held fixed)", pred), ("predictor with the exact weight", prex),
                  (f"crossing share x {s:.3f} (fitted)", b_cross), ("onset alone, monotone fit", b_onset)):
        md, mx = err(p)
        res[nm] = (md, mx)
        w(f"   {nm:<38} median {md:.4f}   largest {mx:.4f}")
    md_p, md_c, md_o = res["predictor (onset pair, held fixed)"][0], err(b_cross)[0], err(b_onset)[0]
    ok2 = md_p <= 0.03 and md_p < 0.5 * md_c and md_p < 0.5 * md_o
    w(f"   (2) {'holds' if ok2 else 'FAILS'}: median {md_p:.4f} (<= 0.03?), half the baselines' {0.5 * md_c:.4f} and {0.5 * md_o:.4f}")
    md_x = res["predictor with the exact weight"][0]
    w(f"       with the exact weight: median {md_x:.4f}, against half the baselines' {0.5 * md_c:.4f} and {0.5 * md_o:.4f}")
    # predictor against exact weight
    allrec = {k: np.concatenate([r["rec"][k] for r in rows]) for k in ("chi", "chi_hat", "nswitch", "cross_hat")}
    same = allrec["nswitch"] == 0
    w("")
    w("== Predicted against exact other-class weight, all samples")
    for nm, msk in (("pair never changed", same), ("pair changed", ~same)):
        if msk.sum() > 1:
            a, b = allrec["chi_hat"][msk], allrec["chi"][msk]
            cc = float(np.corrcoef(a, b)[0, 1]) if a.std() > 0 and b.std() > 0 else float("nan")
            w(f"   {nm:<20} {int(msk.sum()):>7} samples: mean |chi_hat - chi| {np.abs(a - b).mean():.4f}, correlation {cc:.3f}")
    # prediction 3
    w("")
    w("== Prediction (3): invalid share at equal exact chi, between list sizes (pooled over onsets)")
    worst, ok3 = 1.0, True
    for name in runs["sets"]:
        for lo, hi in CHI_BINS:
            shares = {}
            for n in runs["config"]["sizes"]:
                rs = [r["rec"] for r in rows if r["set"] == name and r["size"] == n]
                if not rs:
                    continue
                chi = np.concatenate([q["chi"] for q in rs])
                bad = np.concatenate([q["src"] | q["val"] for q in rs])
                m = (chi >= lo) & (chi < hi)
                shares[n] = (int(m.sum()), float(bad[m].mean()) if m.any() else float("nan"))
            good = {n: v for n, (cnt, v) in shares.items() if cnt >= 30 and v >= 0.05}
            ratio = max(good.values()) / min(good.values()) if len(good) >= 2 else float("nan")
            if ratio == ratio:
                worst = max(worst, ratio)
                ok3 &= ratio < 2
            w(f"   {name:<14} chi in [{lo:.2f}, {min(hi, 1):.2f}): " + ", ".join(f"n={n}: {v:.3f} ({cnt})" for n, (cnt, v) in shares.items())
              + (f"   ratio {ratio:.2f}" if ratio == ratio else ""))
    w(f"   (3) {'holds' if ok3 else 'FAILS'}: largest ratio {worst:.2f}")
    # prediction 4
    w("")
    w("== Prediction (4): mean exact chi and invalid share per list, at useful onsets")
    ok4, rhos = True, []
    for i in range(N_ONSETS):
        at = [r for r in rows if r["onset_i"] == i]
        useful = [r for r in at if r["off05"] >= 0.1]
        if not at:
            continue
        line = "  ".join(f"{r['set'][:8]}/{r['size']}: {r['chi']:.3f},{r['inv']:.3f}" for r in at)
        rho = spearman([r["chi"] for r in at], [r["inv"] for r in at]) if len(at) >= 3 else float("nan")
        far_big = [r for r in useful if r["set"] in FAR and r["size"] == max(SIZES)]
        if far_big and far_big[0]["chi"] > 0.05:
            ok4 = False
        if useful:
            rhos.append(rho)
        w(f"   onset {i} ({'useful' if useful else 'not useful'}; rank corr {rho:.2f}): {line}")
    pos = [x for x in rhos if x == x]
    if pos and sum(x <= 0 for x in pos) > len(pos) / 2:
        ok4 = False
    w(f"   (4) {'holds' if ok4 else 'FAILS'}")
    w("")
    w(f"== Label-tracking identity on every run: largest |a0 x0 + W Y - x| = {max(r['err_id_max'] for r in rows):.2e}")
    open(say_file, "w").write("\n".join(L) + "\n")
    summ = dict(errors={k: dict(median=v[0], largest=v[1]) for k, v in res.items()}, scale=s,
                cells={r["key"]: {k: v for k, v in r.items() if k != "rec"} for r in rows},
                holds={"1": ok1, "2": ok2, "3": ok3, "4": ok4})
    atomic_json(summ, out("summary.json", prefix))
    print("\n".join(L))


# ------------------------------------------------------------------ checks
def check(say):
    ok = True
    torch.manual_seed(0)

    def expect(name, got, want, tol=0.0):
        nonlocal ok
        g, wv = np.asarray(got, float), np.asarray(want, float)
        good = bool(np.all(np.abs(g - wv) <= tol))
        ok &= good
        say(f"   {'ok  ' if good else 'FAIL'} {name}: got {np.round(g, 6).tolist()}, want {wv.tolist()}")

    say("== check: blend weights and partner choice (hand-built list)")
    Y = torch.zeros(5, 784)
    Y[0, 0], Y[1, 0], Y[2, 0], Y[3, 0], Y[4, 0] = 0.0, 1.0, 3.0, 1.5, -0.4
    lab = torch.tensor([0, 0, 0, 1, 1])
    b = blend(Y[0], Y[2], 0.3)
    expect("blend of 0 and 3 at partner weight 0.3", [b[0], b[1:].abs().max()], [0.9, 0.0], 1e-6)
    i_same, i_other = nearest_split(Y, lab, torch.tensor([0, 1, 3]))
    expect("nearest same-class (not itself) for rows 0, 1, 3", i_same, [1, 0, 4])
    expect("nearest other-class for rows 0, 1, 3", i_other, [4, 3, 1])
    expect("median nearest-neighbour half-distance (0.4, 0.5, 0.5, 0.4, 1.5 halved)", nn_half_median(Y), 0.25, 1e-6)

    say("== check: the judge's invalid rule on fixed inputs")
    sc = torch.tensor([0, 0, 1, 1, 0, 0])
    st = torch.tensor([0.99, 0.99, 0.95, 0.70, 0.70, 0.80])
    oc = torch.tensor([0, 1, 1, 1, 1, 0])
    ot = torch.tensor([0.95, 0.99, 0.79, 0.60, 0.90, 0.80])
    s_, v_ = invalid_rule(sc, st, oc, ot)
    expect("source loss: same / flipped / same / same / flipped / same", s_, [0, 1, 0, 0, 1, 0])
    expect("validity loss: none / (source) / under 0.8 from 0.95 / start under 0.8 too / (source) / 0.80 not under",
           v_, [0, 0, 1, 0, 0, 0])

    say("== check: the tracked denoiser equals esf.spl_denoise (resolved and unresolved rows)")
    S = load_set("sneaker_boot")
    Yr, lr = S["lists"][100]
    E = esf.EmpiricalScore(Yr, lr, 2)
    h = nn_half_median(Yr)
    x = Yr[:64] + 0.5 * h * torch.randn(64, 784)
    for t in ((0.3 * h) ** 2, (2.5 * h) ** 2):
        D, Wd, _ = spl_track(E, x, t, KAPPA)
        ref = E.spl_denoise(x, t, KAPPA)
        unres = int((KAPPA * math.sqrt(t) / ((Yr[_[:, 0]] - Yr[_[:, 1]]).norm(dim=1) / 2) >= 1).sum())
        expect(f"sigma = {math.sqrt(t) / h:.1f} h ({unres} of 64 unresolved): largest |D - esf|, |Wd Y - D|, |sum Wd - 1|",
               [(D - ref).abs().max(), (Wd @ Yr - D).abs().max(), (Wd.sum(1) - 1).abs().max()], [0, 0, 0], 2e-4)

    say("== check: label-tracking identity (tracked weights reproduce the output position)")
    for r0 in (0.1 * h, 1.0 * h, 3.0 * h):
        x0 = Yr[:32] + r0 * torch.randn(32, 784)
        xf, W, a0, nsw, steps = integrate_track(E, x0, r0)
        recon = a0[:, None] * x0 + W @ Yr
        lv = W @ torch.nn.functional.one_hot(lr, 2).float()
        lv[torch.arange(32), lr[:32]] += a0
        expect(f"r0 = {r0 / h:.1f} h, {steps} steps: largest |a0 x0 + W Y - x|, |a0 + sum W - 1|, |label sum - 1|, "
               f"most negative weight", [(recon - xf).abs().max(), (a0 + W.sum(1) - 1).abs().max(), (lv.sum(1) - 1).abs().max(),
                                          min(0.0, float(W.min()))], [0, 0, 0, 0], 2e-3)
    chi, _ = summarize_exact(*integrate_track(E, Yr[:8] + 0.3 * h * torch.randn(8, 784), 0.3 * h)[1:3],
                             torch.zeros(len(Yr), dtype=torch.long), torch.arange(8), torch.zeros(8, dtype=torch.long))
    expect("a list of one class: exact other-class weight is 0", chi.abs().max(), 0.0, 0)

    say("== check: the predictor against report_reframe.predict (the tested reference) on the 100-per-class list")
    nt = torch.get_num_threads()
    import report_reframe  # noqa: E402  numpy reference; its simulator import sets the BLAS thread variables
    torch.set_num_threads(nt)
    for r0 in (0.1 * h, 0.8 * h, 2.0 * h):
        x0 = Yr[torch.arange(0, 200, 5)] + r0 * torch.randn(40, 784)
        xp, idx, lam, _ = predict_t(E, x0, r0)
        xr_, y1r, y2r, lamr = report_reframe.predict(x0.double().numpy(), r0, Yr.double().numpy(), KAPPA)
        same_pair = float(np.mean((Yr[idx[:, 0]].double().numpy() == y1r).all(1) & (Yr[idx[:, 1]].double().numpy() == y2r).all(1)))
        expect(f"r0 = {r0 / h:.1f} h: same pair share, largest |lam - ref|, largest |x_hat - ref|",
               [same_pair, np.abs(lam.double().numpy() - lamr).max(), np.abs(xp.double().numpy() - xr_).max()], [1, 0, 0], 1e-3)

    say("== check: the predictor against a real integration on a two-image list (the pair cannot change)")
    Y2, l2 = Yr[[0, 1]], lr[[0, 1]]
    E2 = esf.EmpiricalScore(Y2, l2, 2)
    h2 = float((Y2[0] - Y2[1]).norm() / 2)
    for r0 in (0.3 * h2, 1.0 * h2, 1.6 * h2):
        x0 = Y2[torch.zeros(500, dtype=torch.long)] + r0 * torch.randn(500, 784)
        xp, idx, lam, unres = predict_t(E2, x0, r0)
        xf, W, a0, nsw, _ = integrate_track(E2, x0, r0)
        wt0 = torch.where(idx[:, 0] == 0, lam, 1 - lam)       # predicted weight on image 0
        noise = a0[:, None] * (x0 - Y2[0])                     # noise left at sigma = RHO: norm ~ RHO sqrt(784)
        expect(f"r0 = {r0 / h2:.1f} h ({int(unres.sum())} unresolved): largest |(x_int - leftover noise) - x_hat| / h, "
               f"largest |weight on image 0, tracked - predicted| (tolerance 0.005)",
               [(xf - noise - xp).norm(dim=1).max() / h2, (W[:, 0] + a0 - wt0).abs().max()], [0, 0], 0.005)
        say(f"        leftover noise norm / h: {float(noise.norm(dim=1).max()) / h2:.4f}")

    say("== check: the test's pieces")
    cur = dict(w=[0.0, 0.1, 0.5], inv=[0.0, 0.2, 0.6])
    expect("g interpolates: g(0.05), g(0.3), g(0.7)", g_of(cur, [0.05, 0.3, 0.7]), [0.1, 0.4, 0.6], 1e-12)
    curves = dict(same=dict(w=[0.0, 0.5], inv=[0.0, 0.1]), cross=dict(w=[0.0, 1.0], inv=[0.0, 1.0]))
    rec = dict(cross_hat=np.array([True, False, False]), chi_hat=np.array([0.4, 0.0, 0.0]),
               beta_hat=np.array([0.0, 0.25, 0.75]), chi=np.array([0.5, 0.005, 0.0]), beta=np.array([0.0, 0.2, 0.9]))
    expect("cell prediction: mean of g_cross(0.4), g_same(0.25), g_same(0.25)", predicted_share(rec, curves), (0.4 + 0.05 + 0.05) / 3, 1e-12)
    expect("  exact rule: g_cross(0.5), g_same(0.2) (chi under 0.01), g_same(0.5 capped)", predicted_share(rec, curves, True),
           (0.5 + 0.04 + 0.1) / 3, 1e-12)
    expect("isotonic fit of 1, 3, 2, 4 on x = 0..3", isotonic(np.arange(4.0), np.array([1, 3, 2, 4.0])), [1, 2.5, 2.5, 4], 1e-12)
    expect("isotonic fit with x unsorted", isotonic(np.array([3, 0, 1, 2.0]), np.array([4, 1, 3, 2.0])), [4, 1, 2.5, 2.5], 1e-12)
    expect("fitted scale of y = 0.5 x", scale_fit([0.2, 0.4], [0.1, 0.2])[0], 0.5, 1e-12)
    say(f"   checks {'passed' if ok else 'FAILED'}")
    return ok


def write_predictions(path, say):
    if not os.path.exists(path):
        with open(path, "w") as f:
            f.write(f"Written {stamp()}, before any result of the image run existed.\n\n{PREDICTIONS}")
        say(f"   predictions written to {path}")


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="check", choices=("check", "blend", "sample", "report", "all", "smoke"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sets", default=",".join(CLASS_SETS))
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    prefix = "image_smoke_" if args.stage == "smoke" else "image_"
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say(f"Experiment A, image run, stage {args.stage} ({stamp()}, {torch.get_num_threads()} threads)")
    t0 = time.time()
    if not check(say):
        sys.exit("checks failed: nothing run")
    say(f"   checks took {time.time() - t0:.0f} s")
    pred_path = out("predictions.txt")
    write_predictions(pred_path, say)
    sets = [s for s in args.sets.split(",") if s]
    if args.stage == "check":
        return
    if args.stage == "smoke":
        for f in ("blend.json", "runs.json"):
            if os.path.exists(out(f, prefix)):
                os.remove(out(f, prefix))
        sets = ["sneaker_boot"]
        t1 = time.time()
        stage_blend(sets, prefix, say, False, n_per=100)
        t2 = time.time()
        stage_sample(sets, prefix, say, False, sizes=(SIZES[0],), onset_idx=(2, 6), n_starts=12, draws=2)
        t3 = time.time()
        stage_report(prefix, out("report.txt", prefix), pred_path)
        say(f"   smoke: 5a {t2 - t1:.0f} s, 5b {t3 - t2:.0f} s, report {time.time() - t3:.0f} s")
        # timing probe: 100 tracked Heun steps on one full batch at each list size, then the full grid's estimate
        S = load_set("sneaker_boot")
        per = {}
        for n in SIZES:
            Y, lab = S["lists"][n]
            E = esf.EmpiricalScore(Y, lab, 2)
            h = nn_half_median(S["lists"][1000][0])
            tb = time.time()
            _, _, _, _, steps = integrate_track(E, Y[torch.arange(BATCH) % len(Y)] + h * torch.randn(BATCH, 784), h,
                                                rho=h / math.e)
            per[n] = (time.time() - tb) / steps
            say(f"   timing probe: one tracked Heun step, batch {BATCH}, list {len(Y)}: {per[n] * 1000:.1f} ms")
        batches = math.ceil(2 * SIZES[0] * DRAWS / BATCH)
        est = 0.0
        for name in CLASS_SETS:
            hs = nn_half_median(load_set(name)["lists"][1000][0])
            steps = sum(len(sigma_grid(r0)) - 1 for r0 in hs * np.geomspace(ONSET_LO, ONSET_HI, N_ONSETS))
            est += sum(steps * batches * per[n] for n in SIZES)
            say(f"   {name}: h = {hs:.3f}, {steps} steps over the 8 onsets")
        say(f"   estimate for the full 5b grid ({len(CLASS_SETS) * len(SIZES) * N_ONSETS} cells, {2 * SIZES[0] * DRAWS} "
            f"samples each): {est / 60:.0f} min, plus about 1 min per class set for 5a")
        with open(out("log.txt", prefix), "w") as f:
            f.write("\n".join(lines) + "\n")
        return
    if args.stage in ("blend", "all"):
        stage_blend(sets, prefix, say, args.resume)
    if args.stage in ("sample", "all"):
        stage_sample(sets, prefix, say, args.resume)
    if args.stage in ("report", "all"):
        stage_report(prefix, out("report.txt", prefix), pred_path)
    with open(out(f"log_{args.stage}.txt", prefix), "a") as f:
        f.write("\n".join(lines) + "\n")
    say(f"done in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
