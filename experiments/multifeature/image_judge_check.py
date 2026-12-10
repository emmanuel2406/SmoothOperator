"""Experiment A, check of the image judge on close class pairs. Post hoc to the three image runs; runs no sampler.

The audit of the image runs (REFRAME_3_alignment.md, Section 10, "Audit of the two image runs"; out/image_audit.txt)
found that for close class pairs the judge calls some outputs a change of class although they carry no weight on
other-class images, and fails to call a change in many outputs that are almost wholly other-class images. This file
asks whether that is the judge's error or real ambiguity of the images, by scoring the same images with a second judge.

Pairs. Close: T-shirt/Shirt (run 2), Pullover/Coat (run 1), Coat/Shirt and Sandal/Sneaker (run 3). Controls, far:
Sandal/Dress (run 2), Bag/Ankle boot (run 3). Lists, reserved images, old judges and the invalid rule are image_run.py's,
called unchanged with each run's own class sets and seed.

The new judge. MEMBERS networks of the old judge's architecture (experiments/fmnist/classifier.py::SmallCNN) per class
pair, each trained on the same reserved images as the old judge of that pair (the first 1200 of the 1500 reserved per
class; the last 300 per class stay held out), EPOCHS epochs instead of 10, with shifts of up to 2 pixels and
left-right flips, each with its own seed. The judge's probability is the mean of the members'. Design chosen on an
inner split of the reserved training images (1000 / 200 per class) before anything else; no list image and no blend
was used for it. On that split it was the best of four designs and still only 0 to 3 points above the old recipe
(old recipe 0.855 / 0.913 / 0.878 / 0.973 for T-shirt/Shirt, Pullover/Coat, Coat/Shirt, Sandal/Sneaker; this design
0.865 / 0.913 / 0.905 / 0.978; one network on all ten classes, plain or wider, 0.863 to 0.865 / 0.915 to 0.918 /
0.893 to 0.903 / 0.963 to 0.975). The members are also used one by one, as judges that differ only by seed.

Stages:
  reference  old judge only: the two numbers per pair from the saved samples, and the check of the rebuild
             (sampler outputs as fixed blends, against the saved example outputs and the saved verdicts)
  predict    writes out/image_judge_predictions.txt; refuses once a result of the new judge exists. Commit it first.
  all        trains the new judge (or loads it), scores, writes out/image_judge_check.txt and .json; refuses without
             the predictions file
  selftest   the whole of `all` on two pairs with the OLD judge standing in for the new one (so nothing new is
             scored): every ratio must be 1 and every old case must come back. Writes nothing.

  .venv/bin/python experiments/multifeature/image_judge_check.py --stage reference
  .venv/bin/python experiments/multifeature/image_judge_check.py --stage predict
  .venv/bin/python experiments/multifeature/image_judge_check.py --stage all
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import image_run as ir  # noqa: E402
import image_confirm as ic  # noqa: E402
import image_sizes as isz  # noqa: E402
import classifier  # noqa: E402  experiments/fmnist (path set by image_run)

RUNS = {"image_": (dict(ic.RUN1_SETS), ir.SEED), "image2_": (dict(ic.CONFIRM_SETS), ic.CONFIRM_SEED),
        "image3_": (dict(isz.SETS), isz.SEED3)}
PAIRS = {"tshirt_shirt": ("image2_", "close"), "pullover_coat": ("image_", "close"), "coat_shirt": ("image3_", "close"),
         "sandal_sneaker": ("image3_", "close"), "sandal_dress": ("image2_", "far"), "bag_boot": ("image3_", "far")}
MEMBERS, EPOCHS, BATCH, LR = 3, 40, 128, 2e-3
JUDGE_SEED = 20261209
W = (0.25, 0.5, 0.75, 1.0)
N_LIST = 1000                                   # blends: every image of the 1000-per-class list
TOL_W = 0.005                                   # rebuild: saved exact weights within this of the fixed blend's
TOL_PIX, TOL_AGREE = 0.02, 0.99                 # rebuild holds: largest pixel difference, old judge's agreement
CHI_BINS = ((-1, 0.01), (0.01, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 2))
BETA_BINS = ((-1, 0.01), (0.01, 0.1), (0.1, 0.3), (0.3, 0.51))
A_BIN = dict(chi_max=0.01, beta_lo=0.3, beta_hi=0.51)   # same-class blends: no other-class weight, beta 0.3 to 0.5
B_CHI = 0.9                                     # outputs with at least this other-class weight
RHO_MAX, P_MAX = 0.8, 0.01                      # the new judge is materially stronger: error ratio at most, and p below
Q_ERR, Q_AMB = 2 / 3, 1 / 3
FAR_A, FAR_B = 0.01, 0.95
BOOT = 1000
NAN = float("nan")


def path(name):
    return os.path.join(ir.OUT, "image_judge_" + name)


def use_run(prefix):
    ir.CLASS_SETS, ir.SEED = dict(RUNS[prefix][0]), RUNS[prefix][1]      # image_run reads both at call time


# ------------------------------------------------------------------ the new judge
def augment(x, g):
    """Shift by up to 2 pixels each way (background -1 fills in) and flip left-right with probability 1/2."""
    B = len(x)
    p = F.pad(x, (2, 2, 2, 2), value=-1.0)
    oy, ox = torch.randint(0, 5, (B,), generator=g), torch.randint(0, 5, (B,), generator=g)
    ar = torch.arange(28)
    r = (oy[:, None] + ar)[:, :, None]
    c = torch.where((torch.rand(B, generator=g) < 0.5)[:, None], ox[:, None] + 27 - ar, ox[:, None] + ar)[:, None, :]
    return p[torch.arange(B)[:, None, None], 0, r, c][:, None]


def train_member(S, seed):
    """image_run.train_judge's data and network; more epochs, augmentation, its own seed."""
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    X, Y, per = S["res_x"].reshape(-1, 1, 28, 28), S["res_y"], ir.N_RES
    tr = torch.cat([torch.arange(c * per, c * per + per - ir.N_HOLD) for c in range(S["k"])])
    m = classifier.SmallCNN(S["k"])
    opt = torch.optim.Adam(m.parameters(), LR)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, LR, total_steps=EPOCHS * ((len(tr) + BATCH - 1) // BATCH))
    for _ in range(EPOCHS):
        m.train()
        perm = tr[torch.randperm(len(tr), generator=g)]
        for i in range(0, len(perm), BATCH):
            j = perm[i:i + BATCH]
            loss = F.cross_entropy(m(augment(X[j], g)), Y[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    return m.eval()


def get_members(name, S, say):
    p = path(f"check_judge_{name}.pt")
    cfg = [MEMBERS, EPOCHS, BATCH, LR, JUDGE_SEED]
    if os.path.exists(p):
        ck = torch.load(p, map_location="cpu")
        assert ck["config"] == cfg, "saved judge was made with another configuration"
        ms = []
        for sd in ck["states"]:
            m = classifier.SmallCNN(S["k"])
            m.load_state_dict(sd)
            ms.append(m.eval())
        return ms
    t0 = time.time()
    ms = [train_member(S, JUDGE_SEED + 100 * list(PAIRS).index(name) + k) for k in range(MEMBERS)]
    torch.save(dict(states=[m.state_dict() for m in ms], config=cfg), p + ".tmp")
    os.replace(p + ".tmp", p)
    say(f"   new judge {name}: {MEMBERS} networks, {EPOCHS} epochs each on {S['k'] * (ir.N_RES - ir.N_HOLD)} reserved images ({time.time() - t0:.0f} s)")
    return ms


class Judges:
    """The run's own judge ("old") and, when given, the new judge's networks: "new" is their mean probability,
    "m0", "m1", ... each network alone. Calling it on flat images returns name -> (class, top probability)."""

    def __init__(self, old, members=()):
        self.old, self.members = old, list(members)
        self.names = ["old"] + (["new"] + [f"m{k}" for k in range(len(self.members))] if self.members else [])

    @torch.no_grad()
    def __call__(self, x, batch=2000):
        res = {"old": ir.judge(self.old, x)}
        if self.members:
            ps = []
            for i in range(0, len(x), batch):
                xb = x[i:i + batch].clamp(-1, 1).reshape(-1, 1, 28, 28)        # as image_run.judge
                ps.append(torch.stack([torch.softmax(m(xb), 1) for m in self.members]))
            p = torch.cat(ps, 1)
            for k in range(len(self.members)):
                t, c = p[k].max(1)
                res[f"m{k}"] = (c, t)
            t, c = p.mean(0).max(1)
            res["new"] = (c, t)
        return res


def binom_two_sided(a, b):
    """Exact two-sided p of a against b discordant counts under equal chances."""
    n, k = a + b, min(a, b)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def accuracy_block(S, jd, saved_acc):
    """Held-out accuracy of both judges: the 300 reserved images per class no judge trained on, and the 3000-per-class
    list (no judge ever trained on a list image)."""
    per = ir.N_RES
    ho = torch.cat([torch.arange(c * per + per - ir.N_HOLD, (c + 1) * per) for c in range(S["k"])])
    yr = S["res_y"][ho]
    Yl, ll = S["lists"][3000]
    rr, rl = jd(S["res_x"][ho]), jd(Yl)
    acc = lambda r, y: float((r[0] == y).float().mean())
    res = dict(old_saved=saved_acc, n_res=len(ho), n_list=len(Yl))
    for nm in ("old", "new"):
        res[nm + "_res"], res[nm + "_list"] = acc(rr[nm], yr), acc(rl[nm], ll)
    ms = [nm for nm in jd.names if nm.startswith("m")]
    res["single_res"], res["single_list"] = float(np.mean([acc(rr[m], yr) for m in ms])), float(np.mean([acc(rl[m], ll) for m in ms]))
    ro, rn = rl["old"][0] == ll, rl["new"][0] == ll
    res["only_old"], res["only_new"] = int((ro & ~rn).sum()), int((rn & ~ro).sum())
    res["p"] = binom_two_sided(res["only_old"], res["only_new"])
    res["rho"] = (1 - res["new_list"]) / max(1 - res["old_list"], 1e-12)
    res["stronger"] = bool(res["rho"] <= RHO_MAX and res["p"] < P_MAX)
    return res


# ------------------------------------------------------------------ 2a: half blends
def partners(S, n, rows, seed):
    Y, lab = S["lists"][n]
    i_same, i_near = ir.nearest_split(Y, lab, rows)
    g = torch.Generator().manual_seed(seed)
    i_rand = torch.empty(len(rows), dtype=torch.long)
    for c in range(S["k"]):                              # as image_confirm.blend_set
        m = lab[rows] == c
        pool = torch.nonzero(lab != c).flatten()
        i_rand[m] = pool[torch.randint(len(pool), (int(m.sum()),), generator=g)]
    return dict(same=i_same, near=i_near, rand=i_rand)


def blend_scores(S, jd, n, rows, part, names=("old", "new")):
    """Per judge, partner kind and weight: share judged as changed (src), with a confidence drop (val), either (inv).
    For same-class partners at weight 0.5 also the split by whether the judge reads the two unblended images alike."""
    Y, _ = S["lists"][n]
    read = jd(Y)
    y = Y[rows]
    res = {nm: {} for nm in names}
    for kind, idx in part.items():
        for w in W:
            out = jd(ir.blend(y, Y[idx], w))
            for nm in names:
                jc, jt = read[nm]
                s, v = ir.invalid_rule(jc[rows], jt[rows], *out[nm])
                res[nm].setdefault(kind, {})[str(w)] = dict(src=float(s.float().mean()), val=float(v.float().mean()),
                                                            inv=float((s | v).float().mean()))
                if kind == "same" and w == 0.5:
                    alike = jc[idx] == jc[rows]
                    res[nm]["same_split"] = dict(
                        apart=float((~alike).float().mean()), n_flips=int(s.sum()),
                        inherited=float((s & ~alike).sum() / max(int(s.sum()), 1)), created=float(s[alike].float().mean()))
    return res


# ------------------------------------------------------------------ 2b: sampler outputs rebuilt as fixed blends
def cells_of(prefix, name):
    runs = json.load(open(ir.out("runs.json", prefix)))
    cs = sorted((c for c in runs["cells"].values() if c["set"] == name), key=lambda c: (c["size"], c["onset_i"]))
    return runs, cs


def rebuild_pair(name, S, jd):
    """Every cell of a pair. Returns per-sample arrays pooled over cells: the saved quantities, the mask of samples
    rebuilt, and per judge its verdicts on the rebuilt outputs and how it reads the real images involved. Also the
    rebuild's differences from the saved example outputs and from the saved verdicts."""
    prefix = PAIRS[name][0]
    runs, cs = cells_of(prefix, name)
    cfg = runs["config"]
    starts, z = ir.starts_and_noise(cfg["n_starts"], cfg["draws"], S["k"], ir.SEED + ir.CLASS_SETS_ORDER(name))
    keys = ("chi", "beta", "src", "val", "nswitch", "start_cls", "start_j")
    P = {k: [] for k in keys + ("ok",)}
    J = {nm: {k: [] for k in ("src", "val", "apart", "heavy_alike")} for nm in jd.names}
    diff = dict(plain=0.0, noise=0.0, used=0.0, n_examples=0, start_top=0.0)
    read = {}
    for c in cs:
        n, r0 = c["size"], c["r0"]
        rec = dict(np.load(os.path.join(ir.out("raw", prefix), ir.cell_key(name, n, c["onset_i"]) + ".npz")))
        Y, lab = S["lists"][n]
        assert (rec["start_cls"] == starts[:, 0].numpy()).all() and (rec["start_j"] == starts[:, 1].numpy()).all()
        s_pos = ir.list_pos(n, torch.from_numpy(rec["start_cls"]), torch.from_numpy(rec["start_j"]), ir.SIZES[0])
        i1, i2 = torch.from_numpy(rec["i1"]), torch.from_numpy(rec["i2"])
        lam, a0 = torch.from_numpy(rec["lam_hat"]), torch.from_numpy(rec["a0"])
        ok = ((rec["nswitch"] == 0) & (np.abs(rec["chi"] - rec["chi_hat"]) <= TOL_W)
              & (np.abs(rec["beta"] - np.minimum(rec["lam_hat"], 1 - rec["lam_hat"])) <= TOL_W))
        b = lam[:, None] * Y[i1] + (1 - lam[:, None]) * Y[i2]
        x0 = Y[s_pos] + r0 * z
        cand = dict(plain=b, noise=b + a0[:, None] * r0 * z, used=b + a0[:, None] * (x0 - b))
        ex = torch.from_numpy(rec["examples"].astype(np.float32))
        m = torch.from_numpy(ok[:len(ex)])
        if m.any():
            for k, v in cand.items():
                diff[k] = max(diff[k], float((v[:len(ex)][m] - ex[m]).abs().max()))
            diff["n_examples"] += int(m.sum())
        for k in keys:
            P[k].append(rec[k])
        P["ok"].append(ok)
        if n not in read:
            read[n] = jd(Y)
        out = jd(cand["used"])
        heavy = torch.where(lam >= 0.5, i1, i2)
        for nm in jd.names:
            jc, jt = read[n][nm]
            s, v = ir.invalid_rule(jc[s_pos], jt[s_pos], *out[nm])
            J[nm]["src"].append(s.numpy())
            J[nm]["val"].append(v.numpy())
            J[nm]["apart"].append(((jc[i1] != jc[s_pos]) | (jc[i2] != jc[s_pos])).numpy())
            J[nm]["heavy_alike"].append((jc[heavy] == jc[s_pos]).numpy())
        diff["start_top"] = max(diff["start_top"], float(np.abs(read[n]["old"][1][s_pos].numpy() - rec["start_top"]).max()))
    P = {k: np.concatenate(v) for k, v in P.items()}
    J = {nm: {k: np.concatenate(v) for k, v in d.items()} for nm, d in J.items()}
    ok = P["ok"]
    diff["agree_src"] = float((J["old"]["src"][ok] == P["src"][ok]).mean())
    diff["agree_val"] = float((J["old"]["val"][ok] == P["val"][ok]).mean())
    diff["share_rebuilt"] = float(ok.mean())
    diff["share_noswitch"] = float((P["nswitch"] == 0).mean())
    return P, J, diff


def rebuild_holds(diff):
    return bool(diff["used"] <= TOL_PIX and min(diff["agree_src"], diff["agree_val"]) >= TOL_AGREE)


def bin_masks(P):
    a = (P["chi"] < A_BIN["chi_max"]) & (P["beta"] >= A_BIN["beta_lo"]) & (P["beta"] < A_BIN["beta_hi"])
    return a, P["chi"] >= B_CHI


def share(x, m):
    return float(x[m].mean()) if m.any() else NAN


def two_numbers(P, J):
    """A = share of same-class blends judged as changed, B = share of outputs with at least 0.9 other-class weight
    judged as changed: saved (all samples), and each judge on the rebuilt samples. With the new judge also the ratios
    new / old (intervals from resampling the 200 start images, all their draws, cells and list sizes kept together),
    the split of the old judge's cases, and how far judges that differ only by seed agree."""
    a, b = bin_masks(P)
    ok = P["ok"]
    a, b = a & ok, b & ok
    A0, B0 = bin_masks(P)
    res = dict(n_a=int(A0.sum()), n_b=int(B0.sum()), n_a_rb=int(a.sum()), n_b_rb=int(b.sum()),
               a_saved=share(P["src"], A0), b_saved=share(P["src"], B0))
    for nm, d in J.items():
        res["a_" + nm], res["b_" + nm] = share(d["src"], a), share(d["src"], b)
        res["a_val_" + nm], res["b_val_" + nm] = share(d["val"], a), share(d["val"], b)
        res["a_apart_" + nm] = share(d["apart"], a)                                 # real images not all read alike
        res["a_inherited_" + nm] = share(d["apart"], a & d["src"])                  # ... among the changes
        res["a_created_" + nm] = share(d["src"], a & ~d["apart"])                   # changes where all are read alike
        res["b_heavy_alike_" + nm] = share(d["heavy_alike"], b & ~d["src"])
    if "new" not in J:
        return res
    o, nw = J["old"], J["new"]
    res["ratio_a"] = res["a_new"] / res["a_old"] if res["a_old"] > 0 else NAN
    res["ratio_b"] = (1 - res["b_new"]) / (1 - res["b_old"]) if res["b_old"] < 1 else NAN
    _, gi = np.unique(P["start_cls"] * 1000 + P["start_j"], return_inverse=True)
    cnt = lambda m: np.bincount(gi, m.astype(float), minlength=gi.max() + 1)
    fa = {nm: cnt(a & J[nm]["src"]) for nm in ("old", "new")}
    ub = {nm: cnt(b & ~J[nm]["src"]) for nm in ("old", "new")}
    rng = np.random.default_rng(0)
    ra, rb = [], []
    for _ in range(BOOT):
        i = rng.integers(0, len(fa["old"]), len(fa["old"]))
        if fa["old"][i].sum() > 0:
            ra.append(fa["new"][i].sum() / fa["old"][i].sum())
        if ub["old"][i].sum() > 0:
            rb.append(ub["new"][i].sum() / ub["old"][i].sum())
    res["ratio_a_ci"] = [float(np.percentile(ra, q)) for q in (2.5, 97.5)] if ra else [NAN, NAN]
    res["ratio_b_ci"] = [float(np.percentile(rb, q)) for q in (2.5, 97.5)] if rb else [NAN, NAN]
    # the old judge's cases, one by one, under the new judge
    ca = a & o["src"]
    res["a_cases"] = int(ca.sum())
    res["a_f_own"] = share(~nw["src"], ca)                          # the new judge calls no change
    res["a_f_real"] = share(nw["src"] & nw["apart"], ca)            # it calls one, and reads the real images apart
    res["a_f_made"] = share(nw["src"] & ~nw["apart"], ca)           # it calls one, and reads the real images alike
    cb = b & ~o["src"]
    res["b_cases"] = int(cb.sum())
    res["b_f_own"] = share(nw["src"], cb)                           # the new judge calls a change
    res["b_f_real"] = share(~nw["src"] & nw["heavy_alike"], cb)     # no change; heavier real image read as the start
    res["b_f_made"] = share(~nw["src"] & ~nw["heavy_alike"], cb)
    # judges that differ only by seed
    ms = [nm for nm in J if nm.startswith("m")]
    pa = [share(J[k]["src"], a & J[j]["src"]) for j in ms for k in ms if j != k]
    pb = [share(~J[k]["src"], b & ~J[j]["src"]) for j in ms for k in ms if j != k]
    mean = lambda v: float(np.mean([x for x in v if x == x])) if any(x == x for x in v) else NAN
    res["a_stable"], res["b_stable"] = mean(pa), mean(pb)
    res["a_single"] = float(np.mean([res["a_" + m] for m in ms]))
    res["b_single"] = float(np.mean([res["b_" + m] for m in ms]))
    return res


def reading(ratio, ci, acc):
    """The first reading of one number, by the rule of out/image_judge_predictions.txt. Returns (words, q)."""
    if not acc["stronger"]:
        return "undecided (the new judge is not materially stronger for this pair)", NAN
    if ratio != ratio:
        return "undecided (no cases)", NAN
    rho = acc["rho"]
    q = (1 - ratio) / (1 - rho)
    word = "mostly judge error" if q >= Q_ERR else "real ambiguity" if q <= Q_AMB else "mixed"
    if ci[0] <= 1 - Q_ERR * (1 - rho) and ci[1] >= 1 - Q_AMB * (1 - rho):
        word += " by the point value, but undecided: the interval covers both readings"
    return word, q


def thirds(x, low, high, mid="mixed"):
    return high if x >= Q_ERR else low if x <= Q_AMB else mid


def bins_table(P, J, say):
    ok = P["ok"]

    def row(label, m):
        say(f"      {label:<18} n {int(m.sum()):>6}  saved {share(P['src'], m):.3f} / {share(P['val'], m):.3f}   rebuilt {int((m & ok).sum()):>6}   "
            + "   ".join(f"{nm} {share(J[nm]['src'], m & ok):.3f} / {share(J[nm]['val'], m & ok):.3f}" for nm in ("old", "new")))

    say("      (each: share judged as changed / share with a confidence drop; 'saved' = the run's own verdicts, all samples)")
    for lo, hi in CHI_BINS:
        row(f"chi [{max(lo, 0):.2f}, {min(hi, 1):.2f})", (P["chi"] >= lo) & (P["chi"] < hi))
    say("      no other-class weight (chi < 0.01), by the weight off the largest image:")
    for lo, hi in BETA_BINS:
        row(f"beta [{max(lo, 0):.2f}, {hi:.2f})", (P["chi"] < 0.01) & (P["beta"] >= lo) & (P["beta"] < hi))


# ------------------------------------------------------------------ stages
def load_pair(name, say):
    prefix = PAIRS[name][0]
    use_run(prefix)
    S = ir.load_set(name)
    old, acc = ir.get_judge(name, S, prefix, say)
    return S, old, acc


def stage_reference(say, pairs=tuple(PAIRS)):
    """Old judge only. Returns per pair the two numbers and the rebuild's check."""
    ref = {}
    say("== Reference, old judge only: the two numbers from the saved samples, and the rebuild of sampler outputs")
    say(f"   A = share judged as changed among outputs with no other-class weight (chi < {A_BIN['chi_max']}) and weight "
        f"{A_BIN['beta_lo']} to 0.5 off the largest image; B = the same share among outputs with chi >= {B_CHI}.")
    say(f"   Rebuild: where the nearest pair never changed and the saved exact weights are within {TOL_W} of the onset pair's, "
        "output = b + a0 (x0 - b), with b = lam_hat Y[i1] + (1 - lam_hat) Y[i2] and x0 the noised start from the run's own seed.")
    for name in pairs:
        S, old, acc = load_pair(name, say)
        P, J, diff = rebuild_pair(name, S, Judges(old))
        t = two_numbers(P, J)
        ref[name] = dict(acc=acc, diff=diff, holds=rebuild_holds(diff), **{k: t[k] for k in (
            "n_a", "n_b", "n_a_rb", "n_b_rb", "a_saved", "b_saved", "a_old", "b_old")})
        say(f"   {name:<15} ({PAIRS[name][1]}, old judge {acc:.3f}): A {t['a_saved']:.3f} (n {t['n_a']}), B {t['b_saved']:.3f} (n {t['n_b']}); "
            f"on the rebuilt samples A {t['a_old']:.3f} (n {t['n_a_rb']}), B {t['b_old']:.3f} (n {t['n_b_rb']})")
        say(f"      rebuild: {diff['share_rebuilt']:.3f} of all samples ({diff['share_noswitch']:.3f} never changed pair); on "
            f"{diff['n_examples']} saved example outputs the largest pixel difference is {diff['used']:.4f} (the bare blend b: "
            f"{diff['plain']:.4f}; b + a0 r0 z: {diff['noise']:.4f}); the old judge on the rebuilt outputs agrees with the saved "
            f"verdicts in {diff['agree_src']:.4f} (class change) and {diff['agree_val']:.4f} (confidence drop); start confidence "
            f"differs by at most {diff['start_top']:.1e} -> {'holds' if ref[name]['holds'] else 'DOES NOT HOLD'}")
    return ref


def predictions_text(ref):
    close = [n for n in PAIRS if PAIRS[n][1] == "close"]
    rows = "\n".join(f"      {n:<15} old judge accuracy {ref[n]['acc']:.3f}   A_old {ref[n]['a_saved']:.3f} (rebuilt subset "
                     f"{ref[n]['a_old']:.3f})   B_old {ref[n]['b_saved']:.3f} (rebuilt subset {ref[n]['b_old']:.3f})" for n in PAIRS)
    rb = "\n".join(f"      {n:<15} pixel difference {ref[n]['diff']['used']:.4f}, agreement "
                   f"{min(ref[n]['diff']['agree_src'], ref[n]['diff']['agree_val']):.4f}, {ref[n]['diff']['share_rebuilt']:.2f} of samples rebuilt, "
                   f"{ref[n]['n_a_rb']} of {ref[n]['n_a']} in A, {ref[n]['n_b_rb']} of {ref[n]['n_b']} in B -> "
                   f"{'holds' if ref[n]['holds'] else 'DOES NOT HOLD'}" for n in PAIRS)
    return f"""\
CRITERIA for the check of the image judge (image_judge_check.py). Fixed before anything was scored with the new judge:
it had not been trained in its final form, and no blend, no sampler output and no list image had been shown to any
version of it. Its design was chosen on an inner split of the reserved training images only (see the script's
header): there it was 0 to 3 points above the old recipe, so a clearly stronger judge is NOT expected, and the
criteria say what follows in that case.
The old values below are the old judges', from the saved samples (the first two also in out/image_audit.txt).

The two numbers, per close pair ({', '.join(close)}):
   A = share judged as a change of class among outputs with no other-class weight (chi < {A_BIN['chi_max']}) and weight
       {A_BIN['beta_lo']} to 0.5 off the largest image ("same-class blends").
   B = share judged as a change of class among outputs with at least {B_CHI} of their weight on other-class images.
{rows}
   The new judge scores the rebuilt samples only, so every comparison is old against new on that same subset.

First reading: does the number move with the judge's accuracy?
   rho = (new judge's error) / (old judge's error) on the pair's 3000-per-class list: 6000 images no judge trained on.
   If the old numbers are the judge's errors they should shrink with its error on real images, to first order
   A_new / A_old = rho and (1 - B_new) / (1 - B_old) = rho. (This proportionality is my assumption, not a derived law.)
   If they are real ambiguity of the images, a better judge leaves them where they are: both ratios 1.
   q = (1 - ratio) / (1 - rho), the share of the judge-error prediction that is seen.
      q >= {Q_ERR:.2f} "mostly judge error";  q <= {Q_AMB:.2f} "real ambiguity";  between "mixed".  A and B each get a reading.
   The cut-offs split the distance between the two predictions in thirds: a convention, set here.
   Undecided for a pair when the new judge is not materially stronger there: rho > {RHO_MAX} (under a fifth of the errors
   removed), or the paired test of the two judges on the 6000 list images gives p >= {P_MAX}. Also marked undecided
   when the 95% interval of the ratio (resampling the 200 start images) covers both cut-offs.
   If no close pair has a materially stronger judge, the result of this reading is: a materially better judge cannot
   be had from the reserved images, and comparing two judges' accuracy cannot separate the readings.

Second reading, which needs no stronger judge: the old judge's cases, one by one, under the new judge.
   Each same-class blend the OLD judge called a change (the cases behind A_old) falls in one of three groups:
      own   the new judge calls no change. The old judge's own error.
      real  the new judge calls a change, and it does not read the real images involved (the start and the two
            blended list images) as one class. Blending made nothing: the change is how the judge reads real images
            of this pair, either its error or a real image that looks like the other class. This check cannot say
            which of those two.
      made  the new judge calls a change although it reads all the real images involved as one class. The blend
            itself is read as the other class.
   made >= {Q_ERR:.2f} of the cases: "blends of close classes are ambiguous even inside a class".
   made <= {Q_AMB:.2f}: "the earlier figure was not ambiguity made by blending" (it was own + real).  Between: mixed.
   Beside it, the new judge's rate of "made" changes over all same-class blends, to set against the far pairs'.
   Seen before this file was written, in the script's self-test, where the OLD judge stands in for the new one: for
   T-shirt/Shirt 0.94 of the old judge's cases are ones where it reads the real images apart itself. So "not made
   by blending" is the expected outcome there; what is open is whether a second judge, trained apart, calls the same
   cases, and what the other three pairs show (not looked at).
   The same for B: each output with chi >= {B_CHI} the old judge did NOT call a change is
      own   the new judge calls a change;
      real  it calls none, and reads the heavier of the two real images in the start's class (a real other-class
            image that both judges put in the start's class: a look-alike, misread or truly ambiguous);
      made  it calls none although it reads the heavier image in the other class.
   own >= {Q_ERR:.2f}: "the shortfall was the old judge's own error".  real >= {Q_ERR:.2f}: "the shortfall comes from real
   other-class images that judges read as the start's class".  Otherwise mixed.

Third reading: seed noise. The new judge's {MEMBERS} networks differ only by seed. Among same-class blends one network calls a
   change, the share another also calls a change (mean over ordered pairs of networks), against one network's base
   rate. >= {Q_ERR:.2f}: the verdict belongs to the image, not to the seed. <= {Q_AMB:.2f}: mostly seed noise. Same for the shortfall
   in B. Agreement across seeds does not show a verdict is right: networks trained on the same images share errors.

Controls. For the far pairs (Sandal/Dress, Bag/Ankle boot) the new judge must give A <= {FAR_A} and B >= {FAR_B}; if not,
it is suspect and no reading is drawn from it.

The rebuild is used only if, for every pair, the largest pixel difference on the saved example outputs is at most
{TOL_PIX} (pixel range 2) and the old judge's verdicts on the rebuilt outputs agree with the saved ones in at least
{TOL_AGREE} of the samples. Checked with the old judge before this file was written:
{rb}

Not decided by any rule: the shares with a confidence drop. The new judge averages {MEMBERS} networks, so its confidence is
not on the old judge's scale and the 0.8 threshold does not mean the same. They are reported only. The half blends
of part 2a (nearest same-class, nearest other-class, random other-class partner, every image of the {N_LIST}-per-class
list) are reported with the same splits and carry no rule of their own.

What the write-up may then say about a close pair:
   "Same-class blends stay in class; the earlier figure was judge error": A reads "mostly judge error" in the first
      reading, or, where that is undecided, "made" <= {Q_AMB:.2f} in the second.
   "Blends of close classes are ambiguous even inside a class": "made" >= {Q_ERR:.2f} in the second reading and the verdicts
      hold across seeds (third reading >= {Q_ERR:.2f}).
   Anything else: say plainly that the check could not decide.
"""


def stage_all(say, ref, pairs=tuple(PAIRS), stand_in=False):
    R = {}
    say("")
    say("== 1. The new judge against the old: held-out accuracy")
    say(f"   new judge, per pair: the mean of {MEMBERS} networks (SmallCNN), {EPOCHS} epochs with shifts and flips, trained on the same "
        "1200 reserved images per class as the old judge (which had 10 epochs, no augmentation, one network).")
    loaded = {}
    for name in pairs:
        S, old, acc = load_pair(name, say)
        jd = Judges(old, [old] * MEMBERS if stand_in else get_members(name, S, say))
        loaded[name] = (S, jd)
        a = accuracy_block(S, jd, acc)
        R[name] = dict(kind=PAIRS[name][1], acc=a)
        say(f"   {name:<15} ({PAIRS[name][1]}): {a['n_res']} reserved held-out images: old {a['old_res']:.4f} (saved {a['old_saved']:.4f}), "
            f"new {a['new_res']:.4f} (one network {a['single_res']:.4f});  {a['n_list']} list images: old {a['old_list']:.4f}, new "
            f"{a['new_list']:.4f} (one network {a['single_list']:.4f}); only old right {a['only_old']}, only new right {a['only_new']}, "
            f"p = {a['p']:.2g}; error ratio rho = {a['rho']:.3f} -> {'materially stronger' if a['stronger'] else 'NOT materially stronger'}")
    R["any_stronger"] = any(R[n]["acc"]["stronger"] for n in pairs if PAIRS[n][1] == "close")
    say(f"   a materially stronger judge (rho <= {RHO_MAX}, p < {P_MAX}) for at least one close pair: {'yes' if R['any_stronger'] else 'NO'}")
    say("")
    say(f"== 2a. Half blends at {N_LIST} per class, every list image: share judged as changed / with a confidence drop, by partner weight")
    for name in pairs:
        S, jd = loaded[name]
        use_run(PAIRS[name][0])
        rows = ir.blend_rows(S, N_LIST, N_LIST)
        R[name]["blend"] = blend_scores(S, jd, N_LIST, rows, partners(S, N_LIST, rows, 0))
        say(f"   {name} ({PAIRS[name][1]}), {len(rows)} images")
        for kind, lab in (("same", "nearest same-class"), ("near", "nearest other-class"), ("rand", "random other-class")):
            for nm in ("old", "new"):
                b = R[name]["blend"][nm][kind]
                say(f"      {lab:<20} {nm}  " + "   ".join(f"{w}: {b[str(w)]['src']:.3f} / {b[str(w)]['val']:.3f}" for w in W))
        for nm in ("old", "new"):
            s = R[name]["blend"][nm]["same_split"]
            say(f"      same-class half blends, {nm} judge: the two images read in different classes in {s['apart']:.3f} of pairs; of the "
                f"{s['n_flips']} changes {s['inherited']:.3f} are of such pairs; changes where both are read alike: {s['created']:.4f}")
    say("")
    say("== 2b. Sampler outputs rebuilt as fixed blends, by other-class weight chi and by weight off the largest image beta")
    if not all(ref[n]["holds"] for n in pairs):
        say("   the rebuild does not hold for every pair: part 2b and the two numbers are dropped")
        return R
    for name in pairs:
        S, jd = loaded[name]
        use_run(PAIRS[name][0])
        P, J, diff = rebuild_pair(name, S, jd)
        R[name]["two"] = two_numbers(P, J)
        say(f"   {name} ({PAIRS[name][1]}): {diff['share_rebuilt']:.3f} of {len(P['ok'])} samples rebuilt")
        bins_table(P, J, say)
    say("")
    say("== 3. The two numbers, old judge against new, on the rebuilt samples")
    far_ok = True
    for name in pairs:
        t, a = R[name]["two"], R[name]["acc"]
        say(f"   {name} ({PAIRS[name][1]}; error ratio rho {a['rho']:.3f}, {'materially stronger' if a['stronger'] else 'not materially stronger'})")
        say(f"      A, same-class blends judged as changed: saved {t['a_saved']:.3f} (n {t['n_a']}); rebuilt (n {t['n_a_rb']}): old {t['a_old']:.3f}, "
            f"new {t['a_new']:.3f}, one network {t['a_single']:.3f}; ratio new / old {t['ratio_a']:.3f} [{t['ratio_a_ci'][0]:.3f}, {t['ratio_a_ci'][1]:.3f}]")
        say(f"      B, outputs with chi >= {B_CHI} judged as changed: saved {t['b_saved']:.3f} (n {t['n_b']}); rebuilt (n {t['n_b_rb']}): old {t['b_old']:.3f}, "
            f"new {t['b_new']:.3f}, one network {t['b_single']:.3f}; ratio of the shortfalls {t['ratio_b']:.3f} [{t['ratio_b_ci'][0]:.3f}, {t['ratio_b_ci'][1]:.3f}]")
        say(f"      confidence drops (reported only): A old {t['a_val_old']:.3f}, new {t['a_val_new']:.3f}; B old {t['b_val_old']:.3f}, new {t['b_val_new']:.3f}")
        say(f"      A, the old judge's {t['a_cases']} cases under the new judge: own {t['a_f_own']:.3f}, real {t['a_f_real']:.3f}, made {t['a_f_made']:.3f}. "
            f"New judge over all same-class blends: real images not read as one class in {t['a_apart_new']:.3f}; 'made' changes {t['a_created_new']:.4f} "
            f"(old judge {t['a_created_old']:.4f}); of its own changes {t['a_inherited_new']:.3f} have real images read apart (old {t['a_inherited_old']:.3f})")
        say(f"      B, the old judge's {t['b_cases']} shortfall cases under the new judge: own {t['b_f_own']:.3f}, real {t['b_f_real']:.3f}, made {t['b_f_made']:.3f}")
        say(f"      across seeds: a change one network calls in A, another calls in {t['a_stable']:.3f} (base rate {t['a_single']:.3f}); "
            f"a shortfall in B one network shows, another shows in {t['b_stable']:.3f} (base rate {1 - t['b_single']:.3f})")
        if PAIRS[name][1] == "far":
            good = bool(t["a_new"] <= FAR_A and t["b_new"] >= FAR_B)
            far_ok &= good
            R[name]["control"] = good
            say(f"      control: A_new <= {FAR_A} and B_new >= {FAR_B}: {'passes' if good else 'FAILS'}")
            continue
        V = {}
        for k in ("a", "b"):
            word, q = reading(t["ratio_" + k], t[f"ratio_{k}_ci"], a)
            V["first_" + k] = dict(word=word, q=q)
            say(f"      first reading of {k.upper()}: {word}" + (f" (q = {q:.2f})" if q == q else ""))
        V["second_a"] = thirds(t["a_f_made"], "the earlier figure was not ambiguity made by blending", "blends are ambiguous even inside a class")
        V["second_b"] = ("the shortfall was the old judge's own error" if t["b_f_own"] >= Q_ERR else
                         "the shortfall comes from real other-class images that judges read as the start's class" if t["b_f_real"] >= Q_ERR else "mixed")
        V["third_a"] = thirds(t["a_stable"], "mostly seed noise", "the verdict belongs to the image")
        V["third_b"] = thirds(t["b_stable"], "mostly seed noise", "the verdict belongs to the image")
        for k in ("second_a", "second_b", "third_a", "third_b"):
            say(f"      {k.replace('_', ' reading of ').replace('of a', 'of A').replace('of b', 'of B')}: {V[k]}")
        if V["first_a"]["word"] == "mostly judge error" or (V["first_a"]["word"].startswith("undecided") and t["a_f_made"] <= Q_AMB):
            V["write_up"] = "same-class blends stay in class; the earlier figure was judge error"
        elif t["a_f_made"] >= Q_ERR and t["a_stable"] >= Q_ERR:
            V["write_up"] = "blends of close classes are ambiguous even inside a class"
        else:
            V["write_up"] = "the check could not decide"
        say(f"      what the write-up may say: {V['write_up']}")
        R[name]["verdict"] = V
    R["controls_pass"] = bool(far_ok)
    say(f"   controls: {'pass' if far_ok else 'FAIL: the new judge is suspect, no reading is drawn'}")
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="reference", choices=("reference", "predict", "all", "selftest"))
    args = ap.parse_args()
    os.makedirs(ir.OUT, exist_ok=True)
    torch.set_num_threads(max(torch.get_num_threads(), 8))
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    t0 = time.time()
    pred, res_txt, res_json = path("predictions.txt"), path("check.txt"), path("check.json")
    say(f"Experiment A, check of the image judge, stage {args.stage} ({ir.stamp()}, {torch.get_num_threads()} threads)")
    made = [p for p in [res_txt, res_json] + [path(f"check_judge_{n}.pt") for n in PAIRS] if os.path.exists(p)]
    if args.stage == "predict" and made:
        sys.exit(f"a result of the new judge exists ({made[0]}): the criteria cannot be written now")
    if args.stage == "all" and not os.path.exists(pred):
        sys.exit(f"{pred} is missing: write it with --stage predict and commit it first")
    if args.stage == "selftest":
        pairs = ("tshirt_shirt", "sandal_dress")
        R = stage_all(say, stage_reference(say, pairs), pairs, stand_in=True)
        t, a = R["tshirt_shirt"]["two"], R["tshirt_shirt"]["acc"]
        got = [a["rho"], a["only_old"] + a["only_new"], t["ratio_a"], t["ratio_b"], t["a_f_own"], t["b_f_own"], t["a_stable"], t["b_stable"],
               t["a_f_real"] + t["a_f_made"], abs(t["a_new"] - t["a_single"])]
        want = [1, 0, 1, 1, 0, 0, 1, 1, 1, 0]
        ok = bool(np.allclose(got, want, atol=1e-9))
        say(f"   selftest {'passed' if ok else 'FAILED'}: got {np.round(got, 6).tolist()}, want {want}")
        sys.exit(0 if ok else 1)
    ref = stage_reference(say)
    if args.stage == "predict":
        with open(pred, "w") as f:
            f.write(f"Written {ir.stamp()}, before anything was scored with the new judge.\n\n{predictions_text(ref)}")
        say(f"   criteria written to {pred}")
    if args.stage == "all":
        R = stage_all(say, ref)
        ir.atomic_json(dict(reference=ref, results=R), res_json)
        say(f"done in {time.time() - t0:.0f} s")
        with open(res_txt, "w") as f:
            f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
