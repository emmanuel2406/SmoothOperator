"""Experiment A, rectangle toy: blend the LARGER of two crossed features and keep the smaller one sharp.

Every other run in this folder keeps the larger split and fills in the smaller one. With crossed features the
reverse also makes sense, because the small split is the same on both sides of the large one. This toy asks which
smoothing schedules can do it.

Data. Two crossed two-way features in the plane: the four corners of a rectangle with half-sides A = 10 (large) and
a = 1 (small), turned by THETA so that no feature lies along a coordinate axis. The list is N draws from the four
corners, so the corner weights are uneven and the covariance is an estimate.

Sampler and widths as in r1_product.py: start from a list example plus noise r0, Heun in sigma on a log grid from
r0 down to RHO, dx/dsigma = -sigma * score. The box half-width is h(v) = half-gap - sqrt(v)/24, here with the large
half-gap, since the large feature is the one to fill in.

Schedules (the exact score above the onset is the noised start, as everywhere in Experiment A):
  exact   the exact score from r0 down. Reference: it copies.
  iso     one width in all directions: the score averaged over a disc of radius w = c * (4/pi) * h(v), to the end.
          c = 1 gives the disc the box's density at its centre, so at the midpoint of the large feature it acts
          as `dir` does. Away from the midpoint it pulls inward, which the box does not.
  ese     exact, smoothed, exact: the disc (c = 1) from r0 down to r1, then the exact score from r1 down.
  dir     handed the large direction: the score averaged over a segment of half-width h(v) along it, to the end.
  cov     as `dir`, with nothing handed: the direction is the top eigenvector of the list's covariance and the
          half-gap is the square root of its top eigenvalue. Two extra rows swap in the true half-gap and the
          true direction, one at a time, to show which of the two estimates costs anything.

Outcomes, per sample, in the true feature coordinates (z_L, z_S):
  large in between   |z_L| <= 0.5 A        large sharp   | |z_L| - A | <= 0.05 A
  small in between   |z_S| <= 0.5 a        small sharp   | |z_S| - a | <= 0.05 a
  success            large in between and small sharp

Predictions, written before the first run (2026-12-10; stated in conversation, not committed beforehand):
  exact   large sharp 1, small sharp 1, success 0
  iso     at c = 1 the large feature is in between and the small one is blurred (in between, not sharp): success 0.
          At small c the small feature is filled and the large one is sharp. No c gives success.
  ese     as `exact` at every r1: the final exact stage undoes the blend. Success 0.
  dir     large in between for about Phi(-0.5 A / r0) - Phi(-1.5 A / r0) of samples (0.196 at r0 = 0.6 A: the box
          at this width leaves a sample about where the starting noise put it), and the small feature sharp for
          nearly all of them.
  cov     as `dir` to within sampling noise at N = 400. It should fail once the direction is off by about a / A.
  ideal   (control, added later on 2026-12-10 and written before its run) `dir` on the ideal data, the four corners
          weighted equally, from the same starts: every column within 0.005 of the `dir` row. The list's uneven
          corner counts break exact factoring of the weights, and this says whether that matters.

A list with a corner missing (tables 7 and 8; added later on 2026-12-10, predictions written before their run).
The list of tables 1 to 6 holds every corner. Table 7 uses 400 draws from three corners, with (large +, small +)
left out: the only way a two-feature list can be sparse. Three smoothers, all along the large feature:
  joint      `dir` on this list: the list's own score averaged along the handed direction.
  factored   handed both directions; the score is the sum of two one-coordinate scores, each from the list's
             values along that direction (box-averaged along the large one, exact along the small one).
  fact-cov   factored, with the directions and the half-gap from this list's covariance.
Predictions:
  joint      an averaged list score points at a weighted average of list examples, here the two at the ends of the
             segment. Near the top edge those are (-,+) and (+,-), so the target is on the diagonal between them. So:
             small sharp for 0.65 to 0.90 of the samples with the large feature in between; at least 0.9 of the rest
             on the diagonal (|z_S + (a/A) z_L| <= 0.05 a); no sample on the top edge right of the midpoint
             (at most 0.005) and none at the missing corner.
  factored   small sharp for at least 0.99 of the samples with the large feature in between; large in between
             within 0.03 of 0.196; more than 0.02 of all samples end at the missing corner.
  fact-cov   with a corner gone the two features are correlated in the list, so the covariance's top direction
             tilts towards the diagonal: 0.050 rad by arithmetic for equal thirds. The list's values across that
             direction are then three, not two, and none is a true small value: small sharp for under 0.1 of the
             samples with the large feature in between.
Table 8, a count with no sampling: 24 crossed two-way features with sizes falling by a ratio q, 4096 random
examples (a sparse list: 0.0002 of the combinations). For each of the 8 largest features, take the covariance's
eigenvector as its direction and move along it by the feature's half-size; the leak is the largest displacement of
any other feature, in units of that feature's own half-size. Table 5 puts the tolerance at about 0.2 (no loss)
to 1 (half lost). Predicted, median over lists of the worst leak: under 0.1 at q = 2, under 0.3 at q = 1.2, under
0.6 at q = 1.1, above 1 at q = 1 (equal sizes, where the covariance cannot find the features).
The column "own share" was added after the first run of table 8, when the q = 1 prediction failed (0.43): it is
the eigenvector's component along its own feature, 1 if the feature is found. At equal sizes an eigenvector is a
random direction, spread thinly over all 24 features, so no single leak is large and the leak understates the miss.

Added after a review, with no prediction: the factored smoother's own tolerance to a wrong direction. Table 5 was
first run for `dir` alone, and its tolerance (about a / A) was read as if it held for `factored` too. It does not:
`factored` ends each coordinate on one of the list's values along its direction, so a turned direction leaves the
small feature off by eps times the sample's distance, along the large direction, from the list example whose value
the small coordinate landed on. Table 5 now runs both smoothers and reports the small feature's median error, and
table 1 has rows for `factored` with the directions handed over and from the covariance. Neither had a prediction.
Table 9, added after a second review and also with no prediction: `factored` and `dir` with the covariance's
direction and half-gap over 12 lists, because the one list of table 1 sits where the expected error, about
a / sqrt(N), equals the sharpness tolerance, so its share says little alone.

  .venv/bin/python experiments/multifeature/rectangle_toy.py          (about three minutes)
Writes out/rectangle_toy.txt.
"""
import math
import os
import time

import numpy as np

A, a, RHO, THETA = 10.0, 1.0, 0.01, 0.5
N_LIST, N_MAIN, N_SWEEP, SPE, M_DISC, J_SEG = 400, 2000, 1000, 40, 64, 64
R0_MAIN = 0.6 * A
D = os.path.dirname(os.path.abspath(__file__))
L = []


def say(s=""):
    print(s, flush=True); L.append(s)


def rot(th):
    return np.array([math.cos(th), math.sin(th)]), np.array([-math.sin(th), math.cos(th)])


E_L, E_S = rot(THETA)
SIGNS = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], float)
MU = SIGNS[:, :1] * A * E_L + SIGNS[:, 1:] * a * E_S          # the four corners, (4, 2)


def make_list(n, seed, corners=None):
    """n draws from the four corners (or from `corners`): log weights, the covariance's top direction and its
    half-gap estimate."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, 4, n) if corners is None else rng.choice(corners, n)
    cnt = np.bincount(idx, minlength=4).astype(float)
    pts = MU[idx]
    lam, vec = np.linalg.eigh(np.cov(pts.T, bias=True))
    u = vec[:, 1] * np.sign(vec[:, 1] @ E_L)
    tilt = math.atan2(abs(u @ E_S), abs(u @ E_L))
    with np.errstate(divide="ignore"):
        return idx, np.log(cnt / n), u, math.sqrt(lam[1]), tilt


MU2 = (MU**2).sum(1)


def _q(y, v, lw):
    return lw - ((y**2).sum(-1, keepdims=True) - 2 * (y @ MU.T) + MU2) / (2 * v)


def logp(y, v, lw):
    q = _q(y, v, lw)
    m = q.max(-1)
    return m + np.log(np.exp(q - m[..., None]).sum(-1))


def score_exact(y, v, lw):
    q = _q(y, v, lw)
    w = np.exp(q - q.max(-1, keepdims=True))
    w /= w.sum(-1, keepdims=True)
    return (w @ MU - y) / v


PHI = (np.arange(M_DISC) + 0.5) * 2 * math.pi / M_DISC
RING = np.stack([np.cos(PHI), np.sin(PHI)], 1)                # unit normals on the circle, (M, 2)
TAU = (np.arange(J_SEG) + 0.5) * 2 / J_SEG - 1                # midpoints of [-1, 1]


def score_disc(x, v, lw, c):
    """Mean of the exact score over the disc of radius w, as a boundary average (divergence theorem)."""
    w = c * (4 / math.pi) * (A - math.sqrt(v) / 24)
    lp = logp(x[:, None, :] + w * RING, v, lw)
    lp -= lp.mean(1, keepdims=True)
    return (2 / w) * (lp[..., None] * RING).mean(1)


def score_seg(x, v, lw, u, gap):
    """Mean of the exact score over the segment x + [-h, h] u. Along u exactly, across u by the midpoint rule."""
    h = gap - math.sqrt(v) / 24
    up = np.array([-u[1], u[0]])
    par = (logp(x + h * u, v, lw) - logp(x - h * u, v, lw)) / (2 * h)
    perp = (score_exact(x[:, None, :] + h * TAU[:, None] * u, v, lw) @ up).mean(1)
    return par[:, None] * u + perp[:, None] * up


def logp1(y, v, mu1, lw):
    q = lw - (y[..., None] - mu1) ** 2 / (2 * v)
    m = q.max(-1)
    return m + np.log(np.exp(q - m[..., None]).sum(-1))


def score_factored(x, v, lw, u, gap):
    """The sum of two one-coordinate scores, each from the list's values along that direction: box-averaged
    along u, exact across it. The list enters only through its two one-coordinate marginals."""
    h = gap - math.sqrt(v) / 24
    up = np.array([-u[1], u[0]])
    yl, ys, ml, ms = x @ u, x @ up, MU @ u, MU @ up
    par = (logp1(yl + h, v, ml, lw) - logp1(yl - h, v, ml, lw)) / (2 * h)
    q = lw - (ys[:, None] - ms) ** 2 / (2 * v)
    w = np.exp(q - q.max(-1, keepdims=True))
    perp = ((w * ms).sum(-1) / w.sum(-1) - ys) / v
    return par[:, None] * u + perp[:, None] * up


def flow(x, r_hi, r_lo, S):
    steps = max(20, int(math.ceil(SPE * math.log(r_hi / r_lo))))
    sg = np.exp(np.linspace(math.log(r_hi), math.log(r_lo), steps + 1))
    f = lambda x, s: -s * S(x, s * s)
    for s1, s2 in zip(sg[:-1], sg[1:]):
        k1 = f(x, s1)
        x = x + (s2 - s1) * 0.5 * (k1 + f(x + (s2 - s1) * k1, s2))
    return x


def outcome(x):
    zl, zs = np.abs(x @ E_L), np.abs(x @ E_S)
    lb, ls = zl <= 0.5 * A, np.abs(zl - A) <= 0.05 * A
    sb, ss = zs <= 0.5 * a, np.abs(zs - a) <= 0.05 * a
    ok = lb & ss
    return dict(lb=lb.mean(), ls=ls.mean(), sb=sb.mean(), ss=ss.mean(), ok=ok.mean(),
                cond=ss[lb].mean() if lb.any() else float("nan"))


def starts(idx, r0, n, seed=1):
    rng = np.random.default_rng(seed)                         # the same starts for every schedule at one onset
    return MU[rng.choice(idx, n)] + r0 * rng.standard_normal((n, 2))


def run(name, x0, r0, lw, u=None, gap=None, c=1.0, r1=None):
    if name == "exact":
        return flow(x0, r0, RHO, lambda x, v: score_exact(x, v, lw))
    if name == "iso":
        return flow(x0, r0, RHO, lambda x, v: score_disc(x, v, lw, c))
    if name == "ese":
        x = flow(x0, r0, r1, lambda x, v: score_disc(x, v, lw, c))
        return flow(x, r1, RHO, lambda x, v: score_exact(x, v, lw))
    return flow(x0, r0, RHO, lambda x, v: score_seg(x, v, lw, u, gap))


HEAD = f"{'':34s}{'large':>9s}{'large':>9s}{'small':>9s}{'small':>9s}{'':>10s}{'small sharp':>17s}"
HEAD2 = f"{'schedule':34s}{'between':>9s}{'sharp':>9s}{'between':>9s}{'sharp':>9s}{'success':>10s}{'if large betw.':>17s}"


def row(label, o, extra=""):
    say(f"{label:34s}{o['lb']:9.3f}{o['ls']:9.3f}{o['sb']:9.3f}{o['ss']:9.3f}{o['ok']:10.3f}{o['cond']:17.3f}{extra}")


def nearest(x):
    return np.sqrt(((x[:, None, :] - MU) ** 2).sum(-1)).min(1)


def main():
    t0 = time.time()
    idx, lw, u_cov, gap_cov, tilt = make_list(N_LIST, 0)
    say(f"Rectangle toy: A = {A:g}, a = {a:g}, turned by {THETA} rad. List of {N_LIST}, corner counts "
        f"{np.bincount(idx, minlength=4).tolist()}. {N_MAIN} samples per row in tables 1 and 7, {N_SWEEP} in tables 2 to 5; {SPE} steps per e-fold.")
    say(f"Covariance: top direction off the large feature by {tilt:.4f} rad (a/A = {a / A:.2f}); "
        f"half-gap estimate {gap_cov:.3f} against A = {A:g}.")
    pred = 0.5 * (math.erf(-0.5 * A / R0_MAIN / math.sqrt(2)) - math.erf(-1.5 * A / R0_MAIN / math.sqrt(2)))

    say(f"\n1. The four schedules at onset r0 = {R0_MAIN / A:g} A (r1 = sqrt(A a) for ese)")
    say(HEAD); say(HEAD2)
    x0 = starts(idx, R0_MAIN, N_MAIN)
    row("exact (reference)", outcome(run("exact", x0, R0_MAIN, lw)))
    row("iso, c = 1", outcome(run("iso", x0, R0_MAIN, lw)))
    row("ese", outcome(run("ese", x0, R0_MAIN, lw, r1=math.sqrt(A * a))))
    row("dir (handed)", outcome(run("dir", x0, R0_MAIN, lw, u=E_L, gap=A)))
    row("cov (nothing handed)", outcome(run("cov", x0, R0_MAIN, lw, u=u_cov, gap=gap_cov)))
    row("  cov direction, true half-gap", outcome(run("cov", x0, R0_MAIN, lw, u=u_cov, gap=A)))
    row("  true direction, cov half-gap", outcome(run("cov", x0, R0_MAIN, lw, u=E_L, gap=gap_cov)))
    row("dir, ideal data (equal weights)", outcome(run("dir", x0, R0_MAIN, np.log(np.full(4, 0.25)), u=E_L, gap=A)))
    row("factored (handed)", outcome(flow(x0, R0_MAIN, RHO, lambda x, v: score_factored(x, v, lw, E_L, A))))
    row("factored, cov direction and gap", outcome(flow(x0, R0_MAIN, RHO, lambda x, v: score_factored(x, v, lw, u_cov, gap_cov))))
    say(f"Predicted for dir, large in between: {pred:.3f}.")
    x0 = x0[:N_SWEEP]

    say("\n2. One width in all directions, every radius (iso; w = c * (4/pi) * h)")
    say(HEAD); say(HEAD2)
    for c in (0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.3):
        row(f"iso, c = {c:g} (w ~ {c * 4 / math.pi * A:.1f})", outcome(run("iso", x0, R0_MAIN, lw, c=c)))

    say("\n3. Exact, smoothed, exact, every switch-back point (ese; r1 in units of a)")
    say(HEAD); say(HEAD2)
    for r1 in (0.1, 0.3, 1.0, 3.0):
        xm = flow(x0, R0_MAIN, r1 * a, lambda x, v: score_disc(x, v, lw, 1.0))
        xf = flow(xm, r1 * a, RHO, lambda x, v: score_exact(x, v, lw))
        left = np.median(nearest(xf) / nearest(xm))
        row(f"ese, r1 = {r1:g} a", outcome(xf), f"   left {left:.3f} (RHO / r1 = {RHO / (r1 * a):.3f})")
    say("left: the distance to the nearest list example at the end, as a share of that distance at the switch (median).")
    say("It equals RHO / r1, so a sample is on its way to a list example and stops short only because the run stops at RHO.")

    say("\n4. Other onsets (success, and small sharp if large in between)")
    say(f"{'onset':>10s}{'iso c=1':>18s}{'ese':>18s}{'dir':>18s}{'cov':>18s}")
    for rel in (0.3, 0.45, 1.0):
        r0 = rel * A
        xs = starts(idx, r0, N_SWEEP)
        o = [outcome(run("iso", xs, r0, lw)), outcome(run("ese", xs, r0, lw, r1=math.sqrt(A * a))),
             outcome(run("dir", xs, r0, lw, u=E_L, gap=A)), outcome(run("cov", xs, r0, lw, u=u_cov, gap=gap_cov))]
        say(f"{rel:8g} A" + "".join(f"{q['ok']:10.3f}{q['cond']:8.3f}" for q in o))

    say("\n5. How wrong the direction may be: the direction turned by eps, true half-gap, for two smoothers")
    say("small sharp: of the samples with the large feature in between. small error: their median distance from the")
    say("nearest small value, in units of a.")
    say(f"{'':34s}{'dir (the list own score)':>30s}{'factored':>30s}")
    say(f"{'eps':34s}{'large betw.':>12s}{'sm. sharp':>10s}{'error':>8s}{'large betw.':>12s}{'sm. sharp':>10s}{'error':>8s}")
    for eps in (0.0, 0.0028, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
        u = rot(THETA + eps)[0]
        line = f"{f'eps = {eps:g} rad (A eps = {A * eps:g} a)':34s}"
        for S in (lambda x, v: score_seg(x, v, lw, u, A), lambda x, v: score_factored(x, v, lw, u, A)):
            x = flow(x0, R0_MAIN, RHO, S)
            zl, zs = np.abs(x @ E_L), np.abs(x @ E_S)
            lb = zl <= 0.5 * A
            err = np.abs(zs - a)[lb] / a
            line += f"{lb.mean():12.3f}{(err <= 0.05).mean():10.3f}{np.median(err):8.3f}"
        say(line)

    say("\n6. The covariance's direction error against list size (40 lists each; no sampling)")
    say(f"{'list size':>10s}{'median tilt':>14s}{'largest tilt':>14s}{'median half-gap':>18s}")
    for n in (25, 100, 400, 1600):
        res = [make_list(n, 100 + s) for s in range(40)]
        tl, gp = np.array([r[4] for r in res]), np.array([r[3] for r in res])
        say(f"{n:10d}{np.median(tl):14.4f}{tl.max():14.4f}{np.median(gp):18.3f}")
    say(f"A direction error of a / A = {a / A:.2f} rad moves the far end of the segment by one small half-gap.")

    say("\n7. A list with the corner (large +, small +) missing; onset as in table 1")
    idx3, lw3, u3, gap3, tilt3 = make_list(N_LIST, 0, corners=(0, 1, 2))
    say(f"Corner counts {np.bincount(idx3, minlength=4).tolist()}. Covariance: top direction off the large feature by "
        f"{tilt3:.4f} rad, half-gap estimate {gap3:.3f}.")
    say(f"{'':34s}{'large':>9s}{'small sharp':>16s}{'of the rest,':>14s}{'top edge right':>16s}{'at the missing':>16s}")
    say(f"{'smoother':34s}{'between':>9s}{'if large betw.':>16s}{'on diagonal':>14s}{'of midpoint':>16s}{'corner':>16s}")
    x3 = starts(idx3, R0_MAIN, N_MAIN)
    for label, S in (("joint (the list's own score)", lambda x, v: score_seg(x, v, lw3, E_L, A)),
                     ("factored, directions handed", lambda x, v: score_factored(x, v, lw3, E_L, A)),
                     ("factored, covariance directions", lambda x, v: score_factored(x, v, lw3, u3, gap3))):
        x = flow(x3, R0_MAIN, RHO, S)
        zl, zs = x @ E_L, x @ E_S
        lb = np.abs(zl) <= 0.5 * A
        ss = np.abs(np.abs(zs) - a) <= 0.05 * a
        rest = lb & ~ss
        diag = (np.abs(zs + a / A * zl) <= 0.05 * a)[rest].mean() if rest.any() else float("nan")
        top = (np.abs(zs - a) <= 0.05 * a) & (zl > 0)
        corner = top & (np.abs(zl - A) <= 0.05 * A)
        say(f"{label:34s}{lb.mean():9.3f}{ss[lb].mean():16.3f}{diag:14.3f}{top.mean():16.3f}{corner.mean():16.3f}")

    say("\n8. Many features, sparse random list: how far the covariance's directions leak (no sampling)")
    say("24 crossed two-way features, sizes falling by q, 4096 examples, 5 lists; the 8 largest features.")
    say(f"{'q':>6s}{'median worst leak':>20s}{'largest':>10s}{'median own share':>19s}{'smallest':>10s}")
    for q in (1.0, 1.05, 1.1, 1.2, 1.41, 2.0):
        sizes, worst, own = q ** -np.arange(24.0), [], []
        for sd in range(5):
            X = np.random.default_rng(200 + sd).choice([-1.0, 1.0], (4096, 24)) * sizes
            vec = np.linalg.eigh(np.cov(X.T, bias=True))[1][:, ::-1]
            for i in range(8):
                leak = np.abs(vec[:, i]) * sizes[i] / sizes
                own.append(leak[i])
                leak[i] = 0
                worst.append(leak.max())
        say(f"{q:6g}{np.median(worst):20.3f}{np.max(worst):10.3f}{np.median(own):19.3f}{np.min(own):10.3f}")
    say("Leak: move along the estimated direction by the feature's half-size; the largest displacement of any other")
    say("feature, in units of that feature's half-size. A factored smoother leaves the other feature off by roughly the")
    say("leak itself. Table 5's tolerance for the list's own score does not carry over: it was measured on a list that")
    say("holds every corner, and a list this sparse does not hold the mirror images that smoother needs.")
    say("Own share: the eigenvector's component along its own feature; 1 if the covariance finds the feature.")

    say("\n9. Direction and half-gap from the covariance, over 12 lists of 400 that hold every corner; onset as in table 1")
    say("small sharp: of the samples with the large feature in between. error: their median distance from the nearest")
    say("small value, in units of a.")
    res = []
    for sd in range(12):
        idx9, lw9, u9, gap9, tilt9 = make_list(N_LIST, 300 + sd)
        x9 = starts(idx9, R0_MAIN, N_SWEEP)
        out = [tilt9]
        for S in (lambda x, v: score_seg(x, v, lw9, u9, gap9), lambda x, v: score_factored(x, v, lw9, u9, gap9)):
            x = flow(x9, R0_MAIN, RHO, S)
            lb = np.abs(x @ E_L) <= 0.5 * A
            err = np.abs(np.abs(x @ E_S) - a)[lb] / a
            out += [(err <= 0.05).mean(), np.median(err)]
        res.append(out)
    res = np.array(res)
    say(f"{'':28s}{'smallest':>10s}{'median':>10s}{'largest':>10s}")
    for label, col in (("direction error (rad)", 0), ("dir: small sharp", 1), ("dir: error", 2),
                       ("factored: small sharp", 3), ("factored: error", 4)):
        say(f"{label:28s}{res[:, col].min():10.4f}{np.median(res[:, col]):10.4f}{res[:, col].max():10.4f}")

    say(f"\n{time.time() - t0:.0f} s")
    with open(os.path.join(D, "out", "rectangle_toy.txt"), "w") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    main()
