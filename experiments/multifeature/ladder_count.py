"""Experiment A, the ladder count (REFRAME_3_alignment.md, Section 7, item 4). No sampler.

Question: when the kept splits differ in size, does distance sort them, so that a list point's nearest neighbour
agrees with it on the large splits? And when they are all one size, does it not?

Data: K = 24 crossed two-way splits, one per coordinate, x_i = sign_i * A_i with A_i = A q^-(i-1). q = 1 is one wide
level; q >= 2 is a deep tree of crossed splits. A list is N = 4096 distinct random sign patterns. For every list
point the nearest other list point is found, and for every split i the count is

    pi_i = share of list points whose nearest neighbour differs from them at split i.

Predictions (REFRAME_2_ideal_plan.md, Run G part 2), stated before the count:
  q = 1    pi_i is flat: the nearest point differs in a random handful of splits, so no level is kept.
  q >= 2   pi_i is a step: the nearest point agrees on the top L splits with probability 1 - exp(-N / 2^L),
           which is above 0.95 down to L = 10, and disagrees at random below about L = 12.
  between  the step forms gradually from q = 1 to sqrt(2).
Against: a step at q = 1, or none at q = 3.

Exactness. The squared distance between two points is the sum of 4 A_i^2 over the splits in which they differ. For
q > sqrt(2) each split outweighs all smaller ones together (sum over j > i of q^-2(j-i) = 1/(q^2 - 1) < 1), so the
nearest point is the one whose pattern of differences is smallest as a binary number with the largest split as the
top bit. That is computed in integers. Floating-point distances would lose the small splits at q = 3, where sizes
span 22 orders of magnitude squared. For q <= sqrt(2) the range is 1e7 and floating point is exact enough; the two
methods are compared at q = 2.

  python3 experiments/multifeature/ladder_count.py
"""
import json
import math
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("MULTIFEATURE_OUT", os.path.join(HERE, "out"))
K, N, A = 24, 4096, 10.0
QS = (1.0, 1.1, 1.2, 1.41, 2.0, 3.0)
SEEDS = 5


def make_list(seed, n=N, k=K):
    """n distinct sign patterns as integers; bit k-1 is split 1 (the largest)."""
    rng = np.random.default_rng([91, seed])
    codes = np.zeros(0, np.int64)
    while len(codes) < n:
        codes = np.unique(np.concatenate([codes, rng.integers(0, 2 ** k, n + 64, dtype=np.int64)]))
    return rng.permutation(codes)[:n]


def bits(codes, k=K):
    """(n, k) 0/1, column 0 = split 1."""
    return ((codes[:, None] >> np.arange(k - 1, -1, -1)) & 1).astype(np.int8)


def nearest_lex(codes):
    """Nearest other point when each split outweighs all smaller ones: smallest XOR as an integer."""
    x = codes[:, None] ^ codes[None, :]
    np.fill_diagonal(x, np.iinfo(np.int64).max)
    return x.argmin(1)


def nearest_float(codes, q, k=K):
    Y = (2.0 * bits(codes, k) - 1) * (A * q ** -np.arange(k))
    y2 = (Y ** 2).sum(1)
    d2 = y2[:, None] - 2 * Y @ Y.T + y2[None]
    np.fill_diagonal(d2, np.inf)
    return d2.argmin(1)


def profile(codes, j, k=K):
    """pi_i, and the share whose nearest neighbour agrees on all of the top L splits, L = 0..k."""
    diff = bits(codes, k) != bits(codes[j], k)
    first = np.where(diff.any(1), diff.argmax(1), k)             # number of top splits agreed on
    agree = np.array([(first >= L).mean() for L in range(k + 1)])
    return diff.mean(0), agree, diff.sum(1)


def check(say):
    ok = True
    # four points, three splits; with q = 2 the nearest of 000 is 001, of 111 is 110, of 100 is 110 (differs in split 2)
    codes = np.array([0b000, 0b001, 0b110, 0b111, 0b100], np.int64)
    j = nearest_lex(codes)
    want = [1, 0, 3, 2, 2]
    jf = nearest_float(codes, 2.0, 3)
    good = list(j) == want and list(jf) == want
    ok &= good
    say(f"   {'ok  ' if good else 'FAIL'} nearest point on a hand-built list (integer and floating point): {j.tolist()}, {jf.tolist()}, want {want}")
    pi, agree, nd = profile(codes, j, 3)
    good = np.allclose(pi, [0, 0.2, 0.8]) and np.allclose(agree, [1, 1, 0.8, 0])
    ok &= good
    say(f"   {'ok  ' if good else 'FAIL'} profile on it: pi = {pi.tolist()}, agree on top L = {agree.tolist()}")
    codes = make_list(0)
    good = len(np.unique(codes)) == N
    ok &= good
    say(f"   {'ok  ' if good else 'FAIL'} a list has {N} distinct points")
    same = float((nearest_lex(codes) == nearest_float(codes, 2.0)).mean())
    good = same > 0.999
    ok &= good
    say(f"   {'ok  ' if good else 'FAIL'} integer and floating-point nearest points agree at q = 2 for {same:.4f} of points")
    return ok


def main():
    lines = []

    def say(s=""):
        print(s, flush=True)
        lines.append(s)

    say(f"Experiment A, ladder count. K = {K} crossed splits of sizes A q^-(i-1), N = {N} random points, {SEEDS} lists per q.")
    say("== checks")
    if not check(say):
        raise SystemExit("checks failed")
    res = {}
    for q in QS:
        P, G, D = [], [], []
        for s in range(SEEDS):
            codes = make_list(s)
            j = nearest_lex(codes) if q > math.sqrt(2) else nearest_float(codes, q)
            pi, agree, nd = profile(codes, j)
            P.append(pi), G.append(agree), D.append(nd.mean())
        P, G = np.array(P), np.array(G)
        res[q] = dict(pi=P.mean(0), pi_sd=P.std(0), agree=G.mean(0), ndiff=float(np.mean(D)))
    pred = np.array([1 - (1 - 2.0 ** -L) ** (N - 1) for L in range(K + 1)])

    say("\n== pi_i: share of list points whose nearest neighbour differs at split i (mean over lists; largest sd "
        f"{max(r['pi_sd'].max() for r in res.values()):.3f})")
    say("   split i   size at q = 2    " + "  ".join(f"q={q:<5g}" for q in QS))
    for i in range(K):
        say(f"   {i + 1:<8d}  {A * 2.0 ** -i:<15.3g}  " + "  ".join(f"{res[q]['pi'][i]:.3f}  " for q in QS))
    say("   splits in which the nearest point differs (mean): " + ", ".join(f"q={q:g}: {res[q]['ndiff']:.2f}" for q in QS))

    say("\n== share whose nearest neighbour agrees on all of the top L splits; predicted = 1 - (1 - 2^-L)^(N-1), for q > sqrt(2)")
    say("   L     predicted  " + "  ".join(f"q={q:<5g}" for q in QS))
    for L in range(1, K + 1):
        say(f"   {L:<4d}  {pred[L]:.3f}      " + "  ".join(f"{res[q]['agree'][L]:.3f}  " for q in QS))

    say("\n== summary")
    summ = {}
    for q in QS:
        pi, ag = res[q]["pi"], res[q]["agree"]
        L95 = max([L for L in range(K + 1) if ag[L] >= 0.95])
        top, bottom = float(pi[:8].mean()), float(pi[16:].mean())
        summ[q] = dict(L95=L95, pi_top8=top, pi_bottom8=bottom, spread=float(pi.max() - pi.min()))
        say(f"   q = {q:<5g} agrees on the top {L95:2d} splits for 0.95 of points or more; pi over splits 1-8: {top:.3f}, "
            f"over splits 17-24: {bottom:.3f}; max - min of pi: {summ[q]['spread']:.3f}")
    err = float(np.abs(res[2.0]["agree"] - pred).max())
    say(f"   q = 2 against the prediction for 'agrees on the top L': largest difference {err:.3f}")
    flat = summ[1.0]["spread"] < 0.05
    step = summ[3.0]["pi_top8"] < 0.01 and summ[3.0]["pi_bottom8"] > 0.4
    say(f"   prediction 'flat at q = 1': {'holds' if flat else 'FAILS'}; prediction 'a step at q = 3': {'holds' if step else 'FAILS'}")

    with open(os.path.join(OUT, "ladder_count.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, "ladder_count.json"), "w") as f:
        json.dump(dict(K=K, N=N, A=A, seeds=SEEDS, predicted_agree=pred.tolist(), summary={str(q): v for q, v in summ.items()},
                       results={str(q): {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in r.items()} for q, r in res.items()}), f)


if __name__ == "__main__":
    main()
