"""Commit levels of the exact sampler on digits: the noise level at which the posterior mass on the
final digit class (or the final training image) first reaches 0.5. Two passes, low memory."""
import numpy as np, json
exec(open("real_digits.py").read().split("# reference scales")[0])
f = lambda x, s: (x - D(x, s)) / s
def run(cb=None):
    x = x0.copy()
    for s, s2 in zip(sig[:-1], sig[1:]):
        if cb: cb(x, s)
        k1 = f(x, s); xe = x + (s2 - s) * k1; x = x + (s2 - s) * 0.5 * (k1 + f(xe, s2))
    return x
P = post(run(), SMIN); fi = P.argmax(1); fc = Ytr[fi]; ar = np.arange(N)
lc, li = np.full(N, np.nan), np.full(N, np.nan)
def cb(x, s):
    P = post(x, s); mc = (P * (Ytr[None] == fc[:, None])).sum(1); mi = P[ar, fi]
    lc[np.isnan(lc) & (mc >= .5)] = s; li[np.isnan(li) & (mi >= .5)] = s
run(cb)
out = {n: dict(median=float(np.median(l)), q25=float(np.percentile(l, 25)), q75=float(np.percentile(l, 75)))
       for n, l in [("digit_class", lc), ("training_image", li)]}
print(json.dumps(out, indent=1)); json.dump(out, open("out/real_digits_commit.json", "w"), indent=1)
