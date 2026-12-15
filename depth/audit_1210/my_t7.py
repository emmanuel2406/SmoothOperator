import os
import sys, math, json
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np
from scipy import integrate, optimize
from scipy.special import expit
src = open("/Users/davinyin1/Downloads/CS 2243/project/depth/theory_ext2_check.py").read()
import ast
ns = {"np": np, "math": math, "SQ2": math.sqrt(2)}
from scipy.special import logsumexp; ns["logsumexp"] = logsumexp
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name in ("mean_share", "crossing_true"):
        exec(compile(ast.Module([node], []), "f", "exec"), ns)
ms = ns["mean_share"]
# E w0 at r = r_K, K = 10: s = 2 sqrt(ln K)
s = 2 * math.sqrt(math.log(10))
vals = [ms(s, 10, 400_000, seed=k) for k in range(1, 9)]
print("K=10 r=r_K seed1", round(vals[0], 4), "seeds 2-8 mean", round(np.mean(vals[1:]), 4), "sd", round(np.std(vals[1:]), 4))
# K = 1, q = 0.625 by quadrature
f = lambda s: integrate.quad(lambda g: expit(s * s / 2 - s * g) * math.exp(-g * g / 2) / math.sqrt(2 * math.pi), -12, 12)[0] - 0.625
st = optimize.brentq(f, 0.3, 4); sl = 2 * math.sqrt(math.log(0.625 / 0.375))
print("c(1,0.625) =", round(sl / st, 4), "s_true", round(st, 5))
# K = 99 ratio with a different seed
def cross(K, q, n, seed):
    lo, hi = 0.01, 14.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if ms(mid, K, n, seed=seed) < q else (lo, mid)
    return (lo + hi) / 2
for seed in (1, 3, 7):
    st = cross(99, 0.5, 40_000, seed); print("K=99 seed", seed, "ratio", round(2 * math.sqrt(math.log(99)) / st, 4))
