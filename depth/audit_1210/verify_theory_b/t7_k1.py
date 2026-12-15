"""K = 1 by quadrature: E w0 = E sigma(s^2/2 - s N), N ~ N(0,1).  c(1, q) = s_law / s_true."""
import math
import numpy as np
from scipy import integrate
from scipy.optimize import brentq
from scipy.special import expit
phi = lambda x: math.exp(-x * x / 2) / math.sqrt(2 * math.pi)
def ew0(s):
    return integrate.quad(lambda n: expit(s * s / 2 - s * n) * phi(n), -12, 12, limit=400, epsabs=1e-13, epsrel=1e-13)[0]
for q in (0.55, 0.6, 0.625, 0.7, 0.75, 0.9):
    st = brentq(lambda s: ew0(s) - q, 1e-6, 30, xtol=1e-12)
    sl = 2 * math.sqrt(math.log(q / (1 - q)))
    print(f"K 1 q {q}: s_true {st:.5f} s_law {sl:.5f} c = {sl / st:.4f}")
