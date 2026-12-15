"""True long-time escape rate of dv = -U' dtau + sqrt2 dB out of the core: principal eigenvalue of -(d^2/dv^2 - U' d/dv)
with an absorbing wall far down the ramp (v = -2k - A) and a reflecting wall far right.  Symmetrised form
H = -d^2/dv^2 + (U'^2/4 - U''/2), psi = e^{-U/2} f.  Compared with 1/(2T) and Kramers."""
import math
import numpy as np
from scipy.linalg import eigh_tridiagonal
from p11_kramers import T_quad
for k in (0.25, 0.5, 1.0, 1.5, 2.0):
    vals = []
    for A in (4.0, 6.0):
        lo, hi, n = -2 * k - A, 8.0, 24001
        v = np.linspace(lo, hi, n); dv = v[1] - v[0]
        Up = np.where(v >= -k, v, -(v + 2 * k)); Upp = np.where(v >= -k, 1.0, -1.0)
        V = Up ** 2 / 4 - Upp / 2
        d = 2 / dv ** 2 + V[1:-1]; e = -np.ones(n - 3) / dv ** 2
        lam = eigh_tridiagonal(d, e, select="i", select_range=(0, 0))[0][0]
        vals.append(lam)
    T = T_quad(k)
    print(f"kappa {k}: principal escape rate {vals[0]:.5f} (wall at -2k-4), {vals[1]:.5f} (wall at -2k-6); 1/(2T) {1/(2*T):.5f}; "
          f"1/T {1/T:.5f}; Kramers {math.exp(-k*k)/(2*math.pi):.5f}")
