import numpy as np, math
from scipy.integrate import quad
from scipy.linalg import eigh_tridiagonal
def U(v, k):
    return v * v / 2 if v >= -k else k * k - (v + 2 * k) ** 2 / 2
def T(k):
    inner = lambda y: quad(lambda w: math.exp(-U(w, k)), y, 30, limit=200, points=[-k] if y < -k else None)[0]
    return quad(lambda y: math.exp(U(y, k)) * inner(y), -2 * k, 0, limit=200)[0]
def lam1(k, A=8.0, R=8.0, n=6000):
    # generator f'' - U' f' = e^U (e^-U f')', Dirichlet at v=-2k-A, reflecting at v=R; symmetric with weight e^-U
    x = np.linspace(-2 * k - A, R, n + 1); h = x[1] - x[0]
    Uv = np.array([U(v, k) for v in x]); Um = np.array([U(v, k) for v in (x[:-1] + h / 2)])
    a = np.exp(-(Um - Uv.min()))                      # e^{-U} at half points (shifted)
    wi = np.exp(-(Uv - Uv.min()))                     # weights at nodes
    # unknowns nodes 1..n (node 0 absorbing); last node reflecting (half cell)
    N = n; diag = np.zeros(N); off = np.zeros(N - 1)
    for j in range(1, n + 1):
        i = j - 1
        left = a[j - 1]; right = a[j] if j < n else 0.0
        diag[i] = (left + right) / h ** 2
        if j < n: off[i] = -a[j] / h ** 2
    # symmetric form: -L f = lam f with weight wi; B = W^{-1/2} K W^{-1/2}
    cell = np.ones(N); cell[-1] = 0.5
    w = wi[1:] * cell
    d = diag / w; o = off / np.sqrt(w[:-1] * w[1:])
    ev = eigh_tridiagonal(d, o, select="i", select_range=(0, 0))[0]
    return ev[0]
for k in (0.25, 0.5, 1.0, 2.0):
    t = T(k); l1 = lam1(k); l1b = lam1(k, A=12.0, n=9000)
    print(f"kappa {k}: T {t:.4f} 1/(2T) {1/(2*t):.4f} lam1 {l1:.4f} (wider wall {l1b:.4f}) Kramers {math.exp(-k*k)/(2*math.pi):.4f}")
