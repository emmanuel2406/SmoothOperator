"""PLAN.md D1 (proposal 4.2 follow-up): a shallow ReLU network trained by score matching on the four-point toy.

Data D = {-A-a, -A+a, A-a, A+a}, a = 1, A in {5, 10}. For each of 48 noise levels (0.01 to 3 A) one two-layer ReLU
network eps_theta(x) (width 256) is trained on the denoising loss E |eps_theta(y + s z) - z|^2 with fresh noise every
step, plus weight decay wd/2 (|a|^2 + |w|^2) on both layers (Chen's setting), for 6 values of wd. All levels of one
weight-decay value train together as one batched model. Score = -eps / s; PF-ODE dx/ds = eps.

Measured per network and level:
  slope of eps at the middle of the fine gap and of the central gap, and the matching exact slope
  kappa_eff = |slope| h / (1 + |slope| s)   (the S-PL strength with the same mid-gap slope; exact score: h/s - s/h)
  excess loss  E_x |eps_theta - eps_exact|^2 under the exact marginal
Sampling (8000 samples per cell, proposal metrics, tolerance 0.05, L against the exact completion):
  throughout   the network from the top level down
  switched     exact marginal at the onset (= exact score above it), the network below, for every level as onset
  spl          closed form of plan_toy.fate for class-blind S-PL at kappa = kappa_eff of the fine gap at the onset
"""
import json, math, os, sys, time
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import plan_toy as pt

DEV = torch.device(os.environ.get("D1_DEVICE") or ("mps" if torch.backends.mps.is_available() else "cpu"))
a = 1.0
WDS = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]
NLEV, K, B, STEPS, NS = 48, 256, 1024, int(os.environ.get("D1_STEPS", "6000")), 8000


def exact_eps(x, s, y):
    """E[z | x] under the empirical distribution; x [S, n], s [S, 1]"""
    lw = -(x[..., None] - y) ** 2 / (2 * s[..., None] ** 2)
    P = torch.softmax(lw, -1)
    return (x - P @ y) / s


class Nets(torch.nn.Module):
    def __init__(self, S, scale):
        super().__init__()
        g = torch.Generator().manual_seed(0)
        self.w = torch.nn.Parameter(torch.randn(S, K, generator=g))
        self.b = torch.nn.Parameter(torch.randn(S, K, generator=g))
        self.a = torch.nn.Parameter(torch.randn(S, K, generator=g) / math.sqrt(K))
        self.c = torch.nn.Parameter(torch.zeros(S))
        self.scale = scale
    def forward(self, x):                                                        # x [S, n]
        h = torch.relu((x / self.scale)[..., None] * self.w[:, None] + self.b[:, None])
        return (h * self.a[:, None]).sum(-1) + self.c[:, None]


@torch.enable_grad()
def train(A, wd, sig):
    y = torch.tensor([-A - a, -A + a, A - a, A + a], device=DEV)
    s = torch.tensor(sig, dtype=torch.float32, device=DEV)[:, None]
    torch.manual_seed(1); net = Nets(len(sig), A + a).to(DEV)
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, 1e-5)
    for it in range(STEPS):
        yb = y[torch.randint(0, 4, (len(sig), B), device=DEV)]; z = torch.randn(len(sig), B, device=DEV)
        loss = ((net(yb + s * z) - z) ** 2).mean(1).sum() + 0.5 * wd * ((net.a ** 2).sum() + (net.w ** 2).sum())
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    return net.eval(), y, s


@torch.no_grad()
def analyse(A, wd, sig):
    t0 = time.time(); net, y, s = train(A, wd, sig); S = len(sig); H = A - a
    # slopes at gap midpoints, excess loss
    dx = 1e-2 * torch.minimum(s, torch.ones_like(s))
    mids = torch.tensor([A, 0.0], device=DEV)[None].expand(S, 2)
    sl_net = (net(mids + dx) - net(mids - dx)) / (2 * dx); sl_ex = (exact_eps(mids + dx, s, y) - exact_eps(mids - dx, s, y)) / (2 * dx)
    hh = torch.tensor([a, H], device=DEV)[None]
    keff = lambda sl: torch.where(sl < 0, -sl * hh / (1 - sl * s), torch.zeros_like(sl))
    yb = y[torch.randint(0, 4, (S, 20000), device=DEV)]; xb = yb + s * torch.randn(S, 20000, device=DEV)
    excess = ((net(xb) - exact_eps(xb, s, y)) ** 2).mean(1)

    # sampling: Heun on the level grid (descending), last step Euler to 0
    order = torch.argsort(s[:, 0], descending=True); sd = s[order, 0]
    def eps_at(j, x):                                                            # network of level rank j (0 = largest), x [n]
        i = order[j]
        return torch.relu((x / net.scale)[:, None] * net.w[i][None] + net.b[i][None]) @ net.a[i] + net.c[i]
    def run_from(j0, x):
        for j in range(j0, S - 1):
            k1 = eps_at(j, x); xe = x + (sd[j + 1] - sd[j]) * k1
            x = x + (sd[j + 1] - sd[j]) * 0.5 * (k1 + eps_at(j + 1, xe))
        return x - sd[-1] * eps_at(S - 1, x)
    g = torch.Generator().manual_seed(2); kk = torch.arange(4).repeat_interleave(NS // 4); zz = torch.randn(NS, generator=g)
    rows = []
    for j0 in range(S):
        r0 = float(sd[j0]); x0 = (y.cpu()[kk] + r0 * zz).to(DEV)
        xo = run_from(j0, x0.clone()).cpu().numpy()[None]
        m = pt.metrics(xo, np.where(kk.numpy() < 2, -A, A), np.sign(x0.cpu().numpy())[None] * A, A)
        kf = float(keff(sl_net)[order[j0], 0])
        xq, kq = pt.quantile_states(y.cpu().numpy().astype(float), np.array([r0]))
        p = pt.metrics(pt.fate("spl_blind", xq, np.array([[r0]]), A, max(kf, 1e-6)), np.where(kq < 2, -A, A), np.sign(xq) * A, A)
        rows.append(dict(r0=r0, I=float(m["I_pair_0.05"][0]), L=float(m["L_pair_0.05"][0]), M=float(m["M_pair_0.05"][0]), Ideep=float(m["Ideep_pair"][0]),
                         Lrel=float(m["Lrel_pair"][0]), I_spl=float(p["I_pair_0.05"][0]), L_spl=float(p["L_pair_0.05"][0]), Ideep_spl=float(p["Ideep_pair"][0]),
                         keff_fine=kf, keff_central=float(keff(sl_net)[order[j0], 1]),
                         keff_fine_exact=float(keff(sl_ex)[order[j0], 0]), keff_central_exact=float(keff(sl_ex)[order[j0], 1]),
                         slope_fine=float(sl_net[order[j0], 0]), slope_fine_exact=float(sl_ex[order[j0], 0]),
                         slope_central=float(sl_net[order[j0], 1]), slope_central_exact=float(sl_ex[order[j0], 1]),
                         excess=float(excess[order[j0]])))
    thr = rows[0]
    # where the network leaves the exact score: largest level at which kappa_eff falls below 80% of the exact value
    def depart(key):
        lv = [r["r0"] for r in rows if r[key + "_exact"] > 0.2 and r[key] < 0.8 * r[key + "_exact"]]
        return max(lv) if lv else None
    out = dict(A=A, wd=wd, sec=time.time() - t0, rows=rows, depart_fine=depart("keff_fine"), depart_central=depart("keff_central"),
               throughout=dict(I=thr["I"], L=thr["L"], M=thr["M"], Ideep=thr["Ideep"]))
    lo = [r for r in rows if r["r0"] <= 0.3 * a]
    out["kappa_cap_fine"] = float(np.median([r["keff_fine"] for r in lo])); out["kappa_cap_central"] = float(np.median([r["keff_central"] for r in lo]))
    b = max((r for r in rows if r["L"] <= 0.1), key=lambda r: r["I"], default=None)
    out["best"] = b and dict(r0=b["r0"], I=b["I"], L=b["L"], I_spl=b["I_spl"])
    return out


if __name__ == "__main__":
    res = []
    for A in (5.0, 10.0):
        sig = np.geomspace(0.01, 3 * A, NLEV)
        for wd in WDS:
            o = analyse(A, wd, sig); res.append(o)
            f = lambda v: "none" if v is None else f"{v:.2f}"
            print(f"A/a {A:g} wd {wd:g} ({o['sec']:.0f}s): kappa cap fine {o['kappa_cap_fine']:.2f} central {o['kappa_cap_central']:.2f} | leaves exact score at fine {f(o['depart_fine'])} "
                  f"central {f(o['depart_central'])} | throughout I {o['throughout']['I']:.3f} L {o['throughout']['L']:.3f} M {o['throughout']['M']:.3f} | "
                  f"best switched onset {f(o['best'] and o['best']['r0'])} I {f(o['best'] and o['best']['I'])} L {f(o['best'] and o['best']['L'])} (S-PL form {f(o['best'] and o['best']['I_spl'])})", flush=True)
            print("    onset: I net / S-PL form, L net / S-PL form, kappa_eff fine (exact) | " + "  ".join(
                f"{r['r0']:.2f}: {r['I']:.2f}/{r['I_spl']:.2f}, {r['L']:.2f}/{r['L_spl']:.2f}, {r['keff_fine']:.2f} ({r['keff_fine_exact']:.2f})" for r in o["rows"][::3]), flush=True)
            json.dump(res, open(os.path.join(HERE, "out", "plan_d1.json"), "w"), indent=1)
    print("DONE", flush=True)
