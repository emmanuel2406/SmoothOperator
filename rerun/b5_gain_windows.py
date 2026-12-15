"""PLAN.md B5: windows from the gain of the exact denoiser, with no classifier.

Gain of the exact denoiser along a unit direction e at state x and noise r:
    g = e' J e = Var_w(y . e) / r^2,    w = posterior weights over training points at x,
the e-e entry of the posterior covariance over r^2. For an isolated pair at half-gap a, at the midpoint, g = a^2 / r^2,
which falls through 1 at r = a.
For each level I take probe pairs: a training point and its nearest partner in the same class (fine), in a sibling
class of the same group (class), in another group (group). State: pair midpoint + r z, z orthogonal to e. The gain window
of a level is the largest r where the median gain over pairs is at least 1. I compare it with the measured retention window
of the same level from the condition file.

    python b5_gain_windows.py            # every hierarchy and FashionMNIST condition of Phase 2
"""
import glob, json, math, os, re, sys
import numpy as np, torch

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
from esf import EmpiricalScore, load_reference
import data as fm

DEV = torch.device(os.environ.get("ONSET_DEVICE") or "cpu")
P, NR = 256, 60
SKIP = ("fmnist_cond_gate1", "fmnist_cond_s2c2_n3000v", "fmnist_cond_steps96")


def hier_data(G, C, M, d, ratio, spread, seed=0):
    """same construction as hier_cond.py"""
    ap, ac = 1.0, ratio; ag = ratio * ac
    g = torch.Generator().manual_seed(1000 + seed)
    unit = lambda *s: torch.randn(*s, d, generator=g) / math.sqrt(d)
    ug, uc, up = unit(G), unit(G, C), unit(G, C, M)
    sp = torch.ones(G, C); sp[-1] = spread
    centre = ag * ug[:, None] + ac * uc
    Y = (centre[:, :, None] + (sp[:, :, None, None] * ap) * up).reshape(G * C * M, d)
    return Y, torch.arange(G * C).repeat_interleave(M), torch.arange(G).repeat_interleave(C)


def build(s):
    tag = s["tag"]
    m = re.match(r"hier_G(\d+)C(\d+)_ratio([\d.]+)_d(\d+)$", tag)
    if m: return hier_data(int(m[1]), int(m[2]), 128, int(m[4]), float(m[3]), 1.0)
    m = re.match(r"hier_spread(\d+)$", tag)
    if m: return hier_data(2, 2, 128, 32, 10.0, float(m[1]))
    names, class_idx = fm.parse_classes(",".join(s["classes"])); k = len(names)
    n_ref = s.get("n_ref")
    Y, lab = load_reference(class_idx, n_ref, 0)
    gid = torch.tensor([0, 0, 1, 1]) if k == 4 else None
    return Y, lab, gid


@torch.no_grad()
def gain_curve(esf, lab, gid, level, rs, seed=0):
    g = torch.Generator().manual_seed(seed)
    probe = torch.randperm(esf.N, generator=g)[:P].to(esf.Y.device)
    d = esf.sqdist(esf.Y[probe]).sqrt(); d[torch.arange(P), probe] = float("inf")
    lp, la = lab[probe][:, None], lab[None]
    if level == "fine": ok = lp == la
    elif level == "class": ok = (lp != la) & (gid[lp] == gid[la]) if gid is not None else (lp != la)
    else: ok = gid[lp] != gid[la]
    d = torch.where(ok, d, torch.full_like(d, float("inf"))); nb = d.argmin(1)
    y1, y2 = esf.Y[probe], esf.Y[nb]; m_, e = (y1 + y2) / 2, (y1 - y2); half = e.norm(dim=1) / 2; e = e / e.norm(dim=1, keepdim=True)
    z = torch.randn(m_.shape, generator=g).to(esf.Y.device); z = z - (z * e).sum(1, keepdim=True) * e
    proj = e @ esf.Y.T                                                      # [P, N]: y_j . e for each probe's direction
    out = []
    for r in rs:
        w = esf.weights(m_ + r * z, r * r)
        mu = (w * proj).sum(1, keepdim=True); var = (w * (proj - mu) ** 2).sum(1)
        out.append(var / (r * r))
    return torch.stack(out).cpu(), float(half.median()), lab[probe].cpu()


def window(rs, gm):
    """largest r where the median gain is at least 1, interpolated in log r"""
    above = np.nonzero(gm >= 1)[0]
    if len(above) == 0 or above[-1] == len(rs) - 1: return None
    j = above[-1]; x0, x1 = math.log(rs[j]), math.log(rs[j + 1]); y0, y1 = math.log(gm[j]), math.log(gm[j + 1])
    return math.exp(x0 + (0 - y0) * (x1 - x0) / (y1 - y0))


files = sorted(f for f in glob.glob(os.path.join(HERE, "out", "hier_*.json")) + glob.glob(os.path.join(HERE, "out", "fmnist_cond_*.json"))
               if not os.path.basename(f).startswith(SKIP))
if len(sys.argv) > 1: files = [f for f in files if any(a in f for a in sys.argv[1:])]
res = []
print("condition | level: measured window, gain window, ratio, median half-gap of the probe pairs", flush=True)
for fn in files:
    s = json.load(open(fn)); Y, lab, gid = build(s); k = int(lab.max()) + 1
    esf = EmpiricalScore(Y, lab, k, DEV); sc = s["scales"]; top = max(sc["h_coarse"], sc["h_mean"])
    rs = np.geomspace(0.02 * sc["h_fine"], 4 * top, NR)
    row = dict(tag=s["tag"], family="FashionMNIST" if s["tag"].startswith("fmnist") else "Gaussian hierarchy", levels={})
    txt = []
    for lvl in ("fine", "class", "group"):
        if lvl == "group" and gid is None: continue
        if s["windows"].get(lvl) is None: continue
        gc, half, pl = gain_curve(esf, lab.to(DEV), gid.to(DEV) if gid is not None else None, lvl, rs)
        gm = gc.median(1).values.numpy(); wg = window(rs, gm)
        row["levels"][lvl] = dict(measured=s["windows"][lvl], gain=wg, half_gap=half, g_med=gm.tolist(), g_q25=gc.quantile(0.25, 1).numpy().tolist(),
                                  g_q75=gc.quantile(0.75, 1).numpy().tolist())
        if lvl == "fine":                                                   # one gain window per class
            row["per_class"] = {}
            for c, nm in enumerate(s["classes"]):
                sel = pl == c
                if int(sel.sum()) >= 8 and s["windows"].get(f"fine_{nm}"):
                    row["per_class"][nm] = dict(measured=s["windows"][f"fine_{nm}"], gain=window(rs, gc[:, sel].median(1).values.numpy()), n=int(sel.sum()))
        txt.append(f"{lvl}: {s['windows'][lvl]:.2f} {wg if wg is None else round(wg, 2)} {'-' if wg is None else round(s['windows'][lvl] / wg, 2)} ({half:.2f})")
    row["rs"] = rs.tolist(); res.append(row)
    print(f"{s['tag']:32s} | " + " | ".join(txt), flush=True)
json.dump(res, open(os.path.join(HERE, "out", "b5_gain_windows.json"), "w"), indent=1)
for fam in ("Gaussian hierarchy", "FashionMNIST"):
    for lvl in ("fine", "class", "group"):
        q = [(r["levels"][lvl]["measured"], r["levels"][lvl]["gain"]) for r in res if r["family"] == fam and lvl in r["levels"] and r["levels"][lvl]["gain"]]
        if len(q) < 3: continue
        x, y = np.log([b for a, b in q]), np.log([a for a, b in q]); sl = np.polyfit(x, y, 1)[0]; rat = np.exp(y - x)
        print(f"{fam} {lvl}: {len(q)} conditions, measured against gain window slope {sl:.2f}, correlation {np.corrcoef(x, y)[0, 1]:.3f}, ratio median {np.median(rat):.2f}, range {rat.min():.2f} to {rat.max():.2f}")
for fam in ("Gaussian hierarchy", "FashionMNIST"):
    q = [(v["measured"], v["gain"]) for r in res if r["family"] == fam for v in r.get("per_class", {}).values() if v["gain"]]
    if len(q) >= 3:
        x, y = np.log([b for a, b in q]), np.log([a for a, b in q]); rat = np.exp(y - x)
        print(f"{fam} per-class fine: {len(q)} classes, slope {np.polyfit(x, y, 1)[0]:.2f}, correlation {np.corrcoef(x, y)[0, 1]:.3f}, ratio median {np.median(rat):.2f}, range {rat.min():.2f} to {rat.max():.2f}")
q = [(r["levels"][l]["measured"], r["levels"][l]["gain"]) for r in res for l in r["levels"] if r["levels"][l]["gain"]]
x, y = np.log([b for a, b in q]), np.log([a for a, b in q]); rat = np.exp(y - x)
print(f"all: {len(q)} windows, slope {np.polyfit(x, y, 1)[0]:.2f}, correlation {np.corrcoef(x, y)[0, 1]:.3f}, ratio median {np.median(rat):.2f}, range {rat.min():.2f} to {rat.max():.2f}")
print("DONE", flush=True)
