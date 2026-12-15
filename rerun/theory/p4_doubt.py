"""Part 4 desk check: a second predictor from distances alone. For every dense-band set already run it noises 512 training
points to r = 0.75 half-gaps (x = y0 + r Z) and reads the exact posterior over training points:
  q  class doubt      1 - P(source class | x)
  e  class collision  1 - sum_c P(c | x)^2   (two posterior draws land in different classes)
  x2 cross pair       the two nearest training points differ in class
No sampler, no classifier. Flips at the flips-only peak come from the stored JSONs (seed mean, kappa 0.5, grid peak below
3 fine windows). Fit on hierarchies and 2-class MNIST sets, test on the rest. Writes theory/p4_doubt.jsonl."""
import glob, json, math, os, re, sys, collections, numpy as np, torch
torch.set_num_threads(1); HERE = os.path.dirname(os.path.abspath(__file__)); RR = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(RR, "..", "SmoothOperator", "experiments", "fmnist"))
import data as fm
from esf import load_reference
D, B, R0 = 32, 2, float(os.environ.get("R0H", "0.75"))


def point(f):
    d = json.load(open(f)); rr = [r for r in d["rows"] if r["kappa"] == 0.5 and r["r0"] < 3 * d["windows"]["fine"] and "L_flip" in r]
    if not rr or d["windows"]["class"] is None or not (d.get("dense") or "_d17" in f): return None
    b = max(rr, key=lambda r: r["I_flip"]); h = d["scales"]["h_fine"]
    return dict(cw=d["windows"]["class"] / h, flip=b["L_flip"], h=h, J=d)


def hierarchy(L, M, R, seed):
    g = torch.Generator().manual_seed(2000 + seed); unit = lambda *s: torch.randn(*s, D, generator=g) / math.sqrt(D)
    centre = torch.zeros(*([B] * (L - 1)), D)
    for q in range(1, L):
        u = unit(*([B] * q)); centre = centre + R ** (L - q) * u.reshape(*([B] * q), *([1] * (L - 1 - q)), D)
    up = unit(*([B] * (L - 1)), M); k = B ** (L - 1)
    return (centre[..., None, :] + up).reshape(-1, D).double(), torch.arange(k).repeat_interleave(M), k


@torch.no_grad()
def doubt(Y, lab, k, h, seed=0, n=512):
    Y = Y - Y.mean(0, keepdim=True); y2 = (Y ** 2).sum(1); N = len(Y); g = torch.Generator().manual_seed(11 + seed)
    src = torch.randint(0, N, (n,), generator=g); Z = torch.randn(n, Y.shape[1], generator=g, dtype=Y.dtype); r = R0 * h; q, e, x2 = [], [], []
    for a in range(0, n, 128):
        x = Y[src[a:a + 128]] + r * Z[a:a + 128]; d2 = ((x ** 2).sum(1, keepdim=True) - 2 * x @ Y.T + y2[None]).clamp_min_(0)
        w = torch.softmax(-d2 / (2 * r * r), 1).double(); pc = torch.zeros(len(x), k, dtype=torch.float64).index_add_(1, lab, w)
        q.append(1 - pc[torch.arange(len(x)), lab[src[a:a + 128]]]); e.append(1 - (pc ** 2).sum(1)); i2 = d2.topk(2, dim=1, largest=False).indices; x2.append((lab[i2[:, 0]] != lab[i2[:, 1]]).double())
    return float(torch.cat(q).mean()), float(torch.cat(e).mean()), float(torch.cat(x2).mean())


groups = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(RR, "out", "hierL*_d32_s?.json"))): groups[("hier", re.sub(r"_s\d$", "", os.path.basename(f)[:-5]))].append(f)
for f in sorted(glob.glob(os.path.join(RR, "out", "fmnist_cond_*_d17*.json"))):
    t = os.path.basename(f)[12:-5]
    if not t.endswith("_k"): groups[("mnist" if t.startswith("mnist") else "fmnist", re.sub(r"_s\d$", "", t))].append(f)
out = open(os.path.join(HERE, "p4_doubt.jsonl"), "w")
for (fam, tag), fs in groups.items():
    ps = [p for p in map(point, fs) if p]
    if not ps: continue
    J = ps[0]["J"]; h = float(np.mean([p["h"] for p in ps])) if fam != "hier" else ps[0]["h"]
    if fam == "hier":
        if J["L"] > 12 or J["ratio"] > 2.5: continue
        Y, lab, k = hierarchy(J["L"], J["M"], J["ratio"], J["seed"])
    else:
        os.environ["FMNIST_ROOT"] = os.path.join(RR, "data", "mnist" if fam == "mnist" else "fashion_mnist")
        _, cidx = fm.parse_classes(",".join(J["classes"])); Yi, lab = load_reference(cidx, J.get("n_ref"), 0); Y = Yi.reshape(len(Yi), -1).float(); k = len(cidx)
    q, e, x2 = doubt(Y, lab, k, h)
    r = dict(fam=fam, tag=tag, k=k, seeds=len(ps), cw=float(np.mean([p["cw"] for p in ps])), flip=float(np.mean([p["flip"] for p in ps])), q=q, e=e, x2=x2, acc=J.get("clf_acc"))
    out.write(json.dumps(r) + "\n"); out.flush(); print(f"{fam:6s} {tag:34s} k {k:5d} cw {r['cw']:.2f} flip {r['flip']:.3f} | q {q:.3f} e {e:.3f} x2 {x2:.3f}", flush=True)
print("DONE", flush=True)
