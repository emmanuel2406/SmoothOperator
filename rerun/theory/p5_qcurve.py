"""Part 5 desk check: the class-doubt curve q(r) for every stored dense-band set, at 24 onsets from 0.3 to 2 half-gaps.
x = y0 + r Z with one draw of (y0, Z) per set, so d2(r) = |y0-Y|^2 + 2 r Z.(y0-Y) + r^2 |Z|^2 and all onsets share two matmuls.
Beside q it stores the measured flips-only L and I (kappa 0.5, seed mean, interpolated in log onset) on the same grid.
Writes theory/p5_qcurve.jsonl. No sampler, no classifier."""
import glob, json, math, os, re, sys, collections, numpy as np, torch
torch.set_num_threads(1); HERE = os.path.dirname(os.path.abspath(__file__)); RR = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(RR, "..", "SmoothOperator", "experiments", "fmnist"))
import data as fm
from esf import load_reference
D, B = 32, 2; XS = np.exp(np.linspace(math.log(0.3), math.log(2.0), 24))


def curves(f):
    d = json.load(open(f)); h = d["scales"]["h_fine"]; lx = np.log(XS)
    def one(kap):
        rr = sorted([r for r in d["rows"] if r["kappa"] == kap and "L_flip" in r and r["r0"] < 3 * d["windows"]["fine"]], key=lambda r: r["r0"])
        if len(rr) < 5: return None
        x = np.log([r["r0"] / h for r in rr]); L = np.array([r["L_flip"] for r in rr]); I = np.array([r["I_flip"] for r in rr]); ok = (lx >= x[0]) & (lx <= x[-1]); b = int(np.argmax(I))
        return np.where(ok, np.interp(lx, x, L), np.nan), np.where(ok, np.interp(lx, x, I), np.nan), float(np.exp(x[b])), float(L[b])
    a = one(0.5); c = one(1.0)
    if a is None or d["windows"]["class"] is None or not (d.get("dense") or "_d17" in f): return None
    nan = np.full(len(XS), np.nan)
    return dict(h=h, cw=d["windows"]["class"] / h, J=d, L=a[0], I=a[1], peak=a[2], flip=a[3], L1=c[0] if c else nan, I1=c[1] if c else nan)


def hierarchy(L, M, R, seed, D=32):
    g = torch.Generator().manual_seed(2000 + seed); unit = lambda *s: torch.randn(*s, D, generator=g) / math.sqrt(D)
    centre = torch.zeros(*([B] * (L - 1)), D)
    for q in range(1, L):
        u = unit(*([B] * q)); centre = centre + R ** (L - q) * u.reshape(*([B] * q), *([1] * (L - 1 - q)), D)
    up = unit(*([B] * (L - 1)), M); k = B ** (L - 1)
    return (centre[..., None, :] + up).reshape(-1, D).double(), torch.arange(k).repeat_interleave(M), k


@torch.no_grad()
def qcurve(Y, lab, k, h, seed=0, n=512):
    Y = Y - Y.mean(0, keepdim=True); y2 = (Y ** 2).sum(1); N = len(Y); g = torch.Generator().manual_seed(11 + seed)
    src = torch.randint(0, N, (n,), generator=g); Z = torch.randn(n, Y.shape[1], generator=g, dtype=Y.dtype)
    q = np.zeros(len(XS)); e = np.zeros(len(XS))
    for a in range(0, n, 64):
        s = src[a:a + 64]; y0 = Y[s]; z = Z[a:a + 64]
        A = ((y0 ** 2).sum(1, keepdim=True) - 2 * y0 @ Y.T + y2[None]).clamp_min_(0).double(); Bm = ((z * y0).sum(1, keepdim=True) - z @ Y.T).double()
        for j, xh in enumerate(XS):
            r = xh * h; w = torch.softmax(-(A + 2 * r * Bm) / (2 * r * r), 1)
            pc = torch.zeros(len(s), k, dtype=torch.float64).index_add_(1, lab, w)
            q[j] += float((1 - pc[torch.arange(len(s)), lab[s]]).sum()); e[j] += float((1 - (pc ** 2).sum(1)).sum())
    return q / n, e / n


if os.environ.get("HCAND"):  # hierarchy candidates not run yet: HCAND="L:M:ratio:d ..." , 3 seeds each, half-gap from 512 points
    out = open(os.path.join(HERE, os.environ.get("OUT", "p5_cand.jsonl")), "a")
    for a in os.environ["HCAND"].split():
        L_, M_, R_, d_ = a.split(":"); qs = []; hs = []
        for sd in (0, 1, 2):
            Y, lab, k = hierarchy(int(L_), int(M_), float(R_), sd, int(d_)); g = torch.Generator().manual_seed(5 + sd); pr = torch.randperm(len(Y), generator=g)[:512]
            dd = ((Y[pr] ** 2).sum(1, keepdim=True) - 2 * Y[pr] @ Y.T + (Y ** 2).sum(1)[None]).clamp_min_(0); dd[torch.arange(len(pr)), pr] = float("inf")
            h = float(torch.where(lab[pr][:, None] == lab[None], dd, torch.full_like(dd, float("inf"))).min(1).values.sqrt().median()) / 2; hs.append(h); qs.append(qcurve(Y, lab, k, h, seed=sd)[0])
        q = np.mean(qs, 0); tag = f"hierL{L_}_b2M{M_}_ratio{R_}_d{d_}"
        out.write(json.dumps(dict(fam="hier", tag=tag, k=k, N=len(Y), h=float(np.mean(hs)), xs=[round(float(x), 4) for x in XS], q=[round(float(v), 5) for v in q])) + "\n"); out.flush()
        print(f"hier   {tag:30s} k {k} h {np.mean(hs):.3f} | q(0.5,0.6,0.77,1.0) {np.interp(0.5, XS, q):.3f} {np.interp(0.6, XS, q):.3f} {np.interp(0.77, XS, q):.3f} {np.interp(1.0, XS, q):.3f}", flush=True)
    sys.exit(0)
if os.environ.get("CAND"):  # candidate image sets not run yet: CAND="name=classes;name@n_ref=classes", FMNIST_ROOT picks the dataset
    os.environ.setdefault("FMNIST_ROOT", os.path.join(RR, "data", "fashion_mnist")); fam = os.path.basename(os.environ["FMNIST_ROOT"].rstrip("/")).replace("fashion_mnist", "fmnist")
    assert os.path.exists(os.path.join(os.environ["FMNIST_ROOT"], "train-images-idx3-ubyte.gz")), "dataset files missing: data.py would download FashionMNIST into this folder"
    out = open(os.path.join(HERE, os.environ.get("OUT", "p5_cand.jsonl")), "a")
    for a in os.environ["CAND"].split(";"):
        name, spec = a.split("=", 1); nref = None
        if "@" in name: name, nref = name.split("@"); nref = int(nref)
        _, cidx = fm.parse_classes(spec); Yi, lab = load_reference(cidx, nref, 0); Y = Yi.reshape(len(Yi), -1).float(); Yc = Y - Y.mean(0, keepdim=True); y2 = (Yc ** 2).sum(1); g = torch.Generator().manual_seed(0); fine = []
        for pc in torch.randperm(len(Y), generator=g)[:1000].split(250):
            dd = ((Yc[pc] ** 2).sum(1, keepdim=True) - 2 * Yc[pc] @ Yc.T + y2[None]).clamp_min_(0); dd[torch.arange(len(pc)), pc] = float("inf")
            fine.append(torch.where(lab[pc][:, None] == lab[None], dd, torch.full_like(dd, float("inf"))).min(1).values.sqrt())
        h = float(torch.cat(fine).median()) / 2; q, e = qcurve(Y, lab, len(cidx), h)
        out.write(json.dumps(dict(fam=fam, tag=name, classes=spec, n_ref=nref, k=len(cidx), N=len(Y), h=h, xs=[round(float(x), 4) for x in XS], q=[round(float(v), 5) for v in q], e=[round(float(v), 5) for v in e])) + "\n"); out.flush()
        print(f"{fam:6s} {name:20s} k {len(cidx):2d} N {len(Y):6d} h {h:.2f} | q(0.5,0.6,0.77,1.0) {np.interp(0.5, XS, q):.3f} {np.interp(0.6, XS, q):.3f} {np.interp(0.77, XS, q):.3f} {np.interp(1.0, XS, q):.3f}", flush=True)
    sys.exit(0)
groups = collections.defaultdict(list)
for f in sorted(glob.glob(os.path.join(RR, "out", "hierL*_d*_s?.json"))): groups[("hier", re.sub(r"_s\d$", "", os.path.basename(f)[:-5]))].append(f)
for f in sorted(glob.glob(os.path.join(RR, "out", "fmnist_cond_*_d17*.json"))):
    t = os.path.basename(f)[12:-5]
    if not t.endswith("_k"): groups[("kmnist" if t.startswith("kmnist") else "mnist" if t.startswith("mnist") else "fmnist", re.sub(r"_s\d$", "", t))].append(f)
out = open(os.path.join(HERE, os.environ.get("OUT", "p5_qcurve.jsonl")), "w")
for (fam, tag), fs in groups.items():
    ps = [p for p in map(curves, fs) if p]
    if not ps: continue
    J = ps[0]["J"]
    if fam == "hier":
        if J["L"] > 12 or J["ratio"] > 2.5: continue
        qs = []
        for p in ps:
            Y, lab, k = hierarchy(p["J"]["L"], p["J"]["M"], p["J"]["ratio"], p["J"]["seed"], p["J"].get("d", 32)); qs.append(qcurve(Y, lab, k, p["h"]))
        q = np.mean([a for a, _ in qs], 0); e = np.mean([b for _, b in qs], 0)
    else:
        os.environ["FMNIST_ROOT"] = os.path.join(RR, "data", {"mnist": "mnist", "kmnist": "kmnist"}.get(fam, "fashion_mnist"))
        _, cidx = fm.parse_classes(",".join(J["classes"])); Yi, lab = load_reference(cidx, J.get("n_ref"), 0); Y = Yi.reshape(len(Yi), -1).float(); k = len(cidx)
        q, e = qcurve(Y, lab, k, float(np.mean([p["h"] for p in ps])))
    nm = lambda key: [None if not np.isfinite(v) else round(float(v), 5) for v in np.nanmean([p[key] for p in ps], 0)]
    r = dict(fam=fam, tag=tag, k=k, seeds=len(ps), cw=float(np.mean([p["cw"] for p in ps])), xs=[round(float(x), 4) for x in XS], q=[round(float(v), 5) for v in q],
             e=[round(float(v), 5) for v in e], L=nm("L"), I=nm("I"), L1=nm("L1"), I1=nm("I1"), peak=float(np.exp(np.mean([math.log(p["peak"]) for p in ps]))), flip=float(np.mean([p["flip"] for p in ps])),
             peaks=[p["peak"] for p in ps], flips=[p["flip"] for p in ps], acc=J.get("clf_acc"))
    out.write(json.dumps(r) + "\n"); out.flush()
    print(f"{fam:6s} {tag:34s} k {k:4d} n {len(ps)} cw {r['cw']:.2f} peak {r['peak']:.2f} flip {r['flip']:.3f} | q(0.5,0.77,1.0) {np.interp(0.5, XS, q):.3f} {np.interp(0.77, XS, q):.3f} {np.interp(1.0, XS, q):.3f}", flush=True)
print("DONE", flush=True)
