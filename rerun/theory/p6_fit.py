"""Part 6 desk fits. Inputs: p6_decomp.jsonl (+ p6_decomp_alt.jsonl), p6_blend.jsonl, p5_qcurve.jsonl, p5_frozen.json.
N.  nearest-image flips against q: one slope for every image family?
HB. line HB, no free slope: flips(r) = q(r) * (frozen hierarchy slope(r) + B), B = classifier misreads of 40% cross-class blends minus its
    misreads of training images. Against line H: q(r) * slope(r) + family misreads.
T.  the 10% onset from line HB, on seed means.
A.  the same saved outputs rescored with other classifiers (tags <set>@<prefix>).
F.  candidates not yet run (p6_cand.jsonl with p6_blend_cand.jsonl).
G.  blind check, with each family's own slope from the stored sets as the third line: sets and rescored classifiers that arrived after the freeze (p6_frozen.json). FREEZE=1 rewrites the freeze. ROWS=1 lists sets."""
import json, math, os, re, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); P = lambda n: os.path.join(HERE, n); rd = lambda n: [json.loads(l) for l in open(P(n))] if os.path.exists(P(n)) else []
Z = json.load(open(P("p5_frozen.json"))); LX = np.log(Z["xs"]); SG = np.array(Z["hier"]); SH = lambda X: float(np.interp(math.log(X), LX, SG))
MIS = dict(fmnist=0.027, mnist=0.005, kmnist=0.01); FAM = ("fmnist", "mnist", "kmnist"); TB = "cross_0.4"; base = lambda t: re.sub(r"_s\d$", "", t.split("@")[0])
BL = {r["tag"]: r for r in rd("p6_blend.jsonl")}; QC = {r["tag"]: r for r in rd("p5_qcurve.jsonl")}; D = rd("p6_decomp.jsonl"); DA = rd("p6_decomp_alt.jsonl"); ROWS = os.environ.get("ROWS")
Bof = lambda t: (BL[t][TB] - BL[t]["train"]) if t in BL else None
def cross(lx, y, level=0.1):
    y = np.asarray(y, float); ok = np.isfinite(y); lx, y = np.asarray(lx)[ok], y[ok]
    if len(y) == 0: return 2.0
    if y[0] >= level: return 0.3
    for i in range(1, len(y)):
        if y[i] >= level: return float(np.exp(lx[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (lx[i] - lx[i - 1])))
    return 2.0
def stat(d): d = np.asarray(d); return f"n {len(d):2d} mean {d.mean():+.3f} rms {np.sqrt((d ** 2).mean()):.3f} within 0.03 {int((abs(d) <= 0.03).sum()):2d}"

print("N. nearest-image flips = s q, one s for all image sets (seed 0, saved outputs)")
plain = [r for r in D if r["q"] is not None and not r["tag"].endswith("_cL")]
for X in (0.6, 0.77):
    A = [r for r in plain if r["X"] == X]; q = np.array([r["q"] for r in A]); nn = np.array([r["nn"] for r in A]); s = q @ nn / (q @ q); fam = np.array([r["fam"] for r in A])
    print(f"  onset {X}: s {s:.3f} (hierarchy slope {SH(X):.3f}), sd {np.std(nn - s * q):.3f}, within 0.03 in {int((abs(nn - s * q) <= 0.03).sum())} of {len(A)} | " +
          " | ".join(f"{f}: own s {q[fam == f] @ nn[fam == f] / (q[fam == f] @ q[fam == f]):.3f}, classifier flips minus nearest-image flips {np.mean([r['clf'] - r['nn'] for r in A if r['fam'] == f]):.3f}" for f in FAM))

def lines(r):
    B = Bof(r["tag"]) if "@" in r["tag"] or r["tag"].endswith("_cL") else Bof(base(r["tag"]))
    if B is None or r["q"] is None: return None
    return dict(r, B=B, hb=r["q"] * (SH(r["x"]) + B), h=r["q"] * SH(r["x"]) + MIS[r["fam"]])
print("HB. flips at 0.6 and 0.77 half-gaps against line HB and line H (seed 0, saved outputs)")
E0 = [x for x in map(lines, [r for r in D if not r["tag"].endswith("_cL")]) if x]
for X in (0.6, 0.77):
    for f in FAM:
        F = [r for r in E0 if r["X"] == X and r["fam"] == f]
        if F: print(f"  onset {X} {f:6s} HB: {stat([r['clf'] - r['hb'] for r in F])} | H: {stat([r['clf'] - r['h'] for r in F])} | B {np.mean([r['B'] for r in F]):.3f} ({min(r['B'] for r in F):.3f} to {max(r['B'] for r in F):.3f})")
    F = [r for r in E0 if r["X"] == X]; print(f"  onset {X} all    HB: {stat([r['clf'] - r['hb'] for r in F])} | H: {stat([r['clf'] - r['h'] for r in F])}")
if ROWS:
    for r in sorted(E0, key=lambda r: (r["X"], r["fam"], -r["q"])): print(f"    {r['X']} {r['fam']:6s} {r['tag']:28s} q {r['q']:.3f} B {r['B']:.3f} flips {r['clf']:.3f} HB {r['hb']:.3f} ({r['clf'] - r['hb']:+.3f}) H {r['h']:.3f} ({r['clf'] - r['h']:+.3f}) nn {r['nn']:.3f}")

def onset(tag, fam, lx, L, q):
    B = Bof(tag); m = cross(lx, L)
    if B is None: return None
    return dict(tag=tag, fam=fam, B=B, m=m, hb=cross(LX, np.array(q) * (SG + B)), h=cross(LX, np.array(q) * SG + MIS[fam]))
def tsum(T, key):
    side = sum((r["m"] < 0.77) == (r[key] < 0.77) for r in T); near = [r for r in T if r["m"] < 0.9 or r[key] < 0.9]; d = np.array([r[key] - r["m"] for r in near]) if near else np.zeros(1)
    return f"side of 0.77 right {side} of {len(T)}, onset within 0.1 half-gaps {int((abs(d) <= 0.1).sum())} of {len(near)}, mean {d.mean():+.3f}"
print("T. onset where flips reach 10% (seed means): measured against line HB and line H")
T0 = [x for x in (onset(t, r["fam"], np.log(r["xs"]), [np.nan if v is None else v for v in r["L"]], r["q"]) for t, r in QC.items() if r["fam"] in FAM and not t.endswith("_cL")) if x]
for f in FAM:
    T = [r for r in T0 if r["fam"] == f]
    if T: print(f"  {f:6s} HB: {tsum(T, 'hb')} | H: {tsum(T, 'h')}")
if ROWS:
    for r in sorted(T0, key=lambda r: (r["fam"], r["m"])): print(f"    {r['fam']:6s} {r['tag']:28s} B {r['B']:.3f} measured {r['m']:.2f} HB {r['hb']:.2f} H {r['h']:.2f}")

print("A. saved outputs rescored with another classifier: does line HB follow the classifier?")
E1 = [x for x in map(lines, DA + [r for r in D if r["tag"].endswith("_cL")]) if x]; orig = {(r["tag"], r["X"]): r for r in E0}
for r in sorted(E1, key=lambda r: (r["tag"], r["X"])):
    o = orig.get((re.sub(r"_cL$", "", r["tag"].split("@")[0]), r["X"]))
    print(f"  {r['X']} {r['tag']:44s} acc {r['acc']:.3f} B {r['B']:.3f} flips {r['clf']:.3f} HB {r['hb']:.3f} ({r['clf'] - r['hb']:+.3f})" + (f" | change from the stored classifier: B {r['B'] - o['B']:+.3f}, flips {r['clf'] - o['clf']:+.3f}, HB {r['hb'] - o['hb']:+.3f}" if o else ""))
for X in (0.6, 0.77):
    F = [r for r in E1 if r["X"] == X]
    if F: print(f"  SUM rescored onset {X} HB: {stat([r['clf'] - r['hb'] for r in F])}")

C = {r["tag"]: r for r in rd("p6_cand.jsonl")}; CB = {r["tag"]: r for r in rd("p6_blend_cand.jsonl")}
if C:
    print("F. candidates not yet run: q, B, then flips at 0.6 and 0.77 half-gaps and the 10% onset, line HB then line H")
    for t, c in C.items():
        q = np.array(c["q"]); g = lambda X, y: float(np.interp(math.log(X), LX, y)); B = (CB[t][TB] - CB[t]["train"]) if t in CB else None; mis = MIS.get(c["fam"], 0.01)
        hb = q * (SG + B) if B is not None else None; h = q * SG + mis
        print(f"  {c['fam']:6s} {t:18s} k {c['k']:2d} q(0.6) {g(0.6, q):.3f} q(0.77) {g(0.77, q):.3f} B {'none' if B is None else round(B, 3)} | HB: " + ("no classifier yet" if hb is None else f"{g(0.6, hb):.3f} {g(0.77, hb):.3f} 10% at {cross(LX, hb):.2f}") + f" | H: {g(0.6, h):.3f} {g(0.77, h):.3f} 10% at {cross(LX, h):.2f}")

FZ = P("p6_frozen.json")
if os.environ.get("FREEZE") or not os.path.exists(FZ): json.dump(dict(TB=TB, own={f"{f}_{X}": (lambda F: float(sum(r["q"] * r["clf"] for r in F) / sum(r["q"] ** 2 for r in F)))([r for r in E0 if r["fam"] == f and r["X"] == X]) for f in FAM for X in (0.6, 0.77)}, sets=sorted({base(r["tag"]) for r in D} | set(QC)), alt=sorted({r["tag"] for r in DA})), open(FZ, "w")); print("   froze the set list in p6_frozen.json")
OLD = json.load(open(FZ)); print("G. blind check: what arrived after the freeze")
for X in (0.6, 0.77):
    for f in FAM:
        F = [r for r in E0 if r["X"] == X and r["fam"] == f and base(r["tag"]) not in OLD["sets"]]
        if F: print(f"  SUM new sets {f:6s} onset {X} HB: {stat([r['clf'] - r['hb'] for r in F])} | H: {stat([r['clf'] - r['h'] for r in F])} | family slope {OLD['own'][f'{f}_{X}']:.3f} from the stored sets: {stat([r['clf'] - OLD['own'][f'{f}_{X}'] * r['q'] for r in F])}")
        if F and ROWS:
            for r in sorted(F, key=lambda r: -r["q"]): print(f"      {r['tag']:28s} q {r['q']:.3f} B {r['B']:.3f} flips {r['clf']:.3f} HB {r['hb']:.3f} H {r['h']:.3f} family {OLD['own'][f'{f}_{X}'] * r['q']:.3f}")
    F = [r for r in E1 if r["X"] == X and r["tag"] not in OLD["alt"] and "@" in r["tag"]]
    if F:
        print(f"  SUM new classifiers onset {X} HB: {stat([r['clf'] - r['hb'] for r in F])}")
        dd = [(r["clf"] - orig[(r["tag"].split("@")[0], X)]["clf"], r["hb"] - orig[(r["tag"].split("@")[0], X)]["hb"]) for r in F if (r["tag"].split("@")[0], X) in orig]
        if dd: print(f"  SUM new classifiers onset {X} change in flips against change in HB: n {len(dd)}, within 0.03 {sum(abs(a - b) <= 0.03 for a, b in dd)}, correlation {np.corrcoef([a for a, _ in dd], [b for _, b in dd])[0, 1] if len(dd) > 2 else float('nan'):+.2f}")
for f in FAM:
    T = [r for r in T0 if r["fam"] == f and r["tag"] not in OLD["sets"]]
    if T: print(f"  SUM new sets {f:6s} 10% onset HB: {tsum(T, 'hb')} | H: {tsum(T, 'h')}")
