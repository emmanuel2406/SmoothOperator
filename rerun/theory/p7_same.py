"""Part 7 desk check: does the classifier's misreading of same-class midpoints carry what line HB leaves?
S = classifier misreads of same-class midpoints minus its misreads of training images (theory/p6_blend.jsonl).
Line HB2: flips = q (s + B) + c S, one c for all sets. Reads p6_decomp.jsonl, p6_decomp_alt.jsonl, p6_blend.jsonl, p5_frozen.json, p6_frozen.json."""
import json, math, os, re, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); P = lambda n: os.path.join(HERE, n); rd = lambda n: [json.loads(l) for l in open(P(n))] if os.path.exists(P(n)) else []
Z = json.load(open(P("p5_frozen.json"))); SH = lambda X: float(np.interp(math.log(X), np.log(Z["xs"]), Z["hier"])); OLD = json.load(open(P("p6_frozen.json")))
BL = {r["tag"]: r for r in rd("p6_blend.jsonl")}; base = lambda t: re.sub(r"_s\d$", "", t.split("@")[0]); FAM = ("fmnist", "mnist", "kmnist")
def row(r):
    k = r["tag"] if ("@" in r["tag"] or r["tag"].endswith("_cL")) else base(r["tag"])
    if k not in BL or r["q"] is None: return None
    b = BL[k]; return dict(r, B=b["cross_0.4"] - b["train"], S=b["same"] - b["train"], hb=r["q"] * (SH(r["x"]) + b["cross_0.4"] - b["train"]), new=base(r["tag"]) not in OLD["sets"])
D = [x for x in map(row, [r for r in rd("p6_decomp.jsonl") if not r["tag"].endswith("_cL")]) if x]; A = [x for x in map(row, rd("p6_decomp_alt.jsonl")) if x]
st = lambda d: f"n {len(d):2d} mean {np.mean(d):+.3f} rms {np.sqrt(np.mean(np.square(d))):.3f} in0.03 {int((np.abs(d) <= 0.03).sum()):2d}"
C = {}
for X in (0.6, 0.77):
    F = [r for r in D if r["X"] == X and not r["new"]]; res = np.array([r["clf"] - r["hb"] for r in F]); S = np.array([r["S"] for r in F]); c = float(S @ res / (S @ S)); C[X] = c
    print(f"onset {X}: c fitted on the {len(F)} sets seen before Q37: {c:.3f} | corr(HB residual, S) {np.corrcoef(res, S)[0, 1]:+.2f}")
    for name, G in [(f, [r for r in D if r["X"] == X and r["fam"] == f and not r["new"]]) for f in FAM] + [("new kmnist", [r for r in D if r["X"] == X and r["new"] and r["fam"] == "kmnist"]), ("new other", [r for r in D if r["X"] == X and r["new"] and r["fam"] != "kmnist"]), ("rescored", [r for r in A if r["X"] == X])]:
        if G: print(f"  {name:11s} HB: {st([r['clf'] - r['hb'] for r in G])} | HB2: {st([r['clf'] - r['hb'] - c * r['S'] for r in G])} | S mean {np.mean([r['S'] for r in G]):+.3f} ({min(r['S'] for r in G):+.3f} to {max(r['S'] for r in G):+.3f})")
    o = {(r["tag"], X): r for r in D if r["X"] == X}; dd = [(r["clf"] - o[(r["tag"].split("@")[0], X)]["clf"], r["hb"] - o[(r["tag"].split("@")[0], X)]["hb"], c * (r["S"] - o[(r["tag"].split("@")[0], X)]["S"])) for r in A if r["X"] == X and (r["tag"].split("@")[0], X) in o]
    if dd:
        a = np.array(dd); print(f"  rescored changes n {len(a)}: flips against HB within 0.03 {int((abs(a[:, 0] - a[:, 1]) <= 0.03).sum())}, rms {np.sqrt(np.mean((a[:, 0] - a[:, 1]) ** 2)):.3f} | against HB2 within 0.03 {int((abs(a[:, 0] - a[:, 1] - a[:, 2]) <= 0.03).sum())}, rms {np.sqrt(np.mean((a[:, 0] - a[:, 1] - a[:, 2]) ** 2)):.3f}")
if os.environ.get("ROWS"):
    for r in sorted([r for r in D if r["new"]] + A, key=lambda r: (r["X"], r["tag"])): print(f"  {r['X']} {r['tag']:36s} q {r['q']:.3f} B {r['B']:.3f} S {r['S']:+.3f} flips {r['clf']:.3f} HB {r['hb']:.3f} ({r['clf'] - r['hb']:+.3f}) HB2 ({r['clf'] - r['hb'] - C[r['X']] * r['S']:+.3f})")
