"""Part 7 desk check: the start rule on every image set with a classifier. start = min(0.77, onset where the line reaches 10%), floor 0.40 half-gaps.
Lines: HB = q (s + B); H = q s + family misreads; fixed = 0.77. Reads p5_qcurve.jsonl (seed means), p6_blend.jsonl, p5_frozen.json, p6_frozen.json.
Prints flips at the start, and the loss of flips-only I against (a) its maximum and (b) its maximum among onsets with flips <= 10%."""
import json, math, os, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); P = lambda n: os.path.join(HERE, n); rd = lambda n: [json.loads(l) for l in open(P(n))]
Z = json.load(open(P("p5_frozen.json"))); LX = np.log(Z["xs"]); SG = np.array(Z["hier"]); OLD = set(json.load(open(P("p6_frozen.json")))["sets"]); FLOOR = float(os.environ.get("FLOOR", "0.4")); LIM = float(os.environ.get("LIM", "0.1")); PL = float(os.environ.get("PRED_LIM", "0.08"))  # PRED_LIM: the level the line must reach, a safety margin when below LIM
BL = {r["tag"]: r for r in rd("p6_blend.jsonl")}; MIS = dict(fmnist=0.027, mnist=0.005, kmnist=0.01); FAM = ("fmnist", "mnist", "kmnist")
def cross(y, level):
    if y[0] >= level: return 0.3
    for i in range(1, len(y)):
        if y[i] >= level: return float(np.exp(LX[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (LX[i] - LX[i - 1])))
    return 2.0
R = []
for r in rd("p5_qcurve.jsonl"):
    t = r["tag"]
    if r["fam"] not in FAM or t.endswith("_cL") or t not in BL: continue
    q = np.array(r["q"]); L = np.array([np.nan if v is None else v for v in r["L"]], float); I = np.array([np.nan if v is None else v for v in r["I"]], float); B = BL[t]["cross_0.4"] - BL[t]["train"]
    at = lambda y, x: float(np.interp(math.log(x), LX, y)); ok = np.isfinite(I); Imax = np.nanmax(I); Ic = np.nanmax(np.where(ok & (L <= LIM), I, -1)); o = dict(fam=r["fam"], tag=t, new=t not in OLD, seeds=r["seeds"], m10=cross(np.nan_to_num(L, nan=0.0), LIM))
    for name, st in (("fixed", 0.77), ("H", max(min(0.77, cross(q * SG + MIS[r["fam"]], PL)), FLOOR)), ("HB", max(min(0.77, cross(q * (SG + B), PL)), FLOOR))):
        o[name] = dict(st=st, L=at(L, st), dI=Imax - at(I, st), dIc=Ic - at(I, st))
    R.append(o)
FZ = P("p7_frozen.json")
if not os.path.exists(FZ): json.dump(sorted(r["tag"] for r in rd("p5_qcurve.jsonl")), open(FZ, "w")); print("froze the Part 7 set list in p7_frozen.json")
OLD7 = set(json.load(open(FZ)))
def show(name, G):
    if not G: return
    print(f"{name} ({len(G)} sets)")
    for k in ("fixed", "H", "HB"):
        L = np.array([o[k]["L"] for o in G]); d = np.array([o[k]["dI"] for o in G]); dc = np.array([o[k]["dIc"] for o in G])
        print(f"  RULE {k:5s} flips over 0.10 in {int((L > 0.10).sum()):2d}, over 0.12 in {int((L > 0.12).sum()):2d}, over 0.15 in {int((L > 0.15).sum()):2d}, max {L.max():.3f} | loss of I against its maximum: median {np.median(d):.3f}, max {d.max():.3f} | against the best onset with flips <= 0.10: median {np.median(dc):.3f}, max {dc.max():.3f} | starts below 0.77 in {sum(o[k]['st'] < 0.77 for o in G)}")
for f in FAM: show(f, [o for o in R if o["fam"] == f])
show("all image sets", R); show("sets after the Part 6 freeze", [o for o in R if o["new"]])
B7 = [o for o in R if o["tag"] not in OLD7]
if B7:
    L = np.array([o["HB"]["L"] for o in B7]); d = np.array([o["HB"]["dI"] for o in B7]); L0 = np.array([o["fixed"]["L"] for o in B7])
    print(f"SUM blind rule HB: n {len(B7)}, flips over 0.12 in {int((L > 0.12).sum())}, max {L.max():.3f}, loss of I median {np.median(d):.3f} max {d.max():.3f} | fixed 0.77: flips over 0.12 in {int((L0 > 0.12).sum())}, max {L0.max():.3f}")
    for o in sorted(B7, key=lambda o: -o["fixed"]["L"]): print(f"    {o['fam']:6s} {o['tag']:28s} seeds {o['seeds']} measured 10% at {o['m10']:.2f} | start {o['HB']['st']:.2f} flips {o['HB']['L']:.3f} loss {o['HB']['dI']:+.3f} | at 0.77 flips {o['fixed']['L']:.3f}")
# seed means against line HB, for sets with 3 seeds or more
print("seed means against line HB (sets with 3 seeds or more)")
for X in (0.6, 0.77):
    for f in FAM:
        G = []
        for r in rd("p5_qcurve.jsonl"):
            if r["fam"] != f or r["seeds"] < 3 or r["tag"] not in BL: continue
            L = np.array([np.nan if v is None else v for v in r["L"]], float); B = BL[r["tag"]]["cross_0.4"] - BL[r["tag"]]["train"]; g = lambda y: float(np.interp(math.log(X), LX, y)); G.append((r["tag"], g(L) - g(np.array(r["q"]) * (SG + B))))
        if G:
            d = np.array([x[1] for x in G]); print(f"  SUM seed means {f} onset {X} HB: n {len(d)}, within 0.03 {int((abs(d) <= 0.03).sum())}, mean {d.mean():+.3f}, 0.03 or more above the line {int((d >= 0.03).sum())}" + ("  " + " ".join(f"{t.replace('_d17', '')}:{v:+.3f}" for t, v in G) if f == "kmnist" or os.environ.get("ROWS") else ""))
# kappa = 1 and hierarchies, from the stored curves
print("kappa 1: flips = q (s1 + B), s1 = hierarchy slope at kappa 1 by onset")
Q = rd("p5_qcurve.jsonl"); arr = lambda r, k: np.array([np.nan if v is None else v for v in r.get(k) or [None] * len(LX)], float); H = [r for r in Q if r["fam"] == "hier" and "_d32" in r["tag"]]
S1 = np.array([(lambda q, y: float(q @ y / (q @ q)) if len(q) else np.nan)(np.array([r["q"][j] for r in H if np.isfinite(arr(r, "L1")[j])]), np.array([arr(r, "L1")[j] for r in H if np.isfinite(arr(r, "L1")[j])])) for j in range(len(LX))])
for X in (0.6, 0.77):
    line = f"  onset {X}: s1 {float(np.interp(math.log(X), LX, S1)):.3f} (kappa 0.5: {float(np.interp(math.log(X), LX, SG)):.3f})"
    for f in FAM:
        d = [float(np.interp(math.log(X), LX, arr(r, "L1"))) - float(np.interp(math.log(X), LX, np.array(r["q"]) * (S1 + BL[r["tag"]]["cross_0.4"] - BL[r["tag"]]["train"]))) for r in Q if r["fam"] == f and r["tag"] in BL and not r["tag"].endswith("_cL") and np.isfinite(arr(r, "L1")).any()]
        if d: line += f" | {f} n {len(d)} mean {np.mean(d):+.3f} rms {np.sqrt(np.mean(np.square(d))):.3f} within 0.03 {int((np.abs(d) <= 0.03).sum())}"
    print(line)
print("hierarchies, B = 0: the same rule")
Gh = []
for r in H:
    q = np.array(r["q"]); L = arr(r, "L"); I = arr(r, "I"); st = max(min(0.77, cross(q * SG, PL)), FLOOR); at = lambda y, x: float(np.interp(math.log(x), LX, y)); Gh.append((at(L, st), np.nanmax(I) - at(I, st), at(L, 0.77), st))
Lh = np.array([g[0] for g in Gh]); print(f"  RULE HB    n {len(Gh)} flips over 0.12 in {int((Lh > 0.12).sum())}, max {Lh.max():.3f} | loss of I median {np.median([g[1] for g in Gh]):.3f} max {max(g[1] for g in Gh):.3f} | fixed 0.77: over 0.12 in {sum(g[2] > 0.12 for g in Gh)}, max {max(g[2] for g in Gh):.3f} | starts below 0.77 in {sum(g[3] < 0.77 for g in Gh)}")
if os.environ.get("ROWS"):
    for o in sorted(R, key=lambda o: -o["fixed"]["L"]): print(f"  {o['fam']:6s} {o['tag']:28s} seeds {o['seeds']} 10% at {o['m10']:.2f} | fixed {o['fixed']['L']:.3f} | H start {o['H']['st']:.2f} flips {o['H']['L']:.3f} loss {o['H']['dI']:+.3f} | HB start {o['HB']['st']:.2f} flips {o['HB']['L']:.3f} loss {o['HB']['dI']:+.3f}")

CF = P("p7_cand.jsonl")
if os.path.exists(CF):
    CB = {r["tag"]: r for r in rd("p7_blend_cand.jsonl")} if os.path.exists(P("p7_blend_cand.jsonl")) else {}; MB = dict(fmnist=0.086, mnist=0.089, kmnist=0.150)
    print("candidates: start of the rule and line HB there. B from p7_blend_cand.jsonl, else the family mean (marked est)")
    for c in rd("p7_cand.jsonl"):
        q = np.array(c["q"]); b = CB.get(c["tag"]); B = (b["cross_0.4"] - b["train"]) if b else MB[c["fam"]]; hb = q * (SG + B); st = max(min(0.77, cross(hb, PL)), FLOOR); g = lambda x: float(np.interp(math.log(x), LX, hb))
        print(f"  {c['fam']:6s} {c['tag']:30s} k {c['k']:2d} q(0.6) {float(np.interp(math.log(0.6), LX, q)):.3f} q(0.77) {float(np.interp(math.log(0.77), LX, q)):.3f} B {B:.3f}{'' if b else ' est'} | HB at 0.6 {g(0.6):.3f}, at 0.77 {g(0.77):.3f}, 10% at {cross(hb, 0.1):.2f} | rule starts at {st:.2f}, HB there {g(st):.3f}")
