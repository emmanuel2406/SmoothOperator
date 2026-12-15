"""Part 5 desk fits on theory/p5_qcurve.jsonl. A: flips at a fixed onset vs q there, hierarchy slope tested blind on images.
B: the onset where flips reach 10%, predicted from q(r) alone, against the measured one. C: flips at the measured peak vs q there.
D: the capped start rule min(0.77, predicted 10% onset): flips and loss of I. Env IN, ROWS=1, MIS_F, MIS_M."""
import json, math, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); R = [json.loads(l) for l in open(os.path.join(HERE, os.environ.get("IN", "p5_qcurve.jsonl")))]
MIS = dict(hier=0.0, mnist=float(os.environ.get("MIS_M", "0.005")), fmnist=float(os.environ.get("MIS_F", "0.027")), kmnist=float(os.environ.get("MIS_K", os.environ.get("MIS_NEW", "0.01"))))
for r in R:
    for key in ("q", "e", "L", "I"): r[key] = np.array([np.nan if v is None else v for v in r[key]], float)
    r["lx"] = np.log(r["xs"])
at = lambda r, key, x: float(np.interp(math.log(x), r["lx"], r[key]))
fams = lambda f: [r for r in R if r["fam"] == f]
def cross(lx, y, level):
    """first upward crossing of level, linear in log onset; None if never, 'lo' if already above at the first finite point"""
    ok = np.isfinite(y); lx, y = lx[ok], y[ok]
    if y[0] >= level: return "lo"
    for i in range(1, len(y)):
        if y[i] >= level: return float(np.exp(lx[i - 1] + (level - y[i - 1]) / (y[i] - y[i - 1]) * (lx[i] - lx[i - 1])))
    return None

print("A. flips at a fixed onset = s q(onset) + misreads. s fitted on hierarchies through 0, then blind on images")
SL = {}
for X in (0.5, 0.6, 0.65, 0.7, 0.77, 0.85, 0.92, 1.0, 1.2):
    H = fams("hier"); q = np.array([at(r, "q", X) for r in H]); y = np.array([at(r, "L", X) for r in H]); s = q @ y / (q @ q); SL[X] = s
    b = np.polyfit(q, y, 1); line = f"  onset {X:4.2f} | hier n {len(H)} s {s:.3f} sd {np.std(y - s * q):.3f} free {b[1]:+.3f}+{b[0]:.3f}q"
    for f in ("fmnist", "mnist"):
        F = fams(f); res = np.array([at(r, "L", X) - MIS[f] - s * at(r, "q", X) for r in F]); qq = np.array([at(r, "q", X) for r in F]); yy = np.array([at(r, "L", X) - MIS[f] for r in F])
        line += f" | {f} n {len(F)} mean {res.mean():+.3f} rms {np.sqrt((res ** 2).mean()):.3f} in0.03 {int((abs(res) <= 0.03).sum())} own s {qq @ yy / (qq @ qq):.3f}"
    print(line)
# pooled over onsets: is flips one function of q?
print("A2. pooled over onsets 0.45 to 1.3: flips = a q + b q^2 on hierarchies")
P = [(q, L, x) for r in fams("hier") for q, L, x in zip(r["q"], r["L"], r["xs"]) if 0.45 <= x <= 1.3 and np.isfinite(L)]
pq = np.array([p[0] for p in P]); pL = np.array([p[1] for p in P]); Aq = np.stack([pq, pq ** 2], 1); ab, *_ = np.linalg.lstsq(Aq, pL, rcond=None); s1 = pq @ pL / (pq @ pq)
print(f"  n {len(P)} linear s {s1:.3f} sd {np.std(pL - s1 * pq):.3f} | quadratic {ab[0]:.3f} q {ab[1]:+.3f} q^2 sd {np.std(pL - Aq @ ab):.3f}")
G = lambda q: ab[0] * q + ab[1] * q ** 2
for f in ("fmnist", "mnist"):
    for lo, hi in ((0.45, 0.7), (0.7, 0.9), (0.9, 1.3)):
        res = np.array([L - MIS[f] - G(q) for r in fams(f) for q, L, x in zip(r["q"], r["L"], r["xs"]) if lo <= x <= hi and np.isfinite(L)])
        print(f"  blind {f:6s} onsets {lo}-{hi}: n {len(res)} mean {res.mean():+.3f} rms {np.sqrt((res ** 2).mean()):.3f}")

XG = np.array(R[0]["xs"]); FZ = os.path.join(HERE, "p5_frozen.json")
def slopes(f):
    F = fams(f); o = []
    for j in range(len(XG)):
        q = np.array([r["q"][j] for r in F if np.isfinite(r["L"][j])]); y = np.array([r["L"][j] - MIS[f] for r in F if np.isfinite(r["L"][j])]); o.append(float(q @ y / (q @ q)) if len(q) else float("nan"))
    return np.array(o)
if os.environ.get("FREEZE") or not os.path.exists(FZ):
    json.dump(dict(xs=list(map(float, XG)), hier=list(slopes("hier")), fmnist=list(slopes("fmnist")), mnist=list(slopes("mnist")), MIS=MIS, tags=sorted(r["tag"] for r in R)), open(FZ, "w")); print("   froze slopes in p5_frozen.json")
Z = json.load(open(FZ)); SG = np.array(Z["hier"]); SOWN = dict(hier=SG, fmnist=np.array(Z["fmnist"]), mnist=np.array(Z["mnist"])); OLD = set(Z["tags"])
print("   frozen slope by grid onset, hierarchies:", " ".join(f"{x:.2f}:{v:.3f}" for x, v in zip(XG, SG)))
print("   frozen slope by grid onset, MNIST own:  ", " ".join(f"{x:.2f}:{v:.3f}" for x, v in zip(XG, SOWN["mnist"])))
print("B. onset where flips reach 10%: measured vs predicted from q(r) alone")
def qstar(level):  # invert G
    a, b = ab; return level / a if abs(b) < 1e-9 else (-a + math.sqrt(a * a + 4 * b * level)) / (2 * b)
rowsB = []
for r in R:
    m = cross(r["lx"], r["L"], 0.1); lv = 0.1 - MIS[r["fam"]]
    pq_ = cross(r["lx"], r["q"], qstar(lv)); pl = cross(r["lx"], r["q"], lv / SL[0.77])
    r["pred"] = SG * r["q"] + MIS[r["fam"]]; r["p10s"] = cross(r["lx"], r["pred"], 0.1)
    r["m10"], r["p10"], r["p10lin"] = m, pq_, pl; rowsB.append(r)
num = lambda v: v if isinstance(v, float) else (0.3 if v == "lo" else 2.0)
for f in ("hier", "fmnist", "mnist"):
    F = fams(f); both = [r for r in F if isinstance(r["m10"], float) and isinstance(r["p10"], float)]
    for name, key in (("slope by onset", "p10s"), ("quadratic", "p10"), ("linear 0.77 slope", "p10lin")):
        b2 = [r for r in F if isinstance(r["m10"], float) and isinstance(r[key], float) and r["m10"] <= 0.9]
        if b2:
            d = np.array([math.log(r[key] / r["m10"]) for r in b2]); dd = np.array([r[key] - r["m10"] for r in b2])
            print(f"  {f:6s} {name:18s} measured 10% onset <= 0.9 h: n {len(b2)} of {len(F)} | mean log ratio {d.mean():+.3f} rms {np.sqrt((d ** 2).mean()):.3f} | mean diff {dd.mean():+.3f} h, max |diff| {abs(dd).max():.3f} h, within 0.1 h {int((abs(dd) <= 0.1).sum())}")
        a = sum(1 for r in F if (num(r["m10"]) < 0.77) == (num(r[key]) < 0.77)); mm = [r["tag"] for r in F if (num(r["m10"]) < 0.77) != (num(r[key]) < 0.77)]
        print(f"         {name:18s} 'reaches 10% before 0.77 h' agrees in {a} of {len(F)}; measured yes {sum(1 for r in F if num(r['m10']) < 0.77)}; misses {mm}")

print("C. flips at the measured peak vs q at that peak, and vs q at 0.75")
for f in ("hier", "fmnist", "mnist"):
    F = fams(f); y = np.array([r["flip"] - MIS[f] for r in F]); pk = np.array([r["peak"] for r in F])
    for name, q in (("q(peak)", np.array([at(r, "q", min(max(r["peak"], 0.3), 2.0)) for r in F])), ("q(0.75)", np.array([at(r, "q", 0.75) for r in F]))):
        s = q @ y / (q @ q); b = np.polyfit(q, y, 1); print(f"  {f:6s} {name}: through 0 s {s:.3f} sd {np.std(y - s * q):.3f} | free {b[1]:+.3f}+{b[0]:.3f}q sd {np.std(y - np.polyval(b, q)):.3f}")
    q77 = np.array([at(r, "q", 0.77) for r in F]); b = np.polyfit(q77, pk, 1)
    print(f"         peak onset = {b[1]:.3f} {b[0]:+.3f} q(0.77), corr {np.corrcoef(q77, pk)[0, 1]:+.2f}; peak median {np.median(pk):.2f}, range {pk.min():.2f} to {pk.max():.2f}; for q(0.77)>0.4: mean peak {pk[q77 > 0.4].mean() if (q77 > 0.4).any() else float('nan'):.2f} (n {(q77 > 0.4).sum()}); q<0.2: {pk[q77 < 0.2].mean() if (q77 < 0.2).any() else float('nan'):.2f} (n {(q77 < 0.2).sum()})")

print("D. start = min(0.77, predicted 10% onset), floor 0.45: flips there and loss of flips-only I against its maximum on the grid")
def rule(r, S):
    p = cross(r["lx"], S * r["q"] + MIS[r["fam"]], 0.1); return max(min(0.77, num(p)), 0.45)
RULES = (("fixed 0.77", lambda r: 0.77), ("fixed 0.60", lambda r: 0.60), ("H: hierarchy slope", lambda r: rule(r, SG)), ("C: MNIST slope for all", lambda r: rule(r, SOWN["mnist"])))
for f in ("hier", "fmnist", "mnist"):
    F = fams(f)
    for nm_, fn in RULES:
        out = []
        for r in F:
            st = fn(r); ok = np.isfinite(r["I"]); Imax = np.nanmax(r["I"][ok]); out.append((r["tag"], st, at(r, "L", st), Imax - at(r, "I", st)))
        L = np.array([o[2] for o in out]); d = np.array([o[3] for o in out])
        print(f"  {f:6s} n {len(F)} {nm_:24s} flips>0.10 in {int((L > 0.1).sum()):2d}, >0.12 in {int((L > 0.12).sum()):2d}, max {L.max():.3f} | I loss max {d.max():.3f} median {np.median(d):.3f} | starts below 0.77 in {sum(1 for o in out if o[1] < 0.77)}")
        if os.environ.get("ROWS") and nm_[0] in "HC":
            for o in sorted(out, key=lambda o: -o[2])[:8]: print(f"      {o[0]:34s} start {o[1]:.2f} flips {o[2]:.3f} Iloss {o[3]:+.3f}")
if os.environ.get("ROWS"):
    print("rows: fam tag k cw peak flip q(peak) q(0.77) L(0.77) m10 p10 p10lin")
    f2 = lambda v: f"{v:.2f}" if isinstance(v, float) else str(v)
    for r in sorted(R, key=lambda r: (r["fam"], -at(r, "q", 0.77))):
        print(f"  {r['fam']:6s} {r['tag']:34s} k {r['k']:4d} cw {r['cw']:.2f} peak {r['peak']:.2f} flip {r['flip']:.3f} qpk {at(r, 'q', min(max(r['peak'], 0.3), 2.0)):.3f} q77 {at(r, 'q', 0.77):.3f} L77 {at(r, 'L', 0.77):.3f} m10 {f2(r['m10'])} p10s {f2(r['p10s'])} quad {f2(r['p10'])} lin {f2(r['p10lin'])}")

print("E. kappa = 1: flips at a fixed onset against the same q")
for X in (0.6, 0.77):
    line = f"  onset {X:4.2f}"
    for f in ("hier", "fmnist", "mnist"):
        F = [r for r in fams(f) if r.get("L1") and r["L1"][8] is not None]
        if not F: continue
        l1 = lambda r: float(np.interp(math.log(X), r["lx"], np.array([np.nan if v is None else v for v in r["L1"]], float)))
        q = np.array([at(r, "q", X) for r in F]); y = np.array([l1(r) - MIS[f] for r in F]); y5 = np.array([at(r, "L", X) - MIS[f] for r in F])
        line += f" | {f} n {len(F)} s(k=1) {q @ y / (q @ q):.3f} s(k=0.5) {q @ y5 / (q @ q):.3f} mean L1-L {np.mean(y - y5):+.3f}"
    print(line)
C_ = os.path.join(HERE, os.environ.get("CAND", "p5_cand.jsonl"))
if os.path.exists(C_):
    print("F. candidates not yet run. H = hierarchy slope, O = family's own slope: flips at 0.6 and 0.77 h, 10% onset")
    for l in open(C_):
        c = json.loads(l); q = np.array(c["q"]); lx = np.log(c["xs"]); mis = MIS.get(c["fam"], float(os.environ.get("MIS_NEW", "0.01"))); g = lambda X, y: float(np.interp(math.log(X), lx, y)); line = f"  {c['fam']:6s} {c['tag']:30s} k {c['k']:2d} N {c['N']:6d} q(0.6) {g(0.6, q):.3f} q(0.77) {g(0.77, q):.3f}"
        for nm_, S in (("H", SG), ("O", SOWN.get(c["fam"], SOWN["mnist"]))):
            pred = S * q + mis; p = cross(lx, pred, 0.1); line += f" | {nm_}: {g(0.6, pred):.3f} {g(0.77, pred):.3f} 10% at {p if not isinstance(p, float) else round(p, 2)}"
        print(line)

print("G. blind check: sets run after the freeze, against the frozen lines (H = hierarchy slope, O = the family's own slope)")
NEW = [r for r in R if r["tag"] not in OLD and not r["tag"].endswith("_cL")]; tally = {}  # _cL reruns share samples with their seed-0 sets
for r in sorted(NEW, key=lambda r: (r["fam"], r["tag"])):
    f = r["fam"]; mis = MIS[f]; line = f"  {f:6s} {r['tag']:30s} seeds {r['seeds']}"
    for nm_, S in (("H", SG), ("O", SOWN.get(f, SOWN["mnist"]))):
        pred = S * r["q"] + mis; p = cross(r["lx"], pred, 0.1); m = r["m10"]
        d6 = at(r, "L", 0.6) - float(np.interp(math.log(0.6), r["lx"], pred)); d7 = at(r, "L", 0.77) - float(np.interp(math.log(0.77), r["lx"], pred))
        side = (num(m) < 0.77) == (num(p) < 0.77); dr = (num(p) - num(m)) if (num(m) < 0.9 or num(p) < 0.9) else 0.0
        t = tally.setdefault((f, nm_), dict(n=0, in6=0, in7=0, side=0, r10=0, res7=[])); t["n"] += 1; t["in6"] += abs(d6) <= 0.03; t["in7"] += abs(d7) <= 0.03; t["side"] += side; t["r10"] += abs(dr) <= 0.1; t["res7"].append(d7)
        line += f" | {nm_}: L(0.6) {at(r, 'L', 0.6):.3f} ({d6:+.3f}) L(0.77) {at(r, 'L', 0.77):.3f} ({d7:+.3f}) 10% onset {num(m):.2f} vs {num(p):.2f} side {'ok' if side else 'MISS'}"
    print(line)
for (f, nm_), t in sorted(tally.items()):
    print(f"  SUM {f:6s} line {nm_}: n {t['n']} | within 0.03 at 0.6 h: {t['in6']}, at 0.77 h: {t['in7']} | mean resid at 0.77 {np.mean(t['res7']):+.3f} | 10% side right: {t['side']} | 10% onset within 0.1 h: {t['r10']}")
