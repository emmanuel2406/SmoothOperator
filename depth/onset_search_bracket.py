"""O1: kappa transfer by family, and golden-section search bracketed to [r_min, h/kappa], on stored I(r0) curves.
Run from depth/ (imports onset_search.py). Reads out/*.json only."""
import sys, math, numpy as np; sys.path.insert(0, ".")
from onset_search import *
C = load(gate)
tau = 0.05; Lam = math.log((2 - tau) / tau) / (1 - tau); t1 = lambda k: 2 / (k + math.sqrt(k * k + 2 * Lam)); rT1 = t1(1) / t1(.5)
by = {}
for c in C: by.setdefault(c["tag"], {})[c["kp"]] = c
for fam in "FH":
    rat = []; reg = []
    for t, d in by.items():
        if d[0.5]["fam"] != fam or "spread" in t: continue
        p5 = peak(d[0.5]["r"], d[0.5]["I"])[0]; p1 = peak(d[1.0]["r"], d[1.0]["I"])[0]; rat.append(p1 / p5); reg.append(regret(d[1.0], p5 * rT1))
    print(fam, "n", len(rat), "ratio med %.3f range %.2f-%.2f" % (np.median(rat), min(rat), max(rat)), "regret", q(reg))
# restricted-bracket golden: [r_min, h/kappa] -- unimodal there?
for nm, S in (("gate", C), ("extra", load(extra))):
    for n_eval in (4, 5, 6):
        reg = []; rat = []; viol = 0
        for c in S:
            hi = min(c["r"][-1], c["h"] / c["kp"]); lo = c["r"][0]
            sel = c["r"] <= hi * 1.0001; I = c["I"][sel]; jm = int(I.argmax())
            if np.any(np.diff(I[:jm + 1]) < -0.02) or np.any(np.diff(I[jm:]) > 0.02): viol += 1
            ev = golden(lambda x: interp(c, math.exp(x)), math.log(lo), math.log(hi), n_eval)
            xs = sorted(ev); xv = np.array([t[0] for t in xs]); fv = np.array([t[1] for t in xs]); j = int(fv.argmax()); xb = xv[j]
            if 0 < j < len(xv) - 1:
                cc = np.polyfit(xv[j - 1:j + 2], fv[j - 1:j + 2], 2)
                if cc[0] < 0: xb = float(np.clip(-cc[1] / (2 * cc[0]), xv[j - 1], xv[j + 1]))
            reg.append(regret(c, math.exp(xb)))
        worst = max(zip(reg, [c["tag"] + " k" + str(c["kp"]) for c in S]))
        print(f"golden on [r_min, h/kappa], {nm}, {n_eval} runs: I regret {q(reg)}; non-unimodal (>0.02) curves in bracket {viol}/{len(S)}; worst {worst[1]}")
