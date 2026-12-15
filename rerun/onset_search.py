"""Scratch: test cheap best-onset methods on stored I(r0) curves. Reads only rerun/out JSON. numpy + json only."""
import glob, json, math, os, sys
import numpy as np

OUT = "/Users/davinyin1/Downloads/CS 2243/project/rerun/out"
SKIP = ("fmnist_cond_gate1", "fmnist_cond_s2c2_n3000v", "fmnist_cond_steps96")
T5 = {f"hier_G2C{c}_ratio{r}_d32.json" for c in (2, 8) for r in ("0.5", "0.7", "0.85", "1.0", "1.1", "1.2", "1.3")}
gate = sorted(f for f in glob.glob(OUT + "/fmnist_cond_*.json") + glob.glob(OUT + "/hier_*.json")
              if not os.path.basename(f).startswith(SKIP) and os.path.basename(f) not in T5)
extra = sorted(glob.glob(OUT + "/dim_*.json") + glob.glob(OUT + "/b1b2_*.json") + [OUT + "/" + t for t in T5])


def peak(r, v):
    r, v = np.asarray(r, float), np.asarray(v, float)
    j = int(v.argmax())
    if j == 0 or j == len(v) - 1: return float(r[j]), float(v[j])
    x = np.log(r[j - 1:j + 2]); c = np.polyfit(x, v[j - 1:j + 2], 2)
    if c[0] >= 0: return float(r[j]), float(v[j])
    xs = float(np.clip(-c[1] / (2 * c[0]), x[0], x[2]))
    return math.exp(xs), float(np.polyval(c, xs))


def load(files):
    C = []
    for fn in files:
        s = json.load(open(fn))
        for kp in s["kappas"]:
            rr = [r for r in s["rows"] if r["kappa"] == kp and r["r0"] < s["r0s"][-1]]
            g = lambda k: np.array([r.get(k, np.nan) for r in rr], float)
            C.append(dict(tag=s["tag"], fam="F" if s["tag"].startswith("fmnist") else "H", kp=kp, r=g("r0"), I=g("I"), L=g("L"),
                          Ie=g("I_event"), Ief=g("I_event_fwd"), Lef=g("L_event_fwd"), If=g("I_fwd"), Ir=g("I_relax_fwd"),
                          W=s["windows"]["fine"], Wl=s["windows_pred"]["fine"], h=s["scales"]["h_fine"], Wc=s["windows"].get("class")))
    return C


def interp(c, r0, key="I"):
    """measured I at an off-grid onset: linear in log r0 (clipped to the grid)"""
    x = np.log(c["r"]); return float(np.interp(math.log(r0), x, c[key]))


def regret(c, r0):
    return float(c["I"].max() - interp(c, r0))


def golden(f, lo, hi, n_eval):
    """golden-section on [lo, hi] (log scale) with n_eval evaluations; returns best evaluated x and all evals"""
    g = (math.sqrt(5) - 1) / 2; a, b = lo, hi
    x1, x2 = b - g * (b - a), a + g * (b - a); f1, f2 = f(x1), f(x2); ev = [(x1, f1), (x2, f2)]
    while len(ev) < n_eval:
        if f1 >= f2: b, x2, f2 = x2, x1, f1; x1 = b - g * (b - a); f1 = f(x1); ev.append((x1, f1))
        else: a, x1, f1 = x1, x2, f2; x2 = a + g * (b - a); f2 = f(x2); ev.append((x2, f2))
    return ev


def q(v):
    v = np.asarray(v, float); return f"med {np.median(v):.3f} mean {v.mean():.3f} max {v.max():.3f}"


def main():
    C = load(gate); E = load(extra)
    print(f"gate set: {len(C)} curves ({sum(c['fam']=='F' for c in C)} F, {sum(c['fam']=='H' for c in C)} H); extra {len(E)}")
    # 1. unimodality
    for name, S in (("gate", C), ("extra", E)):
        nm = []; nm2 = []
        for c in S:
            I = c["I"]; loc = [j for j in range(1, len(I) - 1) if I[j] > I[j - 1] and I[j] >= I[j + 1]]
            nm.append(len(loc))
            jm = int(I.argmax()); bad = 0      # dips: from the max, walking outward, any rise > 0.02 above the running min
            for seq in (I[jm::-1], I[jm:]):
                mn = seq[0]
                for v in seq[1:]:
                    mn = min(mn, v)
                    if v > mn + 0.02: bad += 1; break
            nm2.append(bad)
        print(f"[1] {name}: local maxima per curve {np.bincount(nm)}; curves with a rise >0.02 after a fall: {sum(x > 0 for x in nm2)} of {len(S)}")
    # 2. golden section on log r0 over the whole grid, n evaluations, then parabola through best 3 evals
    for name, S in (("gate", C), ("extra", E)):
        for n_eval in (4, 5, 6, 8):
            reg, rat = [], []
            for c in S:
                lo, hi = math.log(c["r"][0]), math.log(c["r"][-1])
                ev = golden(lambda x: interp(c, math.exp(x)), lo, hi, n_eval)
                xs = sorted(ev); xb = max(ev, key=lambda t: t[1])[0]
                # parabola through best and its evaluated neighbours
                xv = np.array([t[0] for t in xs]); fv = np.array([t[1] for t in xs]); j = int(fv.argmax())
                if 0 < j < len(xv) - 1:
                    cc = np.polyfit(xv[j - 1:j + 2], fv[j - 1:j + 2], 2)
                    if cc[0] < 0: xb = float(np.clip(-cc[1] / (2 * cc[0]), xv[j - 1], xv[j + 1]))
                pk, _ = peak(c["r"], c["I"])
                reg.append(regret(c, math.exp(xb))); rat.append(math.exp(xb) / pk)
            print(f"[2] {name} golden full grid, {n_eval} runs: I regret {q(reg)}; onset/peak ratio median {np.median(rat):.2f} range {min(rat):.2f}-{max(rat):.2f}")
    # 3. distance-only rules: c * law fine window, c * NN half-gap; c from the other family (out-of-family) and leave-one-out
    for kp in (0.5, 1.0):
        S = [c for c in C if c["kp"] == kp]
        pk = np.array([peak(c["r"], c["I"])[0] for c in S])
        for nm, base in (("law fine window", np.array([c["Wl"] for c in S])), ("measured fine window", np.array([c["W"] for c in S])),
                         ("NN half-gap", np.array([c["h"] for c in S]))):
            ratio = pk / base; reg, err = [], []
            for i, c in enumerate(S):
                cc = math.exp(np.median(np.log(np.delete(ratio, i))))          # leave-one-out constant
                r0 = cc * base[i]; reg.append(regret(c, r0)); err.append(abs(math.log(r0 / pk[i])))
            fam = np.array([c["fam"] for c in S])
            print(f"[3] k{kp:g} rule c*{nm}: c med {np.median(ratio):.2f} (F {np.median(ratio[fam=='F']):.2f}, H {np.median(ratio[fam=='H']):.2f}); "
                  f"LOO I regret {q(reg)}; |log err| med {np.median(err):.2f} max {max(err):.2f}")
    # same on the extra set (dimension sweep etc.) with constants from the gate set
    for kp in (0.5, 1.0):
        S = [c for c in C if c["kp"] == kp]; X = [c for c in E if c["kp"] == kp]
        pk = np.array([peak(c["r"], c["I"])[0] for c in S])
        for nm, key in (("law fine window", "Wl"), ("NN half-gap", "h")):
            cc = math.exp(np.median(np.log(pk / np.array([c[key] for c in S]))))
            reg = [regret(c, cc * c[key]) for c in X]
            worst = max(zip(reg, [c["tag"] for c in X]))
            print(f"[3x] k{kp:g} extra set, c*{nm} (c {cc:.2f} from gate): I regret {q(reg)} worst {worst[1]} {worst[0]:.3f}")
    # 4. prior + 3 runs: evaluate at c*Wl*{1/s, 1, s}, fit parabola in log r0, take vertex (clip to [r/s^2, r*s^2])
    for kp in (0.5, 1.0):
        S = [c for c in C if c["kp"] == kp] + [c for c in E if c["kp"] == kp]
        pk_g = np.array([peak(c["r"], c["I"])[0] for c in C if c["kp"] == kp]); Wg = np.array([c["Wl"] for c in C if c["kp"] == kp])
        cc = math.exp(np.median(np.log(pk_g / Wg)))
        for sp in (1.3, 1.5):
            for nm, Sx in (("gate", S[:len(pk_g)]), ("extra", S[len(pk_g):])):
                reg, rat = [], []
                for c in Sx:
                    x0 = math.log(cc * c["Wl"]); xs = np.array([x0 - math.log(sp), x0, x0 + math.log(sp)])
                    fv = np.array([interp(c, math.exp(x)) for x in xs])
                    # walk: if the best is at an end, step once more in that direction (one extra run)
                    runs = 3
                    if fv.argmax() == 0: xs = np.r_[xs[0] - math.log(sp), xs]; fv = np.r_[interp(c, math.exp(xs[0])), fv]; runs += 1
                    elif fv.argmax() == 2: xs = np.r_[xs, xs[-1] + math.log(sp)]; fv = np.r_[fv, interp(c, math.exp(xs[-1]))]; runs += 1
                    j = int(fv.argmax()); xb = xs[j]
                    if 0 < j < len(xs) - 1:
                        p = np.polyfit(xs[j - 1:j + 2], fv[j - 1:j + 2], 2)
                        if p[0] < 0: xb = float(np.clip(-p[1] / (2 * p[0]), xs[j - 1], xs[j + 1]))
                    reg.append(regret(c, math.exp(xb))); rat.append(math.exp(xb) / peak(c["r"], c["I"])[0])
                print(f"[4] k{kp:g} {nm} prior c*Wl ({cc:.2f}) + 3-4 runs spacing x{sp}: I regret {q(reg)}; onset/peak med {np.median(rat):.2f} range {min(rat):.2f}-{max(rat):.2f}")
    # 5. kappa transfer: peak(k=1) from peak(k=0.5) times the T1 ratio
    tau = 0.05; Lam = math.log((2 - tau) / tau) / (1 - tau)
    t1 = lambda k: 2 / (k + math.sqrt(k * k + 2 * Lam))
    rT1 = t1(1.0) / t1(0.5)
    for nm, S in (("gate", C), ("extra", E)):
        by = {}
        for c in S: by.setdefault(c["tag"], {})[c["kp"]] = c
        rat, reg, reg_rev = [], [], []
        for t, d in by.items():
            if 0.5 in d and 1.0 in d:
                p5 = peak(d[0.5]["r"], d[0.5]["I"])[0]; p1 = peak(d[1.0]["r"], d[1.0]["I"])[0]
                rat.append(p1 / p5); reg.append(regret(d[1.0], p5 * rT1)); reg_rev.append(regret(d[0.5], p1 / rT1))
        rat = np.array(rat)
        print(f"[5] {nm}: measured peak(k1)/peak(k0.5) med {np.median(rat):.3f} range {rat.min():.2f}-{rat.max():.2f}; T1 ratio {rT1:.3f}; "
              f"regret predicting k1 {q(reg)}; predicting k0.5 from k1 {q(reg_rev)}")
    # 6. no-sampler predictors: peak of I_event_fwd, I_fwd (snapshot fwd), I_relax_fwd; and I_event (needs exact prefix)
    for nm, S in (("gate", C), ("extra", E)):
        for key in ("Ief", "If", "Ir", "Ie"):
            reg, rat = [], []
            for c in S:
                if np.all(np.isnan(c[key])): continue
                p, _ = peak(c["r"], np.nan_to_num(c[key], nan=-1)); reg.append(regret(c, p)); rat.append(p / peak(c["r"], c["I"])[0])
            print(f"[6] {nm} peak of {key}: I regret {q(reg)}; onset/peak med {np.median(rat):.2f} range {min(rat):.2f}-{max(rat):.2f}")
    # 7. L monotone? bisection for L = 0.1 crossing; constrained best regret of rules
    nonmono = 0; tot = 0
    for c in C:
        L = c["L"]; tot += 1
        if np.any(np.diff(L) < -0.02): nonmono += 1
    print(f"[7] gate curves with L falling by >0.02 between neighbouring onsets: {nonmono} of {tot}")
    # constrained best = max I over onsets with L<=0.1 (interpolated); compare rule min(c*Wl, r_L from event_fwd)
    for kp in (0.5, 1.0):
        S = [c for c in C if c["kp"] == kp]
        pk = np.array([peak(c["r"], c["I"])[0] for c in S]); cc = math.exp(np.median(np.log(pk / np.array([c["Wl"] for c in S]))))
        reg_a, reg_b, reg_c = [], [], []
        for c in S:
            xs = np.geomspace(c["r"][0], c["r"][-1], 400)
            Iv = np.array([interp(c, x) for x in xs]); Lv = np.array([interp(c, x, "L") for x in xs])
            ok = Lv <= 0.1; best = Iv[ok].max() if ok.any() else np.nan
            def cross(Lkey):
                Lx = np.array([interp(c, x, Lkey) for x in xs]); bad = np.nonzero(Lx > 0.1)[0]
                return xs[bad[0] - 1] if len(bad) and bad[0] > 0 else xs[-1]
            def score(r0):
                return best - interp(c, r0) if interp(c, r0, "L") <= 0.1 + 1e-9 else best - interp(c, r0) + 1.0 * (interp(c, r0, "L") - 0.1)
            pe, _ = peak(c["r"], c["Ief"])
            reg_a.append(score(min(cc * c["Wl"], cross("Lef"))))
            reg_b.append(score(min(pe, cross("Lef"))))
            reg_c.append(score(cc * c["Wl"]))
        print(f"[7] k{kp:g} constrained (L<=0.1) regret [I lost + any L excess]: rule min(c*Wl, fwd-event L crossing) {q(reg_a)}; "
              f"fwd-event peak & crossing {q(reg_b)}; c*Wl alone {q(reg_c)}")


if __name__ == "__main__":
    main()
