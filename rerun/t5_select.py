"""T5 / B3 extension: level selection per hierarchy. For each condition and kappa: I peak, L at the peak,
onset where L (class change) and L_group (group change) reach 0.1, best I under L <= 0.1, and window ratios."""
import glob, json, math, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from onset_lib import crossing


def summ(f):
    j = json.load(open(f)); W = j["windows"]; out = []
    for kp in j["kappas"]:
        rows = [r for r in j["rows"] if r["kappa"] == kp and r["r0"] is not None and isinstance(r["r0"], (int, float))]
        rs = np.array([r["r0"] for r in rows]); I = np.array([r["I"] for r in rows]); L = np.array([r["L"] for r in rows])
        Lg = np.array([r.get("L_group", np.nan) for r in rows]); cp = np.array([r.get("cross_pair", np.nan) for r in rows])
        o = np.argsort(rs); rs, I, L, Lg, cp = rs[o], I[o], L[o], Lg[o], cp[o]
        ip = int(np.argmax(I)); ok = L <= 0.1
        out.append(dict(tag=j["tag"], C=j["C"], ratio=j["ratio"], kappa=kp, w_f=W["fine"], w_c=W["class"], w_g=W["group"],
                        peak=rs[ip], I_peak=I[ip], L_peak=L[ip], cross_peak=cp[ip], Lg_peak=Lg[ip], best_I=I[ok].max() if ok.any() else 0.0,
                        r_L=j["best"][f"{kp:g}"]["measured"]["r_L"], r_Lg=j["best"][f"{kp:g}"]["group"]["r_L"],
                        I_at_wc=float(np.interp(math.log(W["class"]), np.log(rs), I)),
                        Lg_at_wg=float(np.interp(math.log(W["group"]), np.log(rs), Lg)) if W["group"] else np.nan))
    return out


if __name__ == "__main__":
    fs = sorted(glob.glob(os.path.join(HERE, "out", "hier_G2C[28]_ratio*_d32.json")), key=lambda f: (json.load(open(f))["C"], json.load(open(f))["ratio"]))
    allr = [s for f in fs for s in summ(f)]
    f2 = lambda v: "none" if v is None else f"{v:.2f}"
    print(f"{'tag':24s} kap  w_c/w_f  peak/w_f  I_pk  L_pk  bestI  rL/w_c  rL/peak  rLg/w_g  xpair_pk  Lg_pk")
    for s in allr:
        print(f"{s['tag']:24s} {s['kappa']:3.1f} {s['w_c'] / s['w_f']:7.2f} {s['peak'] / s['w_f']:8.2f} {s['I_peak']:5.2f} {s['L_peak']:5.3f} {s['best_I']:5.2f} "
              f"{f2(s['r_L'] / s['w_c'] if s['r_L'] else None):>7s} {f2(s['r_L'] / s['peak'] if s['r_L'] else None):>7s} {f2(s['r_Lg'] / s['w_g'] if s['r_Lg'] else None):>7s}  {s['cross_peak']:6.3f}  {s['Lg_peak']:5.3f}")
    json.dump(allr, open(os.path.join(HERE, "out", "t5_select.json"), "w"), indent=1, default=float)
