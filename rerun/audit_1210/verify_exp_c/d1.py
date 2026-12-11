import json, numpy as np
d = json.load(open("/Users/davinyin1/Downloads/CS 2243/project/rerun/out/plan_d1.json"))
print(len(d), [ (o["A"], o["wd"]) for o in d])
for o in d:
    print(f"A {o['A']} wd {o['wd']:g}: depart_fine {o['depart_fine']} depart_central {o['depart_central']} (share of half-width {None if o['depart_central'] is None else o['depart_central']/(o['A']-1):.3f}) cap fine {o['kappa_cap_fine']:.3f} central {o['kappa_cap_central']:.3f} throughout {o['throughout']} best {o['best']}")
# fine window for four points? 0.78/0.72 = 1.083
A5 = [o for o in d if o["A"] == 5.0]
r0s = [r["r0"] for r in A5[0]["rows"]]
print("levels", np.round(r0s, 3))
targets = [0.06, 0.12, 0.22, 0.42, 0.78, 1.06, 1.98, 3.70]
for o in A5:
    if o["wd"] in (0.0, 1e-2):
        print("wd", o["wd"])
        for t in targets:
            r = min(o["rows"], key=lambda r: abs(r["r0"] - t))
            print(f"  onset {r['r0']:.3f}: I {r['I']:.3f} L {r['L']:.3f} M {r['M']:.3f} keff_fine {r['keff_fine']:.3f} exact {r['keff_fine_exact']:.3f} keff_c {r['keff_central']:.3f} ex {r['keff_central_exact']:.3f} I_spl {r['I_spl']:.3f} L_spl {r['L_spl']:.3f}")
# all rows for wd=0: L vs onset
for o in A5:
    if o["wd"] in (0.0, 1e-2):
        print("wd", o["wd"], "all onsets r0:I/L/M")
        print("  " + " ".join(f"{r['r0']:.2f}:{r['I']:.3f}/{r['L']:.3f}/{r['M']:.3f}" for r in o["rows"]))
# range of I flat from fine window up; L near 0.18 at every onset above 0.2a
o = A5[0]
print("wd0 L for onset>0.2:", min(r["L"] for r in o["rows"] if r["r0"] > 0.2), max(r["L"] for r in o["rows"] if r["r0"] > 0.2))
print("wd0 I for onset>=0.78:", min(r["I"] for r in o["rows"] if r["r0"] >= 0.77), max(r["I"] for r in o["rows"] if r["r0"] >= 0.77))
o = [x for x in A5 if x["wd"] == 1e-2][0]
print("wd1e-2 I for onset>=0.78:", min(r["I"] for r in o["rows"] if r["r0"] >= 0.77), max(r["I"] for r in o["rows"] if r["r0"] >= 0.77))
# detail of departure: keff net vs exact near 0.78
for o in A5:
    print("wd", o["wd"], " ".join(f"{r['r0']:.2f}:{r['keff_fine']:.2f}/{r['keff_fine_exact']:.2f}" for r in o["rows"] if 0.3 < r["r0"] < 1.6))
    print("   central", " ".join(f"{r['r0']:.2f}:{r['keff_central']:.2f}/{r['keff_central_exact']:.2f}" for r in o["rows"] if 0.6 < r["r0"] < 6))
A10 = [o for o in d if o["A"] == 10.0]
for o in A10: print("A10 wd", o["wd"], "cap fine", round(o["kappa_cap_fine"], 3), "throughout", o["throughout"], "depart", o["depart_fine"], o["depart_central"])
# depart sensitivity: threshold 0.8 -> 0.7 / 0.9 ; and factor-2 gain style
for thr in (0.5, 0.7, 0.8, 0.9):
    out = []
    for o in A5:
        lv = [r["r0"] for r in o["rows"] if r["keff_fine_exact"] > 0.2 and r["keff_fine"] < thr * r["keff_fine_exact"]]
        out.append(max(lv) if lv else None)
    print("thr", thr, "depart fine per wd", [None if x is None else round(x, 3) for x in out])
