import json, numpy as np, math
P="/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
for sp in (1,2,4,8):
    s=json.load(open(P+f"hier_spread{sp}.json"))
    w=s["windows"]; wp=s["windows_pred"]; names=s["classes"]
    print(f"\n=== spread {sp}: tag {s['tag']} ratio {s.get('ratio')} C {s.get('C')} M {s.get('M')} d {s.get('d')} N {s['N_ref']} n {s['n']} spread {s.get('spread')}")
    print(" windows", {k:round(v,3) if v else v for k,v in w.items()})
    print(" law    ", {k:round(v,3) if v else v for k,v in wp.items()})
    print(" law ratio per class (meas/law):", {c: round(w[f'fine_{c}']/wp[f'fine_{c}'],3) for c in names})
    for kp in ("0.5","1"):
        b=s["best"][kp]
        print(" kappa",kp,"overall measured",{k:(round(v,3) if v is not None else None) for k,v in b["measured"].items()})
        for c in names:
            bc=b[f"class_{c}"]; print("   class",c,{k:(round(v,3) if v is not None else None) for k,v in bc.items()}, "fine",round(w[f"fine_{c}"],3), "peak/fine", round(bc["r_peak"]/w[f"fine_{c}"],3))
    rr=[r for r in s["rows"] if r["kappa"]==0.5 and r["r0"]<s["r0s"][-1]]
    r0=np.array([r["r0"] for r in rr])
    Ic=np.array([[r[f"I_{c}"] for c in names] for r in rr])  # [onset, class]
    Lc=np.array([[r[f"L_{c}"] for c in names] for r in rr])
    Iall=np.array([r["I"] for r in rr]); Lall=np.array([r["L"] for r in rr])
    g1=Ic[:,:2].mean(1); g2=Ic[:,2:].mean(1)
    print(" grid r0:",np.round(r0,3))
    print(" I overall:",np.round(Iall,3))
    print(" I group1 (mean of 2 classes):",np.round(g1,3))
    print(" I group2:",np.round(g2,3))
    print(" L overall max:",Lall.max())
    j=Iall.argmax(); print(f" shared onset best: r0 {r0[j]:.3f} I {Iall[j]:.4f}; mean-of-class I at shared onset best {Ic.mean(1).max():.4f} at r0 {r0[Ic.mean(1).argmax()]:.3f}")
    print(" one onset per class: mean of per-class max I =",Ic.max(0).mean(), "per-class max",np.round(Ic.max(0),3),"at r0",np.round(r0[Ic.argmax(0)],3))
    j1=g1.argmax(); j2=g2.argmax()
    print(f" group1 peak r0 {r0[j1]:.3f} I {g1[j1]:.3f}; at that onset group2 I {g2[j1]:.3f} | group2 peak r0 {r0[j2]:.3f} I {g2[j2]:.3f}; at that onset group1 I {g1[j2]:.3f}")
    # class counts among ref classes? rows have I per ref class only
