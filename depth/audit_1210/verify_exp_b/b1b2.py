import json, numpy as np, math
P="/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
def peak(r,v):
    r,v=np.asarray(r,float),np.asarray(v,float); ok=~np.isnan(v); r,v=r[ok],v[ok]; j=int(v.argmax())
    if j==0 or j==len(v)-1: return float(r[j]),float(v[j])
    x=np.log(r[j-1:j+2]); c=np.polyfit(x,v[j-1:j+2],2)
    if c[0]>=0: return float(r[j]),float(v[j])
    xs=float(np.clip(-c[1]/(2*c[0]),x[0],x[2])); return math.exp(xs),float(np.polyval(c,xs))
def show(f,label):
    s=json.load(open(P+f)); w,wp=s["windows"],s["windows_pred"]; cl=s["classes"]
    print(f"\n== {label} [{f}] N {s['N_ref']} n {s['n']} d {s.get('d')} h_fine {s['scales']['h_fine']:.4f}")
    print(f"  fine {w['fine']:.3f} (law {wp['fine']:.3f}) class {w['class']:.3f} (law {wp['class']:.3f}) | fine/h {w['fine']/s['scales']['h_fine']:.3f} | per-class fine {[round(w['fine_'+c],3) for c in cl]}")
    out={}
    for kp in (0.5,1.0):
        rr=[r for r in s["rows"] if r["kappa"]==kp and r["r0"]<s["r0s"][-1]]
        r0=[r["r0"] for r in rr]; I=[r["I"] for r in rr]; L=[r["L"] for r in rr]; j=int(np.argmax(I)); pk,Ipk=peak(r0,I)
        pc=[]; pcg=[]
        for c in cl:
            Ic=[r[f"I_{c}"] for r in rr]; a,_=peak(r0,Ic); pc.append(a/w[f"fine_{c}"]); pcg.append(r0[int(np.nanargmax(Ic))]/w[f"fine_{c}"])
        allL=[r["L"] for r in s["rows"] if r["kappa"]==kp]
        print(f"  kappa {kp}: grid peak {r0[j]:.4f} = {r0[j]/w['fine']:.3f} fw = {r0[j]/s['scales']['h_fine']:.3f} h; I {I[j]:.4f} | parabola {pk/w['fine']:.3f} fw = {pk/s['scales']['h_fine']:.3f} h, I {Ipk:.4f} | per class peak/own fine: grid {np.round(pcg,3)} parabola {np.round(pc,3)} | max L all onsets {max(allL):.4f} (excl sigma_max {max(L):.4f})")
        out[kp]=(r0[j]/w['fine'],pk/w['fine'])
    return s
show("hier_G2C2_ratio3_d32.json","Isotropic")
for nm,lab in (("aniso_shared16","shared16"),("aniso_rot16","rot16"),("aniso_rot64","rot64"),("sizes","sizes")):
    show(f"b1b2_{nm}.json",lab)
print("\n\n######## B2 and dimension")
for nm in ("b1b2_b2_R3.json","b1b2_b2_R5.json"): show(nm,nm)
for D in (2,4,8,16):
    show(f"dim_hier_G2C2_ratio3_d{D}.json",f"d={D}")
show("hier_G2C2_ratio3_d32.json","d=32"); show("dim_hier_G2C2_ratio3_d64.json","d=64")
print("\nFMNIST five sizes: fine/h and peak/h (kappa .5)")
R=json.load(open("c5c6_rows.json"))
for t in ["s2c2_n100","s2c2_n300","s2c2_n1000","s2c2_n3000","s2c2_full"]:
    d=R[t+"|0.5"]; print(t,"fine/h",round(d["wf"]/d["h"],3),"peak/h parabola",round(d["pk"]/d["h"],3),"grid",round(d["pk_grid"]/d["h"],3))
