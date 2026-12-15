import json, numpy as np, math
P="/Users/davinyin1/Downloads/CS 2243/project/rerun/out/"
d=json.load(open(P+"fmnist_onset_s2c2.json"))
rows=d["rows"]; ks=d["kappas"]; r0s=d["r0s"]
print("windows",d["windows"]); print("scales",d["scales"])
print("r0s",[round(r,3) for r in r0s])
print("== C10: best cell L<=0.1 per kappa")
for k in ks:
    rr=[r for r in rows if r["kappa"]==k]
    ok=[r for r in rr if r["L"]<=0.1]
    b=max(ok,key=lambda r:r["I"])
    # excluding r0=80
    ok2=[r for r in ok if r["r0"]<79]
    b2=max(ok2,key=lambda r:r["I"])
    print(f"k={k}: best r0={b['r0']:.3f} I={b['I']:.4f} L={b['L']:.4f} | excl r0=80: r0={b2['r0']:.3f} I={b2['I']:.4f} L={b2['L']:.4f}")
# I at kappa=1.69 interpolate
bestI={}
for k in ks:
    rr=[r for r in rows if r["kappa"]==k and r["L"]<=0.1]
    bestI[k]=max(r["I"] for r in rr)
I169=np.interp(1.69,[1.5,1.75],[bestI[1.5],bestI[1.75]])
print("h_fine/r_fine",d["scales"]["h_fine"]/d["windows"]["r_half_fine"], "I at 1.69 interp",I169, "ratio to k=.25", I169/bestI[0.25], "I(1.75)/I(.25)",bestI[1.75]/bestI[0.25])
print("half of I(0.25)=",bestI[0.25]/2,"; I(1.5)=",bestI[1.5],"ratio",bestI[1.5]/bestI[0.25], "I(1.25) ratio",bestI[1.25]/bestI[0.25])
# kappa where I halves (linear interp)
kk=np.array(ks); II=np.array([bestI[k] for k in ks])
half=bestI[0.25]/2
for i in range(len(kk)-1):
    if II[i]>=half>II[i+1]:
        print("halves at kappa", kk[i]+(II[i]-half)/(II[i]-II[i+1])*(kk[i+1]-kk[i]))
# median h
print("h_med by onset (k=0.5):",[(round(r["r0"],2),round(r["h_med"],2)) for r in rows if r["kappa"]==0.5])
print("h_med by onset (k=0.25):",[(round(r["r0"],2),round(r["h_med"],2)) for r in rows if r["kappa"]==0.25])
print("h_med by onset (k=3):",[(round(r["r0"],2),round(r["h_med"],2)) for r in rows if r["kappa"]==3.0])
print("== C7 k=0.5")
rr=[r for r in rows if r["kappa"]==0.5]
for r in rr: print(f"r0={r['r0']:.3f} L={r['L']:.4f} Lgroup={r['L_group']:.4f} I={r['I']:.4f}")
def cross(rr,key,lev,log=True):
    out=[]
    for a,b in zip(rr[:-1],rr[1:]):
        if a[key]<lev<=b[key]:
            f=(lev-a[key])/(b[key]-a[key])
            out.append((math.exp(math.log(a["r0"])+f*(math.log(b["r0"])-math.log(a["r0"]))), a["r0"]+f*(b["r0"]-a["r0"])))
    return out
w=d["windows"]
c=cross(rr,"L",0.1); print("class L crosses 0.1 at (log,lin)",c, [ (x/w["r_half_class"],y/w["r_half_class"]) for x,y in c])
c=cross(rr,"L_group",0.1); print("group L crosses 0.1 at",c, [ (x/w["r_half_group"],y/w["r_half_group"]) for x,y in c])
# between windows
for r in rr:
    if w["r_half_class"]<=r["r0"]<=w["r_half_group"]:
        print("between windows: r0",round(r["r0"],2),"L",round(r["L"],3),"Lgroup",round(r["L_group"],3))
