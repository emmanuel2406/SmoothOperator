import json, numpy as np, math, glob, os
P="/Users/davinyin1/Downloads/CS 2243/project/rerun/out/"
# ---------- tree law
def shares(r,G,C,M,ap,ac,ag):
    D2=np.array([0.0,2*ap**2,2*ap**2+2*ac**2,2*ap**2+2*ac**2+2*ag**2]); cnt=np.array([1,M-1,(C-1)*M,(G-1)*C*M],float)
    w=cnt*np.exp(-D2/(4*r*r)); tot=w.sum(); return w[0]/tot,w[:2].sum()/tot,w[:3].sum()/tot
def window(i,th,*a):
    lo,hi=1e-3,1e3
    for _ in range(200):
        mid=math.sqrt(lo*hi)
        if shares(mid,*a)[i]>th: lo=mid
        else: hi=mid
    return math.sqrt(lo*hi)
files=sorted(glob.glob(P+"hier_G*C*_ratio*_d*.json"))
H=[]
for f in files:
    j=json.load(open(f))
    if j.get("spread",1.0)!=1.0: continue
    H.append(j)
print("n hierarchies:",len(H), sorted((j["C"],j["ratio"],j["d"]) for j in H))
q=[[],[],[]]
for j in H:
    G,C,M=j["G"],j["C"],j["M"]; k=G*C; th=[0.5,(1+1/k)/2,(1+1/G)/2]
    t=[window(i,th[i],G,C,M,j["a_p"],j["a_c"],j["a_g"]) for i in range(3)]
    m=[j["windows"][n] for n in ("fine","class","group")]
    for i in range(3):
        if m[i]: q[i].append(m[i]/t[i])
    if j["C"]==2 and j["ratio"]==1.0: print("R=1,C=2: tree class/fine",t[1]/t[0],"measured class/fine",m[1]/m[0],"class gap/fine gap",math.sqrt(2+2)/math.sqrt(2))
for i,nm in enumerate(("fine","class","group")):
    a=np.array(q[i]); print(nm,"measured/tree median",np.median(a),"max/min",a.max()/a.min(),"n",len(a),"range",a.min(),a.max())
# saved file
T=json.load(open(P+"t5_tree_law.json"))
for i,nm in enumerate(("fine","class","group")):
    a=np.array([r["measured"][i]/r["tree"][i] for r in T if r["measured"][i]]); print(" saved:",nm,np.median(a),a.max()/a.min(),len(a))
# R needed for window ratio 1.6
for C in (2,4,8):
    G,M=2,128; k=G*C; th=[0.5,(1+1/k)/2,(1+1/G)/2]
    lo,hi=0.2,3
    for _ in range(60):
        R=0.5*(lo+hi); a=(G,C,M,1.0,R,R*R)
        ratio=window(1,th[1],*a)/window(0,th[0],*a)
        if ratio<1.6: lo=R
        else: hi=R
    print(f"C={C}: R for tree window ratio 1.6 = {R:.3f}")
# ---------- selection
print("\n=== selection table (recomputed from raw hier files, C=2,8 d32)")
cells=[]
for j in H:
    if j["d"]!=32 or j["C"] not in (2,8): continue
    W=j["windows"]
    for kp in j["kappas"]:
        rows=[r for r in j["rows"] if r["kappa"]==kp]
        rows=sorted(rows,key=lambda r:r["r0"])
        rs=np.array([r["r0"] for r in rows]); I=np.array([r["I"] for r in rows]); L=np.array([r["L"] for r in rows]); Lg=np.array([r["L_group"] for r in rows])
        cp=np.array([r["cross_pair"] for r in rows]); co=np.array([r.get("cross_onset",np.nan) for r in rows]); Lb=np.array([r.get("L_blend",np.nan) for r in rows]); Le=np.array([r.get("L_early",np.nan) for r in rows])
        ip=int(np.argmax(I)); ok=L<=0.1
        # excluding sigma_max row
        ip2=int(np.argmax(I[:-1]))
        rL=j["best"][f"{kp:g}"]["measured"]["r_L"]
        cells.append(dict(C=j["C"],R=j["ratio"],kp=kp,wr=W["class"]/W["fine"],peak=rs[ip],peak_excl=rs[ip2],Ipk=I[ip],Lpk=L[ip],cp=cp[ip],co=co[ip],best=I[ok].max(),best_excl=I[:-1][ok[:-1]].max(),rL=rL,
                          binds=(L[ip]>0.1), binds_rL=(rL is not None and rL<rs[ip]), Lb=Lb[ip],Le=Le[ip], is_last=(ip==len(rs)-1)))
for kp in (0.5,1.0):
    print("kappa",kp)
    for c in sorted([c for c in cells if c["kp"]==kp],key=lambda c:(c["C"],c["R"])):
        print(f"  C={c['C']} R={c['R']:<4} wratio {c['wr']:.3f} | cross(out) {c['cp']:.3f} cross(onset) {c['co']:.3f} | L_pk {c['Lpk']:.4f} (blend {c['Lb']:.3f} early {c['Le']:.3f}) I_pk {c['Ipk']:.4f} bestI {c['best']:.4f} | L>0.1 at peak: {c['binds']} rL<peak: {c['binds_rL']} rL={c['rL']} peak={c['peak']:.3f} drop {c['Ipk']-c['best']:.4f} {'PEAK AT SIGMA_MAX ROW' if c['is_last'] else ''}")
# regression L_peak vs cross
for name in ("cp","co"):
    x=np.array([c[name] for c in cells]); y=np.array([c["Lpk"] for c in cells]); msk=np.isfinite(x); x=x[msk]; y=y[msk]
    slope0=(x*y).sum()/(x*x).sum(); r=np.corrcoef(x,y)[0,1]; miss=np.abs(y-slope0*x).max()
    sl,ic=np.polyfit(x,y,1)
    print(f"L_peak vs {name}: n={len(x)} slope through origin {slope0:.3f} corr {r:.3f} largest miss {miss:.3f} | free fit slope {sl:.3f} icpt {ic:.3f}; median ratio {np.median(y[x>0]/x[x>0]):.3f}")
fail=[c for c in cells if c["binds"]]
print("cells failing (L at peak>0.1):",[(c["C"],c["R"],c["kp"],round(c["wr"],2),round(c["Lpk"],3),round(c["cp"],3)) for c in fail])
hold=[c for c in cells if not c["binds"]]
print("max cross(out) among holding:",max(c["cp"] for c in hold),"min cross among failing:",min(c["cp"] for c in fail))
print("cells with cross_onset:",sum(1 for c in cells if c["co"]==c["co"]))
for kp in (0.5,1.0):
    ff=[c for c in fail if c["kp"]==kp]
    print("kappa",kp,"max drop peak->best among failing:",max(c["Ipk"]-c["best"] for c in ff) if ff else None, "window ratios failing:",sorted(round(c["wr"],2) for c in ff))
    hh=[c for c in hold if c["kp"]==kp]; print("   min window ratio holding:",min(c["wr"] for c in hh), sorted(round(c["wr"],2) for c in hh)[:6])
json.dump(cells,open("/private/tmp/claude-503/s/765071059015/scratchpad/verify_exp_b/t5_cells.json","w"),default=float)
# ---------- next level up
print("\n=== next level up, all 30 hierarchies")
res={0.5:[],1.0:[]}
for j in H:
    W=j["windows"]
    if not W["group"] or not W["class"]: print("missing window",j["tag"],W); continue
    rm=math.sqrt(W["class"]*W["group"])
    for kp in j["kappas"]:
        rows=sorted([r for r in j["rows"] if r["kappa"]==kp],key=lambda r:r["r0"])
        rs=np.array([r["r0"] for r in rows]); L=np.array([r["L"] for r in rows]); Lg=np.array([r["L_group"] for r in rows])
        res[kp].append((np.interp(math.log(rm),np.log(rs),Lg), np.interp(math.log(rm),np.log(rs),L), j["tag"]))
for kp in res:
    a=res[kp]; print("kappa",kp,"n",len(a),"max Lg at midpoint",max(a)[0],max(a)[2],"| L range",min(x[1] for x in a),max(x[1] for x in a))
GS=json.load(open(P+"t5_group_select.json"))
for kp in (0.5,1.0):
    a=[g for g in GS if g["kappa"]==kp]; print(" saved: kappa",kp,"n",len(a),"max Lg",max(g["Lg"] for g in a),"L range",min(g["L"] for g in a),max(g["L"] for g in a))
allL=[g["L"] for g in GS]; print(" saved all L range",min(allL),max(allL))
# ---------- unequal
print("\n=== unequal")
U=json.load(open(P+"t5_unequal.json"))
for u in U: print({k:(round(v,3) if isinstance(v,float) else v) for k,v in u.items()})
