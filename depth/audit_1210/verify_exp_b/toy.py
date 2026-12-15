import json, numpy as np, math
from scipy.special import ndtr, ndtri
P="/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
d=json.load(open(P+"plan_toy.json"))
cells=d["cells"]; print(d.keys(), d["windows"])
def get(ratio,kappa,kind):
    return next(c for c in cells if c["ratio"]==ratio and c["kappa"]==kappa and c["kind"]==kind)
K=[0.25,0.5,1.0,2.0]
print("=== A3, A/a=50")
c=get(50,0.25,"exact"); print("exact max I",max(c["meas"]["I_pair_0.05"]), "I_start", max(c["meas"]["I_start_0.05"]))
for kind in ["spl_blind","spl_aware","spl_nn2","box"]:
    for k in K:
        c=get(50,k,kind); m=c["meas"]; r0=np.array(c["r0"])
        I=np.array(m["I_pair_0.05"]); L=np.array(m["L_pair_0.05"]); M=np.array(m["M_pair_0.05"])
        ok=L<=0.1
        j=int(np.argmax(np.where(ok,I,-1)))
        Is=np.array(m["I_start_0.05"]); Ls=np.array(m["L_start_0.05"])
        print(f"{kind:10s} k={k}: from start (r0={r0[-1]:.0f}) I={I[-1]:.4f} M={M[-1]:.4f} L={L[-1]:.4f} | max I any onset {I.max():.4f} at r0={r0[I.argmax()]:.3f} | best I with L<=0.1 {I[j]:.4f} at r0 {r0[j]:.3f} L {L[j]:.3f} | Istart max {Is.max():.4f}")
print("=== A5: spl_blind L at onset ~0.5a, all ratios")
for ratio in [3,5,10,25,50]:
    for k in K:
        c=get(ratio,k,"spl_blind"); r0=np.array(c["r0"]); L=np.array(c["meas"]["L_pair_0.05"]); I=np.array(c["meas"]["I_pair_0.05"])
        j=int(np.argmin(np.abs(np.log(r0/0.5))))
        A=ratio
        form=lambda r: 0.5*ndtr(-k-0.05*(1/r-k/(A-1)))
        Li=np.interp(math.log(0.5),np.log(r0),L)
        # largest onset with L<=0.1 (measured grid): largest r0 below first crossing
        ok=L<=0.1
        # first index where L>0.1
        bad=np.where(~ok)[0]
        jl=(bad[0]-1) if len(bad) else len(r0)-1
        # I at formula cap
        cap = None
        if k<0.8416:
            cap=1/((0.8416-k)/0.05 + k/(A-1))
        Icap=np.interp(math.log(cap),np.log(r0),I) if cap else None
        Lstart=np.array(c["meas"]["L_start_0.05"]);
        print(f"A/a={ratio} k={k}: grid r0={r0[j]:.3f} Lsim={L[j]:.4f} form(grid)={form(r0[j]):.4f} form(0.5)={form(0.5):.4f} Linterp(0.5)={Li:.4f} | Lstart(grid)={Lstart[j]:.4f} | cap formula={cap} Icap(interp)={Icap} | grid largest r0 with L<=.1 before first exceed: {r0[jl]:.3f} I={I[jl]:.4f}; bestI under L<=.1 = {np.where(ok,I,-1).max():.4f}; max L all onsets {L.max():.3f}")
print("=== A5: other rules max L over onsets, k=0.25")
for kind in ["spl_aware","spl_nn2","box"]:
    for ratio in [3,5,10,25,50]:
        for k in K:
            c=get(ratio,k,kind); L=np.array(c["meas"]["L_pair_0.05"]); r0=np.array(c["r0"])
            print(f"{kind} A/a={ratio} k={k}: max L {L.max():.4f} at r0 {r0[L.argmax()]:.2f}; max L_start {np.max(c['meas']['L_start_0.05']):.4f}; Lrel max {np.max(c['meas']['Lrel_pair']):.4f}")
print("=== A2 depth")
for dd in d["depth"]:
    if dd["kind"]=="spl_aware" and dd["kappa"]==0.25:
        m=dd["meas"]; p=dd.get("pred")
        print(dd["ratio"],dd["r0"],"meas",{k:round(v,4) for k,v in m.items() if k!="hist"},"pred",{k:round(v,4) for k,v in p.items() if k!="hist"})
print("max |meas-pred| over all spl_aware depth rows per kappa:")
for k in K:
    e=[]
    for dd in d["depth"]:
        if dd["kind"]=="spl_aware" and dd["kappa"]==k:
            for key in ("I","ge25","med_itp"):
                e.append(abs(dd["meas"][key]-dd["pred"][key]))
    print(k,max(e))
print("=== A2: onset with most deep blends, per ratio and kappa (spl_aware), meas and pred; and onset most blends")
for k in K:
    for ratio in [3,5,10,25,50]:
        c=get(ratio,k,"spl_aware"); r0=np.array(c["r0"])
        for src in ("meas","pred"):
            D=np.array(c[src]["Ideep_pair"]); I=np.array(c[src]["I_pair_0.05"])
            print(f"k={k} A/a={ratio} {src}: deep best r0 {r0[D.argmax()]:.3f} ({D.max():.4f}); I best r0 {r0[I.argmax()]:.3f} ({I.max():.4f})")
# closed form of deep onset: Ideep = P(|z|<0.5a) under map z-> a clip(z/(a-k r0)): |zf| < 0.5 (a - k r0)
def Ideep(r,k):
    w=0.5*(1-k*r)
    if w<=0: return 0
    # onset state: zf = ±a + r g  (relative to pair centre); P(|zf|<w)
    return ndtr((w-1)/r)-ndtr((-w-1)/r)
def Iany(r,k,tau=0.05):
    if k*r>=1: return 0
    return ndtr(-k-tau*(1/r-k))-ndtr(-(2-tau)/r+k*(1-tau))
rr=np.geomspace(0.05,5,20000)
for k in K:
    Dv=np.array([Ideep(r,k) for r in rr]); Iv=np.array([Iany(r,k) for r in rr])
    print(f"closed form k={k}: deep best onset {rr[Dv.argmax()]:.3f} ({Dv.max():.4f}); any best {rr[Iv.argmax()]:.3f} ({Iv.max():.4f}); ratio {rr[Dv.argmax()]/rr[Iv.argmax()]:.3f}")
