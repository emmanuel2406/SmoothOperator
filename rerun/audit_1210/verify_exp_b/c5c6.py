import json, numpy as np, math, sys
sys.path.insert(0,"/private/tmp/claude-503/s/765071059015/scratchpad/verify_exp_b")
P="/Users/davinyin1/Downloads/CS 2243/project/rerun/out/"
def peak(r,v):
    r,v=np.asarray(r,float),np.asarray(v,float); j=int(v.argmax())
    if j==0 or j==len(v)-1: return float(r[j]),float(v[j])
    x=np.log(r[j-1:j+2]); c=np.polyfit(x,v[j-1:j+2],2)
    if c[0]>=0: return float(r[j]),float(v[j])
    xs=float(np.clip(-c[1]/(2*c[0]),x[0],x[2])); return math.exp(xs),float(np.polyval(c,xs))
def cross_at(rr,key,level):
    for u,v in zip(rr[:-1],rr[1:]):
        if u[key]<=level<v[key]:
            f=(level-u[key])/(v[key]-u[key]); return math.exp(math.log(u["r0"])+f*(math.log(v["r0"])-math.log(u["r0"])))
    return None
tags=["s2c2_n100","s2c2_n300","s2c2_n1000","s2c2_n3000","s2c2_full","tops3","knit_shoes","tops_legs","shoes3","boots_tops","bag_dress"]
R={}
for kp in (0.5,1.0):
    print("\n===== kappa",kp)
    for t in tags:
        s=json.load(open(P+f"fmnist_cond_{t}.json")); w,wp=s["windows"],s["windows_pred"]
        rr=[r for r in s["rows"] if r["kappa"]==kp and r["r0"]<s["r0s"][-1]]
        r0=[r["r0"] for r in rr]; I=[r["I"] for r in rr]; L=[r["L"] for r in rr]
        pk,Ipk=peak(r0,I); jg=int(np.argmax(I)); b=s["best"][f"{kp:g}"]; m,e=b["measured"],b["events"]
        near=min(rr,key=lambda r:abs(math.log(r["r0"]/w["fine"])))
        re_=cross_at(rr,"L_early",0.1); rg=cross_at(rr,"L_group",0.1) if "L_group" in rr[0] else None
        # blend at fine window by interpolation; cross_onset at that onset
        d=dict(tag=t,N=s["N_ref"],n=s["n"],classes=s["classes"],h=s["scales"]["h_fine"],wf=w["fine"],wc=w["class"],wg=w.get("group"),lf=wp["fine"],lc=wp["class"],
               pk=pk,Ipk=Ipk,pk_grid=r0[jg],Ipk_grid=I[jg],Lpk_grid=L[jg],cross_out_pk=rr[jg]["cross_pair"],cross_on_pk=rr[jg]["cross_onset"],
               rbest=m["r0"],Ibest=m["I"],Lbest=m["L"],rL=m["r_L"],rLp=e["r_L"],blend_fine=near["L_blend"],cross_on_fine=near["cross_onset"],near_r0=near["r0"],cross0=rr[0]["cross_onset"],cross0_out=rr[0]["cross_pair"],
               r_early=re_,rg=rg,errI=s["err"]["I_event"]["mean"],errImax=s["err"]["I_event"]["max"],errLmax=s["err"]["L_event"]["max"],agree=s["agree_event"],
               Ibest_e=e["I"], rbest_e=e["r0"], clf=s.get("clf_acc"))
        R[(t,kp)]=d
        f=lambda v: "None" if v is None else f"{v:.3f}"
        print(f"{t:11s} N={d['N']:5d} n={d['n']} h={d['h']:.3f} | win f {d['wf']:.3f} c {d['wc']:.3f} g {f(d['wg'])} | law f {d['lf']:.3f} | cross0(onset) {d['cross0']:.3f} cross0(out) {d['cross0_out']:.3f} | peak {d['pk']:.3f} ({d['pk']/d['wf']:.3f} fw) Ipk {d['Ipk']:.4f}; grid peak {d['pk_grid']:.3f} ({d['pk_grid']/d['wf']:.3f}) I {d['Ipk_grid']:.4f} L {d['Lpk_grid']:.4f} crossout {d['cross_out_pk']:.3f} crosson {d['cross_on_pk']:.3f} | best r {f(d['rbest'])} I {f(d['Ibest'])} L {f(d['Lbest'])} | rL {f(d['rL'])} ({f(d['rL']/d['wf'] if d['rL'] else None)} fw, {f(d['rL']/d['wc'] if d['rL'] else None)} cw) pred {f(d['rLp'])} ratio {f(d['rL']/d['rLp'] if d['rL'] and d['rLp'] else None)} | blend@fine {d['blend_fine']:.3f} (r0 {d['near_r0']:.2f}; cross_on there {d['cross_on_fine']:.3f}; ratio {d['blend_fine']/d['cross_on_fine']:.3f}) | early=.1 at {f(d['r_early'])} ({f(d['r_early']/d['wc'] if d['r_early'] else None)} cw) | errI {d['errI']:.4f} max {d['errImax']:.3f} errLmax {d['errLmax']:.3f} agree {d['agree']:.3f} | bestI event {f(d['Ibest_e'])} at {f(d['rbest_e'])}")
json.dump({f"{k[0]}|{k[1]}":v for k,v in R.items()},open("c5c6_rows.json","w"))
# C5 derived
print("\n--- C5 derived (kappa 0.5)")
ns=["s2c2_n100","s2c2_n300","s2c2_n1000","s2c2_n3000","s2c2_full"]; N=np.array([100,300,1000,3000,6000])
h=np.array([R[(t,0.5)]["h"] for t in ns]); wf=np.array([R[(t,0.5)]["wf"] for t in ns]); wc=np.array([R[(t,0.5)]["wc"] for t in ns]); wg=np.array([R[(t,0.5)]["wg"] for t in ns])
print("fine/h:",wf/h, "| h NN distance 2h? :",2*h)
print("fine falls by",1-wf[-1]/wf[0],"class falls by",1-wc[-1]/wc[0],"group change",wg[-1]/wg[0]-1, "class/fine:",wc/wf)
sl=np.polyfit(np.log(N),np.log(h),1); print("h ~ N^",sl[0],"-> dimension",-1/sl[0])
sl2=np.polyfit(np.log(N[[0,-1]]),np.log(h[[0,-1]]),1); print("endpoints slope",sl2[0],-1/sl2[0])
print("rL/fine:",[R[(t,0.5)]["rL"]/R[(t,0.5)]["wf"] for t in ns])
