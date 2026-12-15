import json, numpy as np, math, glob, os
P="/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
files=[f"hier_G2C{C}_ratio{R}_d32.json" for C in (2,4,8) for R in ("1.5","2","3","5")]+[f"hier_G2C4_ratio{R}_d16.json" for R in ("1.5","2","3","5")]
S={}
for f in files:
    s=json.load(open(P+f)); S[f]=s
s=S[files[0]]; print(list(s.keys())); print(s["windows"]); print(s["best"]["0.5"]["measured"]); print(len(s["rows"]), s["r0s"][:3], s.get("ratio"), s.get("M"), s.get("C"), s.get("d"), s["n"])
def stats(kp):
    out=[]
    for f in files:
        s=S[f]; w=s["windows"]; b=s["best"][kp]["measured"]
        rr=[r for r in s["rows"] if abs(r["kappa"]-float(kp))<1e-9 and r["r0"]<s["r0s"][-1]]
        pk=max(rr,key=lambda r:r["I"])
        # L first crossing
        rL=b["r_L"]
        # any L>0.1 at all (including r0=sigma_max row)?
        allrows=[r for r in s["rows"] if abs(r["kappa"]-float(kp))<1e-9]
        maxL=max(r["L"] for r in allrows)
        # grid step ratio
        r0s=s["r0s"]; step=r0s[1]/r0s[0]
        out.append(dict(f=f,fine=w["fine"],cls=w["class"],grp=w["group"],rpk=pk["r0"],Ipk=pk["I"],Lpk=pk["L"],rL=rL,maxL=maxL,step=step,
                        errI=s["err"]["I_event"]["mean"],errImax=s["err"]["I_event"]["max"],errL=s["err"]["L_event"]["mean"],errLmax=s["err"]["L_event"]["max"],agree=s["agree_event"],
                        rbest=b["r0"],Ibest=b["I"], N=s["N_ref"]))
    return out
for kp in ("0.5","1"):
    o=stats(kp)
    print("\nkappa",kp)
    for r in o:
        print(f"{r['f']:32s} N={r['N']} fine {r['fine']:.3f} class {r['cls']:.3f} grp {r['grp']:.2f} | peak r {r['rpk']:.3f} ({r['rpk']/r['fine']:.3f} fw) I {r['Ipk']:.3f} L {r['Lpk']:.4f} | rL {r['rL']} ({(r['rL']/r['cls']) if r['rL'] else None}) maxL {r['maxL']:.3f} | best r {r['rbest']:.3f} | step x{r['step']:.3f} | errI {r['errI']:.4f}/{r['errImax']:.3f} errL {r['errL']:.4f}/{r['errLmax']:.3f} agree {r['agree']:.3f}")
    g=lambda k:[r[k] for r in o]
    print("fine", min(g('fine')), max(g('fine')), "| class", min(g('cls')), max(g('cls')), "| peak onset", min(g('rpk')), max(g('rpk')))
    rat=[r['rpk']/r['fine'] for r in o]; print("peak/fine",min(rat),max(rat),"median",np.median(rat))
    print("I peak",min(g('Ipk')),max(g('Ipk')),"L at peak max",max(g('Lpk')))
    rl=[(r['rL']/r['cls']) for r in o if r['rL']]; print("n with rL:",len(rl),"range rL/class",min(rl),max(rl), "n never:",sum(1 for r in o if not r['rL']), "of those maxL:",[round(r['maxL'],3) for r in o if not r['rL']])
    print("mean errI over conditions:",np.mean(g('errI')),"max of mean errI",max(g('errI')),"max errI max",max(g('errImax')),"max errL max",max(g('errLmax')),"agree range",min(g('agree')),max(g('agree')))
    print("best==peak?", sum(1 for r in o if abs(r['rbest']-r['rpk'])<1e-9), "of", len(o))
# errors across both kappas: s["err"] is over all rows (both kappa)
