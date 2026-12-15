import json, numpy as np, math
P="/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
tags=["s2c2_n100","s2c2_n300","s2c2_n1000","s2c2_n3000","s2c2_full","tops3","knit_shoes","tops_legs","shoes3","boots_tops","bag_dress"]
S=json.load(open(P+"per_class_onset.json"))
for kp in (0.5,1.0):
    g=[o["per_class"]["I"]-o["shared"]["I"] for o in S if o["kappa"]==kp]
    print("saved search: kappa",kp,"n",len(g),"gain mean",np.mean(g),"range",min(g),max(g), {o["tag"]:round(o["per_class"]["I"]-o["shared"]["I"],3) for o in S if o["kappa"]==kp})
def run(c,interp="log"):
    out={}
    for kp in (0.5,1.0):
        res=[]
        for t in tags:
            s=json.load(open(P+f"fmnist_cond_{t}.json")); cl=s["classes"]; w=s["windows"]
            rr=[r for r in s["rows"] if r["kappa"]==kp and r["r0"]<s["r0s"][-1]]
            r0=np.array([r["r0"] for r in rr]); lr=np.log(r0)
            I={cc:np.array([r[f"I_{cc}"] for r in rr]) for cc in cl}; L={cc:np.array([r[f"L_{cc}"] for r in rr]) for cc in cl}
            f=lambda arr,x: float(np.interp(math.log(x),lr,arr))
            if interp=="nearest":
                f=lambda arr,x: float(arr[int(np.argmin(np.abs(lr-math.log(x))))])
            Ish=np.mean([f(I[cc],c*w["fine"]) for cc in cl]); Lsh=np.mean([f(L[cc],c*w["fine"]) for cc in cl])
            Ipc=np.mean([f(I[cc],c*w[f"fine_{cc}"]) for cc in cl]); Lpc=np.mean([f(L[cc],c*w[f"fine_{cc}"]) for cc in cl])
            fw=[w[f"fine_{cc}"] for cc in cl]
            res.append(dict(tag=t,dI=Ipc-Ish,dL=Lpc-Lsh,spread=max(fw)/min(fw),fw={cc:round(w[f"fine_{cc}"],2) for cc in cl}))
        out[kp]=res
    return out
for interp in ("log","nearest"):
    for c in (1.0,):
        o=run(c,interp)
        for kp in (0.5,1.0):
            r=o[kp]; print(f"\n[{interp}] c={c} kappa {kp}: mean dI {np.mean([x['dI'] for x in r]):+.4f} mean dL {np.mean([x['dL'] for x in r]):+.4f}")
            for x in r: print(f"    {x['tag']:11s} dI {x['dI']:+.4f} dL {x['dL']:+.4f} class fine-window spread x{x['spread']:.3f} {x['fw'] if kp==0.5 else ''}")
            ten=[x for x in r if x["tag"]!="bag_dress"]; print("    ten others: max |dI|",max(abs(x["dI"]) for x in ten),"spread range",min(x["spread"] for x in ten),max(x["spread"] for x in ten))
