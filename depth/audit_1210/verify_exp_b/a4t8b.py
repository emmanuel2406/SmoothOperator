import json, numpy as np
P="/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
cells=json.load(open(P+"plan_toy_sde.json"))["cells"]
get=lambda r,k,kind,e: next(c for c in cells if (c["ratio"],c["kappa"],c["kind"],c["eta"])==(r,k,kind,e))
r0=np.array(get(50,0.25,"spl_aware",0.0)["r0"])
for k in (0.25,0.5,1.0,2.0):
    o=get(50,k,"spl_aware",0.0)["meas"]; s=get(50,k,"spl_aware",1.0)["meas"]
    dd=np.array(s["Ideep_pair"])-np.array(o["Ideep_pair"])
    j=int(np.argmax(abs(dd)))
    print("kappa",k,"max |deep SDE-ODE| over onsets",round(float(abs(dd).max()),4),"at onset",round(r0[j],3),"ODE",o["Ideep_pair"][j],"SDE",s["Ideep_pair"][j])
    print("   I SDE at 3.0a",s["I_pair_0.05"][-1]," ODE",o["I_pair_0.05"][-1]," SDE deep at 3.0a",s["Ideep_pair"][-1],"ODE deep",o["Ideep_pair"][-1])
    print("   SDE I onsets>=a/k:",[round(x,3) for x,r in zip(s["I_pair_0.05"],r0) if r>=1/k], "ODE:",[round(x,3) for x,r in zip(o["I_pair_0.05"],r0) if r>=1/k])
for c in cells:
    for key in ("L_pair_0.05","Lrel_pair","L_start_0.05"):
        m=float(np.max(c["meas"][key]))
        if m>0: print("nonzero",key,c["ratio"],c["kappa"],c["kind"],c["eta"],m, "at onset", round(c["r0"][int(np.argmax(c["meas"][key]))],3))
# ramp formula peak
for k in (0.25,0.5,1.0,2.0):
    c=get(50,k,"spl_aware",1.0); print("ramp formula max tol .05 kappa",k, round(max(c["ramp"]["0.05"]),4), "ODE ramp", round(max(get(50,k,"spl_aware",0.0)["ramp"]["0.05"]),4))
g=json.load(open(P+"fmnist_cond_gate1.json")); 
def find(o,path=""):
    if isinstance(o,dict):
        for k,v in o.items():
            if "agree" in k: print(path+"/"+k, v if not isinstance(v,(list,dict)) else (type(v), (v[:12] if isinstance(v,list) else list(v.keys())[:12])))
            find(v,path+"/"+k)
    elif isinstance(o,list) and o and isinstance(o[0],dict):
        for i,v in enumerate(o[:40]): find(v,path+f"[{i}]")
print(type(g), list(g.keys())[:30] if isinstance(g,dict) else len(g)); find(g)
