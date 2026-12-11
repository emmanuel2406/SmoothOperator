import json, numpy as np, math
P="/Users/davinyin1/Downloads/CS 2243/project/rerun/out/"
d=json.load(open(P+"plan_toy_sde.json"))
cells=d["cells"]
print(len(cells), cells[0].keys(), cells[0]["meas"].keys(), cells[0]["ramp"].keys())
get=lambda r,k,kind,e: next(c for c in cells if (c["ratio"],c["kappa"],c["kind"],c["eta"])==(r,k,kind,e))
r0=np.array(get(50,0.25,"spl_aware",0.0)["r0"]); print("r0 grid",np.round(r0,3))
for tol in ("0.05","0.1","0.2","0.5"):
    key=f"I_pair_{tol}"
    if key not in cells[0]["meas"]: print("no",key); continue
    print("tol",tol)
    for k in (0.25,0.5,1.0,2.0):
        row=[]
        for e in (0.0,0.25,1.0):
            c=get(50,k,"spl_aware",e); I=np.array(c["meas"][key]); j=I.argmax()
            row.append((round(c["r0"][j],3),round(I[j],4),round(c["meas"]["Ideep_pair"][j],4), round(float(np.max(c["meas"]["L_pair_0.05"])),4)))
        print("  kappa",k,row)
# I at onset 1.76a
j=int(np.argmin(abs(r0-1.76))); print("onset",r0[j])
for k in (0.25,0.5,1.0,2.0):
    print(" I@1.76 kappa",k,[round(get(50,k,"spl_aware",e)["meas"]["I_pair_0.05"][j],4) for e in (0.0,0.25,1.0)])
# deep share: max over onsets
for k in (0.25,0.5,1.0,2.0):
    print(" deep max kappa",k,[round(float(np.max(get(50,k,"spl_aware",e)["meas"]["Ideep_pair"])),4) for e in (0.0,0.25,1.0)],
          " deep at I-peak", [round(get(50,k,"spl_aware",e)["meas"]["Ideep_pair"][int(np.argmax(get(50,k,"spl_aware",e)["meas"]["I_pair_0.05"]))],4) for e in (0.0,0.25,1.0)])
# SDE best I vs tolerance: fall per factor e
tols=[t for t in cells[0]["ramp"].keys()]; print("tols",tols)
for k in (0.25,0.5,1.0,2.0):
    c=get(50,k,"spl_aware",1.0)
    b=[float(np.max(c["meas"][f"I_pair_{t}"])) for t in tols]
    tt=np.array([float(t) for t in tols])
    sl=np.polyfit(np.log(tt),b,1)[0]
    print(" SDE kappa",k,"best I by tol",[round(x,4) for x in b]," slope per e (fit)",round(-sl,4)," endpoints",round((b[0]-b[-1])/math.log(tt[-1]/tt[0]),4)," pred",round(math.exp(-k*k)/ (2*math.pi),4))
    c0=get(50,k,"spl_aware",0.0); b0=[float(np.max(c0["meas"][f"I_pair_{t}"])) for t in tols]
    print("   ODE best I by tol",[round(x,4) for x in b0])
# A/a=10 too
for k in (0.25,0.5,1.0,2.0):
    print(" A/a 10 kappa",k,[round(float(np.max(get(10,k,"spl_aware",e)["meas"]["I_pair_0.05"])),4) for e in (0.0,0.25,1.0)])
# max L anywhere
print("max L_pair_0.05 over all cells", max(float(np.max(c["meas"]["L_pair_0.05"])) for c in cells))
print([k for k in cells[0]["meas"].keys()])
