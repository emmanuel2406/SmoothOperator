import json, numpy as np, math
P="/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
d=json.load(open(P+"commit_check_fmnist_n6000.json"))
rows=d["rows"]
print("fmnist rows",len(rows))
print("r0     mism  mismG cross | L.1 e.1 b.1 | L.5 e.5 b.5 | L1 e1 b1 | L2 e2 b2 | nnkept .5 1 2")
for r in rows:
    print(f"{r['r0']:6.3f} {r['mismatch']:.4f} {r['mismatch_group']:.3f} {r['cross_pair']:.4f} | {r['L_0.1']:.4f} {r['early_0.1']:.4f} {r['blend_0.1']:.4f} | {r['L_0.5']:.4f} {r['early_0.5']:.4f} {r['blend_0.5']:.4f} | {r['L_1']:.4f} {r['early_1']:.4f} {r['blend_1']:.4f} | {r['L_2']:.4f} {r['early_2']:.4f} {r['blend_2']:.4f} | {r['nn_kept_0.5']:.3f} {r['nn_kept_1']:.3f} {r['nn_kept_2']:.3f}")
r0=np.array([r["r0"] for r in rows]); mm=np.array([r["mismatch"] for r in rows]); e5=np.array([r["early_0.5"] for r in rows]); b5=np.array([r["blend_0.5"] for r in rows]); cp=np.array([r["cross_pair"] for r in rows]); L5=np.array([r["L_0.5"] for r in rows])
print("max |mismatch - early_0.5| over all rows:", np.abs(mm-e5).max(), "by row", np.round(mm-e5,4))
for kp in ["0.1","1","2"]:
    e=np.array([r["early_"+kp] for r in rows]); print("max |mismatch - early_%s|"%kp, np.abs(mm-e).max())
def cross(x,y,lev):
    out=[]
    for i in range(len(x)-1):
        if y[i]<lev<=y[i+1]:
            f=(lev-y[i])/(y[i+1]-y[i]); out.append((math.exp(math.log(x[i])+f*(math.log(x[i+1])-math.log(x[i]))), x[i]+f*(x[i+1]-x[i])))
    return out
print("mismatch crosses 0.1 (log, lin):",cross(r0,mm,0.1), "over 4.22:", [ (a/4.219,b/4.219) for a,b in cross(r0,mm,0.1)])
print("early_0.5 crosses 0.1:",cross(r0,e5,0.1),[ (a/4.219,b/4.219) for a,b in cross(r0,e5,0.1)])
print("L_0.5 crosses 0.1:",cross(r0,L5,0.1))
print("blend/cross ratio by onset:", [(round(a,2), round(b/c,3)) for a,b,c in zip(r0,b5,cp)])
sel=(r0>=1.6)&(r0<=4.8)
print("blend/cross for onsets 1.7 to 4.7:", np.round(b5[sel]/cp[sel],3), "mean", (b5[sel]/cp[sel]).mean())
print("blend max", b5.max(), "at", r0[b5.argmax()])
d2=json.load(open(P+"commit_check_hier_ratio2_C2.json"))
print("hier scales", d2["scales"])
for r in d2["rows"]:
    print(f"{r['r0']:6.3f} mism {r['mismatch']:.4f} cross {r['cross_pair']:.4f} | L.1 {r['L_0.1']:.4f} e {r['early_0.1']:.4f} b {r['blend_0.1']:.4f} | L.5 {r['L_0.5']:.4f} e {r['early_0.5']:.4f} b {r['blend_0.5']:.4f} | L1 {r['L_1']:.4f} | L2 {r['L_2']:.4f}")
print("hier max L per kappa", {k:max(r["L_"+k] for r in d2["rows"]) for k in ["0.1","0.5","1","2"]})
print("hier max blend per kappa", {k:max(r["blend_"+k] for r in d2["rows"]) for k in ["0.1","0.5","1","2"]})
