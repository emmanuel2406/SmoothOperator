import json, numpy as np, math, glob
P="/Users/davinyin1/Downloads/CS 2243/project/rerun/out/"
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
def sep(D,n,th):
    arg=th*(n-1)/(1-th); return D/(2*math.sqrt(math.log(arg))) if arg>1 else float("inf")
def tree_ratio(C,R,G=2,M=128):
    k=G*C; th=[0.5,(1+1/k)/2,(1+1/G)/2]; a=(G,C,M,1.0,R,R*R)
    return window(1,th[1],*a)/window(0,th[0],*a)
def sep_ratio(C,R,G=2,M=128):
    k=G*C; th=[0.5,(1+1/k)/2]
    return sep(math.sqrt(2+2*R*R),C,th[1])/sep(math.sqrt(2),M,th[0])
def solve(f,target,lo=0.2,hi=5):
    for _ in range(80):
        m=0.5*(lo+hi)
        if f(m)<target: lo=m
        else: hi=m
    return m
for C in (2,4,8):
    print(f"C={C}: tree-law exact R for ratio 1.6: {solve(lambda R:tree_ratio(C,R),1.6):.3f}; calibrated (x1.078/0.963) R: {solve(lambda R:tree_ratio(C,R)*1.0779/0.9631,1.6):.3f}; separated closed form R: {solve(lambda R:sep_ratio(C,R),1.6) if C>2 else float('nan'):.3f}")
    print("    tree ratios at R=0.5,0.66,0.7,0.78,0.85,0.89,1.0,1.1:",[round(tree_ratio(C,R),3) for R in (0.5,0.66,0.7,0.78,0.85,0.89,1.0,1.1)])
# measured window ratio vs R
for C in (2,8,4):
    pts=[]
    for f in glob.glob(P+f"hier_G2C{C}_ratio*_d32.json"):
        j=json.load(open(f)); pts.append((j["ratio"],j["windows"]["class"]/j["windows"]["fine"]))
    pts.sort(); R=[p[0] for p in pts]; W=[p[1] for p in pts]
    print(f"C={C} measured (R, class/fine):",[(r,round(w,3)) for r,w in pts], "-> R at measured ratio 1.6 (lin interp):", np.interp(1.6,W,R) if W[0]<1.6 else None)
