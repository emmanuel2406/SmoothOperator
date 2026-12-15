import json, numpy as np, math
d=json.load(open("/Users/davinyin1/Downloads/CS 2243/project/depth/out/team_theory_check.json"))
P1,P2,S=d["part1"],d["part2"],d["steps"]
print("steps",S, "diff part1", abs(S[0]["part1_end"]-S[1]["part1_end"]), "diff part2", abs(S[0]["part2_path"]-S[1]["part2_path"]))
# Theorem 5.1 cells
cells=[(r,b) for r in P1 for b in ("0.5","0.95")]
print("cells",len(cells))
viol=[(r["M"],r["lam"],r["c"],b) for r,b in cells if r[f"stay_{b}"]<r[f"pstar_{b}"]]
print("Thm5.1 violations (stay<pstar)",viol)
violend=[(r["M"],r["lam"],r["c"],b) for r,b in cells if r[f"end_{b}"]<r[f"pstar_{b}"]]
print("end<pstar",violend)
nonvac=[(r,b) for r,b in cells if r[f"pstar_{b}"]>0]
print("cells with pstar>0:",len(nonvac)," cert19 True:",sum(1 for r,b in cells if r[f"cert19_{b}"]))
print("cells with pstar>1e-6:",sum(1 for r,b in cells if r[f"pstar_{b}"]>1e-6), " >1e-3:",sum(1 for r,b in cells if r[f"pstar_{b}"]>1e-3))
# by M
from collections import Counter
print("cert False by (M,beta)",Counter((r["M"],b) for r,b in cells if not r[f"cert19_{b}"]))
# Cor 5.2
v2=[(r["M"],r["lam"],r["c"]) for r in P1 if r["Lcoarse"]>r["eps_d"]]
print("Cor5.2 violations",v2," rows with eps_d<1:",sum(1 for r in P1 if r["eps_d"]<1)," of",len(P1))
print("  eps_d<1 by M",Counter(r["M"] for r in P1 if r["eps_d"]<1))
# Thm 8.1
c6=[r for r in P2 if r["certified"]]
for r in c6: print("  cert",r["K"],r["m"],r["c"],r["s0"],"path",round(r["path_min"],5),"bound",round(r["bound"],5),"ratio",round(r["path_min"]/r["bound"],2),"L",r["Lcoarse_max"],"exact",round(r["exact_bound"],5), "path/exact", round(r["path_min"]/r["exact_bound"],1))
print("viol 8.1",[1 for r in c6 if r["path_min"]<r["bound"]])
# One-level table M=50
cs=(0.25,0.35,0.5,0.7,1.0,1.4,1.9)
g=lambda M,lam,c: next(r for r in P1 if (r["M"],r["lam"],r["c"])==(M,lam,c))
for lam in (0.0,0.25,0.5):
    print("end lam",lam,[round(g(50,lam,c)["end_0.95"],4) for c in cs if lam*c<1])
print("stay lam .5",[round(g(50,0.5,c)["stay_0.95"],4) for c in cs])
print("stay lam 0",[round(g(50,0.0,c)["stay_0.95"],4) for c in cs]); print("stay lam .25",[round(g(50,0.25,c)["stay_0.95"],4) for c in cs])
print("pstar lam .5",[f'{g(50,0.5,c)["pstar_0.95"]:.3g}' for c in cs])
for lam in (0.0,0.25,0.5):
    e=np.array([g(50,lam,c)["end_0.95"] for c in cs]); print("lam",lam,"max",round(e.max(),4),"max - end from 1.0a up",np.round(e.max()-e[4:],4), "monotone",bool(np.all(np.diff(e)>=-1e-12)))
# ratio measured/bound for all lam, beta .95, M=50
for lam in (0.0,0.25,0.5):
    print("ratio stay/pstar beta .95 lam",lam,[f'{g(50,lam,c)["stay_0.95"]/g(50,lam,c)["pstar_0.95"]:.3g}' if g(50,lam,c)["pstar_0.95"]>0 else "inf" for c in cs])
    print("ratio end/pstar  beta .95 lam",lam,[f'{g(50,lam,c)["end_0.95"]/g(50,lam,c)["pstar_0.95"]:.3g}' if g(50,lam,c)["pstar_0.95"]>0 else "inf" for c in cs])
    print("ratio stay/pstar beta .5  lam",lam,[f'{g(50,lam,c)["stay_0.5"]/g(50,lam,c)["pstar_0.5"]:.3g}' if g(50,lam,c)["pstar_0.5"]>0 else "inf" for c in cs])
# over all M
for ci,c in enumerate(cs):
    rr=[r[f"stay_{b}"]/r[f"pstar_{b}"] for r in P1 for b in ("0.5","0.95") if r["c"]==c and r[f"pstar_{b}"]>0]
    rr95=[r["stay_0.95"]/r["pstar_0.95"] for r in P1 if r["c"]==c and r["pstar_0.95"]>0]
    rr95_50=[r["stay_0.95"]/r["pstar_0.95"] for r in P1 if r["c"]==c and r["M"]==50 and r["pstar_0.95"]>0]
    print("c",c,"ratio all cells min/max",f"{min(rr):.3g} {max(rr):.3g}"," beta.95 all M",f"{min(rr95):.3g} {max(rr95):.3g}"," beta .95 M=50",f"{min(rr95_50):.3g} {max(rr95_50):.3g}")
# coarse loss table
for M in (3,5,10,50):
    print("M",M,"L@1.0",f'{g(M,0.5,1.0)["Lcoarse"]:.3g}',"eps@1.0",g(M,0.5,1.0)["eps_d"],"L@1.9",f'{g(M,0.5,1.9)["Lcoarse"]:.3g}',"eps@1.9",g(M,0.5,1.9)["eps_d"], " eps all c",[f'{g(M,0.5,c)["eps_d"]:.2g}' for c in cs], "Lmax", f'{max(g(M,0.5,c)["Lcoarse"] for c in cs):.3g}')
# bridge mass vs M
for lam in (0.0,0.25,0.5):
    for c in cs:
        e=[g(M,lam,c)["end_0.95"] for M in (5,10,50)]
        if max(e)-min(e)>1e-4: print("end differs across M>=5",lam,c,e)
    e3=[(c,round(g(3,lam,c)["end_0.95"],4),round(g(50,lam,c)["end_0.95"],4)) for c in cs]; print("M=3 vs 50 lam",lam,e3)
# Part 2 tables
for K in (3,4):
    print("K",K)
    for m in (3,5,10,30,100,1000):
        row=[]; 
        for c in (1.5,2,3,5,10,30,100):
            rr=[r for r in P2 if r["K"]==K and r["m"]==m and r["c"]==c and r["s0"]==1]
            row.append(f'{rr[0]["path_min"]:.4f}{"*" if rr[0]["certified"] else ""}/{rr[0]["Lcoarse_max"]:.2g}' if rr else "-")
        print("  m",m,row)
    pm=[r["path_min"] for r in P2 if r["K"]==K]; print("  path range",min(pm),max(pm))
# coarse loss under 0.004 while c<=m/3, m>=10
for K in (3,4):
    x=[(r["m"],r["c"],r["Lcoarse_max"]) for r in P2 if r["K"]==K and r["m"]>=10 and r["c"]<=r["m"]/3]
    print("K",K,"max L for c<=m/3, m>=10:",max(x,key=lambda t:t[2]), " exceptions >0.004:",[t for t in x if t[2]>0.004])
    y=[(r["m"],r["c"],r["Lcoarse_max"]) for r in P2 if r["K"]==K and r["m"]>=10 and r["c"]>r["m"]/3]; print("   c>m/3:",[(a,b,round(c,4)) for a,b,c in y])
    print("   m=1000 max L",max(r["Lcoarse_max"] for r in P2 if r["K"]==K and r["m"]==1000), " m=5:",[(r["c"],round(r["Lcoarse_max"],4)) for r in P2 if r["K"]==K and r["m"]==5])
# factor per level
for (m,c,s0) in ((1000,30,1),(1000,100,1),(1000,100,-1)):
    a=next(r for r in P2 if (r["K"],r["m"],r["c"],r["s0"])==(3,m,c,s0)); b=next(r for r in P2 if (r["K"],r["m"],r["c"],r["s0"])==(4,m,c,s0))
    print("level factor",m,c,s0,a["path_min"]/b["path_min"], "bounds",a["bound"],b["bound"],a["bound"]/b["bound"])
print("level factor all (m,c):",sorted(set(round(next(r for r in P2 if (r["K"],r["m"],r["c"],r["s0"])==(3,q["m"],q["c"],q["s0"]))["path_min"]/q["path_min"],3) for q in P2 if q["K"]==4)))
print("exact_bound set",sorted(set(round(r["exact_bound"],6) for r in P2)))
x=[(r["K"],r["m"],r["c"],r["path_min"]/r["exact_bound"]) for r in P2]
print("path/exact range K3",min(t[3] for t in x if t[0]==3),max(t[3] for t in x if t[0]==3),"K4",min(t[3] for t in x if t[0]==4),max(t[3] for t in x if t[0]==4))
print("failed lists for m>=100:",[(r["K"],r["m"],r["c"],r["failed"]) for r in P2 if r["m"]>=100 and r["K"]==3])
