import json, numpy as np, math
P="/Users/davinyin1/Downloads/CS 2243/project/rerun/out/"
res=json.load(open(P+"b5_gain_windows.json"))
print("entries",len(res),"families",{f:sum(1 for r in res if r["family"]==f) for f in set(r["family"] for r in res)})
def window(rs,gm):
    gm=np.array(gm); above=np.nonzero(gm>=1)[0]
    if len(above)==0 or above[-1]==len(rs)-1: return None
    j=above[-1]; x0,x1=math.log(rs[j]),math.log(rs[j+1]); y0,y1=math.log(gm[j]),math.log(gm[j+1])
    return math.exp(x0+(0-y0)*(x1-x0)/(y1-y0))
# check stored gain windows against stored median gain curves
mx=0
for r in res:
    for l,v in r["levels"].items():
        w=window(r["rs"],v["g_med"])
        if (w is None)!=(v["gain"] is None): print("None mismatch",r["tag"],l)
        elif w: mx=max(mx,abs(w/v["gain"]-1))
print("max rel diff recomputed gain window vs stored:",mx)
def stats(q,name):
    x,y=np.log([b for a,b in q]),np.log([a for a,b in q]); sl=np.polyfit(x,y,1)[0]; rat=np.exp(y-x)
    print(f"{name}: n={len(q)} slope {sl:.3f} corr {np.corrcoef(x,y)[0,1]:.3f} ratio median {np.median(rat):.3f} range {rat.min():.3f}..{rat.max():.3f}; share within 14% of gain window: {np.mean(np.abs(rat-1)<=0.14):.2f}; after dividing by median, range {rat.min()/np.median(rat):.3f}..{rat.max()/np.median(rat):.3f}, share within 14%: {np.mean(np.abs(rat/np.median(rat)-1)<=0.14):.2f}")
    return rat
for fam in ("Gaussian hierarchy","FashionMNIST"):
    q=[(v["measured"],v["gain"]) for r in res if r["family"]==fam for v in r.get("per_class",{}).values() if v["gain"]]
    nall=sum(len(r.get("per_class",{})) for r in res if r["family"]==fam)
    print("classes total",nall); stats(q,fam+" per-class fine")
    for lvl in ("fine","class","group"):
        q=[(r["levels"][lvl]["measured"],r["levels"][lvl]["gain"]) for r in res if r["family"]==fam and lvl in r["levels"] and r["levels"][lvl]["gain"]]
        nn=sum(1 for r in res if r["family"]==fam and lvl in r["levels"])
        print(" (conditions with level:",nn,")"); stats(q,fam+" "+lvl)
print("FMNIST class-level gain windows:",sorted(round(r["levels"]["class"]["gain"],2) for r in res if r["family"]=="FashionMNIST"), "fine-level gain windows:",sorted(round(r["levels"]["fine"]["gain"],2) for r in res if r["family"]=="FashionMNIST"))
print("FMNIST group-level gain windows:",sorted(round(r["levels"]["group"]["gain"],2) for r in res if r["family"]=="FashionMNIST" and "group" in r["levels"]))
for C in (2,4,8):
    v=[r["levels"]["class"]["measured"]/r["levels"]["class"]["gain"] for r in res if r["family"]!="FashionMNIST" and f"C{C}_" in r["tag"]]
    print("C",C,"class const",round(min(v),2),round(max(v),2),len(v))
v=[r["levels"]["class"]["measured"]/r["levels"]["class"]["gain"] for r in res if "spread" in r["tag"]]; print("spread runs class const",np.round(v,2))
# which hierarchy classes are outliers
out=[(r["tag"],nm,round(v["measured"]/v["gain"],3)) for r in res if r["family"]!="FashionMNIST" for nm,v in r.get("per_class",{}).items() if v["gain"] and (v["measured"]/v["gain"]>1.3 or v["measured"]/v["gain"]<1.0)]
print("hier per-class outliers:",out[:30])
