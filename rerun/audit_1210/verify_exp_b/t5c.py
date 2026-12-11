import json, numpy as np, math
P="/Users/davinyin1/Downloads/CS 2243/project/rerun/out/"
R=json.load(open("c5c6_rows.json")); H=json.load(open("t5_cells.json"))
F=[]
for k,d in R.items():
    t,kp=k.split("|"); F.append(dict(tag=t,kp=float(kp),L=d["Lpk_grid"],cp=d["cross_out_pk"],co=d["cross_on_pk"],drop=d["Ipk_grid"]-d["Ibest"],drop_par=d["Ipk"]-d["Ibest"],blend=d["blend_fine"],cof=d["cross_on_fine"],wr=d["wc"]/d["wf"]))
for name in ("cp","co"):
    x=np.array([c[name] for c in F]); y=np.array([c["L"] for c in F])
    print(f"FMNIST L_peak vs {name}: n={len(x)} slope thru origin {(x*y).sum()/(x*x).sum():.3f} corr {np.corrcoef(x,y)[0,1]:.3f} median ratio {np.median(y/x):.3f} mean ratio {np.mean(y/x):.3f}")
    for kp in (0.5,1.0):
        m=[c for c in F if c["kp"]==kp]; x=np.array([c[name] for c in m]); y=np.array([c["L"] for c in m])
        print(f"   kappa {kp}: n={len(x)} slope {(x*y).sum()/(x*x).sum():.3f} corr {np.corrcoef(x,y)[0,1]:.3f}")
for kp in (0.5,1.0):
    m=[c for c in F if c["kp"]==kp]
    fail=[c for c in m if c["L"]>0.1]; hold=[c for c in m if c["L"]<=0.1]
    print(f"kappa {kp}: fail {len(fail)} cross(out) {min(c['cp'] for c in fail):.4f}..{max(c['cp'] for c in fail):.4f}; hold {len(hold)} cross {min(c['cp'] for c in hold):.4f}..{max(c['cp'] for c in hold):.4f}; drop grid {min(c['drop'] for c in fail):.4f}..{max(c['drop'] for c in fail):.4f}; drop parabola {min(c['drop_par'] for c in fail):.4f}..{max(c['drop_par'] for c in fail):.4f}")
    for c in sorted(m,key=lambda c:c["cp"]): print(f"     {c['tag']:11s} cross(out) {c['cp']:.4f} L_pk {c['L']:.4f} {'FAIL' if c['L']>0.1 else 'hold'} wratio {c['wr']:.2f}")
allc=[(c["cp"],c["L"]>0.1,"F:"+c["tag"]+f"|{c['kp']}") for c in F]+[(c["cp"],bool(c["binds"]),f"H:C{c['C']}R{c['R']}|{c['kp']}") for c in H]
print("total cells",len(allc))
print("cells above 18% that hold:",[(round(a,4),n) for a,b,n in allc if a>0.18 and not b])
print("cells below 13% that fail:",[(round(a,4),n) for a,b,n in allc if a<0.13 and b])
print("max cross among holding",max(a for a,b,n in allc if not b),"min cross among failing",min(a for a,b,n in allc if b))
# C6 blend ratio
print("\nC6 blend@fine / cross_on@that onset, kappa .5:")
m=[c for c in F if c["kp"]==0.5]
rat=[(c["tag"],c["blend"],c["cof"],c["blend"]/c["cof"]) for c in m]
for r in rat: print("  ",r)
a=np.array([r[3] for r in rat]); print(" all 11: min",a.min(),"max",a.max(),"median",np.median(a))
seven=[r[3] for r in rat if not r[0].startswith("s2c2_n")]; print(" seven sets: min",min(seven),"max",max(seven),"median",np.median(seven))
S=json.load(open(P+"phase2_fmnist.json"))
print("\nsaved phase2_fmnist.json blend_at_fine, kappa .5:",[(s["tag"],round(s["blend_at_fine"],4),round(s["cross0"],4)) for s in S if s["kappa"]==0.5])
# interpolated blend at exact fine window
for t in ["s2c2_full","tops3"]:
    s=json.load(open(P+f"fmnist_cond_{t}.json")); rr=[r for r in s["rows"] if r["kappa"]==0.5 and r["r0"]<79]
    r0=np.array([r["r0"] for r in rr]); Lb=np.array([r["L_blend"] for r in rr]); co=np.array([r["cross_onset"] for r in rr])
    wf=s["windows"]["fine"]
    print(t,"fine",wf,"L_blend near:",[(round(a,3),round(b,4),round(c,4)) for a,b,c in zip(r0,Lb,co) if 0.6*wf<a<1.6*wf],"interp at fine:",np.interp(math.log(wf),np.log(r0),Lb))
