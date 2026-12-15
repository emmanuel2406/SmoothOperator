import json, numpy as np, math
P="/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
v=json.load(open(P+"fmnist_validity_s2c2_n3000v.json")); s=json.load(open(P+"fmnist_cond_s2c2_n3000v.json"))
wf=s["windows"]["fine"]; print("fine window",wf,"N",s["N_ref"],"n",s["n"],"n_ref",s.get("n_ref"))
f=lambda q: {k:(round(x,3) if isinstance(x,float) else x) for k,x in q.items()}
print("real_H2",f(v["real_H2"])); print("reference",f(v["reference_copies"]))
for d,q in v["blend_depth"].items(): print("blend depth",d,f(q))
for kp in (0.5,1.0):
    print("kappa",kp)
    cells=[c for c in v["cells"] if c["kappa"]==kp]
    best=None
    for c in cells:
        itp=c["itp"]; n=c["all"]["n"]
        deep_share=c["deep"]["n"]/itp["n"] if itp["n"] else float('nan')
        ip=c["I"]*itp.get("called_real",float('nan')) if itp["n"] else 0
        print(f"  r0 {c['r0']:.3f} ({c['r0']/wf:.3f} fw) I {c['I']:.4f} n_itp {itp['n']} | deep share {deep_share:.3f} | itp pass {itp.get('called_real',float('nan')):.3f} auc {itp.get('auc',float('nan')):.3f} conf {itp.get('conf',float('nan')):.3f} dist {itp.get('nn_dist',float('nan')):.3f} hf {itp.get('hf',float('nan')):.3f} | I*pass {ip:.4f} | shallow n {c['shallow']['n']} pass {c['shallow'].get('called_real',float('nan')):.3f} | mid n {c['mid']['n']} pass {c['mid'].get('called_real',float('nan')):.3f} | deep n {c['deep']['n']} pass {c['deep'].get('called_real',float('nan')):.3f} auc {c['deep'].get('auc',float('nan')):.3f}")
# compare I with cond file rows
rr=[r for r in s["rows"] if r["kappa"]==0.5]
print("cond I rows:",[(round(r["r0"],3),round(r["I"],4)) for r in rr])
