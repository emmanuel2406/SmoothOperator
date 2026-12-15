import json, numpy as np, math
P="/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
def cmp(fa,fb,kps=(0.5,1.0)):
    a=json.load(open(P+fa)); b=json.load(open(P+fb))
    print(fa,"vs",fb, "| r0s equal:", np.allclose(a["r0s"],b["r0s"]) if len(a["r0s"])==len(b["r0s"]) else (len(a["r0s"]),len(b["r0s"])), "N",a["N_ref"],b["N_ref"], "kappas",a["kappas"],b["kappas"])
    for kp in kps:
        ra=[r for r in a["rows"] if r["kappa"]==kp]; rb=[r for r in b["rows"] if r["kappa"]==kp]
        if not ra or not rb: print(" no rows for kappa",kp); continue
        print(" kappa",kp)
        for x,y in zip(ra,rb):
            print(f"   r0 {x['r0']:.3f}/{y['r0']:.3f}: I24 {x['I']:.4f} I96 {y['I']:.4f} diff {x['I']-y['I']:+.4f} | L24 {x['L']:.4f} L96 {y['L']:.4f}")
cmp("hier_G2C2_ratio5_d32.json","steps96_hier_G2C2_ratio5_d32.json")
cmp("fmnist_cond_s2c2_n1000.json","fmnist_cond_steps96_n1000.json")
