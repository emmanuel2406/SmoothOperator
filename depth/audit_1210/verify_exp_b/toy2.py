import json, numpy as np, math
from scipy.special import ndtr
P="/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
d=json.load(open(P+"plan_toy.json"))
cells=d["cells"]
def get(ratio,kappa,kind):
    return next(c for c in cells if c["ratio"]==ratio and c["kappa"]==kappa and c["kind"]==kind)
for ratio in [3,5,10,25,50]:
  for k in [1.0,2.0]:
    c=get(ratio,k,"spl_blind"); r0=np.array(c["r0"]); L=np.array(c["meas"]["L_pair_0.05"]); Lp=np.array(c["pred"]["L_pair_0.05"],dtype=float)
    form=0.5*ndtr(-k-0.05*(1/r0-k/(ratio-1)))
    bad=L>0.1
    print(f"A/a={ratio} k={k}: onsets with L>0.1: {[(round(a,2),round(b,3),round(p,3),round(f,3)) for a,b,p,f in zip(r0[bad],L[bad],Lp[bad],form[bad])]}  (r0, L meas, L closed-form-from-map, text formula)")
# max abs error of text formula vs simulated for spl_blind over onsets <= a/kappa
for k in [0.25,0.5,1.0,2.0]:
    c=get(50,k,"spl_blind"); r0=np.array(c["r0"]); L=np.array(c["meas"]["L_pair_0.05"])
    form=0.5*ndtr(-k-0.05*(1/r0-k/49))
    print("k",k,"text formula vs sim, |err| by onset:", [(round(a,2),round(abs(b-f),3)) for a,b,f in zip(r0,L,form) if a<10])
