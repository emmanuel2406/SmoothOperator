import json, numpy as np, math
from scipy.special import ndtr
from scipy import integrate, optimize
P="/Users/davinyin1/Downloads/CS 2243/project/rerun/out/"
d=json.load(open(P+"fmnist_onset_s2c2.json"))
rows=d["rows"]
def row(k): return [r for r in rows if r["kappa"]==k]
for k in [0.5,1.0,2.0]:
    print("k",k)
    for r in row(k):
        print(f"  r0={r['r0']:.3f} ramp={r['ramp']:.4f} depth_med={r['depth_med']:.4f} late={r['late']:.4f} cross_pair={r['cross_pair']:.4f}")
print("Phi(-0.5)=",ndtr(-0.5), "Phi(-1)",ndtr(-1))
# Theorem 8: share = 1 - E[Phi(sqrt2*kappa - G0)^K], G0 ~ N(0,1)
def share(K,kappa):
    f=lambda g: np.exp(-g*g/2)/math.sqrt(2*math.pi)*ndtr(math.sqrt(2)*kappa-g)**K
    v,_=integrate.quad(f,-10,10,limit=200)
    return 1-v
print("share(K=1,k=0.5)",share(1,0.5),"Phi(-k)",ndtr(-0.5), "share(K=2,.5)",share(2,0.5))
r5={round(r["r0"],2):r["ramp"] for r in row(0.5)}; r1={round(r["r0"],2):r["ramp"] for r in row(1.0)}
errs=[]
for on in sorted(r5):
    if on>3: continue
    tgt=r5[on]
    try:
        K=optimize.brentq(lambda K: share(K,0.5)-tgt, 0.01, 1e6)
    except Exception as e:
        K=float('nan')
    pred=share(K,1.0)
    errs.append(abs(pred-r1[on]))
    print(f"onset {on}: ramp.5={tgt:.3f} K={K:.1f} -> pred ramp k=1 {pred:.3f} measured {r1[on]:.3f} err {pred-r1[on]:+.3f}")
print("max err over onsets <=2.92:",max(errs))
