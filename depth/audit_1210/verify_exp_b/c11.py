import json, numpy as np
P="/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
d=json.load(open(P+"c11_sde_s2c2_full.json")); rows=d["rows"]
for kp in (0.5,1.0):
    print("kappa",kp)
    rr=[r for r in rows if r["kappa"]==kp]
    for r in rr:
        print(f"  r0 {r['r0']:.3f} | heun I {r['heun']['I']:.4f} L {r['heun']['L']:.4f} | eta0 I {r['eta0']['I']:.4f} L {r['eta0']['L']:.4f} | eta.25 I {r['eta0.25']['I']:.4f} L {r['eta0.25']['L']:.4f} kept {r['eta0.25']['kept']:.3f} | eta1 I {r['eta1']['I']:.4f} L {r['eta1']['L']:.4f} kept {r['eta1']['kept']:.3f} | dL(eta1-eta0) {r['eta1']['L']-r['eta0']['L']:+.4f} | heun-eta0 dI {r['heun']['I']-r['eta0']['I']:+.4f} dL {r['heun']['L']-r['eta0']['L']:+.4f}")
    for key in ("heun","eta0","eta0.25","eta1"):
        ok=[r for r in rr if r[key]["L"]<=0.1]; b=max(ok,key=lambda r:r[key]["I"])
        print(f"   best under L<=0.1 [{key}]: r0 {b['r0']:.3f} I {b[key]['I']:.4f} L {b[key]['L']:.4f};  unconstrained max I {max(r[key]['I'] for r in rr):.4f}")
    print("   max |heun-eta0| I up to 7.62:",max(abs(r['heun']['I']-r['eta0']['I']) for r in rr if r['r0']<8),"L:",max(abs(r['heun']['L']-r['eta0']['L']) for r in rr if r['r0']<8), "| at 12:",[ (r['heun']['I']-r['eta0']['I'], r['heun']['L']-r['eta0']['L']) for r in rr if r['r0']>8])
