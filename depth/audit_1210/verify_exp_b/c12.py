import json, numpy as np, math
P="/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
V=json.load(open(P+"c12_latent_fmnist_validity.json"))
def peak(r,v):
    r,v=np.asarray(r,float),np.asarray(v,float); j=int(v.argmax())
    if j==0 or j==len(v)-1: return float(r[j]),float(v[j])
    x=np.log(r[j-1:j+2]); c=np.polyfit(x,v[j-1:j+2],2)
    if c[0]>=0: return float(r[j]),float(v[j])
    xs=float(np.clip(-c[1]/(2*c[0]),x[0],x[2])); return math.exp(xs),float(np.polyval(c,xs))
for name,f in (("pixels","fmnist_cond_s2c2_n3000.json"),("pixels_v","fmnist_cond_s2c2_n3000v.json"),("plain","latent_fmnist_lam0_d16.json"),("sup","latent_fmnist_lam1_d16.json")):
    s=json.load(open(P+f)); w,wp=s["windows"],s["windows_pred"]
    print(f"\n== {name}: N {s['N_ref']} n {s['n']} recon {s.get('recon_mse')} head_acc {s.get('head_acc')}")
    print(f"  fine {w['fine']:.4f} class/fine {w['class']/w['fine']:.3f} | law const fine {w['fine']/wp['fine']:.3f} class {w['class']/wp['class']:.3f} group {w['group']/wp['group']:.3f}")
    for kp in (0.5,1.0):
        rr=[r for r in s["rows"] if r["kappa"]==kp and r["r0"]<s["r0s"][-1]]
        r0=[r["r0"] for r in rr]; I=[r["I"] for r in rr]; j=int(np.argmax(I)); b=s["best"][f"{kp:g}"]["measured"]
        pk,Ipk=peak(r0,I)
        print(f"  kappa {kp}: grid peak r0 {r0[j]:.4f} ({r0[j]/w['fine']:.3f} fw) I {I[j]:.4f} L {rr[j]['L']:.4f} mem {rr[j]['mem']:.4f} | parabola peak {pk/w['fine']:.3f} fw I {Ipk:.4f} | rL {b['r_L']} ({(b['r_L']/w['fine']) if b['r_L'] else None} fw) | best r0 {b['r0']:.4f} I {b['I']:.4f} L {b['L']:.4f}")
    print(f"  err I_event mean {s['err']['I_event']['mean']:.4f} max {s['err']['I_event']['max']:.4f}; L_event mean {s['err']['L_event']['mean']:.4f}")
for name,v in V.items():
    print("\n",name,"decoded_unseen",v["decoded_unseen"],"copies",v["decoded_copies"],"blends",v["code_blends"])
    for kp in (0.5,1.0):
        cc=[c for c in v["cells"] if c["kappa"]==kp]; j=int(np.argmax([c["I"] for c in cc]))
        print(f"   kappa {kp}: peak cell r0 {cc[j]['r0']} I {cc[j]['I']:.4f} itp_pass {cc[j]['itp_pass']:.3f} auc {cc[j]['itp_auc']:.3f} deep_pass {cc[j]['deep_pass']:.3f}; itp_pass range over cells {min(c['itp_pass'] for c in cc):.3f}..{max(c['itp_pass'] for c in cc):.3f}")
