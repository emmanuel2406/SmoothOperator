import json, math, os, numpy as np
R=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); OUT=os.path.join(R,"out")
def onset(s, ge, gn, fac=2.0):
    lr = np.log(np.maximum(ge, 1e-9) / np.maximum(gn, 1e-9))
    for i in range(len(s) - 2, -1, -1):
        if abs(lr[i]) > math.log(fac) >= abs(lr[i + 1]):
            f = (math.log(fac) - abs(lr[i + 1])) / (abs(lr[i]) - abs(lr[i + 1]))
            return math.exp(math.log(s[i + 1]) + f * (math.log(s[i]) - math.log(s[i + 1])))
    return None if abs(lr[0]) > math.log(fac) else float(s[0])
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
ctag = {100: "fmnist_cond_s2c2_n100", 300: "fmnist_cond_s2c2_n300", 1000: "fmnist_cond_s2c2_n1000", 3000: "fmnist_cond_s2c2_n3000", 6000: "fmnist_cond_s2c2_full"}
for n in ctag: print(n, 'w_fine', P2[ctag[n]]['w_fine'], 'h_fine', P2[ctag[n]]['h_fine'], 'w/h', P2[ctag[n]]['w_fine']/P2[ctag[n]]['h_fine'])
probe = {r["net"]: r for r in json.load(open(os.path.join(OUT, "theory_ext2_check.json")))["probe"]}
real = {b['n']: b['rows'] for b in json.load(open(os.path.join(OUT,'prop12_real.json')))}
nets = [(100,"size100","gen100"),(100,"size100","reg"),(100,"size100","mem"),(300,"size300","gen300"),(1000,"size1000","gen1000"),(3000,"size3000","gen3k"),(6000,"full","gen")]
nets += [(100,f"ladder{st}",f"mem{st}") for st in range(3000,13000,1000)]
nets += [(100,"wd100","gen100wd03"),(100,"wd100","gen100wd1"),(100,"wd100","gen100wd3"),(100,"ch100","gen100c32"),(100,"ch100","gen100c48")]
modelK = {100:"gen100",300:"gen300",1000:"gen1000",3000:"gen3k",6000:"gen"}
res=[]
for n,tag,net in nets:
    G=json.load(open(os.path.join(OUT,f"fmnist_net_gain_{tag}.json")))["gain_orth"]
    if net not in G: print('missing',net,tag, list(G.keys())); continue
    W=P2[ctag[n]]["w_fine"]
    s=np.array([x["sigma"] for x in G["exact"]])/W
    ge=np.array([x["g_med"] for x in G["exact"]]); gn=np.array([x["g_med"] for x in G[net]])
    gm=np.array(probe[modelK[n]]["model"])
    gv=np.array([r['gain_med'] for r in real[n]]); gb=np.array([r['bound_med'] for r in real[n]])
    om=onset(s,ge,gn); omod=onset(s,gm,gn); ov=onset(s,gv,gn); ob=onset(s,gb,gn)
    # ratio exact/net at the level in 0.8-0.9
    i=[j for j,x in enumerate(s) if 0.79<=x<=0.91]
    rat=[ge[j]/gn[j] for j in i]
    # max ratio above onset
    above=[max(ge[j]/gn[j], gn[j]/ge[j]) for j in range(len(s)) if s[j]>om]
    res.append((n,net,om,omod,ov,ob,rat,max(above),gn.min(),gn.max(),gn[0], float(np.interp(math.log(1.12),np.log(s),gn))))
    print(f"{n:5d} {net:11s} onset meas {om:.3f} model {omod:.3f} diff {om-omod:+.3f} | postvar {ov:.3f} | pair-term {ob if ob is None else round(ob,3)} | ratio@0.8-0.9 {[round(x,2) for x in rat]} | max ratio above onset {max(above):.2f} | gn range {gn.min():.3f}-{gn.max():.3f}")
print('measured range', min(r[2] for r in res), max(r[2] for r in res))
print('100: measured range', min(r[2] for r in res if r[0]==100), max(r[2] for r in res if r[0]==100))
print('100: diff range', min(r[2]-r[3] for r in res if r[0]==100), max(r[2]-r[3] for r in res if r[0]==100))
print('>100: diff range', min(r[2]-r[3] for r in res if r[0]>100), max(r[2]-r[3] for r in res if r[0]>100))
print('model range all', min(r[3] for r in res), max(r[3] for r in res))
pb=[r[5] for r in res if r[5] is not None]; print('pair-term onsets', len(pb), min(pb), max(pb), [r[1] for r in res if r[5] is None])
print('min ratio at 0.8-0.9', min(min(r[6]) for r in res))
print('max ratio above onset', max(r[7] for r in res))
print('gn overall', min(r[8] for r in res), max(r[9] for r in res))
print('mem ckpt g_low', [(r[1], round(r[10],3), round(r[11],3)) for r in res if r[1].startswith('mem')])
