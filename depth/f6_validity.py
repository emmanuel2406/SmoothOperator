"""PLAN.md F6 summary. Realism of the U-Net and Gaussian tails across data size, from fmnist_validity.py outputs
(same blend detector and held-out yardstick as C9). Per run and onset: share of interpolants the detector calls
real, share of all outputs that are interpolants and pass, high-frequency energy and distance to the nearest
yardstick image (real-to-real = 1). Writes out/f6_validity.json."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
RUNS = [("d2x", 100, "fmnist_cond_s2c2_n100"), ("w_n100", 100, "fmnist_cond_s2c2_n100"), ("d3n100", 100, "fmnist_cond_s2c2_n100"),
        ("d3n300", 300, "fmnist_cond_s2c2_n300"), ("d3n1000", 1000, "fmnist_cond_s2c2_n1000"), ("d3v", 3000, "fmnist_cond_s2c2_n3000"),
        ("w_n3000", 3000, "fmnist_cond_s2c2_n3000"), ("d3", 6000, "fmnist_cond_s2c2_full")]
res = {}
for tag, n, ct in RUNS:
    f = os.path.join(OUT, f"fmnist_validity_{tag}.json")
    if not os.path.exists(f): continue
    d = json.load(open(f)); W = P2[ct]["w_fine"]; rows = []
    for c in d["cells"]:
        it = c["itp"]; a = c["all"]
        rows.append(dict(r0_w=c["r0"] / W if c["r0"] < 79 else None, I=c["I"], pass_itp=it.get("called_real"), pass_all=c["I"] * it["called_real"] if it.get("n") else 0.0,
                         hf=it.get("hf"), nn_dist=it.get("nn_dist"), auc=it.get("auc")))
    res[tag] = dict(n=n, real=d["real_H2"]["called_real"], rows=rows)
    print(f"{tag:8s} n {n:5d} real pass {d['real_H2']['called_real']:.2f}")
    for r in rows[:6] + rows[-1:]:
        print(f"   {('%.3f' % r['r0_w']) if r['r0_w'] is not None else 'throughout':>10s} w_f | I {r['I']:.3f} itp pass {r['pass_itp'] or 0:.2f} itp&pass {r['pass_all']:.2f}"
              f" hf {r['hf'] or 0:.2f} nn {r['nn_dist'] or 0:.2f}")
json.dump(res, open(os.path.join(OUT, "f6_validity.json"), "w"), indent=1)
