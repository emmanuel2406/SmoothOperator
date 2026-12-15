import json, os, sys
OUT = "/Users/davinyin1/Downloads/CS 2243/project/depth/out"
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
WF = {"d2": "n100", "d2x": "n100", "d3": "full", "d3v": "n3000", "d3n100": "n100", "d3n300": "n300", "d3n1000": "n1000", "w_n100": "n100", "w_n3000": "n3000"}
for tag in sys.argv[1:]:
    d = json.load(open(os.path.join(OUT, f"fmnist_validity_{tag}.json"))); W = P2["fmnist_cond_s2c2_" + WF[tag]]["w_fine"]
    print(f"== {tag} w_fine {W:.3f} real_H2 {d['real_H2']}")
    print("   reference_copies", d["reference_copies"])
    print("   r0/w   I    n_all n_itp | itp: pass  auc   hf   nn_dist conf | I*pass | all: pass hf nn")
    for c in d["cells"]:
        it = c["itp"]; a = c["all"]
        print(f"   {c['r0']/W:6.3f} {c['I']:.3f} {a['n']:4d} {it['n']:4d} | {it.get('called_real', float('nan')):.3f} {it.get('auc', float('nan')):.3f} {it.get('hf', float('nan')):.3f} {it.get('nn_dist', float('nan')):.3f} {it.get('conf', float('nan')):.3f} | {c['I']*it.get('called_real', 0):.3f} | {a['called_real']:.3f} {a['hf']:.3f} {a['nn_dist']:.3f}")
