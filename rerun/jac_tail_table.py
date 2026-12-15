"""Summarise out/jac_tail.json for Corollary 15.1: per net and onset the tail's median copy ratio, the formula's, the
switched run's at the nearest onset, and the share of tails past the onset error. Prints markdown tables and the fit
over the cells where most tails end past the onset error. Writes out/jac_tail_table.json."""
import json, os
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
J = json.load(open(os.path.join(OUT, "jac_tail.json")))
P2 = {x["tag"]: x for x in json.load(open(os.path.join(OUT, "phase2_table.json")))}
C = {100: "fmnist_cond_s2c2_n100", 300: "fmnist_cond_s2c2_n300", 1000: "fmnist_cond_s2c2_n1000", 3000: "fmnist_cond_s2c2_n3000", None: "fmnist_cond_s2c2_full"}
SW = {"gen100": "d3n100", "gen300": "d3n300", "gen1000": "d3n1000", "gen3k": "d3v", "gen": "d3", "reg": "d2x", "gen100wd03": "d3wd03", "gen100wd1": "d3wd1", "gen100wd3": "d3wd3", "gen100c32": "d3c32", "gen100c48": "d3c48", "gen100s1": "d3s1", "gen100s2": "d3s2"}
ORDER = ["gen100", "mem3000", "mem12000", "reg", "gen300", "gen1000", "gen3k", "gen", "gen100wd03", "gen100wd1", "gen100wd3", "gen100c32", "gen100c48", "gen100s1", "gen100s2"]


def switched(net, rw):
    if net not in SW or not os.path.exists(os.path.join(OUT, f"fmnist_net_switch_{SW[net]}.json")): return None
    d = json.load(open(os.path.join(OUT, f"fmnist_net_switch_{SW[net]}.json")))
    W = P2[C[J[net]["n"]]]["w_fine"]
    r = min(d["rows"], key=lambda r: abs(r["r0"] / W - rw))
    return dict(r0_w=r["r0"] / W, rho_med=r["rho_med"]) if abs(r["r0"] / W - rw) < 0.06 else None


nets = [n for n in ORDER if n in J]
res, good, bad = {}, [], []
for nm in nets:
    res[nm] = []
    for r in J[nm]["rows"]:
        sw = switched(nm, r["r0_w"])
        c = dict(r0_w=r["r0_w"], trJ=r["trJ_med"], rho=r["rho_med"], rho_pred=r["rhopred_med"], past=r["tail_ge_err"],
                 near=r["near"], near_pred=r["near_pred"], copies=r["copies"], D_over_pred=r["ratio_med"],
                 switched=sw["rho_med"] if sw else None, switched_r0_w=sw["r0_w"] if sw else None)
        res[nm].append(c)
        (good if c["past"] >= 0.5 else bad).append((nm, c))
f = lambda v, p=3: "" if v is None else f"{v:.{p}f}"
for rw_i in range(len(J[nets[0]]["rows"])):
    rw = J[nets[0]]["rows"][rw_i]["r0_w"]
    print(f"\nonset {rw} fine windows")
    print("| Net | " + " | ".join(nets) + " |")
    print("|---|" + "---|" * len(nets))
    for lab, key, p in [("tr J", "trJ", 0), ("Copy ratio, tail", "rho", 3), ("Copy ratio, formula", "rho_pred", 3),
                        ("Copy ratio, switched run", "switched", 3), ("Share past the onset error", "past", 2), ("Copies, tail", "copies", 2)]:
        print(f"| {lab} | " + " | ".join(f(res[n][rw_i][key], p) for n in nets) + " |")
dg = [abs(c["rho"] - c["rho_pred"]) for _, c in good]
print(f"\ncells with at least half past the onset error: {len(good)} of {len(good) + len(bad)}, max |d rho| {max(dg):.3f}")
for nm, c in bad:
    print(f"  fails: {nm} at {c['r0_w']} w_f: past {c['past']:.2f}, rho {c['rho']:.3f} formula {c['rho_pred']:.3f}")
ds = [abs(c["rho"] - c["switched"]) for v in res.values() for c in v if c["switched"] is not None and c["r0_w"] >= 0.1]
print(f"tail vs switched run, onsets from 0.15 w_f: max |d rho| {max(ds):.3f} over {len(ds)} cells")
json.dump(dict(nets=res, n_good=len(good), n_cells=len(good) + len(bad), max_drho_good=max(dg), max_drho_switched=max(ds)),
          open(os.path.join(OUT, "jac_tail_table.json"), "w"), indent=1)
