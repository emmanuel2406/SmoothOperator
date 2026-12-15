import json, os, collections, numpy as np
H = os.path.dirname(os.path.abspath(__file__))
g = collections.defaultdict(list)
for l in open(os.path.join(H, "ta_tb_hier.jsonl")):
    r = json.loads(l); g[(r["L"], r["M"], r["ratio"])].append(r)
rng = lambda v, f="{:.2f}": (f.format(min(v)) + " to " + f.format(max(v))) if len(v) > 1 else f.format(v[0])
print("L M R seeds | class/fine | k0.5: peak h | peak fw | I | L | flip | low | cross_on | L/cross_on || k1: peak h | peak fw | I | L | k1/k0.5")
for key in sorted(g):
    rs = g[key]; p = [r["peak"]["0.5"] for r in rs]; q = [r["peak"]["1"] for r in rs]
    c = np.mean([x["cross_onset"] for x in p]); Lm = np.mean([x["L"] for x in p])
    print(key, len(rs), "|", rng([r["cls"] / r["fine"] for r in rs]), "|", rng([x["half_gaps"] for x in p]), "|", rng([x["fine_windows"] for x in p]), "|",
          rng([x["I"] for x in p]), "|", rng([x["L"] for x in p], "{:.3f}"), "|", f"{np.mean([x['L_flip'] for x in p]):.3f}", "|", f"{np.mean([x['L_low'] for x in p]):.3f}", "|",
          rng([x["cross_onset"] for x in p], "{:.3f}"), "|", f"{Lm / c:.2f}" if c > 0.004 else "-", "||", rng([x["half_gaps"] for x in q]), "|", rng([x["fine_windows"] for x in q]), "|",
          rng([x["I"] for x in q]), "|", rng([x["L"] for x in q], "{:.3f}"), "|", f"{np.mean([x['half_gaps'] for x in q]) / np.mean([x['half_gaps'] for x in p]):.2f}")
if os.path.exists(os.path.join(H, "ta_fmnist.jsonl")):
    print("FMNIST tag | fw/h | k0.5 peak h | fw | I | L | cross_on | L=0.1 fw || k1 peak h | fw")
    for l in open(os.path.join(H, "ta_fmnist.jsonl")):
        r = json.loads(l); p, q = r["peak"]["0.5"], r["peak"]["1"]
        print(r["tag"], f"| {r['fine'] / r['h']:.3f} | {p['half_gaps']:.2f} | {p['fine_windows']:.2f} | {p['I']:.2f} | {p['L']:.3f} | {p['cross_onset']:.2f} | {p['r_L_fw']} || {q['half_gaps']:.2f} | {q['fine_windows']:.2f}")
