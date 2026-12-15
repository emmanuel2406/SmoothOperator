import json, math, os, re, numpy as np
from scipy.stats import spearmanr
OUT = "/Users/davinyin1/Downloads/CS 2243/project/depth/out"
d = json.load(open(os.path.join(OUT, "d5_ladder.json")))
print("w_fine", d["w_fine"])
loss = {int(a): float(b) for a, b in re.findall(r"step (\d+)/\d+ loss ([\d.]+)", open(os.path.join(OUT, "fmnist_net_train_mem.log")).read())}
for r in d["rows"]:
    print(f"step {r['step']:6d} loss {loss[r['step']]:.4f} copies {r['share']} near {r['share_third']:.4f} rho_med {r['rho_med']:.4f} onset {r['onset_w']:.4f} cross1 {r['cross1_w']:.4f} g_low {r['g_low']:.4f} gamma {r['gamma']:+.4f} above1_low {r['above1_low']:.3f} cross1_exact {r['cross1_exact_w']:.4f}")
print("mem_check_mem.jsonl:"); print(open(os.path.join(OUT, "mem_check_mem.jsonl")).read())
for f in ("mem_check_mem3000.jsonl", "mem_check_mem4000.jsonl", "mem_check.log"):
    print(f, ":", open(os.path.join(OUT, f)).read().strip()[:1600])
# D5 size
s = json.load(open(os.path.join(OUT, "d5_size.json")))
for r in s: print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
x = np.log([r["w_fine"] for r in s]); y = np.log([r["onset"] for r in s])
print("slope all 5", np.polyfit(x, y, 1)[0], "corr", np.corrcoef(x, y)[0, 1])
print("slope from 300 (4 pts)", np.polyfit(x[1:], y[1:], 1)[0], "corr", np.corrcoef(x[1:], y[1:])[0, 1])
# spearman over 10 ladder + 5 sizes
G = [r["gamma"] for r in d["rows"]] + [r["gamma"] for r in s]
RM = [r["rho_med"] for r in d["rows"]] + [r["rho_med"] for r in s]
NR = [r["share_third"] for r in d["rows"]] + [r["near"] for r in s]
print("15 nets: spearman gamma vs rho_med", spearmanr(G, RM)[0], "gamma vs near", spearmanr(G, NR)[0])
wd = json.load(open(os.path.join(OUT, "d5_wd.json"))); f7 = json.load(open(os.path.join(OUT, "f7_width.json")))
for r in wd: print("wd", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
for r in f7: print("f7", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})
G18 = G + [r["gamma"] for r in wd[1:]]; RM18 = RM + [r["rho_med"] for r in wd[1:]]; NR18 = NR + [r["near"] for r in wd[1:]]
print("18 nets: spearman", spearmanr(G18, RM18)[0], spearmanr(G18, NR18)[0])
G20 = G18 + [r["gamma"] for r in f7[:2]]; RM20 = RM18 + [r["rho_med"] for r in f7[:2]]; NR20 = NR18 + [r["near"] for r in f7[:2]]
print("20 nets: spearman", spearmanr(G20, RM20)[0], spearmanr(G20, NR20)[0])
# only the nets with 512-sample copy checks (5 sizes + 3 wd + 2 widths = 10)
G10 = G[10:] + [r["gamma"] for r in wd[1:]] + [r["gamma"] for r in f7[:2]]; RM10 = RM[10:] + [r["rho_med"] for r in wd[1:]] + [r["rho_med"] for r in f7[:2]]; NR10 = NR[10:] + [r["near"] for r in wd[1:]] + [r["near"] for r in f7[:2]]
print("10 non-ladder nets: spearman", spearmanr(G10, RM10)[0], spearmanr(G10, NR10)[0])
print("ladder only (10 checkpoints of ONE run): spearman", spearmanr(G[:10], RM[:10])[0], spearmanr(G[:10], NR[:10])[0])
print("min gamma with near>0:", sorted(zip(G20, NR20))[:9])
for nm in ("gen", "gen100", "gen300", "gen1000", "gen3k", "gen100wd03", "gen100wd1", "gen100wd3", "gen100c32", "gen100c48", "reg", "mem_final"):
    print(nm, open(os.path.join(OUT, f"mem_check_{nm}.jsonl")).read().strip())
for nm in ("gen100", "gen300", "gen1000", "gen100wd03", "gen100wd1", "gen100wd3", "gen100c32", "gen100c48", "gen100s1", "gen100s2"):
    t = open(os.path.join(OUT, f"fmnist_net_train_{nm}.log")).read().strip().split("\n"); print(nm, "|", t[0][:110], "|", t[-2][:70] if t[-1].startswith("DONE") else t[-1][:70])
