import json, math, glob, os, numpy as np
from collections import Counter, defaultdict
OUT = "/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
P = json.load(open(OUT + "phase2_table.json"))
head_tags = sorted({x["tag"] for x in P if x["kind"] == "fmnist" or x["tag"].startswith("hier_G2C")})
assert len(head_tags) == 27, len(head_tags)
EPS = 0.1
def best_idx(rows, Ik, Lk):
    ok = [i for i, r in enumerate(rows) if r[Lk] <= EPS]
    if not ok: return None
    return max(ok, key=lambda i: rows[i][Ik])   # first max, like python max()
def nearest(r0, v):
    return int(np.argmin(np.abs(np.log(np.array(r0) / v))))
res = defaultdict(list); detail = []
for tag in head_tags:
    s = json.load(open(OUT + tag + ".json"))
    fam = "fmnist" if tag.startswith("fmnist") else "hier"
    grid = s["r0s"][:-1]; step = (grid[-1] / grid[0]) ** (1 / (len(grid) - 1))
    for kp in s["kappas"]:
        rows = [r for r in s["rows"] if r["kappa"] == kp and r["r0"] < s["r0s"][-1]]
        assert len(rows) == len(grid)
        r0 = [r["r0"] for r in rows]; I = np.array([r["I"] for r in rows]); L = np.array([r["L"] for r in rows])
        jm = best_idx(rows, "I", "L"); je = best_idx(rows, "I_event", "L_event")
        assert abs(r0[jm] - s["best"][f"{kp:g}"]["measured"]["r0"]) < 1e-9 and abs(r0[je] - s["best"][f"{kp:g}"]["events"]["r0"]) < 1e-9
        feas = np.where(L <= EPS)[0]; jpk = int(I.argmax())
        binding = jm != jpk         # damage limit cuts before the unconstrained peak
        last_feas = jm == feas.max()
        # flatness: neighbours (feasible) of jm
        nb = [j for j in (jm - 1, jm + 1) if 0 <= j < len(rows) and L[j] <= EPS]
        gap = I[jm] - max(I[j] for j in nb) if nb else float("nan")
        gap_any = I[jm] - max(I[j] for j in (jm - 1, jm + 1) if 0 <= j < len(rows))
        n_within = int(np.sum((L <= EPS) & (I >= I[jm] - 0.02)))
        n = s["n"]; se = math.sqrt(I[jm] * (1 - I[jm]) / n)
        cand = dict(
            events=je,
            snapshot=best_idx(rows, "I_snap", "L_snap"), relaxed=best_idx(rows, "I_relax", "L_relax"),
            events_forward=best_idx(rows, "I_event_fwd", "L_event_fwd"), forward=best_idx(rows, "I_fwd", "L_fwd"),
            near_wfine=nearest(r0, s["windows"]["fine"]), near_lawfine=nearest(r0, s["windows_pred"]["fine"]),
            below_wfine=max(j for j in range(len(r0)) if r0[j] <= s["windows"]["fine"]),
            below_lawfine=max(j for j in range(len(r0)) if r0[j] <= s["windows_pred"]["fine"]),
            near_hfine_over_2=nearest(r0, s["scales"]["h_fine"] / 2), near_hfine_over_k=nearest(r0, s["scales"]["h_fine"] / max(kp, 1e-9) / 2),
            median_grid=len(r0) // 2,
        )
        detail.append(dict(tag=tag, fam=fam, kp=kp, step=step, jm=jm, je=je, jpk=jpk, binding=binding, last_feas=last_feas, gap=gap, gap_any=gap_any, n_within=n_within, se=se,
                           I=I[jm], L=L[jm], cand=cand, grid_r0=list(r0), Icurve=I.tolist(), Lcurve=L.tolist(), w_fine=s["windows"]["fine"], law_fine=s["windows_pred"]["fine"], r_best=r0[jm], nfeas=len(feas), ngrid=len(r0),
                           Lstep=(L[jm + 1] if jm + 1 < len(r0) else float("nan")), Le=rows[jm]["L_event"], Le_next=(rows[jm + 1]["L_event"] if jm + 1 < len(r0) else float("nan"))))
print("grid: n points", Counter(d["ngrid"] for d in detail), "step ratio per family:",
      {f: (round(min(d["step"] for d in detail if d["fam"] == f), 3), round(max(d["step"] for d in detail if d["fam"] == f), 3)) for f in ("hier", "fmnist")})
print("\nper run: tag kappa | jm (grid index of measured best) je | jpeak | L-binding | gap to best feasible neighbour | n feasible within 0.02 | binom SE | L at jm, L at jm+1")
for d in detail:
    print(f"{d['tag'][-26:]:26s} k{d['kp']:<4g} jm {d['jm']:2d} je {d['je']:2d} jpk {d['jpk']:2d} bind {int(d['binding'])} gapN {d['gap']:+.3f} within0.02 {d['n_within']} se {d['se']:.3f} L {d['L']:.3f}->{d['Lstep']:.3f}  Lev {d['Le']:.3f}->{d['Le_next']:.3f}  r_best/w_fine {d['r_best']/d['w_fine']:.2f}  cand " +
          " ".join(f"{k}:{v}" for k, v in d["cand"].items() if k in ("near_wfine", "near_lawfine", "below_lawfine", "snapshot", "events_forward")))
print("\n== hit rates (same grid point as measured best), out of 54 and by family x kappa")
names = list(detail[0]["cand"].keys())
for nm in names:
    hit = [d["cand"][nm] == d["jm"] for d in detail]; within1 = [d["cand"][nm] is not None and abs(d["cand"][nm] - d["jm"]) <= 1 for d in detail]
    by = {(f, kp): f"{sum(h for h, d in zip(hit, detail) if d['fam'] == f and d['kp'] == kp)}/{sum(1 for d in detail if d['fam'] == f and d['kp'] == kp)}" for f in ("hier", "fmnist") for kp in (0.5, 1.0)}
    print(f"  {nm:18s} exact {sum(hit):2d}/54  within one step {sum(within1):2d}/54   {by}")

print("\n== calibrated trivial rule: grid point nearest (in log) to c * law_fine, c fitted to maximise hits")
def hits(dd, c): return sum(d["grid_r0"][nearest(d["grid_r0"], c * d["law_fine"])] == d["r_best"] for d in dd)
cs = np.geomspace(0.3, 2.5, 600)
tot_g = 0; tot_f = 0
for kp in (0.5, 1.0):
    dd = [d for d in detail if d["kp"] == kp]; hs = [hits(dd, c) for c in cs]; j = int(np.argmax(hs)); tot_g += hs[j]
    print(f"  kappa {kp}: one c for both families: best c {cs[j]:.2f} hits {hs[j]}/{len(dd)}")
    for f in ("hier", "fmnist"):
        dd = [d for d in detail if d["kp"] == kp and d["fam"] == f]; hs = [hits(dd, c) for c in cs]; j = int(np.argmax(hs)); tot_f += hs[j]
        print(f"     {f}: best c {cs[j]:.2f} hits {hs[j]}/{len(dd)}")
        # leave-one-out
        loo = 0
        for i, d in enumerate(dd):
            rest = dd[:i] + dd[i + 1:]; hh = [hits(rest, c) for c in cs]; cj = cs[int(np.argmax(hh))]; loo += hits([d], cj)
        print(f"        leave-one-out hits {loo}/{len(dd)}")
print(f"  total: one c per kappa {tot_g}/54; one c per family x kappa {tot_f}/54")
print("\n== most common grid index of measured best, per family x kappa (rule: always pick that index)")
tot = 0
for f in ("hier", "fmnist"):
    for kp in (0.5, 1.0):
        c = Counter(d["jm"] for d in detail if d["fam"] == f and d["kp"] == kp); tot += c.most_common(1)[0][1]
        print(f"  {f} k{kp}: index counts {dict(sorted(c.items()))}")
print(f"  constant-index rule total {tot}/54")
print("\n== flatness and binding")
for f in ("hier", "fmnist"):
    for kp in (0.5, 1.0):
        dd = [d for d in detail if d["fam"] == f and d["kp"] == kp]
        print(f"  {f} k{kp}: L-limit binding (best != unconstrained peak) {sum(d['binding'] for d in dd)}/{len(dd)}; best is last feasible point {sum(d['last_feas'] for d in dd)}/{len(dd)}; "
              f"median gap to best feasible neighbour {np.nanmedian([d['gap'] for d in dd]):.3f} (min {np.nanmin([d['gap'] for d in dd]):.3f}); gap<0.02 in {sum(d['gap'] < 0.02 for d in dd)}; gap<0.04 in {sum(d['gap'] < 0.04 for d in dd)}; "
              f"median binom SE {np.median([d['se'] for d in dd]):.3f}; mean #feasible pts within 0.02 of best {np.mean([d['n_within'] for d in dd]):.2f}; feasible pts {np.mean([d['nfeas'] for d in dd]):.1f}/{dd[0]['ngrid']}")
print("\n== misses: step size")
for d in detail:
    if d["je"] != d["jm"]: print("  ", d["tag"], d["kp"], "jm", d["jm"], "je", d["je"], "grid step ratio", round(d["step"], 3), "I meas at jm/je", d["Icurve"][d["jm"]], d["Icurve"][d["je"]])
import pickle; pickle.dump(detail, open("detail.pkl", "wb"))
