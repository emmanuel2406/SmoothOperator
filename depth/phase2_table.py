"""PLAN.md Gate 2: does the best onset follow the window? One row per condition from the Phase 2 runs.

Reads out/fmnist_cond_*.json and out/hier_*.json (onset_lib.run_condition summaries) and prints, per condition and kappa:
windows measured and from the law, the best onset (grid optimum with L <= 0.1, the onset where L crosses 0.1, the onset
where I peaks), the same from the predictors, and ratios to the windows. Then log-log fits of onset against window
across conditions. Writes out/phase2_table.json.
"""
import glob, json, math, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

_rng = np.random.default_rng(1)
def c_of(Ncomp, q, M=3000):
    """window constant of one level of a symmetric tree: the source and Ncomp - 1 competitors at distance D = 1
    (correlation 1/2); returns r / D where the mean source share equals q"""
    G0 = _rng.standard_normal(M)[:, None]; GJ = _rng.standard_normal((M, Ncomp - 1))
    def mass(c):
        lw = -1 / (2 * c * c) - (G0 + GJ) / (c * math.sqrt(2)); mx = np.maximum(lw.max(1), 0)
        return float(np.mean(np.exp(-mx) / (np.exp(-mx) + np.exp(lw - mx[:, None]).sum(1))))
    lo, hi = 0.02, 20.0
    for _ in range(40):
        mid = math.sqrt(lo * hi); lo, hi = (mid, hi) if mass(mid) > q else (lo, mid)
    return math.sqrt(lo * hi)
SKIP = ("fmnist_cond_gate1", "fmnist_cond_s2c2_n3000v", "fmnist_cond_steps96")     # duplicates of other conditions (gate check, validity run)
files = sorted(f for f in glob.glob(os.path.join(HERE, "out", "fmnist_cond_*.json")) + glob.glob(os.path.join(HERE, "out", "hier_*.json"))
               if not os.path.basename(f).startswith(SKIP) and "phase2" not in f)
f2 = lambda v: "  -  " if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:5.2f}"
table = []
for fn in files:
    s = json.load(open(fn)); w, wp = s["windows"], s["windows_pred"]
    for kp, b in s["best"].items():
        m = b["measured"]
        row = dict(tag=s["tag"], kind="fmnist" if s["tag"].startswith("fmnist") else "hier", kappa=float(kp), N=s["N_ref"], k=len(s["classes"]),
                   h_fine=s["scales"]["h_fine"], w_fine=w["fine"], w_class=w["class"], w_group=w.get("group"),
                   law_fine=wp["fine"], law_class=wp["class"], law_group=wp.get("group"),
                   r_best=m["r0"], I_best=m["I"], r_L=m["r_L"], r_peak=m["r_peak"], I_peak=m["I_peak"],
                   r_best_relax=b["relaxed"]["r0"], r_L_relax=b["relaxed"]["r_L"], r_peak_relax=b["relaxed"]["r_peak"], I_best_relax=b["relaxed"]["I"],
                   r_best_snap=b["snapshot"]["r0"], r_L_snap=b["snapshot"]["r_L"],
                   r_best_event=b["events"]["r0"], r_L_event=b["events"]["r_L"], r_peak_event=b["events"]["r_peak"], I_best_event=b["events"]["I"],
                   I_peak_event=b["events"]["I_peak"], err_I_event=s["err"]["I_event"]["mean"], err_I_event_max=s["err"]["I_event"]["max"],
                   err_L_event=s["err"]["L_event"]["mean"], err_L_event_max=s["err"]["L_event"]["max"], agree_event=s.get("agree_event"),
                   r_L_group=b["group"]["r_L"] if "group" in b else None,
                   err_I_relax=s["err"]["I_relax"]["mean"], err_L_relax=s["err"]["L_relax"]["mean"], err_I_snap=s["err"]["I_snap"]["mean"],
                   per_class={c: dict(w_fine=w.get(f"fine_{c}"), r_best=b[f"class_{c}"]["r0"], r_L=b[f"class_{c}"]["r_L"], r_peak=b[f"class_{c}"]["r_peak"],
                                      I=b[f"class_{c}"]["I"]) for c in s["classes"]})
        for key in ("ratio", "spread", "d", "C", "M", "n_ref", "groups"):
            if key in s: row[key] = s[key]
        if "a_c" in s and s.get("spread", 1) == 1:      # symmetric tree: closed-form law r = sqrt(2) a_level c(N, q)
            kk = len(s["classes"]); G = s["G"]
            row["tree_fine"] = math.sqrt(2) * s["a_p"] * c_of(s["M"], 0.5, M=1500)
            row["tree_class"] = math.sqrt(2) * s["a_c"] * c_of(s["C"], (1 + 1 / kk) / 2)
            row["tree_group"] = math.sqrt(2) * s["a_g"] * c_of(G, (1 + 1 / G) / 2)
        table.append(row)
json.dump(table, open(os.path.join(HERE, "out", "phase2_table.json"), "w"), indent=1)

for kp in sorted({r["kappa"] for r in table}):
    print(f"\nkappa {kp:g}")
    print(f"{'condition':34s} {'N':>6s} | windows fine class group | law fine class group | best  I    L=eps peak  Ipk | exact pred best I L=eps peak | errI  errL | L=eps/class peak/fine best/fine | group L=eps /window")
    for r in table:
        if r["kappa"] != kp: continue
        rat = lambda a_, b_: "  -  " if a_ is None or b_ is None else f"{a_ / b_:5.2f}"
        print(f"{r['tag'][-34:]:34s} {r['N']:6d} | {f2(r['w_fine'])} {f2(r['w_class'])} {f2(r['w_group'])} | {f2(r['law_fine'])} {f2(r['law_class'])} {f2(r['law_group'])} | "
              f"{f2(r['r_best'])} {f2(r['I_best'])} {f2(r['r_L'])} {f2(r['r_peak'])} {f2(r['I_peak'])} | {f2(r['r_best_event'])} {f2(r['I_best_event'])} {f2(r['r_L_event'])} {f2(r['r_peak_event'])} | {r['err_I_event']:.3f} {r['err_L_event']:.3f} | "
              f"{rat(r['r_L'], r['w_class'])} {rat(r['r_peak'], r['w_fine'])} {rat(r['r_best'], r['w_fine'])} | {f2(r['r_L_group'])} {rat(r['r_L_group'], r['w_group'])}")


def fit(xs, ys, name):
    pts = [(x, y) for x, y in zip(xs, ys) if x and y]
    if len(pts) < 3: print(f"  {name}: {len(pts)} points, no fit"); return
    lx, ly = np.log([p[0] for p in pts]), np.log([p[1] for p in pts])
    slope, icpt = np.polyfit(lx, ly, 1); r = np.corrcoef(lx, ly)[0, 1]
    ratio = np.exp(ly - lx)
    print(f"  {name}: {len(pts)} conditions, log-log slope {slope:.2f}, correlation {r:.3f}, onset / window median {np.median(ratio):.2f} (range {ratio.min():.2f} to {ratio.max():.2f})")


for kind in ("fmnist", "hier"):
    for kp in sorted({r["kappa"] for r in table}):
        rr = [r for r in table if r["kappa"] == kp and r["kind"] == kind]
        if not rr: continue
        print(f"\nFits across {kind} conditions, kappa {kp:g}")
        fit([r["w_fine"] for r in rr], [r["r_best"] for r in rr], "best onset against fine window")
        fit([r["w_fine"] for r in rr], [r["r_peak"] for r in rr], "I peak against fine window")
        fit([r["w_class"] for r in rr], [r["r_best"] for r in rr], "best onset against class window")
        fit([r["w_class"] for r in rr], [r["r_L"] for r in rr], "L = eps onset against class window")
        fit([r["w_group"] for r in rr], [r["r_L_group"] for r in rr], "group L = eps onset against group window")
        fit([r["r_best_event"] for r in rr], [r["r_best"] for r in rr], "best onset against the exact predictor's best onset")
        fit([r["r_peak_event"] for r in rr], [r["r_peak"] for r in rr], "I peak against the exact predictor's I peak")
        fit([r["r_L_event"] for r in rr], [r["r_L"] for r in rr], "L = eps onset against the exact predictor's")
        fit([r["I_best_event"] for r in rr], [r["I_best"] for r in rr], "best I against the exact predictor's best I")
        fit([r["h_fine"] / r["kappa"] for r in rr], [r["r_peak"] for r in rr], "I peak against h_fine / kappa")
        fit([r["law_fine"] for r in rr], [r["w_fine"] for r in rr], "fine window against the law")
        fit([r["law_class"] for r in rr], [r["w_class"] for r in rr], "class window against the law")
        fit([r["law_group"] for r in rr], [r["w_group"] for r in rr], "group window against the law")
        pc = [(v["w_fine"], v["r_peak"], v["r_best"]) for r in rr for v in r["per_class"].values()]
        fit([p[0] for p in pc], [p[1] for p in pc], "per class: I peak against the class's own fine window")
        fit([p[0] for p in pc], [p[2] for p in pc], "per class: best onset against the class's own fine window")

tr = [r for r in table if "tree_fine" in r and r["kappa"] == min(x["kappa"] for x in table)]
if tr:
    print("\nSymmetric-tree law r = sqrt(2) a c(N, q) against measured windows (hierarchies)")
    for nm in ("fine", "class", "group"):
        fit([r[f"tree_{nm}"] for r in tr], [r[f"w_{nm}"] for r in tr], f"{nm} window against the tree law")
