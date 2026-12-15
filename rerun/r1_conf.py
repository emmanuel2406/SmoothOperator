"""R1 in PLAN_next.md, Q6 in QUEUE_next.md: rescore the saved FashionMNIST outputs under other damage rules.

Reads out/fmnist_cond_<tag>.json and out/fmnist_cond_<tag>_outputs.npz (runs with --save_out, which store each output's
class and confidence and the exact-finish reference). Runs no sampler.
  rules        damage = pred != ref_pred, or (conf < c and ref_conf >= c), for c in none, 0.5, 0.7, 0.8, 0.9
  classifiers  the cached one (seed 0) and two more trained by fmnist_cond.py's loop under seeds 1 and 2 (cached too)
Per set, classifier, kappa and rule: the peak onset of I, L at the peak, the onset where L first reaches 0.1, whether the
limit comes first, and the best onset under the limit. Also the share of real test images below each c, the I lost by
the onset 0.77 half-gaps against the peak, and the forward-noise events predictor's peak. Writes out/r1_conf.json.
Usage: r1_conf.py [TAG ...]   (default: the 11 dense-band sets)
"""
import json, math, os, sys
import numpy as np, torch, torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
import onset_lib  # noqa: F401  (puts the team's fmnist code on the path)
import data as fm
from classifier import SmallCNN

TAGS = sys.argv[1:] or ["s2c2_full_d17", "tops3_d17", "boots_tops_d17", "knit_shoes_d17", "tops_legs_d17", "bag_dress_d17",
                        "shoes3_d17", "s2c2_n100_d17", "s2c2_n300_d17", "s2c2_n1000_d17", "s2c2_n3000_d17"]
RULES = [None, 0.5, 0.7, 0.8, 0.9]
SEEDS = [0, 1, 2]
EPS, MEM_TOL, H_RULE = 0.1, 0.025, 0.77
torch.set_num_threads(2)


def clf_for(names, class_idx, seed):
    stem = "-".join(n.lower().replace("/", "").replace(" ", "_") for n in names)
    path = os.path.join(HERE, "out", (os.environ.get("CLF_PREFIX", "fmnist_clf_") if seed == 0 else f"fmnist_clf_s{seed}_") + stem + ".pt")
    clf = SmallCNN(len(names))
    if os.path.exists(path):
        clf.load_state_dict(torch.load(path, map_location="cpu")["state"]); return clf.eval()
    assert seed != 0, f"missing base classifier {path}"
    torch.manual_seed(seed)                                    # fmnist_cond.py's loop, other seed
    xtr, ytr = fm.load_subset(class_idx, "train")
    perm = torch.randperm(len(xtr)); ho, tr = perm[:len(xtr) // 10], perm[len(xtr) // 10:]
    xa, ya = xtr[tr], ytr[tr]
    opt = torch.optim.Adam(clf.parameters(), 2e-3)
    steps = 3 * ((len(xa) + 255) // 256); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for ep in range(3):
        clf.train(); pm = torch.randperm(len(xa))
        for i in range(0, len(xa), 256):
            j = pm[i:i + 256]; loss = F.cross_entropy(clf(xa[j]), ya[j])
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
    clf.eval()
    with torch.no_grad():
        acc = float((torch.cat([clf(xtr[ho][i:i + 1000]).argmax(1) for i in range(0, len(ho), 1000)]) == ytr[ho]).float().mean())
    torch.save({"state": clf.state_dict(), "acc": acc}, path)
    print(f"  trained classifier seed {seed}: held-out accuracy {acc:.4f}", flush=True)
    return clf


@torch.no_grad()
def classify(clf, x):
    prob = torch.softmax(torch.cat([clf(x[i:i + 1000].clamp(-1, 1)) for i in range(0, len(x), 1000)]), 1)
    return prob.max(1)


def peak(x, I):
    """K1's estimate: parabola in log onset through the 5 points round the top. x in fine windows, sorted."""
    j = int(np.argmax(I)); lo, hi = max(j - 2, 0), min(j + 3, len(x))
    c = np.polyfit(np.log(x[lo:hi]), I[lo:hi], 2)
    return (float(np.exp(-c[1] / (2 * c[0]))) if c[0] < 0 else float(x[j])), j


def first_cross(x, L, level=EPS):
    for a in range(len(x) - 1):
        if L[a] < level <= L[a + 1]:
            return float(np.exp(np.log(x[a]) + (level - L[a]) / (L[a + 1] - L[a]) * (np.log(x[a + 1]) - np.log(x[a]))))
    return float(x[0]) if L[0] >= level else None


def interp_log(x, y, x0):
    return float(np.interp(np.log(x0), np.log(x), y))


out = {}
for tag in TAGS:
    jp = os.path.join(HERE, "out", f"fmnist_cond_{tag}.json"); zp = jp.replace(".json", "_outputs.npz")
    if not (os.path.exists(jp) and os.path.exists(zp)):
        print(f"[{tag}] missing outputs, skipped", flush=True); continue
    d = json.load(open(jp)); z = np.load(zp)
    if not any(f.startswith("ref_") for f in z.files):
        print(f"[{tag}] saved before references were stored, skipped", flush=True); continue
    names = d["classes"]; _, class_idx = fm.parse_classes(",".join(names))
    wf, wc, h = d["windows"]["fine"], d["windows"]["class"], d["scales"]["h_fine"]
    xt, _ = fm.load_subset(class_idx, "test"); shape = tuple(xt.shape[1:])
    res = dict(classes=names, fine=wf, class_window=wc, h=h, real_below={}, sets={})
    print(f"[{tag}] {names}  fine {wf:.3f}  class {wc:.3f}  h {h:.3f}", flush=True)
    for s in SEEDS:
        clf = clf_for(names, class_idx, s)
        cr, _ = classify(clf, xt)
        res["real_below"][str(s)] = {str(c): float((cr < c).float().mean()) for c in RULES if c is not None}
        refs = {}
        for kp in d["kappas"]:
            rows = sorted([r for r in d["rows"] if r["kappa"] == kp], key=lambda r: r["r0"])
            r0 = np.array([r["r0"] for r in rows]); x = r0 / wf
            curves = {str(c): ([], []) for c in RULES}
            for r in rows:
                key = f"k{kp:g}_r{r['r0']:.3f}"; rk = f"ref_r{r['r0']:.3f}"
                rho = torch.as_tensor(z[key + "_rho"])
                if s == 0:
                    conf, pred = torch.as_tensor(z[key + "_conf"]), torch.as_tensor(z[key + "_pred"]).long()
                    rconf, rpred = torch.as_tensor(z[rk + "_conf"]), torch.as_tensor(z[rk + "_pred"]).long()
                else:
                    conf, pred = classify(clf, torch.as_tensor(z[key]).float().reshape(-1, *shape))
                    if rk not in refs: refs[rk] = classify(clf, torch.as_tensor(z[rk]).float().reshape(-1, *shape))
                    rconf, rpred = refs[rk]
                for c in RULES:
                    deg = pred != rpred
                    if c is not None: deg = deg | ((conf < c) & (rconf >= c))
                    itp = ~deg & ~(rho < MEM_TOL)
                    curves[str(c)][0].append(float(itp.float().mean())); curves[str(c)][1].append(float(deg.float().mean()))
            for c, (I, L) in curves.items():
                I, L = np.array(I), np.array(L)
                below = x < 3                                  # C24: the 24-step tail above 3 fine windows is solver error
                pk, j = peak(x[below], I[below]); rL = first_cross(x, L)
                ok = L <= EPS; jb = int(np.argmax(np.where(ok, I, -1))) if ok.any() else None
                cell = dict(peak_fw=pk, peak_h=pk * wf / h, I_peak=float(I[below][j]), L_peak=float(L[below][j]),
                            L_hits_fw=rL, binds_first=bool(rL is not None and rL < pk),
                            best_fw=float(x[jb]) if jb is not None else None, I_best=float(I[jb]) if jb is not None else None,
                            I_rule=interp_log(x, I, H_RULE * h / wf), I_curve=I.round(4).tolist(), L_curve=L.round(4).tolist(), x=x.round(4).tolist())
                if s == 0 and c == "0.8":                      # the stored rule: check the rescoring reproduces the run's own L
                    cell["L_stored_maxdiff"] = float(np.max(np.abs(L - np.array([r["L"] for r in rows]))))
                    ie = np.array([r.get("I_event_fwd", np.nan) for r in rows])
                    if np.isfinite(ie[below]).sum() >= 3: cell["event_fwd_peak_fw"] = peak(x[below], np.nan_to_num(ie[below], nan=-1))[0]
                res["sets"][f"clf{s}_k{kp:g}_c{c}"] = cell
    out[tag] = res
    for kp in d["kappas"]:
        for c in RULES:
            v = [res["sets"].get(f"clf{s}_k{kp:g}_c{c}") for s in SEEDS]
            print(f"  k{kp:g} c {str(c):<4}  peak h " + " ".join(f"{u['peak_h']:.2f}" for u in v) +
                  "  L@peak " + " ".join(f"{u['L_peak']:.3f}" for u in v) +
                  "  L=0.1 at fw " + " ".join(f"{u['L_hits_fw']:.2f}" if u["L_hits_fw"] else "none" for u in v) +
                  "  binds first " + "".join("Y" if u["binds_first"] else "n" for u in v), flush=True)
    b = res["sets"]["clf0_k0.5_c0.8"]
    print(f"  stored-rule check: max |L - stored L| {b['L_stored_maxdiff']:.4f}   I at 0.77 h {b['I_rule']:.3f} vs peak {b['I_peak']:.3f}"
          f"   events-forward peak {b.get('event_fwd_peak_fw', float('nan')):.2f} fw vs {b['peak_fw']:.2f}", flush=True)
    print(f"  real test images below c: " + "  ".join(f"clf{s} " + " ".join(f"{c}:{v:.3f}" for c, v in res['real_below'][str(s)].items()) for s in SEEDS), flush=True)
    json.dump(out, open(os.path.join(HERE, "out", "r1_conf.json"), "w"))
print("DONE", flush=True)
