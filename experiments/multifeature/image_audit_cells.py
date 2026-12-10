"""Post hoc audit of the two image runs (REFRAME_3_alignment.md, Section 10, "Audit of the two image runs"). Reads saved files only; runs no sampler.
All three parts, into out/image_audit.txt:
  for p in cells lists margins; do uv run --no-project --with torch --with numpy --with scipy python experiments/multifeature/image_audit_$p.py; done > experiments/multifeature/out/image_audit.txt

Part 1. Audit of the two image runs from the saved per-sample files. numpy only."""
import json, os, sys
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
SIZES = (100, 1000, 3000)


def iso(x, y):
    o = np.argsort(x, kind="stable"); v, w, bl = [], [], []
    for i in o:
        v.append(float(y[i])); w.append(1.0); bl.append([i])
        while len(v) > 1 and v[-2] > v[-1]:
            tw = w[-2] + w[-1]; v[-2] = (v[-2] * w[-2] + v[-1] * w[-1]) / tw; w[-2] = tw; bl[-2] += bl[-1]
            v.pop(); w.pop(); bl.pop()
    f = np.empty(len(y))
    for val, b in zip(v, bl):
        f[b] = val
    return f


def load(prefix):
    runs = json.load(open(f"{OUT}/{prefix}runs.json"))
    cells = []
    for key, c in runs["cells"].items():
        rec = dict(np.load(f"{OUT}/{prefix}raw/{key}.npz"))
        cells.append(dict(c, key=key, rec=rec))
    sets = list(runs["sets"])
    cells.sort(key=lambda c: (sets.index(c["set"]), c["size"], c["onset_i"]))
    return runs, cells, sets


for prefix, title in (("image_", "RUN 1"), ("image2_", "RUN 2 (confirmation)")):
    runs, cells, sets = load(prefix)
    print(f"\n################ {title}")
    inv = np.array([c["inv"] for c in cells]); src = np.array([c["src"] for c in cells]); val = np.array([c["val"] for c in cells])
    ch = np.array([c["chi_hat"] for c in cells]); chi = np.array([c["chi"] for c in cells])
    r0 = np.array([c["r0"] for c in cells]); cross = np.array([c["cross_hat"] for c in cells])
    st = np.array([c["set"] for c in cells]); sz = np.array([c["size"] for c in cells]); oi = np.array([c["onset_i"] for c in cells])
    acc = {s: runs["sets"][s]["judge_acc"] for s in sets}

    # ---- A. C3 recount
    d = np.abs(src - ch)
    print("A. C3 (|src - chi_hat| <= 0.03):")
    for lab, m in (("all cells", inv >= 0), ("active (inv>=0.02)", inv >= 0.02), ("inactive", inv < 0.02),
                   ("src>=0.02", src >= 0.02), ("last 3 onsets", oi >= 5)):
        print(f"   {lab:20s} n={m.sum():2d} within 0.03: {(d[m] <= 0.03).mean():.3f}  largest {d[m].max():.4f}  signed mean (chi_hat-src) {np.mean((ch - src)[m]):+.4f}")
    for s in sets:
        m = (st == s) & (src >= 0.02)
        print(f"   {s:14s} judge acc {acc[s]:.3f}: cells src>=0.02: {m.sum()}, fails {int((d[m] > 0.03).sum())}, src/chi median {np.median(src[m] / chi[m]):.3f}, src/chi_hat median {np.median(src[m] / ch[m]):.3f}")

    # ---- B. C2 robustness
    print("B. C2: median / mean abs error; target = invalid, by active threshold")
    def base_pooled():
        s = (cross * inv).sum() / (cross * cross).sum()
        return np.clip(s * cross, 0, 1), iso(r0, inv)
    bc, bo = base_pooled()
    # per-pair fitted baselines
    bc_p, bo_p = np.empty_like(inv), np.empty_like(inv)
    for s in sets:
        m = st == s
        sc = (cross[m] * inv[m]).sum() / (cross[m] ** 2).sum()
        bc_p[m] = np.clip(sc * cross[m], 0, 1); bo_p[m] = iso(r0[m], inv[m])
    # leave-one-pair-out baselines
    bc_l, bo_l = np.empty_like(inv), np.empty_like(inv)
    for s in sets:
        m = st == s; t = ~m
        sc = (cross[t] * inv[t]).sum() / (cross[t] ** 2).sum()
        bc_l[m] = np.clip(sc * cross[m], 0, 1)
        f = iso(r0[t], inv[t]); o = np.argsort(r0[t]); bo_l[m] = np.interp(r0[m], r0[t][o], f[o])
    P = {"chi_hat (no fit)": ch, "exact chi": chi, "cross x scale, pooled": bc, "onset iso, pooled": bo,
         "cross x scale, per pair": bc_p, "onset iso, per pair": bo_p, "cross x scale, leave-pair-out": bc_l, "onset iso, leave-pair-out": bo_l}
    for thr in (0.0, 0.01, 0.02, 0.05, 0.10):
        m = inv >= thr
        print(f"   active >= {thr:.2f} ({m.sum()} cells): " + "; ".join(f"{k} {np.median(np.abs(p - inv)[m]):.3f}/{np.abs(p - inv)[m].mean():.3f}" for k, p in P.items()))
    m = inv >= 0.02
    print(f"   signed (inv - chi_hat) on active: min {np.min((inv - ch)[m]):+.3f}, median {np.median((inv - ch)[m]):+.3f}, max {np.max((inv - ch)[m]):+.3f}; share positive {np.mean((inv - ch)[m] > 0):.2f}")
    print(f"   target = src on active: chi_hat median err {np.median(np.abs(ch - src)[m]):.3f}, signed median {np.median((ch - src)[m]):+.3f}")
    for s in sets:
        mm = m & (st == s)
        print(f"   {s:14s} active {mm.sum():2d}: chi_hat med err {np.median(np.abs(ch - inv)[mm]):.3f}; inv-chi_hat mean {np.mean((inv - ch)[mm]):+.3f}; val mean {val[mm].mean():.3f}; chi_hat-src mean {np.mean((ch - src)[mm]):+.3f}")
    # floor: invalid at the lowest onset (no blending)
    for s in sets:
        print(f"   {s:14s} floor (onset 0): inv " + ", ".join(f"{inv[(st == s) & (sz == n) & (oi == 0)][0]:.3f}" for n in SIZES))

    # ---- C. per-sample: how bimodal is chi, and src/val by chi bin
    print("C. per sample, pooled over sizes and onsets: share / src / val by exact chi bin")
    bins = ((-1, 0.01), (0.01, 0.1), (0.1, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 2))
    for s in sets:
        R = [c["rec"] for c in cells if c["set"] == s]
        x = np.concatenate([r["chi"] for r in R]); sr = np.concatenate([r["src"] for r in R]); vl = np.concatenate([r["val"] for r in R])
        be = np.concatenate([r["beta"] for r in R])
        tot_src, tot_val = sr.sum(), vl.sum()
        line = []
        for lo, hi in bins:
            m = (x >= lo) & (x < hi)
            line.append(f"[{max(lo,0):.2f},{min(hi,1):.2f}) n={m.sum()} src {sr[m].mean():.2f} val {vl[m].mean():.2f}")
        print(f"   {s}: " + " | ".join(line))
        m0 = x < 0.01; mid = (x >= 0.1) & (x < 0.9); hi_ = x >= 0.9
        print(f"      of all src: chi<0.01 {sr[m0].sum() / tot_src:.2f}, mid {sr[mid].sum() / tot_src:.2f}, chi>=0.9 {sr[hi_].sum() / tot_src:.2f};  "
              f"of all val: chi<0.01 {vl[m0].sum() / tot_val:.2f}, 0.01-0.1 {vl[(x >= 0.01) & (x < 0.1)].sum() / tot_val:.2f}, mid {vl[mid].sum() / tot_val:.2f}, chi>=0.9 {vl[hi_].sum() / tot_val:.2f}")
        # within chi<0.01: val by beta (same-class blending)
        l = []
        for lo, hi in ((-1, 0.01), (0.01, 0.1), (0.1, 0.3), (0.3, 0.51)):
            m = m0 & (be >= lo) & (be < hi)
            l.append(f"beta[{max(lo,0):.2f},{hi:.2f}) n={m.sum()} val {vl[m].mean():.3f} src {sr[m].mean():.3f}")
        print("      chi<0.01, by same-class blend weight beta: " + " | ".join(l))
        # mean chi given sample mass
        print(f"      mean chi {x.mean():.4f}; share of chi mass from chi>=0.9: {x[hi_].sum() / x.sum():.2f}, from 0.1-0.9: {x[mid].sum() / x.sum():.2f}")

    # ---- E. C4 with paired bootstrap over starts (starts and noise are shared across sizes)
    print("E. 3000 minus 100 per class, last two onsets; bootstrap over the 200 starts (8 draws each kept together)")
    rng = np.random.default_rng(0)
    for s in sets:
        for i in (6, 7):
            a = next(c["rec"] for c in cells if c["set"] == s and c["size"] == 100 and c["onset_i"] == i)
            b = next(c["rec"] for c in cells if c["set"] == s and c["size"] == 3000 and c["onset_i"] == i)
            assert (a["start_j"] == b["start_j"]).all() and (a["start_cls"] == b["start_cls"]).all()
            g = a["start_cls"] * 1000 + a["start_j"]; ug, gi = np.unique(g, return_inverse=True)
            out = []
            for nm, f in (("invalid", lambda r: (r["src"] | r["val"]).astype(float)), ("src", lambda r: r["src"].astype(float)),
                          ("val", lambda r: r["val"].astype(float)), ("chi", lambda r: r["chi"]), ("chi_hat", lambda r: r["chi_hat"])):
                dd = f(b) - f(a)
                per = np.bincount(gi, dd) / np.bincount(gi)
                bs = np.array([per[rng.integers(0, len(per), len(per))].mean() for _ in range(2000)])
                out.append(f"{nm} {dd.mean():+.3f} [{np.percentile(bs, 2.5):+.3f},{np.percentile(bs, 97.5):+.3f}]")
            print(f"   {s:14s} onset {i}: " + "; ".join(out))
    # all onsets, mean chi by size
    print("   mean exact chi by size at each onset (100 / 1000 / 3000):")
    for s in sets:
        print(f"   {s:14s} " + "  ".join("/".join(f"{chi[(st == s) & (sz == n) & (oi == i)][0]:.3f}" for n in SIZES) for i in range(3, 8)))
