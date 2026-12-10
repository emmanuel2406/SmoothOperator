"""Post hoc audit of the two image runs (REFRAME_3_alignment.md, Section 10, "Audit of the two image runs"). Reads saved files only; runs no sampler.
All three parts, into out/image_audit.txt:
  for p in cells lists margins; do uv run --no-project --with torch --with numpy --with scipy python experiments/multifeature/image_audit_$p.py; done > experiments/multifeature/out/image_audit.txt

Part 2. (a) list spacing per size and C4 at equal relative onset; (b) what the nearest other-class partners are."""
import json, os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import image_run as ir
import image_confirm as ic

OUT = ir.OUT
RUNS = (("image_", dict(ir.CLASS_SETS), ir.SEED), ("image2_", dict(ic.CONFIRM_SETS), ic.CONFIRM_SEED))
say = lambda s="": None


def ink(x):
    return ((x + 1) / 2).sum(1)


def cos(a, b):
    a, b = a + 1, b + 1
    return (a * b).sum(1) / (a.norm(dim=1) * b.norm(dim=1)).clamp_min(1e-9)


for prefix, sets, seed in RUNS:
    ir.CLASS_SETS, ir.SEED = sets, seed
    runs = json.load(open(f"{OUT}/{prefix}runs.json"))
    cells = runs["cells"]
    for name in sets:
        S = ir.load_set(name)
        clf, acc = ir.get_judge(name, S, prefix, say)
        print(f"\n===== {name} (judge {acc:.3f})")
        # ---------- (a) spacing per list size
        hn, hs, hc = {}, {}, {}
        for n in ir.SIZES:
            Y, lab = S["lists"][n]
            d = torch.cdist(Y, Y); d.fill_diagonal_(float("inf"))
            same = lab[:, None] == lab[None]
            hn[n] = d.min(1).values.median().item() / 2
            hs[n] = torch.where(same, d, torch.full_like(d, float("inf"))).min(1).values.median().item() / 2
            hc[n] = torch.where(~same, d, torch.full_like(d, float("inf"))).min(1).values.median().item() / 2
        print("   half-distance to nearest image (any / same class / other class), ratio other:same")
        for n in ir.SIZES:
            print(f"      n={n:4d}: {hn[n]:.3f} / {hs[n]:.3f} / {hc[n]:.3f}   ratio {hc[n] / hs[n]:.2f}")
        r0 = np.array(runs["sets"][name]["onsets"])
        tab = {n: {f: np.array([cells[ir.cell_key(name, n, i)][f] for i in range(8)]) for f in ("inv", "chi", "src", "beta", "off05")} for n in ir.SIZES}
        print("   at equal onset relative to each list's own spacing (log-linear interpolation between grid onsets):")
        for rel in (0.5, 0.75, 1.0, 1.25, 1.5):
            line = []
            for n in ir.SIZES:
                x = rel * hn[n]
                if x < r0[0] or x > r0[-1]:
                    line.append(f"n={n}: out of grid"); continue
                line.append(f"n={n}: r0 {x:.2f} chi {np.interp(np.log(x), np.log(r0), tab[n]['chi']):.3f} inv {np.interp(np.log(x), np.log(r0), tab[n]['inv']):.3f} beta {np.interp(np.log(x), np.log(r0), tab[n]['beta']):.3f}")
            print(f"      r0 = {rel:.2f} h_n: " + " | ".join(line))
        # trade-off: invalid share at equal amount of blending (mean beta), rising branch only (up to the beta peak)
        print("   invalid share at equal blending (mean weight off the largest image), rising branch of beta:")
        for b in (0.05, 0.10, 0.15, 0.20, 0.25):
            line = []
            for n in ir.SIZES:
                bt = tab[n]["beta"]; k = int(np.argmax(bt)) + 1
                if b > bt[:k].max():
                    line.append(f"n={n}: not reached"); continue
                lr = np.interp(b, bt[:k], np.log(r0[:k]))
                line.append(f"n={n}: r0 {np.exp(lr):.2f} inv {np.interp(lr, np.log(r0), tab[n]['inv']):.3f} chi {np.interp(lr, np.log(r0), tab[n]['chi']):.3f}")
            print(f"      beta = {b:.2f}: " + " | ".join(line))

        # ---------- (b) partners, 1000 per class
        n = 1000
        Y, lab = S["lists"][n]
        rows = ir.blend_rows(S, n, ir.N_BLEND)
        i_same, i_near = ir.nearest_split(Y, lab, rows)
        jc, jt = ir.judge(clf, Y)
        y = Y[rows]
        I = ink(Y)
        g = torch.Generator().manual_seed(1)
        R = 5
        i_rand = torch.empty(R, len(rows), dtype=torch.long)
        for c in range(S["k"]):
            m = lab[rows] == c
            pool = torch.nonzero(lab != c).flatten()
            i_rand[:, m] = pool[torch.randint(len(pool), (R, int(m.sum())), generator=g)]

        def half(idx, w=0.5):
            oc, ot = ir.judge(clf, ir.blend(y, Y[idx], w))
            s, v = ir.invalid_rule(jc[rows], jt[rows], oc, ot)
            return (s | v).float(), s.float(), v.float()

        inv_near, src_near, _ = half(i_near)
        inv_rand = torch.stack([half(i_rand[r])[0] for r in range(R)])
        # ink percentile of each partner within its own class
        pct = torch.empty(len(Y))
        for c in range(S["k"]):
            m = lab == c
            pct[m] = (I[m][:, None] > I[m][None]).float().mean(1)
        print(f"   partners at 1000 per class ({len(rows)} starts). ink = sum of (pixel+1)/2")
        for c in range(S["k"]):
            m = lab[rows] == c
            oth = S["names"][1 - c]
            print(f"      starts {S['names'][c]:12s} -> nearest {oth:12s}: half blend invalid {inv_near[m].mean():.3f} (random {inv_rand[:, m].mean():.3f}); "
                  f"partner ink percentile in its class, median {pct[i_near[m]].median():.2f}; ink partner/start median {(I[i_near[m]] / I[rows][m]).median():.2f} "
                  f"(random {(I[i_rand[:, m]] / I[rows][m][None]).median():.2f}); cosine {cos(y[m], Y[i_near[m]]).median():.2f} (random {cos(y[m], Y[i_rand[0, m]]).median():.2f}); "
                  f"judge right on partner {(jc[i_near[m]] == lab[i_near[m]]).float().mean():.2f}, partner top prob median {jt[i_near[m]].median():.2f}; "
                  f"distinct partners {len(torch.unique(i_near[m]))}")
        # does ink ratio / overlap explain it? kNN regression of random-partner invalidity on (log ink ratio, cosine), applied to nearest partners
        fr = torch.stack([torch.log(I[i_rand] / I[rows][None]).flatten(), torch.cat([cos(y, Y[i_rand[r]]) for r in range(R)])], 1)
        yr = inv_rand.flatten()
        fn = torch.stack([torch.log(I[i_near] / I[rows]), cos(y, Y[i_near])], 1)
        mu, sd = fr.mean(0), fr.std(0)
        for nm, cols in (("ink ratio only", [0]), ("overlap (cosine) only", [1]), ("ink ratio and overlap", [0, 1])):
            a, b = ((fr - mu) / sd)[:, cols], ((fn - mu) / sd)[:, cols]
            dd = torch.cdist(b, a)
            k = 100
            nn = dd.topk(k, dim=1, largest=False)
            pred = yr[nn.indices].mean(1)
            print(f"      nearest-partner half blends, invalid: observed {inv_near.mean():.3f}; predicted from random-partner blends matched on {nm}: {pred.mean():.3f} "
                  f"(share of nearest partners farther than 0.5 sd from every matched random blend: {(nn.values[:, 0] > 0.5).float().mean():.2f})")
        # random partners by ink-ratio quintile
        q = torch.quantile(fr[:, 0], torch.tensor([0.2, 0.4, 0.6, 0.8]))
        b = torch.bucketize(fr[:, 0], q)
        print("      random-partner half blends by ink ratio partner/start, quintiles low to high: " + " ".join(f"{yr[b == j].mean():.2f}" for j in range(5))
              + f"   (nearest partners fall in quintiles: " + " ".join(f"{(torch.bucketize(fn[:, 0], q) == j).float().mean():.2f}" for j in range(5)) + ")")
        q = torch.quantile(fr[:, 1], torch.tensor([0.2, 0.4, 0.6, 0.8]))
        b = torch.bucketize(fr[:, 1], q)
        print("      random-partner half blends by overlap (cosine), quintiles low to high:        " + " ".join(f"{yr[b == j].mean():.2f}" for j in range(5))
              + f"   (nearest partners fall in quintiles: " + " ".join(f"{(torch.bucketize(fn[:, 1], q) == j).float().mean():.2f}" for j in range(5)) + ")")
        # which image does the half blend go to: judged class of the blend vs the inkier image
        oc, ot = ir.judge(clf, ir.blend(y, Y[i_rand[0]], 0.5))
        heavier_is_partner = I[i_rand[0]] > I[rows]
        print(f"      random half blends: judged as the partner's class {(oc == lab[i_rand[0]]).float().mean():.2f}; when partner has more ink {(oc == lab[i_rand[0]])[heavier_is_partner].float().mean():.2f}, less ink {(oc == lab[i_rand[0]])[~heavier_is_partner].float().mean():.2f}")
        # the sampler's own cross-class pairs at the last onset: who are the other-class members (ink percentile), 1000 per class
        rec = dict(np.load(f"{OUT}/{prefix}raw/{ir.cell_key(name, n, 7)}.npz"))
        i1, i2 = torch.tensor(rec["i1"]), torch.tensor(rec["i2"]); sc = torch.tensor(rec["start_cls"])
        om = torch.cat([i1[lab[i1] != sc], i2[lab[i2] != sc]])
        print(f"      sampler, last onset, other-class members of the onset pair: {len(om)} of {2 * len(i1)}; ink percentile median {pct[om].median():.2f}; "
              f"distinct {len(torch.unique(om))}; judge right on them {(jc[om] == lab[om]).float().mean():.2f}; "
              f"share that are also some start's nearest other-class partner {torch.isin(om, torch.unique(i_near)).float().mean():.2f}")
