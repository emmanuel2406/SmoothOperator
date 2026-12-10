"""Post hoc audit of the two image runs (REFRAME_3_alignment.md, Section 10, "Audit of the two image runs"). Reads saved files only; runs no sampler.
All three parts, into out/image_audit.txt:
  for p in cells lists margins; do uv run --no-project --with torch --with numpy --with scipy python experiments/multifeature/image_audit_$p.py; done > experiments/multifeature/out/image_audit.txt

Part 3. is the nearest other-class partner simply a low-margin member of its class for the judge?"""
import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import image_run as ir
import image_confirm as ic

RUNS = (("image_", dict(ir.CLASS_SETS), ir.SEED), ("image2_", dict(ic.CONFIRM_SETS), ic.CONFIRM_SEED))
say = lambda s="": None
LN4 = float(np.log(4.0))


@torch.no_grad()
def margin(clf, x, cls):
    """Logit of class `cls` minus the other class's logit (two-class judge)."""
    z = clf(x.clamp(-1, 1).reshape(-1, 1, 28, 28))
    own = z.gather(1, cls[:, None]).squeeze(1)
    return own - z.gather(1, (1 - cls)[:, None]).squeeze(1)


for prefix, sets, seed in RUNS:
    ir.CLASS_SETS, ir.SEED = sets, seed
    for name in sets:
        S = ir.load_set(name)
        clf, acc = ir.get_judge(name, S, prefix, say)
        n = 1000
        Y, lab = S["lists"][n]
        rows = ir.blend_rows(S, n, ir.N_BLEND)
        _, i_near = ir.nearest_split(Y, lab, rows)
        g = torch.Generator().manual_seed(1)
        R = 5
        i_rand = torch.empty(R, len(rows), dtype=torch.long)
        for c in range(2):
            m = lab[rows] == c
            pool = torch.nonzero(lab != c).flatten()
            i_rand[:, m] = pool[torch.randint(len(pool), (R, int(m.sum())), generator=g)]
        y = Y[rows]
        jc, jt = ir.judge(clf, Y)
        sc, st = jc[rows], jt[rows]
        mY = margin(clf, Y, lab)                       # each image's margin for its own LABEL
        mS = margin(clf, y, sc)                        # start's margin for its JUDGED class (the rule's reference)

        def obs(idx, w=0.5):
            oc, ot = ir.judge(clf, ir.blend(y, Y[idx], w))
            s, v = ir.invalid_rule(sc, st, oc, ot)
            return (s | v).float()

        def partner_margin_vs_start(idx):
            """Partner's margin AGAINST the start's judged class (positive = judge sees the partner as the other class)."""
            return -margin(clf, Y[idx], sc)

        on = obs(i_near)
        orr = torch.stack([obs(i_rand[r]) for r in range(R)]).flatten()
        pn = partner_margin_vs_start(i_near)
        pr = torch.cat([partner_margin_vs_start(i_rand[r]) for r in range(R)])
        sr = mS.repeat(R)
        elig_n, elig_r = st >= ir.THR, (st >= ir.THR).repeat(R)
        lin_n = (((mS - pn) / 2 < LN4) & elig_n).float()      # logits averaged along the blend
        lin_r = (((sr - pr) / 2 < LN4) & elig_r).float()
        print(f"\n===== {name} (judge {acc:.3f}); 1000 per class")
        print(f"   margin against the start's class, median: nearest other-class partners {pn.median():+.2f}, random other-class {pr.median():+.2f}; start's own margin {mS.median():+.2f}")
        print(f"   share of partners with margin under 2 (top probability under 0.88, or on the start's side): nearest {float((pn < 2).float().mean()):.2f}, random {float((pr < 2).float().mean()):.2f}")
        print(f"   half blend invalid: nearest observed {on.mean():.3f}, averaged-logit rule {lin_n.mean():.3f} | random observed {orr.mean():.3f}, averaged-logit rule {lin_r.mean():.3f}")
        # random-partner blends matched to the nearest partners on (start margin, partner margin): kNN
        fr = torch.stack([sr, pr], 1); fn = torch.stack([mS, pn], 1)
        mu, sd = fr.mean(0), fr.std(0)
        dd = torch.cdist((fn - mu) / sd, (fr - mu) / sd)
        nn = dd.topk(50, dim=1, largest=False)
        print(f"   nearest-partner half blends predicted from random-partner blends matched on the two margins: {orr[nn.indices].mean():.3f} "
              f"(observed {on.mean():.3f}; matched within 0.25 sd for {float((nn.values[:, -1] < 0.25).float().mean()):.2f} of them)")
        # random partners by partner-margin quintile
        q = torch.quantile(pr, torch.tensor([0.2, 0.4, 0.6, 0.8]))
        b = torch.bucketize(pr.contiguous(), q)
        print("   random-partner half blends, invalid by the partner's margin, quintiles low to high: " + " ".join(f"{orr[b == j].mean():.2f}" for j in range(5))
              + "   (quintile edges " + " ".join(f"{v:+.1f}" for v in q.tolist()) + f"; nearest partners below the first edge: {float((pn < q[0]).float().mean()):.2f})")
        # displacement: does invalid follow how far the blend moved?
        for lab_, idx in (("nearest", i_near), ("random", i_rand[0])):
            d = (Y[idx] - y).norm(dim=1)
            print(f"   {lab_} partners: median distance {d.median():.2f}; invalid at partner weight 0.25 / 0.5 / 0.75: " + " / ".join(f"{obs(idx, w).mean():.3f}" for w in (0.25, 0.5, 0.75))
                  + f"; blend's displacement at 0.5: {0.5 * d.median():.2f}")
