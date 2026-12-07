"""Dose-response: new pairs vs cross-half coupling. D_lam = (1 - lam) D_halves + lam D_other, with D_halves the trained
per-half U-Net (coupling 0) and D_other the dense U-Net (memoriser, coupling ~0.6) or the plain whole-image U-Net.
For each mix: coupling at s = 1.3 and 3.8 (JVP probes) and samples along the WHOLE path (600, same start noise)."""
import json
import numpy as np, torch
src = open("compose_global2.py").read()
exec(src.split("import os\nres = json.load")[0])
def load(m, p): m = m.to(DEV); m.load_state_dict(torch.load(p, map_location=DEV)); m.eval(); return precond(m)
Dh = load(Split("halves"), "out/compose_global_unet_halves.pt")
Dd = load(Full(UNetDense()), "out/compose_global_unet_dense.pt")
Dp = load(Split("full"), "out/compose_global_unet_long.pt")
NS = 600
g = torch.Generator(device="cpu").manual_seed(3); x0 = T[torch.randperm(n, generator=g)[:48].to(DEV)]
def coupling(D, s):
    xs = x0 + s * torch.randn(x0.shape, generator=g).to(DEV); sv = torch.full((len(xs),), s, device=DEV)
    acc = {"LL": 0., "LR": 0., "RR": 0., "RL": 0.}
    for _ in range(3):
        for h in "LR":
            v = torch.zeros_like(xs); sl = slice(0, 28) if h == "L" else slice(28, 56); v[..., sl] = torch.randn_like(v[..., sl])
            _, jv = torch.func.jvp(lambda x: D(x, sv), (xs,), (v,))
            acc["L" + h] += float((jv[..., :28] ** 2).sum()); acc["R" + h] += float((jv[..., 28:] ** 2).sum())
    return 0.5 * ((acc["LR"] / acc["LL"]) ** .5 + (acc["RL"] / acc["RR"]) ** .5)
res = []
for other_nm, Do in [("dense", Dd), ("plain", Dp)]:
    for lam in ([0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0] if other_nm == "dense" else [0.5, 1.0]):
        D = lambda x, s, lam=lam, Do=Do: (1 - lam) * Dh(x, s) + lam * Do(x, s)
        c13, c38 = coupling(D, 1.32), coupling(D, 3.8)
        with torch.no_grad(): xs = sample(D)
        r = judge_samples(xs); share = r["new_pair"] / max(r["confident"], 1e-9)
        res.append(dict(other=other_nm, lam=lam, coupling_1_3=c13, coupling_3_8=c38, unseen_share=share, **r))
        print(f"{other_nm:5s} lam {lam:.1f}: coupling s=1.3 {c13:.3f} s=3.8 {c38:.3f} | unseen share {share:.3f} new {r['new_pair']:.3f} "
              f"({r['distinct_new_pairs']}/50) conf {r['confident']:.2f} copy {r['copy']:.2f} seen&new {r['seen_pair_not_copy']:.2f}", flush=True)
        json.dump(res, open("out/compose_coupling_dose.json", "w"), indent=1)
print("DONE", flush=True)
