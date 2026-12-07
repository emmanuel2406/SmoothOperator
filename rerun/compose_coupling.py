"""How much does each trained denoiser couple the two halves? For noise s, at noisy training images, random-probe
estimate of the cross/self Jacobian ratio  C(s) = ||dD_left/dx_right|| / ||dD_left/dx_left||  (and right<-left),
via JVPs with probes confined to one half. Exact half-by-half: 0; exact whole-image: > 0 at large s."""
import json
import numpy as np, torch
src = open("compose_global.py").read()
exec(src.rsplit("res, grids = {}, {}", 1)[0])
dense = Full(UNetDense()).to(DEV); dense.load_state_dict(torch.load("out/compose_global_unet_dense.pt", map_location=DEV)); dense.eval()
plain = Split("full").to(DEV); plain.load_state_dict(torch.load("out/compose_global_unet_long.pt", map_location=DEV)); plain.eval()
def D_exact(x, s):
    s = float(s[0]); xf = x.reshape(len(x), -1)
    P = torch.softmax(-((xf ** 2).sum(1, keepdim=True) - 2 * xf @ Tf.T + Tsq[None]) / (2 * s * s), 1)
    return (P @ Tf).view_as(x)
models = {"plain_unet": precond(plain), "dense_unet": precond(dense), "exact": D_exact}
g = torch.Generator(device="cpu").manual_seed(3)
x0 = T[torch.randperm(n, generator=g)[:64].to(DEV)]
res = {}
for s in [20.0, 9.6, 5.66, 3.8, 2.92, 2.24, 1.72, 1.32, 1.01, 0.6, 0.4, 0.1]:
    xs = x0 + s * torch.randn(x0.shape, generator=g).to(DEV)
    sv = torch.full((len(xs),), s, device=DEV); row = {}
    for nm, D in models.items():
        f = lambda x: D(x, sv)
        acc = {"LL": 0., "LR": 0., "RR": 0., "RL": 0.}
        for _ in range(4):
            for src_h in "LR":
                v = torch.zeros_like(xs); sl = slice(0, 28) if src_h == "L" else slice(28, 56)
                v[..., sl] = torch.randn_like(v[..., sl])
                _, jv = torch.func.jvp(f, (xs,), (v,))
                acc["L" + src_h] += float((jv[..., :28] ** 2).sum()); acc["R" + src_h] += float((jv[..., 28:] ** 2).sum())
        row[nm] = dict(left_from_right=(acc["LR"] / max(acc["LL"], 1e-30)) ** .5, right_from_left=(acc["RL"] / max(acc["RR"], 1e-30)) ** .5)
    res[s] = row
    print(f"s={s:6.2f} | " + " | ".join(f"{k}: L<-R {v['left_from_right']:.3f} R<-L {v['right_from_left']:.3f}" for k, v in row.items()), flush=True)
json.dump(res, open("out/compose_coupling.json", "w"), indent=1)
print("DONE", flush=True)
