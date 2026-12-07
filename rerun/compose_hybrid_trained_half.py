"""Where does the mid-range gap come from? Same dense-model states at the switch, then the EXACT half-by-half denoiser
below w (instead of the trained plain U-Net). Compare with the prediction and with the trained-below result."""
import json
import numpy as np, torch
src = open("compose_hybrid_trained.py").read()
exec(src.split("    r_all = judge_samples")[0])
exec(open("compose_images.py").read().split("def sample(")[0].split("def D_exact")[1].join(["def D_exact", ""]) if False else "")
def D_half(x, s):
    s = float(s[0]); out = []
    for half, TH in [(x[..., :28], TL), (x[..., 28:], TR)]:
        hf = half.reshape(len(x), -1)
        P = torch.softmax(-((hf ** 2).sum(1, keepdim=True) - 2 * hf @ TH.T + (TH ** 2).sum(1)[None]) / (2 * s * s), 1)
        out.append((P @ TH).view_as(half))
    return torch.cat(out, -1)
prev = {round(r["w"], 4): r for r in json.load(open("out/compose_hybrid_trained.json"))}
res = []
with torch.no_grad():
    for i in [16, 20, 23, 25, 27, 29, 31, 33]:
        w = sig[i]; xw = states[i]; y = xw.clone()
        for a, b in zip(sig[i:-1], sig[i + 1:]): y = step(y, a, b, D_half)
        r = judge_samples(y.cpu().numpy()); share = r["new_pair"] / max(r["confident"], 1e-9); p = prev[round(float(w), 4)]
        res.append(dict(w=float(w), predicted=p["predicted_share"], half_exact_below=share, trained_below=p["measured_share"], **r))
        print(f"w={w:6.3f}: predicted {p['predicted_share']:.3f} | exact-half below {share:.3f} (conf {r['confident']:.2f}, copy {r['copy']:.2f}) "
              f"| trained U-Net below {p['measured_share']:.3f}", flush=True)
json.dump(res, open("out/compose_hybrid_trained_half.json", "w"), indent=1)
print("DONE", flush=True)
