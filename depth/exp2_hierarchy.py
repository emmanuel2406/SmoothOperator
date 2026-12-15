"""Exp 2: 32-dimensional hierarchy, 2 animals x 3 breeds x 8 photos.

Reconstruction (their code is not available; constants chosen by us):
  animal centres +-30 u (separation 60); breed centres = animal centre + random offset of norm 14
  (breed separation ~20); photo = breed centre + N(0, I_32) (photo spacing ~8).
Protocol: noise a photo to level r, then clean up with one of three methods (switch at r):
  none   : exact empirical-score probability-flow ODE down to sigma ~ 0
  stop   : exact ODE down to sigma = w, then stop (score switched off below the smoothing scale;
           our stand-in for Chen's smoothing at full strength)
  blend  : ODE with the posterior temperature floored at w, i.e. denoiser
           D_w(x, s) = sum_i softmax(-|x - x_i|^2 / 2 max(s, w)^2) x_i  -> outputs are blends of nearby photos
Labels: copy (< 0.5 from a photo); realistic if within the 99.9% chi^2_32 ball of some true breed
(then same breed / other breed same animal / other animal); otherwise unrealistic.
"""
import json
import numpy as np
from scipy.stats import chi2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

rng = np.random.default_rng(2)
d, W = 32, 5.0
u = rng.standard_normal(d); u /= np.linalg.norm(u)
animal_c = np.stack([30 * u, -30 * u])
breed_c, breed_animal = [], []
for a in range(2):
    for b in range(3):
        v = rng.standard_normal(d); v /= np.linalg.norm(v)
        breed_c.append(animal_c[a] + 14 * v); breed_animal.append(a)
breed_c = np.array(breed_c); breed_animal = np.array(breed_animal)
photos = np.concatenate([breed_c[b] + rng.standard_normal((8, d)) for b in range(6)])
photo_breed = np.repeat(np.arange(6), 8)
photo_animal = breed_animal[photo_breed]
R2 = chi2.ppf(0.999, d)


def denoise(x, s):
    lw = -((x[:, None, :] - photos[None]) ** 2).sum(-1) / (2 * s * s)
    lw -= lw.max(1, keepdims=True)
    w = np.exp(lw); w /= w.sum(1, keepdims=True)
    return w @ photos, w


def clean(x, r, method, steps_per_decade=150, s_min=0.01):
    s_end = W if method == "stop" else s_min
    if r <= s_end:
        return x if method == "stop" else denoise(x, max(s_min, W if method == "blend" else s_min))[0]
    n = max(int(np.log10(r / s_end) * steps_per_decade), 5)
    sig = np.geomspace(r, s_end, n + 1)
    floor = W if method == "blend" else 0.0
    for hi, lo in zip(sig[:-1], sig[1:]):
        D, _ = denoise(x, max(hi, floor))
        x = x + (lo - hi) * (x - D) / hi        # Euler step of dx/dsigma = (x - D)/sigma
    if method == "stop":
        return x
    return denoise(x, max(s_min, floor))[0]


def label(xf, start):
    dphoto = np.sqrt(((xf[:, None] - photos[None]) ** 2).sum(-1)).min(1)
    dbreed2 = ((xf[:, None] - breed_c[None]) ** 2).sum(-1)
    b = dbreed2.argmin(1)
    real = dbreed2.min(1) <= R2
    lab = np.full(len(xf), "unrealistic", dtype=object)
    sb, sa = photo_breed[start], photo_animal[start]
    lab[real & (b == sb)] = "new_same_breed"
    lab[real & (b != sb) & (breed_animal[b] == sa)] = "new_other_breed"
    lab[real & (breed_animal[b] != sa)] = "new_other_animal"
    lab[dphoto < 0.5] = "copy"
    return lab, b, real


# ---- windows from exact posterior retention (same rule as Exp 0) ----
r_grid = np.geomspace(0.3, 100, 60)
ret = {"photo": [], "breed": [], "animal": []}
for r in r_grid:
    start = np.repeat(np.arange(48), 200)
    x = photos[start] + r * rng.standard_normal((len(start), d))
    _, w = denoise(x, r)
    ret["photo"].append(w[np.arange(len(start)), start].mean())
    ret["breed"].append((w * (photo_breed[None] == photo_breed[start][:, None])).sum(1).mean())
    ret["animal"].append((w * (photo_animal[None] == photo_animal[start][:, None])).sum(1).mean())
ret = {k: np.array(v) for k, v in ret.items()}


def cross(y, lvl):
    k = np.where(y < lvl)[0][0]
    return float(np.exp(np.interp(lvl, [y[k], y[k - 1]], np.log([r_grid[k], r_grid[k - 1]]))))

win_breed = (cross(ret["photo"], 0.75), cross(ret["breed"], 0.9))
win_animal = (cross(ret["breed"], 0.75), cross(ret["animal"], 0.9))
print("breed window", win_breed, "animal window", win_animal)

# ---- main sweep ----
levels = np.geomspace(0.3, 100, 30)
cats = ["copy", "new_same_breed", "new_other_breed", "new_other_animal", "unrealistic"]
res = {m: {c: [] for c in cats} for m in ["none", "stop", "blend"]}
variety = []
for r in levels:
    start = np.repeat(np.arange(48), 12)               # 576 runs
    x0 = photos[start] + r * rng.standard_normal((576, d))
    for m in res:
        xf = clean(x0.copy(), r, m)
        lab, b, real = label(xf, start)
        for c in cats:
            res[m][c].append(float((lab == c).mean()))
        if m == "blend":
            ok = lab == "new_same_breed"
            v = [np.trace(np.cov(xf[ok & (photo_breed[start] == k)].T)) / np.trace(np.cov(photos[photo_breed == k].T))
                 for k in range(6) if (ok & (photo_breed[start] == k)).sum() > 5]
            variety.append(float(np.mean(v)) if v else np.nan)


def in_win(win):
    return (levels >= win[0]) & (levels <= win[1])

summary = {}
for name, win in [("breed_window", win_breed), ("animal_window", win_animal)]:
    mk = in_win(win)
    summary[name] = dict(range=[round(win[0], 2), round(win[1], 2)], n_levels=int(mk.sum()),
                         **{m: {c: round(float(np.mean(np.array(res[m][c])[mk])), 3) for c in cats} for m in res})
summary["blend_all_levels"] = {c: [round(min(res["blend"][c]), 3), round(max(res["blend"][c]), 3)] for c in cats}
summary["blend_novel_realistic_min_over_levels"] = round(min(1 - np.array(res["blend"]["copy"]) - np.array(res["blend"]["unrealistic"])), 3)
summary["blend_variety_ratio_in_breed_window"] = round(float(np.nanmean(np.array(variety)[in_win(win_breed)])), 3)
print(json.dumps(summary, indent=1))
json.dump(dict(levels=levels.tolist(), res=res, variety=variety, summary=summary), open("out/exp2_results.json", "w"), indent=1)

colors = {"copy": "#f08a24", "new_same_breed": "#3b7dd8", "new_other_breed": "#8a5cc7", "new_other_animal": "#3aa655", "unrealistic": "#a0a0a0"}
fig, axs = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
for ax, (m, title) in zip(axs, [("none", "no smoothing"), ("stop", "stop early (sigma = w)"), ("blend", "blend nearby photos (w = 5)")]):
    ax.stackplot(levels, *[res[m][c] for c in cats], labels=cats, colors=[colors[c] for c in cats])
    for win in (win_breed, win_animal):
        ax.axvspan(*win, fill=False, hatch="//", ec="k", lw=0)
    ax.set_xscale("log"); ax.set_ylim(0, 1); ax.set_title(title); ax.set_xlabel("noise before clean-up (r)")
axs[0].set_ylabel("share of 576 runs"); axs[2].legend(fontsize=7, loc="lower right")
fig.suptitle("Rerun Exp 2 - 32-dim hierarchy"); fig.tight_layout(); fig.savefig("out/exp2_hierarchy.png", dpi=150)
