"""Show Sandal/Sneaker same-class blends that both judges call a change of class although the second judge
reads every real image involved as one class (the "made" cases of image_judge_check.py). Read-only on the repo
except for the PNG it writes. No sampler: outputs are rebuilt as in image_judge_check.rebuild_pair."""
import os, sys, json
import numpy as np, torch
D = "/Users/cdwan/SmoothOperator/experiments/multifeature"
sys.path.insert(0, D); os.chdir("/Users/cdwan/SmoothOperator")
import image_judge_check as jc
ir = jc.ir
name = sys.argv[1] if len(sys.argv) > 1 else "sandal_sneaker"
say = lambda *a: None
S, old, acc = jc.load_pair(name, say)
jd = jc.Judges(old, jc.get_members(name, S, say))
prefix = jc.PAIRS[name][0]
runs, cs = jc.cells_of(prefix, name)
cfg = runs["config"]
starts, z = ir.starts_and_noise(cfg["n_starts"], cfg["draws"], S["k"], ir.SEED + ir.CLASS_SETS_ORDER(name))
rows, n_a, n_old, n_made = [], 0, 0, 0
read = {}
for c in cs:
    n, r0 = c["size"], c["r0"]
    rec = dict(np.load(os.path.join(ir.out("raw", prefix), ir.cell_key(name, n, c["onset_i"]) + ".npz")))
    Y, lab = S["lists"][n]
    s_pos = ir.list_pos(n, torch.from_numpy(rec["start_cls"]), torch.from_numpy(rec["start_j"]), ir.SIZES[0])
    i1, i2 = torch.from_numpy(rec["i1"]), torch.from_numpy(rec["i2"])
    lam, a0 = torch.from_numpy(rec["lam_hat"]), torch.from_numpy(rec["a0"])
    ok = ((rec["nswitch"] == 0) & (np.abs(rec["chi"] - rec["chi_hat"]) <= jc.TOL_W)
          & (np.abs(rec["beta"] - np.minimum(rec["lam_hat"], 1 - rec["lam_hat"])) <= jc.TOL_W))
    b = lam[:, None] * Y[i1] + (1 - lam[:, None]) * Y[i2]
    x0 = Y[s_pos] + r0 * z
    used = b + a0[:, None] * (x0 - b)
    if n not in read:
        read[n] = jd(Y)
    out = jd(used)
    a = (rec["chi"] < jc.A_BIN["chi_max"]) & (rec["beta"] >= jc.A_BIN["beta_lo"]) & (rec["beta"] < jc.A_BIN["beta_hi"]) & ok
    v = {}
    for nm in ("old", "new"):
        c_, t_ = read[n][nm]
        s_, _ = ir.invalid_rule(c_[s_pos], t_[s_pos], *out[nm])
        v[nm] = dict(src=s_.numpy(), apart=((c_[i1] != c_[s_pos]) | (c_[i2] != c_[s_pos])).numpy())
    made = a & v["old"]["src"] & v["new"]["src"] & ~v["new"]["apart"]
    n_a += int(a.sum()); n_old += int((a & v["old"]["src"]).sum()); n_made += int(made.sum())
    for i in np.flatnonzero(made):
        rows.append(dict(n=n, r0=r0, start=Y[s_pos[i]].numpy(), y1=Y[i1[i]].numpy(), y2=Y[i2[i]].numpy(), out=used[i].numpy(),
                         lam=float(lam[i]), key=(int(rec["start_cls"][i]), int(rec["start_j"][i])),
                         lab=(int(lab[s_pos[i]]), int(lab[i1[i]]), int(lab[i2[i]])),
                         old=(int(out["old"][0][i]), float(out["old"][1][i])), new=(int(out["new"][0][i]), float(out["new"][1][i])),
                         sread=(int(read[n]["new"][0][s_pos[i]]),)))
from collections import Counter
print("start classes of the made cases:", Counter(r["lab"][0] for r in rows))
print(f"{name}: same-class blends in the bin (rebuilt) {n_a}; old judge calls a change {n_old}; of those 'made' {n_made}; distinct start images among 'made' {len(set(r['key'] for r in rows))}")
names = [w.capitalize() for w in name.split("_")]
rng = np.random.default_rng(0)
order = rng.permutation(len(rows))
pick, seen = [], {}
for i in order:                                   # at most two per start image, random otherwise
    k = rows[i]["key"]
    if seen.get(k, 0) < 2:
        pick.append(rows[i]); seen[k] = seen.get(k, 0) + 1
    if len(pick) == 12:
        break
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
fig, axes = plt.subplots(6, 9, figsize=(15, 10.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 1, 0.25, 1, 1, 1, 1]))
for ax in axes.ravel():
    ax.axis("off")
for j, r in enumerate(pick):
    row, col = j % 6, (j // 6) * 5
    w1, w2 = r["lam"], 1 - r["lam"]
    cells = [(r["start"], f"start: {names[r['lab'][0]]}"), (r["y1"], f"list image, weight {w1:.2f}"),
             (r["y2"], f"list image, weight {w2:.2f}"),
             (r["out"], f"output: {names[r['old'][0]]}\n{r['old'][1]:.2f} / {r['new'][1]:.2f}")]
    for q, (im, title) in enumerate(cells):
        ax = axes[row, col + q]
        ax.imshow(im.reshape(28, 28), cmap="gray", vmin=-1, vmax=1)
        ax.set_title(title, fontsize=7.5)
fig.suptitle(f"{names[0]}/{names[1]}: blends of same-class images that both judges call the other class,\n"
             f"although judge 2 reads the start and both list images as the start's class ({n_made} such outputs; 12 drawn at random, at most 2 per start image).\n"
             f"Under each output: the class both judges give it, and the confidence of judge 1 / judge 2.",
             fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.92))
p = os.path.join(D, "out", f"blends_{name}.png")
fig.savefig(p, dpi=110); print("wrote", p)
