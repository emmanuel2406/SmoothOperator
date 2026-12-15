"""Do the parts need to be spatially separate? Two-digit images where the right digit is slid K pixels over the left one
(canvas 28 x (56 - K), pixelwise max). K = 0 is the original setup. Plain whole-image U-Net, 12k steps, same recipe.
Judged by two MLP judges (left digit, right digit) trained on overlapped composites of all 100 pairs from the MNIST
judge's digit pool (disjoint from training digits); their reading of the TRAINING images is the reference. Usage: python compose_overlap.py K"""
import sys, json, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
K = int(sys.argv[1]); SEED = int(sys.argv[2]) if len(sys.argv) > 2 else 0; DIM = float(sys.argv[3]) if len(sys.argv) > 3 else 1.0; TAG = f"{K}" if SEED == 0 else f"{K}_seed{SEED}"; TAG += "" if DIM == 1.0 else f"_dim{DIM:g}"
exec(open("compose_images.py").read().split("class FiLMConv")[0])
W = 56 - K
def overlap(Z):
    out = np.zeros((len(Z), 28, W), np.float32); out[:, :, :28] = Z[:, :, :28]
    out[:, :, 28 - K:] = np.maximum(out[:, :, 28 - K:], DIM * Z[:, :, 28:]); return out
X = overlap(X); Xho = overlap(Xho)
flat = X.reshape(n, -1); sd = float(flat.std())
M = float(np.median(np.sqrt(((Xho.reshape(len(Xho), -1)[:, None] - flat[None]) ** 2).sum(-1)).min(1)))
T = torch.tensor(X, device=DEV)[:, None]
print(f"K={K}: {n} training images 28x{W}, M = {M:.2f}, sd = {sd:.3f}", flush=True)
import os
from sklearn.neural_network import MLPClassifier
JP = f"out/overlap_judge_{K}" + ("" if DIM == 1.0 else f"_dim{DIM:g}") + ".pkl"
if os.path.exists(JP): jl, jr = pickle.load(open(JP, "rb"))
else:   # judges for the left / right digit of an OVERLAPPED composite, trained on all 100 pairs from the judge's digit pool
    jr_ = np.random.default_rng(5); jpool = [p[500:2500] for p in perm]
    a, b = jr_.integers(0, 10, 30000), jr_.integers(0, 10, 30000)
    Z = np.concatenate([Xall[[jr_.choice(jpool[c]) for c in a]], Xall[[jr_.choice(jpool[c]) for c in b]]], 2)
    Zo = overlap(Z).reshape(len(Z), -1)
    jl = MLPClassifier(hidden_layer_sizes=(512,), max_iter=40, random_state=0).fit(Zo[:27000], a[:27000])
    jr = MLPClassifier(hidden_layer_sizes=(512,), max_iter=40, random_state=0).fit(Zo[:27000], b[:27000])
    print(f"overlap judges: held-out accuracy left {jl.score(Zo[27000:], a[27000:]):.3f} right {jr.score(Zo[27000:], b[27000:]):.3f}", flush=True)
    pickle.dump((jl, jr), open(JP, "wb"))
def judge_k(x):
    x = np.clip(x.reshape(-1, 28, W), 0, 1)
    pl = jl.predict_proba(x.reshape(len(x), -1)); pr = jr.predict_proba(x.reshape(len(x), -1))
    cl, cr = pl.argmax(1), pr.argmax(1); conf = (pl.max(1) > 0.9) & (pr.max(1) > 0.9)
    xf = x.reshape(len(x), -1)
    dn = np.sqrt(np.maximum((xf ** 2).sum(1)[:, None] - 2 * xf @ flat.T + (flat ** 2).sum(1)[None], 0)).min(1)
    copy = dn < 0.3 * M; new = conf & ~seen[cl, cr]
    return dict(confident=float(conf.mean()), copy=float(copy.mean()), new_pair=float(new.mean()),
                seen_pair_not_copy=float((conf & seen[cl, cr] & ~copy).mean()), unseen_share=float(new.sum() / max(conf.sum(), 1)),
                distinct_new_pairs=int(len({(a, b) for a, b in zip(cl[new], cr[new])})), nn_over_M=float(np.median(dn) / M),
                label_match=None)
ref = judge_k(X); pl = jl.predict(np.clip(X, 0, 1).reshape(n, -1)); pr = jr.predict(np.clip(X, 0, 1).reshape(n, -1))
ref["label_match"] = float(((pl == lab[:, 0]) & (pr == lab[:, 1])).mean())
print(f"training images under the judge: confident {ref['confident']:.2f}, both labels right {ref['label_match']:.2f}, unseen share {ref['unseen_share']:.3f} (misreads)", flush=True)
unet_src = open("compose_unet.py").read().split('exec(open("compose_images.py").read().split("class FiLMConv")[0])')[1].split("res, grids = {}, {}")[0]
unet_src = unet_src.replace("torch.randn(NS, 1, 28, 56,", "torch.randn(NS, 1, 28, W,")
exec(unet_src)
torch.manual_seed(SEED); model = Split("full").to(DEV); opt = torch.optim.Adam(model.parameters(), 2e-4); D = precond(model); t0 = time.time()
model.train()
for step in range(12000):
    y = T[torch.randint(0, n, (64,), device=DEV)]
    s = torch.exp(torch.randn(64, device=DEV) * 1.2 - 1.2)
    w = (s ** 2 + sd ** 2) / (s * sd) ** 2
    loss = (w.view(-1, 1, 1, 1) * (D(y + s.view(-1, 1, 1, 1) * torch.randn_like(y), s) - y) ** 2).mean()
    opt.zero_grad(); loss.backward(); opt.step()
    if step % 3000 == 2999: print(f"step {step+1} loss {float(loss.detach()):.3f} ({time.time()-t0:.0f}s)", flush=True)
model.eval(); torch.save(model.state_dict(), f"out/compose_overlap_{TAG}.pt")
with torch.no_grad(): xs = sample(D, seed=1 + SEED)
r = judge_k(xs)
print(f"K={K} dim {DIM} seed {SEED} plain U-Net 12k: unseen share {r['unseen_share']:.3f} new {r['new_pair']:.3f} ({r['distinct_new_pairs']}/50) conf {r['confident']:.2f} "
      f"copy {r['copy']:.3f} seen&new {r['seen_pair_not_copy']:.2f} nn/M {r['nn_over_M']:.2f}", flush=True)
json.dump(dict(K=K, M=M, train_ref=ref, unet_full=r), open(f"out/compose_overlap_{TAG}.json", "w"), indent=1)
np.save(f"out/compose_overlap_{TAG}_samples.npy", xs[:32])
print("DONE", flush=True)
