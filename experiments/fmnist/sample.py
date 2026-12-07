"""Deterministic PF-ODE sampling from a trained FashionMNIST run, plus the mode histogram.

    python experiments/fmnist/sample.py --run experiments/sd_out/fmnist/<run> --n 2000 --steps 18 --seed 0
    python experiments/fmnist/sample.py --run ... --cfg 2.0          # cond=label runs only: classifier-free guidance

Writes <run>/samples_<tag>.png (grid), <run>/samples_<tag>.pt (all samples, 32x32 padded, [-1, 1]) and
updates <run>/metrics.json with the predicted-class histogram of the samples vs. the training proportions.
Same seed, steps and solver give the same samples (the initial noise is drawn on CPU).

For gating experiments, load the model and wrap its denoiser:
    model, cfg = load_run(run_dir, device)
    D = lambda x, t: my_gate(model.denoiser(x, t), x, t)
    x = sample_ode(D, n, steps=18, seed=0, device=device)
"""

import argparse
import json
import os

import torch

import classifier as C
import data
import store
from model import Denoiser, sample_ode

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None


def load_run(run_dir, device="cpu", ckpt="ema.pt"):
    cfg = store.load_json(run_dir, "config.json")
    model = Denoiser(num_labels=cfg["k"] if cfg["cond"] == "label" else 0, ch=tuple(cfg["ch"]),
                     blocks=cfg["blocks"], dropout=0.0)
    model.load_state_dict(store.load_torch(run_dir, ckpt))
    return model.to(device).eval(), cfg


def save_grid(x, path, nrow=None, pad=2):
    """x: [N, 1, H, W] in [-1, 1] -> PNG grid (padding of the 32x32 canvas is cropped)."""
    x = data.unpad(x.detach().float().cpu().clamp(-1, 1), pad)
    n, _, h, w = x.shape
    nrow = nrow or int(n ** 0.5 + 0.999)
    rows = (n + nrow - 1) // nrow
    canvas = torch.ones(rows * (h + 2) + 2, nrow * (w + 2) + 2)
    for i in range(n):
        r, c = divmod(i, nrow)
        canvas[2 + r * (h + 2): 2 + r * (h + 2) + h, 2 + c * (w + 2): 2 + c * (w + 2) + w] = (x[i, 0] + 1) / 2
    img = (canvas.numpy() * 255).round().astype("uint8")
    Image.fromarray(img, mode="L").resize((img.shape[1] * 3, img.shape[0] * 3), Image.NEAREST).save(path)


@torch.no_grad()
def generate(model, n, steps, seed, solver="heun", device="cpu", batch=500, label=None, cfg=1.0):
    """n samples in chunks; chunk j uses seed + j, so results depend only on (n, batch, seed)."""
    flags = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    was_training = model.training
    model.eval()
    out = []
    try:
        for j, i in enumerate(range(0, n, batch)):
            m = min(batch, n - i)
            lab = None if label is None else label[i:i + m].to(device)
            D = lambda x, t: model.denoiser(x, t, lab, cfg)
            out.append(sample_ode(D, m, steps, seed + j, solver, device=device).cpu())
    finally:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = flags
        model.train(was_training)
    return torch.cat(out)


def evaluate(model, cfg, run_dir, device, n=1000, steps=18, seed=0, solver="heun", guidance=1.0, tag=None,
             clf=None, conditional=False, log=print):
    """Unconditional samples by default (null token for cond=label runs). conditional=True or guidance != 1
    draws balanced labels 0..k-1 (cond=label runs only)."""
    k = cfg["k"]
    label = None
    if cfg["cond"] == "label" and (conditional or guidance != 1.0):
        label = torch.arange(n) % k
    x = generate(model, n, steps, seed, solver, device, label=label, cfg=guidance)
    tag = tag or f"{solver}{steps}_s{seed}" + (f"_cond_cfg{guidance:g}" if label is not None else "")
    save_grid(x[:100], os.path.join(run_dir, f"samples_{tag}.png"), nrow=10)
    store.save_torch(x.half(), run_dir, f"samples_{tag}.pt", sync=False)
    if clf is None:
        if store.exists(run_dir, "classifier.pt"):
            clf, acc = C.load_classifier(run_dir, device)
        else:
            clf, acc = C.train_classifier(cfg["class_idx"], device, log=log)
            C.save_classifier(clf, acc, run_dir, k)
    else:
        clf, acc = clf
    hist = C.mode_histogram(clf, x, k).tolist()
    p_gen = [h / n for h in hist]
    p_train = cfg["train_proportions"]
    tv = 0.5 * sum(abs(a - b) for a, b in zip(p_gen, p_train))
    res = {"tag": tag, "n": n, "conditional": label is not None, "steps": steps, "solver": solver, "seed": seed, "cfg": guidance,
           "classes": cfg["classes"], "counts": hist, "p_gen": p_gen, "p_train": p_train, "tv": tv,
           "classifier_test_acc": acc}
    log(f"[eval] {tag}: n={n}")
    for name, c, pg, pt in zip(cfg["classes"], hist, p_gen, p_train):
        log(f"[eval]   {name:12s} {c:6d}  p_gen={pg:.3f}  p_train={pt:.3f}")
    log(f"[eval]   TV(p_gen, p_train) = {tv:.4f}   (classifier test acc {acc:.4f})")
    metrics = store.load_json(run_dir, "metrics.json", default={}) if os.path.exists(os.path.join(run_dir, "metrics.json")) else {}
    metrics.setdefault("eval", {})[tag] = res
    store.save_json(metrics, run_dir, "metrics.json", sync=True)
    return res


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True)
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--steps", type=int, default=18)
    p.add_argument("--solver", choices=["heun", "euler"], default="heun")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--cfg", type=float, default=1.0, help="guidance weight (cond=label runs; 1 = no guidance)")
    p.add_argument("--conditional", action="store_true", help="cond=label runs: sample balanced labels, not the null token")
    p.add_argument("--ckpt", default="ema.pt")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    model, cfg = load_run(a.run, a.device, a.ckpt)
    evaluate(model, cfg, a.run, a.device, a.n, a.steps, a.seed, a.solver, a.cfg, conditional=a.conditional)
