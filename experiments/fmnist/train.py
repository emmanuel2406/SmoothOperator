"""Train a small EDM-preconditioned UNet on a k-class FashionMNIST subset (no text conditioning).

    python experiments/fmnist/train.py --classes "Sandal,Sneaker,Ankle boot"              # unconditional k-mode mixture
    python experiments/fmnist/train.py --classes "Trouser,Bag" --cond label               # + class-index embedding / CFG
    python experiments/fmnist/train.py --classes "Sandal,Sneaker" --steps 300 --device cpu --batch 32   # smoke test

Convention: VE x_t = x_0 + sqrt(t) z, PF-ODE dx/dt = -1/2 s_t(x), s_t = (D_t - x)/t (see model.py).
Outputs in experiments/sd_out/fmnist/<run>/: config.json, ema.pt (EMA weights, used for sampling), model.pt,
last.pt (resume state), grid_step*.png (EMA samples, fixed seed), classifier.pt, samples_*.png/pt, metrics.json.

Template credit: training-loop structure follows https://github.com/Xilillusion/Diffusion-Model_Fashion-MNIST
(Yingwen Liu, 2025; no license file, so nothing is copied).
"""

import argparse
import copy
import json
import math
import os
import time

import torch

import classifier as C
import data
import store
from model import SIGMA_DATA, Denoiser, count_params, edm_loss
from esf import load_reference
from sample import evaluate, generate, save_grid

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

p = argparse.ArgumentParser()
p.add_argument("--classes", default="Sandal,Sneaker,Ankle boot", help="comma-separated FashionMNIST class names (k >= 2)")
p.add_argument("--cond", choices=["none", "label"], default="none",
               help="none: unconditional over the union of the classes; label: class-index embedding + null token")
p.add_argument("--p_uncond", type=float, default=0.1, help="cond=label: label dropout to the null token (enables CFG)")
p.add_argument("--steps", type=int, default=20000)
p.add_argument("--batch", type=int, default=128)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--warmup", type=int, default=500)
p.add_argument("--ema", type=float, default=0.999)
p.add_argument("--ch", type=int, nargs=3, default=[64, 128, 128], help="UNet widths at 32/16/8 px")
p.add_argument("--blocks", type=int, default=1, help="res blocks per level")
p.add_argument("--dropout", type=float, default=0.1)
p.add_argument("--n_per_class", type=int, default=None,
               help="train on only this many images per class (small -> the net memorises; proposal 4.3 'less regularised')")
p.add_argument("--wd", type=float, default=0.0, help="AdamW weight decay (more -> smoother learned score)")
p.add_argument("--hflip", action="store_true", help="random horizontal flips (off: keeps the data distribution exact)")
p.add_argument("--grid_every", type=int, default=2000)
p.add_argument("--ckpt_every", type=int, default=5000)
p.add_argument("--log_every", type=int, default=200)
p.add_argument("--sample_steps", type=int, default=18, help="Heun steps for grids and the final evaluation")
p.add_argument("--eval_n", type=int, default=2000, help="ODE samples for the final mode histogram (0 = skip eval)")
p.add_argument("--clf_epochs", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--run", default=None, help="run name (default: <classes>_<cond>)")
p.add_argument("--out", default=os.path.join(_REPO, "experiments", "sd_out", "fmnist"))
p.add_argument("--resume", action="store_true", help="continue from <run>/last.pt if it exists")
p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
p.add_argument("--no_amp", action="store_true", help="disable bf16 autocast on CUDA")
p.add_argument("--compile", action="store_true", help="torch.compile the UNet for training")
args = p.parse_args()

names, class_idx = data.parse_classes(args.classes)
k = len(names)
run = args.run or "-".join(n.lower().replace("/", "").replace(" ", "_") for n in names) + f"_{args.cond}"
run_dir = os.path.join(args.out, run)
os.makedirs(run_dir, exist_ok=True)
dev = torch.device(args.device)
torch.manual_seed(args.seed)
if dev.type == "cuda":
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
amp = dev.type == "cuda" and not args.no_amp

xtr, ytr = load_reference(class_idx, args.n_per_class, args.seed)  # same subset the ESF uses with --n_ref
xte, yte = data.load_subset(class_idx, "test")
counts = torch.bincount(ytr, minlength=k)
cfg = {
    "classes": names, "class_idx": class_idx, "k": k, "cond": args.cond,
    "train_counts": counts.tolist(), "train_proportions": (counts / counts.sum()).tolist(),
    "n_train": len(xtr), "n_test": len(xte), "image": [1, 32, 32], "pad": 2, "pixel_range": [-1, 1],
    "ch": args.ch, "blocks": args.blocks, "sigma_data": SIGMA_DATA,
    "convention": "VE x_t = x_0 + sqrt(t) z; sigma = sqrt(t); PF-ODE dx/dt = -1/2 s_t(x); s_t = (D_t(x) - x)/t",
    "template": "https://github.com/Xilillusion/Diffusion-Model_Fashion-MNIST (structure only, no license, no code copied)",
    "args": vars(args),
}

model = Denoiser(num_labels=k if args.cond == "label" else 0, ch=tuple(args.ch), blocks=args.blocks,
                 dropout=args.dropout).to(dev)
ema = copy.deepcopy(model).eval().requires_grad_(False)
n_params = count_params(model)
cfg["params"] = n_params
print(f"[fmnist] run={run_dir}\n[fmnist] classes={names} (k={k}, cond={args.cond}) n_train={len(xtr)} "
      f"proportions={[round(v, 3) for v in cfg['train_proportions']]}")
print(f"[fmnist] UNet params: {n_params:,} ({n_params / 1e6:.2f}M)  device={dev}  amp_bf16={amp}", flush=True)
store.save_json(cfg, run_dir, "config.json", sync=True)

opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
step, history = 0, []
if args.resume and store.exists(run_dir, "last.pt"):
    st = store.load_torch(run_dir, "last.pt", map_location=dev)
    model.load_state_dict(st["model"]), ema.load_state_dict(st["ema"]), opt.load_state_dict(st["opt"])
    step, history = st["step"], st["history"]
    torch.set_rng_state(st["rng"])
    print(f"[fmnist] resumed at step {step}")
fwd = torch.compile(model) if args.compile else model
xtr, ytr = xtr.to(dev), ytr.to(dev)
xte_eval, yte_eval = xte[:1000].to(dev), yte[:1000].to(dev)


@torch.no_grad()
def test_loss(m):
    """EDM loss of the EMA model on 1000 test images with a fixed noise draw."""
    state = torch.get_rng_state(), (torch.cuda.get_rng_state(dev) if dev.type == "cuda" else None)
    torch.manual_seed(1234)
    if dev.type == "cuda":
        torch.cuda.manual_seed(1234)
    with torch.autocast("cuda", torch.bfloat16, enabled=amp):
        lab = yte_eval if args.cond == "label" else None
        v = sum(edm_loss(m, xte_eval[i:i + 250], None if lab is None else lab[i:i + 250]).item()
                for i in range(0, 1000, 250)) / 4
    torch.set_rng_state(state[0])
    if state[1] is not None:
        torch.cuda.set_rng_state(state[1], dev)
    return v


def snapshot(tag):
    x = generate(ema, 64, args.sample_steps, seed=0, device=dev)
    save_grid(x, os.path.join(run_dir, f"grid_{tag}.png"), nrow=8)
    if args.cond == "label":  # one row per class, plus the null token in the grid above
        lab = torch.arange(k).repeat_interleave(8)
        save_grid(generate(ema, 8 * k, args.sample_steps, seed=0, device=dev, label=lab),
                  os.path.join(run_dir, f"grid_{tag}_cond.png"), nrow=8)


def save_state():
    store.save_torch({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                      "history": history, "rng": torch.get_rng_state()}, run_dir, "last.pt", sync=False)
    store.save_torch(model.state_dict(), run_dir, "model.pt", sync=False)
    store.save_torch(ema.state_dict(), run_dir, "ema.pt")  # commits the Volume (on Modal)


t0, run_loss, n_loss = time.time(), 0.0, 0
step0 = step
model.train()
while step < args.steps:
    idx = torch.randint(0, len(xtr), (args.batch,), device=dev)
    x0 = xtr[idx]
    if args.hflip:
        flip = torch.rand(args.batch, device=dev) < 0.5
        x0 = torch.where(flip[:, None, None, None], x0.flip(-1), x0)
    lab = None
    if args.cond == "label":
        lab = torch.where(torch.rand(args.batch, device=dev) < args.p_uncond, torch.full_like(ytr[idx], k), ytr[idx])
    for g in opt.param_groups:
        g["lr"] = args.lr * min(1.0, (step + 1) / args.warmup)
    with torch.autocast("cuda", torch.bfloat16, enabled=amp):
        loss = edm_loss(fwd, x0, lab)
    opt.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    opt.step()
    step += 1
    decay = min(args.ema, (1 + step) / (10 + step))
    with torch.no_grad():
        for pe, pm in zip(ema.parameters(), model.parameters()):
            pe.lerp_(pm, 1 - decay)
        for be, bm in zip(ema.buffers(), model.buffers()):
            be.copy_(bm)
    run_loss, n_loss = run_loss + loss.item(), n_loss + 1

    if step % args.log_every == 0 or step == args.steps:
        el = time.time() - t0
        rate = (step - step0) / el
        print(f"[fmnist] step {step:6d}/{args.steps}  loss {run_loss / n_loss:.4f}  {rate:.1f} it/s  "
              f"elapsed {el / 60:.1f} min  eta {(args.steps - step) / rate / 60:.1f} min", flush=True)
        history.append({"step": step, "loss": run_loss / n_loss, "time_s": el})
        run_loss, n_loss = 0.0, 0
    if step % args.grid_every == 0 or step == args.steps:
        model.eval()
        tl = test_loss(ema)
        history.append({"step": step, "test_loss_ema": tl})
        snapshot(f"step{step:06d}")
        print(f"[fmnist]   test loss (EMA) {tl:.4f}; grid saved", flush=True)
        model.train()
    if step % args.ckpt_every == 0 or step == args.steps:
        save_state()

train_min = (time.time() - t0) / 60
print(f"[fmnist] training done: {step - step0} steps in {train_min:.1f} min", flush=True)
save_state()
mpath = os.path.join(run_dir, "metrics.json")
metrics = store.load_json(run_dir, "metrics.json") if os.path.exists(mpath) else {}
metrics.update({"params": n_params, "train_minutes": train_min, "history": history, "device": str(dev),
                "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None})
store.save_json(metrics, run_dir, "metrics.json", sync=True)

if args.eval_n:
    snapshot("final")
    clf = C.train_classifier(class_idx, dev, epochs=args.clf_epochs)
    C.save_classifier(clf[0], clf[1], run_dir, k)
    evaluate(ema, cfg, run_dir, dev, n=args.eval_n, steps=args.sample_steps, seed=0, clf=clf)
    if args.cond == "label":
        evaluate(ema, cfg, run_dir, dev, n=args.eval_n, steps=args.sample_steps, seed=0, clf=clf, conditional=True)
print(f"[fmnist] outputs in {run_dir}")
