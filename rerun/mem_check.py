"""Memorisation check of a U-Net checkpoint (D2): sample from pure noise on the CPU and count copies of training images.
copy ratio rho = distance to the nearest training image / distance between the two nearest training images; copy if rho < 0.025.
Appends {steps, share, rho_med, rho_q90} to out/mem_check_{name}.jsonl."""
import argparse, json, os, sys, time
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
import data as fm
from esf import load_reference
from model import Denoiser, sample_ode

p = argparse.ArgumentParser()
p.add_argument("--name", default="mem"); p.add_argument("--n_per_class", type=int, default=100)
p.add_argument("--classes", default="Sneaker,Sandal,Shirt,Coat"); p.add_argument("--n", type=int, default=64); p.add_argument("--steps", type=int, default=18)
a = p.parse_args(); T0 = time.time()
ck = torch.load(os.path.join(HERE, "out", f"fmnist_net_{a.name}.pt"), map_location="cpu")
net = Denoiser(num_labels=0, ch=tuple(ck.get("ch", (64, 128, 128))), blocks=1, dropout=ck["dropout"]); net.load_state_dict(ck["ema"]); net.eval().requires_grad_(False)
names, class_idx = fm.parse_classes(a.classes)
Y, _ = load_reference(class_idx, a.n_per_class, 0); Yf = Y.reshape(len(Y), -1)
with torch.no_grad():
    x = sample_ode(lambda x, t: net.denoiser(x, t), a.n, steps=a.steps, seed=1, device="cpu").reshape(a.n, -1)
    d = torch.cdist(x, Yf); dd, idx = d.topk(2, largest=False)
    rho = dd[:, 0] / (Yf[idx[:, 0]] - Yf[idx[:, 1]]).norm(dim=1).clamp_min(1e-8)
rec = dict(steps=ck["steps"], share=float((rho < 0.025).float().mean()), rho_med=float(rho.median()), rho_q90=float(rho.quantile(0.9)),
           rho_q10=float(rho.quantile(0.1)), share_third=float((rho < 1 / 3).float().mean()), secs=round(time.time() - T0))
open(os.path.join(HERE, "out", f"mem_check_{a.name}.jsonl"), "a").write(json.dumps(rec) + "\n"); print(rec, flush=True)
