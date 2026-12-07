"""Tiny k-way CNN classifier on the same FashionMNIST subset, used to read off the mode proportions of samples.

    python experiments/fmnist/classifier.py --run experiments/sd_out/fmnist/<run>      # train / retrain
Trains for a few epochs (seconds on GPU, ~1 min on CPU), saves <run>/classifier.pt and reports test accuracy.
`mode_histogram(clf, x)` returns predicted-class counts for 32x32 padded samples in [-1, 1].
"""

import argparse
import json
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

import data
import store


class SmallCNN(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.f = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),     # 16
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),    # 8
            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Dropout(0.2), nn.Linear(128, k))

    def forward(self, x):
        return self.f(x)


def train_classifier(class_idx, device, epochs=3, batch=256, seed=0, max_train=None, log=print):
    torch.manual_seed(seed)
    xtr, ytr = data.load_subset(class_idx, "train")
    xte, yte = data.load_subset(class_idx, "test")
    if max_train:
        xtr, ytr = xtr[:max_train], ytr[:max_train]
    xtr, ytr, xte, yte = xtr.to(device), ytr.to(device), xte.to(device), yte.to(device)
    k = len(class_idx)
    clf = SmallCNN(k).to(device)
    opt = torch.optim.Adam(clf.parameters(), 2e-3)
    steps = epochs * ((len(xtr) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    t0 = time.time()
    for ep in range(epochs):
        clf.train()
        perm = torch.randperm(len(xtr), device=device)
        for i in range(0, len(xtr), batch):
            j = perm[i:i + batch]
            loss = F.cross_entropy(clf(xtr[j]), ytr[j])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
    acc = accuracy(clf, xte, yte)
    log(f"[clf] {k}-way classifier: {epochs} epochs on {len(xtr)} images, test acc {acc:.4f} ({time.time() - t0:.1f}s)")
    return clf.eval(), acc


@torch.no_grad()
def predict(clf, x, batch=1000):
    clf.eval()
    dev = next(clf.parameters()).device
    return torch.cat([clf(x[i:i + batch].to(dev)).argmax(1).cpu() for i in range(0, len(x), batch)])


def accuracy(clf, x, y):
    return (predict(clf, x) == y.cpu()).float().mean().item()


def mode_histogram(clf, x, k):
    return torch.bincount(predict(clf, x.clamp(-1, 1)), minlength=k)


def load_classifier(run_dir, device="cpu"):
    ck = store.load_torch(run_dir, "classifier.pt", map_location=device)
    clf = SmallCNN(ck["k"]).to(device)
    clf.load_state_dict(ck["state"])
    return clf.eval(), ck["test_acc"]


def save_classifier(clf, acc, run_dir, k):
    store.save_torch({"state": clf.state_dict(), "k": k, "test_acc": acc}, run_dir, "classifier.pt")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--run", required=True, help="run dir containing config.json")
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    cfg = store.load_json(a.run, "config.json")
    clf, acc = train_classifier(cfg["class_idx"], a.device, a.epochs)
    save_classifier(clf, acc, a.run, len(cfg["class_idx"]))
