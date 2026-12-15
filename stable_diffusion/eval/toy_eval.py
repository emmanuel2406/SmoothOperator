"""Phase 0b evaluation (local CPU): MNIST feature KID + mode proportions.

Input: results/toy/samples.pt (from `modal volume get kmode-toy samples.pt results/toy/`).
Trains a small MNIST classifier once (cached) for features and digit labels.
Acceptance (paper Phase 0): KID(mixture, two-class model) within the seed-to-seed
KID(two-class seed a, seed b).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from eval.metrics import bootstrap_prop, kid  # noqa: E402

OUT = Path("results/toy")


class MnistNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(128, 10)

    def forward(self, x):
        h = self.f(x)
        return self.head(h), h


def mnist_tensors(train: bool):
    from torchvision import datasets
    ds = datasets.MNIST(str(OUT / "mnist"), train=train, download=True)
    X = F.pad(ds.data.float().div(127.5).sub(1)[:, None], (2, 2, 2, 2), value=-1.0)
    return X, ds.targets


def get_classifier() -> MnistNet:
    path = OUT / "mnist_clf.pt"
    net = MnistNet()
    if path.exists():
        net.load_state_dict(torch.load(path))
        return net.eval()
    X, Y = mnist_tensors(True)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    g = torch.Generator().manual_seed(0)
    for epoch in range(2):
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 256):
            idx = perm[i:i + 256]
            loss = F.cross_entropy(net(X[idx])[0], Y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        print(f"mnist clf epoch {epoch} loss {loss.item():.3f}")
    Xt, Yt = mnist_tensors(False)
    with torch.no_grad():
        acc = (net(Xt)[0].argmax(1) == Yt).float().mean().item()
    print(f"mnist clf test acc {acc:.4f}")
    torch.save(net.state_dict(), path)
    return net.eval()


def main():
    d = torch.load(OUT / "samples.pt")
    digits = tuple(d["digits"])
    net = get_classifier()
    Xt, Yt = mnist_tensors(False)
    real = Xt[(Yt == digits[0]) | (Yt == digits[1])]
    sets = {k: d[k].float().clamp(-1, 1) for k in ("cond_mixture", "cond_labelfirst", "uncond_a", "uncond_b")}
    sets["real_test"] = real
    feats, labels = {}, {}
    with torch.no_grad():
        for k, x in sets.items():
            lo, h = net(x)
            feats[k], labels[k] = h, lo.argmax(1)
    # standardize features with real-data statistics so the cubic KID kernel is well scaled
    mu, sd = feats["real_test"].mean(0), feats["real_test"].std(0) + 1e-6
    feats = {k: (v - mu) / sd for k, v in feats.items()}

    summary = {"digits": digits, "lambda": d["lambda"].tolist(), "mode_stats": {}, "kid": {}}
    for k in sets:
        is0 = labels[k] == digits[0]
        off = ~((labels[k] == digits[0]) | (labels[k] == digits[1]))
        summary["mode_stats"][k] = {f"frac_{digits[0]}": bootstrap_prop(is0[~off].float()),
                                    "off_mode_rate": bootstrap_prop(off.float())}
    pairs = [("uncond_a", "uncond_b"), ("cond_mixture", "uncond_a"), ("cond_mixture", "uncond_b"),
             ("cond_labelfirst", "uncond_a"), ("cond_labelfirst", "uncond_b"), ("cond_mixture", "cond_labelfirst"),
             ("cond_mixture", "real_test"), ("uncond_a", "real_test"), ("uncond_b", "real_test")]
    for a, b in pairs:
        summary["kid"][f"{a}__vs__{b}"] = kid(feats[a], feats[b])
    # Bayes posterior at the end vs the classifier's digit
    w = d["cond_mixture_final_w"]
    agree = (w.argmax(1) == (labels["cond_mixture"] == digits[1]).long()).float()
    summary["final_bayes_vs_classifier_agreement"] = bootstrap_prop(agree)
    seed_gap = summary["kid"]["uncond_a__vs__uncond_b"]["kid_x1e3"]
    summary["acceptance"] = {
        "seed_to_seed_kid_x1e3": seed_gap,
        "mixture_vs_target_kid_x1e3": [summary["kid"]["cond_mixture__vs__uncond_a"]["kid_x1e3"],
                                       summary["kid"]["cond_mixture__vs__uncond_b"]["kid_x1e3"]],
    }
    summary["acceptance"]["pass"] = max(summary["acceptance"]["mixture_vs_target_kid_x1e3"]) <= max(
        seed_gap, 0) + 2 * summary["kid"]["uncond_a__vs__uncond_b"]["std_x1e3"]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary["acceptance"], indent=2))
    print(json.dumps(summary["mode_stats"], indent=1))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, k in zip(axes, ("cond_mixture", "cond_labelfirst", "uncond_a", "uncond_b")):
        grid = sets[k][:64].view(8, 8, 32, 32).permute(0, 2, 1, 3).reshape(256, 256)
        ax.imshow(grid, cmap="gray", vmin=-1, vmax=1)
        ax.set_title(k, loc="left", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT / "samples.png", dpi=150)
    plt.close(fig)
    tr = d["cond_mixture_traces"]                 # [N, 64, 2]
    fig, ax = plt.subplots(figsize=(6, 3))
    for b in range(16):
        ax.plot(tr[:, b, 0].numpy(), color="#257de0", lw=1, alpha=0.6)
    ax.set_xlabel("sampler step (t = 999 → 0)")
    ax.set_ylabel(f"Bayes-tracked w(digit {digits[0]})")
    ax.set_title("MNIST mixture sampler: posterior traces (16 samples)", loc="left", fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "traces.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
