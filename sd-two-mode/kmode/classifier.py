"""Time-conditioned noisy-latent classifier q_phi(j | z_t, t) (Proposition 4).

Small ResNet on SD latents [4, 64, 64] with FiLM time conditioning and per-time-bin
temperature calibration. Torch-only, so it trains on Modal and evaluates locally on CPU.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def timestep_embedding(t: torch.Tensor, dim: int = 128) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = t.float()[:, None] * freqs[None]
    return torch.cat([a.sin(), a.cos()], dim=1)


class Block(nn.Module):
    def __init__(self, cin: int, cout: int, temb: int, down: bool):
        super().__init__()
        self.n1 = nn.GroupNorm(8, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.n2 = nn.GroupNorm(8, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.film = nn.Linear(temb, 2 * cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()
        self.down = down

    def forward(self, x, te):
        h = self.c1(F.silu(self.n1(x)))
        scale, shift = self.film(te)[:, :, None, None].chunk(2, dim=1)
        h = self.n2(h) * (1 + scale) + shift
        h = self.c2(F.silu(h))
        out = h + self.skip(x)
        return F.avg_pool2d(out, 2) if self.down else out


class NoisyLatentClassifier(nn.Module):
    def __init__(self, num_classes: int = 2, ch: tuple[int, ...] = (64, 128, 256, 256), temb: int = 256,
                 n_time_bins: int = 20, dropout: float = 0.0):
        super().__init__()
        self.temb = nn.Sequential(nn.Linear(128, temb), nn.SiLU(), nn.Linear(temb, temb))
        self.inp = nn.Conv2d(4, ch[0], 3, padding=1)
        blocks, cin = [], ch[0]
        for c in ch:                                   # 64 -> 32 -> 16 -> 8 -> 4
            blocks.append(Block(cin, c, temb, down=True))
            cin = c
        self.blocks = nn.ModuleList(blocks)
        self.head = nn.Sequential(nn.GroupNorm(8, cin), nn.SiLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(cin, num_classes))
        self.n_time_bins = n_time_bins
        self.register_buffer("log_temp", torch.zeros(n_time_bins))   # per-time-bin calibration

    def logits(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        te = self.temb(timestep_embedding(t))
        h = self.inp(z)
        for b in self.blocks:
            h = b(h, te)
        return self.head(h)

    def time_bin(self, t: torch.Tensor) -> torch.Tensor:
        return (t.long() * self.n_time_bins // 1000).clamp(0, self.n_time_bins - 1)

    def log_posterior(self, z: torch.Tensor, t) -> torch.Tensor:
        """Calibrated log q_phi(j | z_t, t), shape [B, J]."""
        if not torch.is_tensor(t) or t.dim() == 0:
            t = torch.full((z.shape[0],), int(t), device=z.device, dtype=torch.long)
        lg = self.logits(z, t) / self.log_temp[self.time_bin(t)].exp()[:, None]
        return lg.log_softmax(dim=1)


def train_classifier(latents: torch.Tensor, labels: torch.Tensor, abar: torch.Tensor, steps: int = 6000,
                     batch: int = 256, lr: float = 2e-4, val_frac: float = 0.1, seed: int = 0,
                     device: str = "cuda", log=print, ch: tuple[int, ...] = (64, 128, 256, 256),
                     dropout: float = 0.0, weight_decay: float = 1e-4, flip: bool = False
                     ) -> tuple[NoisyLatentClassifier, dict]:
    """latents: [M, 4, 64, 64] clean SD latents z0 (scaled); labels: [M] component index.

    Cross-entropy on forward-noised z_t with t ~ U{0..999} (Prop. 4), then per-time-bin
    temperature calibration on a held-out split. Returns (model, report).
    """
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(latents), generator=g)
    n_val = int(len(latents) * val_frac)
    vi, ti = perm[:n_val], perm[n_val:]
    Xtr, Ytr = latents[ti].to(device).float(), labels[ti].to(device)
    Xva, Yva = latents[vi].to(device).float(), labels[vi].to(device)
    abar = abar.to(device).float()
    J = int(labels.max()) + 1
    model = NoisyLatentClassifier(num_classes=J, ch=ch, dropout=dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    def noised(X, idx, t):
        a = abar[t][:, None, None, None]
        return a.sqrt() * X[idx] + (1 - a).sqrt() * torch.randn_like(X[idx])

    model.train()
    for step in range(steps):
        idx = torch.randint(0, len(Xtr), (batch,), device=device)
        t = torch.randint(0, 1000, (batch,), device=device)
        x = noised(Xtr, idx, t)
        if flip:                                  # horizontal flip: label-preserving for cat/dog photos
            m = torch.rand(batch, device=device) < 0.5
            x = torch.where(m[:, None, None, None], x.flip(-1), x)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = F.cross_entropy(model.logits(x, t), Ytr[idx])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 500 == 0:
            log(f"step {step} loss {loss.item():.4f}")

    # calibration: per time bin, fit a temperature on held-out noised latents (several noise draws)
    model.eval()
    report = {"bins": [], "config": {"ch": list(ch), "dropout": dropout, "weight_decay": weight_decay,
                                     "flip": flip, "steps": steps, "n_train": len(Xtr), "n_val": len(Xva)}}
    with torch.no_grad():                         # train vs val accuracy at low noise (overfitting check)
        tl = torch.randint(0, 50, (min(len(Xtr), 2048),), device=device)
        it = torch.arange(len(tl), device=device)
        report["train_acc_t_lt_50"] = (model.logits(noised(Xtr, it, tl), tl).argmax(1) == Ytr[it]).float().mean().item()
    with torch.no_grad():
        for b in range(model.n_time_bins):
            lo, hi = b * 1000 // model.n_time_bins, (b + 1) * 1000 // model.n_time_bins
            L, Y = [], []
            for _ in range(4):
                t = torch.randint(lo, hi, (len(Xva),), device=device)
                L.append(model.logits(noised(Xva, torch.arange(len(Xva), device=device), t), t).float())
                Y.append(Yva)
            L, Y = torch.cat(L), torch.cat(Y)
            temps = torch.exp(torch.linspace(-2, 2, 81, device=device))
            nll = torch.stack([F.cross_entropy(L / T, Y) for T in temps])
            best = int(nll.argmin())
            model.log_temp[b] = temps[best].log()
            p = (L / temps[best]).softmax(1)
            conf, pred = p.max(1)
            # 10-bin expected calibration error
            ece = 0.0
            edges = torch.linspace(0, 1, 11, device=device)
            for k in range(10):
                m = (conf > edges[k]) & (conf <= edges[k + 1])
                if m.any():
                    ece += m.float().mean().item() * abs((pred[m] == Y[m]).float().mean().item() - conf[m].mean().item())
            report["bins"].append({"t_range": [lo, hi], "temp": temps[best].item(), "nll": nll[best].item(),
                                   "nll_uncalibrated": F.cross_entropy(L, Y).item(),
                                   "acc": (pred == Y).float().mean().item(), "ece": ece})
    return model, report


# ---------------------------------------------------------------------------------------------
# Head on frozen SD-UNet features: q_phi(j | z_t, t) = softmax(head(pool(mid_block(z_t, t, "")), t))
# ---------------------------------------------------------------------------------------------
class FeatureHead(nn.Module):
    def __init__(self, feat_dim: int = 1280, num_classes: int = 2, hidden: int = 512, dropout: float = 0.3,
                 n_time_bins: int = 20):
        super().__init__()
        self.norm = nn.LayerNorm(feat_dim)
        self.net = nn.Sequential(nn.Linear(feat_dim + 128, hidden), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, num_classes))
        self.n_time_bins = n_time_bins
        self.register_buffer("log_temp", torch.zeros(n_time_bins))
        # log(pi_true / pi_train): corrects a class-rebalanced training set back to the true priors
        self.register_buffer("log_prior_shift", torch.zeros(num_classes))

    def logits(self, f: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([self.norm(f.float()), timestep_embedding(t)], 1))

    def time_bin(self, t: torch.Tensor) -> torch.Tensor:
        return (t.long() * self.n_time_bins // 1000).clamp(0, self.n_time_bins - 1)

    def log_posterior(self, f: torch.Tensor, t) -> torch.Tensor:
        if not torch.is_tensor(t) or t.dim() == 0:
            t = torch.full((f.shape[0],), int(t), device=f.device, dtype=torch.long)
        lg = self.logits(f, t) / self.log_temp[self.time_bin(t)].exp()[:, None] + self.log_prior_shift
        return lg.log_softmax(dim=1)


def train_feature_head(F_: torch.Tensor, T_: torch.Tensor, Y_: torch.Tensor, latent_id: torch.Tensor,
                       steps: int = 4000, batch: int = 512, lr: float = 1e-3, val_frac: float = 0.1,
                       seed: int = 0, device: str = "cuda", log=print) -> tuple[FeatureHead, dict]:
    """F_: [M, D] cached features of noised latents at timesteps T_ [M], labels Y_ [M].
    Validation split is by latent_id (all noise draws of a latent go to the same side)."""
    g = torch.Generator().manual_seed(seed)
    ids = latent_id.unique()
    val_ids = ids[torch.randperm(len(ids), generator=g)[: int(len(ids) * val_frac)]]
    is_val = torch.isin(latent_id, val_ids)
    Ftr, Ttr, Ytr = F_[~is_val].to(device).float(), T_[~is_val].to(device), Y_[~is_val].to(device)
    Fva, Tva, Yva = F_[is_val].to(device).float(), T_[is_val].to(device), Y_[is_val].to(device)
    J = int(Y_.max()) + 1
    model = FeatureHead(feat_dim=F_.shape[1], num_classes=J).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    model.train()
    for step in range(steps):
        i = torch.randint(0, len(Ftr), (batch,), device=device)
        loss = F.cross_entropy(model.logits(Ftr[i], Ttr[i]), Ytr[i])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0:
            log(f"head step {step} loss {loss.item():.4f}")
    model.eval()
    report = {"bins": [], "n_train": int((~is_val).sum()), "n_val": int(is_val.sum())}
    with torch.no_grad():
        lo_tr = Ttr < 50
        report["train_acc_t_lt_50"] = (model.logits(Ftr[lo_tr], Ttr[lo_tr]).argmax(1) == Ytr[lo_tr]).float().mean().item()
        for b in range(model.n_time_bins):
            m = model.time_bin(Tva) == b
            L, Y = model.logits(Fva[m], Tva[m]), Yva[m]
            temps = torch.exp(torch.linspace(-2, 2, 81, device=device))
            nll = torch.stack([F.cross_entropy(L / T, Y) for T in temps])
            best = int(nll.argmin())
            model.log_temp[b] = temps[best].log()
            p = (L / temps[best]).softmax(1)
            conf, pred = p.max(1)
            ece, edges = 0.0, torch.linspace(0, 1, 11, device=device)
            for k in range(10):
                mm = (conf > edges[k]) & (conf <= edges[k + 1])
                if mm.any():
                    ece += mm.float().mean().item() * abs((pred[mm] == Y[mm]).float().mean().item() - conf[mm].mean().item())
            lo, hi = b * 1000 // model.n_time_bins, (b + 1) * 1000 // model.n_time_bins
            report["bins"].append({"t_range": [lo, hi], "n": int(m.sum()), "temp": temps[best].item(),
                                   "nll": nll[best].item(), "acc": (pred == Y).float().mean().item(), "ece": ece})
        # held-out accuracy at low noise (gate), overall and between the first two classes
        lo = Tva < 100
        L = model.logits(Fva[lo], Tva[lo])
        report["val_acc_t_lt_100"] = (L.argmax(1) == Yva[lo]).float().mean().item()
        if J > 2:
            pm = Yva[lo] < 2
            report["val_pair_acc_t_lt_100"] = (L[pm][:, :2].argmax(1) == Yva[lo][pm]).float().mean().item()
        report["max_ece"] = max(b["ece"] for b in report["bins"])
    return model, report
