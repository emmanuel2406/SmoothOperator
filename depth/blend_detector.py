"""Blend detector shared by fmnist_validity.py and t9_blend_validity.py.

A small CNN separates real images from pixel blends of nearest same-class neighbours (weight on the neighbour uniform in
[0.05, 0.5]). Its raw 0.5 threshold moves from one training run to the next, so I use an ensemble of three and report
two calibrated numbers against unseen real images:
    passes   share of a group scoring above the threshold that 90% of unseen real images pass
    auc      P(an unseen real image scores above a member of the group); 0.5 means the group cannot be told from real
"""
import numpy as np, torch, torch.nn.functional as F


def flat(t): return t.reshape(len(t), -1).float()


@torch.no_grad()
def nearest_other(X, dev):
    """index of and distance to the nearest other image in X"""
    A = flat(X).to(dev); n2 = (A ** 2).sum(1); idx, dist = [], []
    for i in range(0, len(A), 1024):
        d2 = (n2[i:i + 1024, None] - 2 * A[i:i + 1024] @ A.T + n2[None]).clamp_min(0)
        d2[torch.arange(len(d2)), torch.arange(i, i + len(d2))] = float("inf")
        v, j = d2.min(1); idx.append(j.cpu()); dist.append(v.sqrt().cpu())
    return torch.cat(idx), torch.cat(dist)


def blend_pairs(X, Xl, k, lam, dev):
    """blend of each image with its nearest same-class neighbour; lam is a number or a function n -> weights"""
    out, dist = [], []
    for c in range(k):
        Xc = X[Xl == c]; j, d = nearest_other(Xc, dev)
        w = lam(len(Xc)) if callable(lam) else torch.full((len(Xc),), float(lam))
        out.append((1 - w[:, None, None, None]) * Xc + w[:, None, None, None] * Xc[j]); dist.append(d)
    return torch.cat(out), torch.cat(dist)


def train_on(real, make_fake, dev, SmallCNN, seeds=(0, 1, 2), epochs=8):
    """ensemble of small CNNs, real images against make_fake(generator); returns the mean P(real) as a function"""
    nets = []
    for s in seeds:
        torch.manual_seed(s); g = torch.Generator().manual_seed(s)
        B = make_fake(g)
        xa = torch.cat([real, B]); ya = torch.cat([torch.ones(len(real)), torch.zeros(len(B))]).long()
        net = SmallCNN(2).to(dev); opt = torch.optim.Adam(net.parameters(), 1e-3)
        for ep in range(epochs):
            net.train(); pm = torch.randperm(len(xa))
            for i in range(0, len(xa), 256):
                j = pm[i:i + 256]; loss = F.cross_entropy(net(xa[j].to(dev)), ya[j].to(dev))
                opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        nets.append(net.eval())

    @torch.no_grad()
    def score(X):
        if len(X) == 0: return torch.zeros(0)
        return torch.stack([torch.cat([torch.softmax(n(X[i:i + 1000].clamp(-1, 1).float().to(dev)), 1)[:, 1].cpu() for i in range(0, len(X), 1000)]) for n in nets]).mean(0)
    return score


def train_detector(H1, H1l, k, dev, SmallCNN, seeds=(0, 1, 2), epochs=8):
    """real images H1 against pixel blends of nearest same-class neighbours in H1, weight uniform in [0.05, 0.5]"""
    return train_on(H1, lambda g: blend_pairs(H1, H1l, k, lambda n: 0.05 + 0.45 * torch.rand(n, generator=g), dev)[0], dev, SmallCNN, seeds, epochs)


class Yardstick:
    """calibration against the scores of unseen real images"""
    def __init__(self, real_scores, pass_rate=0.9):
        self.real = np.sort(real_scores.numpy()); self.thr = float(np.quantile(self.real, 1 - pass_rate))

    def passes(self, s): return float((s > self.thr).float().mean()) if len(s) else float("nan")

    def auc(self, s):
        if len(s) == 0: return float("nan")
        v = s.numpy(); below = np.searchsorted(self.real, v, side="left"); ties = np.searchsorted(self.real, v, side="right") - below
        return float(1 - (below + 0.5 * ties).mean() / len(self.real))      # P(real > member) + half of ties
