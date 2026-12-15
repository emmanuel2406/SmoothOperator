"""Class window in half-gaps against depth (QUEUE_next.md part 2). Same training sets as the hierarchy runs, distances only:
h = half the median same-class nearest-neighbour distance, class window = onset where the posterior share of the source's
class at x = y0 + r Z crosses (1 + 1/k)/2. Usage: cw_depth.py L:M:ratio:seed ..."""
import json, math, os, sys, time
import numpy as np, torch
torch.set_num_threads(1); D, B = 32, 2; HERE = os.path.dirname(os.path.abspath(__file__))


def hierarchy(L, M, R, seed):
    g = torch.Generator().manual_seed(2000 + seed); unit = lambda *s: torch.randn(*s, D, generator=g) / math.sqrt(D)
    centre = torch.zeros(*([B] * (L - 1)), D)
    for q in range(1, L):
        u = unit(*([B] * q)); centre = centre + R ** (L - q) * u.reshape(*([B] * q), *([1] * (L - 1 - q)), D)
    up = unit(*([B] * (L - 1)), M); k = B ** (L - 1)
    return (centre[..., None, :] + up).reshape(-1, D).double(), torch.arange(k).repeat_interleave(M), k


def crossing(rs, vs, level):
    for i in range(len(rs) - 1, 0, -1):
        if vs[i] < level <= vs[i - 1]:
            f = (level - vs[i]) / (vs[i - 1] - vs[i]); return float(math.exp(math.log(rs[i]) + f * (math.log(rs[i - 1]) - math.log(rs[i]))))


for cfg in sys.argv[1:]:
    T0 = time.time(); L, M, R, s = cfg.split(":"); L, M, R, s = int(L), int(M), float(R), int(s)
    Y, lab, k = hierarchy(L, M, R, s); N = len(Y); y2 = (Y ** 2).sum(1); sq = lambda x: ((x ** 2).sum(1, keepdim=True) - 2 * x @ Y.T + y2[None]).clamp_min_(0)
    g = torch.Generator().manual_seed(5 + s); pr = torch.randperm(N, generator=g)[:512]; fine = []
    for pc in pr.split(128):
        d = sq(Y[pc]); d[torch.arange(len(pc)), pc] = float("inf")
        fine.append(torch.where(lab[pc][:, None] == lab[None], d, torch.full_like(d, float("inf"))).min(1).values.sqrt())
    h = float(torch.cat(fine).median()) / 2; n = 256; src = torch.randint(0, N, (n,), generator=g); Z = torch.randn(n, D, generator=g, dtype=torch.float64)
    y0, c0 = Y[src], lab[src]; rg = np.geomspace(0.4 * h, 3 * h, 24); wf, wc = [], []
    for r in rg:
        w = torch.softmax(-sq(y0 + r * Z) / (2 * r * r), 1); wf.append(float(w[torch.arange(n), src].mean())); wc.append(float((w * (lab[None] == c0[:, None])).sum(1).mean()))
    f, c = crossing(rg, wf, 0.5), crossing(rg, wc, (1 + 1 / k) / 2)
    print(f"L{L} M{M} R{R:g} s{s}: N {N} h {h:.3f} fine {f / h:.2f} h class {c / h:.2f} h = {c / f:.2f} fw ({time.time() - T0:.0f}s)", flush=True)
    open(os.path.join(HERE, "cw_depth.jsonl"), "a").write(json.dumps(dict(L=L, M=M, ratio=R, seed=s, h=h, fine_h=f / h, cls_h=c / h)) + "\n")
print("DONE", flush=True)
