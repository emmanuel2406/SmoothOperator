"""Does a TRAINED denoiser compose? (follow-up to theory_compose.py / theory_findparts.py)

Same shared-parts data (10 classes x 10 styles, half of the pairs seen, 10 images per seen pair). Denoisers trained
with denoising score matching (EDM preconditioning, sigma log-uniform), then sampled with the same Heun PF-ODE:
  mlp_axis     one MLP on the whole vector, data in its natural (axis-aligned) coordinates
  mlp_rot      same, data randomly rotated (parts hidden)
  fact_true    sum of three MLPs, each sees and outputs only its own block (true class / style / image blocks)
  fact_rand    same with random blocks of the same sizes (architecture locality NOT aligned with the parts)
Checkpoints at several training lengths (memorisation usually grows with training). Judged as in theory_compose.py,
plus 'copy' (sample sits on a training point) and 'blurry' (neither part clean).
"""
import json, time
import numpy as np, torch, torch.nn as nn

DEV = "mps" if torch.backends.mps.is_available() else "cpu"
torch.manual_seed(0); rng = np.random.default_rng(0)
K, S, PER, IMG = 10, 10, 5, 10
N, STEPS = 2000, 120
seen = np.zeros((K, S), bool)
for c in range(K): seen[c, rng.choice(S, PER, replace=False)] = True
combos = np.argwhere(seen)
labc = np.repeat(combos[:, 0], IMG); labs = np.repeat(combos[:, 1], IMG); n = len(labc)
dim = K + S + n
CKPT = [2000, 8000, 30000]


def build(ac, as_, ai):
    Y = np.zeros((n, dim)); Y[np.arange(n), labc] = ac; Y[np.arange(n), K + labs] = as_; Y[np.arange(n), K + S + np.arange(n)] = ai
    return Y


def measure(x, ac, as_, ai, Y):
    def clean(C):
        s = np.sort(C, 1); return C.argmax(1), (s[:, -1] >= 0.9) & (s[:, -2] <= 0.1)
    c, cc = clean(x[:, :K] / ac); s, sc = clean(x[:, K:K + S] / as_)
    dn = np.sqrt(np.maximum((x ** 2).sum(1)[:, None] - 2 * x @ Y.T + (Y ** 2).sum(1)[None], 0)).min(1)
    copy = dn < 0.3 * ai
    both = cc & sc; un = both & ~seen[c, s]
    return dict(class_clean=float(cc.mean()), style_clean=float(sc.mean()), copy=float(copy.mean()),
                new_combo=float(un.mean()), new_combo_not_copy=float((un & ~copy).mean()),
                seen_not_copy=float((both & seen[c, s] & ~copy).mean()), blurry=float((~cc & ~sc).mean()),
                distinct_new_combos=int(len({(a, b) for a, b in zip(c[un], s[un])})), nn_median=float(np.median(dn)))


class MLP(nn.Module):
    def __init__(s, din, width=512, depth=3):
        super().__init__()
        s.emb = nn.Linear(16, width)
        s.inp = nn.Linear(din, width)
        s.hid = nn.ModuleList([nn.Linear(width, width) for _ in range(depth)])
        s.out = nn.Linear(width, din); nn.init.zeros_(s.out.weight); nn.init.zeros_(s.out.bias)
        s.freq = nn.Parameter(torch.randn(8) * 2, requires_grad=False)
    def forward(s, x, cn):
        e = cn[:, None] * s.freq[None]; e = s.emb(torch.cat([e.sin(), e.cos()], 1))
        h = torch.nn.functional.silu(s.inp(x) + e)
        for l in s.hid: h = h + torch.nn.functional.silu(l(h))
        return s.out(h)


class Fact(nn.Module):
    def __init__(s, blocks):
        super().__init__()
        s.B = [torch.tensor(B, dtype=torch.float32, device=DEV) for B in blocks]
        s.nets = nn.ModuleList([MLP(B.shape[1]) for B in blocks])
    def forward(s, x, cn):
        return sum(net(x @ B, cn) @ B.T for net, B in zip(s.nets, s.B))


class Full(nn.Module):
    def __init__(s): super().__init__(); s.net = MLP(dim, width=1024)
    def forward(s, x, cn): return s.net(x, cn)


def train_and_sample(model, X, sd, smax, Ymeas, R, ac, as_, ai, tag):
    opt = torch.optim.Adam(model.parameters(), 3e-4)
    T = torch.tensor(X, dtype=torch.float32, device=DEV)
    def D(x, s):                                   # s: tensor (B,)
        s = s[:, None]; cin = 1 / torch.sqrt(s * s + sd * sd)
        return sd * sd / (s * s + sd * sd) * x + s * sd * cin * model(x * cin, torch.log(s[:, 0]) / 4)
    out, step, t0 = {}, 0, time.time()
    for ck in CKPT:
        model.train()
        while step < ck:
            y = T[torch.randint(0, n, (512,), device=DEV)]
            s = torch.exp(torch.empty(512, device=DEV).uniform_(np.log(0.01), np.log(smax)))
            x = y + s[:, None] * torch.randn_like(y)
            w = (s * s + sd * sd) / (s * sd) ** 2
            loss = (w[:, None] * (D(x, s) - y) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); step += 1
        model.eval()
        sig = np.exp(np.linspace(np.log(smax), np.log(0.01), STEPS + 1))
        g = torch.Generator(device="cpu").manual_seed(1)
        x = T.mean(0) + smax * torch.randn(N, dim, generator=g).to(DEV)
        with torch.no_grad():
            for a, b in zip(sig[:-1], sig[1:]):
                f = lambda x, s: (x - D(x, torch.full((N,), s, device=DEV))) / s
                k1 = f(x, a); xe = x + (b - a) * k1; x = x + (b - a) * 0.5 * (k1 + f(xe, b))
        y = x.cpu().numpy() @ R.T
        m = measure(y, ac, as_, ai, Ymeas); m["loss"] = float(loss); out[ck] = m
        print(f"{tag:28s} step {ck:6d} ({time.time()-t0:4.0f}s) class_clean {m['class_clean']:.2f} style_clean {m['style_clean']:.2f} "
              f"copy {m['copy']:.2f} NEW COMBO {m['new_combo']:.3f} ({m['distinct_new_combos']}/50, not copy {m['new_combo_not_copy']:.3f}) "
              f"seen&new {m['seen_not_copy']:.2f} blurry {m['blurry']:.2f} nn {m['nn_median']:.2f}", flush=True)
    return out


import os, re
res = json.load(open("out/theory_learned.json")) if os.path.exists("out/theory_learned.json") else {}
# models finished before the pause (only in the log): recover them so they are skipped
if os.path.exists("out/theory_learned_part1.log"):
    for ln in open("out/theory_learned_part1.log"):
        m = re.match(r"(\S+) (\S+)\s+step\s+(\d+).*class_clean ([\d.]+) style_clean ([\d.]+) copy ([\d.]+) NEW COMBO ([\d.]+) \((\d+)/50, not copy ([\d.]+)\) seen&new ([\d.]+) blurry ([\d.]+) nn ([\d.]+)", ln)
        if m:
            v = list(map(float, m.groups()[3:]))
            res.setdefault(m[1], {}).setdefault(m[2], {})[m[3]] = dict(class_clean=v[0], style_clean=v[1], copy=v[2], new_combo=v[3],
                distinct_new_combos=int(v[4]), new_combo_not_copy=v[5], seen_not_copy=v[6], blurry=v[7], nn_median=v[8], from_log=True)
for name, (ac, as_, ai) in {"equal3": (3.0, 3.0, 1.0), "class4_style2": (4.0, 2.0, 1.0)}.items():
    Y = build(ac, as_, ai); sd = float(Y.std()); smax = 30 * float(np.sqrt(2 * (ac * ac + as_ * as_ + ai * ai)))
    I = np.eye(dim); Rr = np.linalg.qr(rng.standard_normal((dim, dim)))[0]
    true_blocks = [I[:, :K], I[:, K:K + S], I[:, K + S:]]
    Qr = np.linalg.qr(rng.standard_normal((dim, dim)))[0]; rand_blocks = np.split(Qr, np.cumsum([K, S]), axis=1)
    out = res.setdefault(name, {})
    for tag, model, R in [("mlp_axis", Full(), I), ("mlp_rot", Full(), Rr),
                          ("fact_true", Fact(true_blocks), I), ("fact_rand", Fact(rand_blocks), I)]:
        if len(out.get(tag, {})) == len(CKPT): print(f"{name} {tag}: done before the pause, skipped", flush=True); continue
        torch.manual_seed(0)
        out[tag] = train_and_sample(model.to(DEV), Y @ R, sd, smax, Y, R, ac, as_, ai, f"{name} {tag}")
        json.dump(res, open("out/theory_learned.json", "w"), indent=1)
print("DONE", flush=True)
