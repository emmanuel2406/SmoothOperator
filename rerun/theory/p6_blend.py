"""Part 6 desk check: how the cached classifier reads blends of training images, with no sampler.
For 512 training images a of each set: b = nearest image of another class, c = nearest image of a's class.
  cross_t  classifier((1-t) a + t b) != class(a), for t = 0.1 .. 0.5      same  classifier((a + c) / 2) != class(a)      train  classifier(a) != class(a)
Reads data and out/<prefix><names>.pt only. Writes theory/p6_blend.jsonl. CAND="name=classes;..." with FMNIST_ROOT and CLF_PREFIX does sets not yet run.
ALT=<classifier prefix> appends rows tagged <tag>@<prefix> for the stored sets that have a classifier under that prefix."""
import glob, json, os, re, sys, numpy as np, torch
torch.set_num_threads(1); HERE = os.path.dirname(os.path.abspath(__file__)); RR = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(RR, "..", "SmoothOperator", "experiments", "fmnist"))
import data as fm
from esf import load_reference
from classifier import SmallCNN
TS = (0.1, 0.2, 0.3, 0.4, 0.5)


@torch.no_grad()
def blend(classes, n_ref, prefix):
    names, cidx = fm.parse_classes(classes); k = len(cidx); p = os.path.join(RR, "out", prefix + "-".join(n.lower().replace("/", "").replace(" ", "_") for n in names) + ".pt")
    if not os.path.exists(p): return None
    clf = SmallCNN(k); ck = torch.load(p, map_location="cpu"); clf.load_state_dict(ck["state"]); clf.eval()
    Yi, lab = load_reference(cidx, n_ref, 0); Y = Yi.reshape(len(Yi), -1).float(); y2 = (Y ** 2).sum(1); g = torch.Generator().manual_seed(3); src = torch.randperm(len(Y), generator=g)[:512]
    d2 = ((Y[src] ** 2).sum(1, keepdim=True) - 2 * Y[src] @ Y.T + y2[None]); d2[torch.arange(len(src)), src] = float("inf"); same = lab[src][:, None] == lab[None]
    b = torch.where(same, torch.full_like(d2, float("inf")), d2).argmin(1); c = torch.where(same, d2, torch.full_like(d2, float("inf"))).argmin(1)
    pred = lambda x: clf(x.reshape(-1, *Yi.shape[1:]).clamp(-1, 1)).argmax(1); a = Y[src]; la = lab[src]
    o = dict(k=k, acc=ck["acc"], train=float((pred(a) != la).float().mean()), same=float((pred((a + Y[c]) / 2) != la).float().mean()))
    for t in TS: o[f"cross_{t}"] = float((pred((1 - t) * a + t * Y[b]) != la).float().mean())
    o["gap_ratio"] = float((d2[torch.arange(len(src)), b].sqrt() / d2[torch.arange(len(src)), c].sqrt()).median()); return o


out = open(os.path.join(HERE, os.environ.get("OUT", "p6_blend.jsonl")), "a" if os.environ.get("CAND") or os.environ.get("ALT") else "w"); jobs = []
if os.environ.get("CAND"):
    fam = os.path.basename(os.environ["FMNIST_ROOT"].rstrip("/")).replace("fashion_mnist", "fmnist")
    for a in os.environ["CAND"].split(";"):
        name, spec = a.split("=", 1); nref = None
        if "@" in name: name, nref = name.split("@"); nref = int(nref)
        jobs.append((fam, name, spec, nref, os.environ.get("CLF_PREFIX", fam + "_clf_")))
else:
    for f in sorted(glob.glob(os.path.join(RR, "out", "fmnist_cond_*_d17*_outputs.npz"))):
        t = os.path.basename(f)[12:-12]; J = json.load(open(f[:-12] + ".json")); fam = "kmnist" if t.startswith("kmnist") else "mnist" if t.startswith("mnist") else "fmnist"
        if re.search(r"_s\d$", t) or (os.environ.get("ALT") and t.endswith("_cL")) or (os.environ.get("ONLY") and not re.search(os.environ["ONLY"], t)): continue
        jobs.append((fam, t + ("@" + os.environ["ALT"] if os.environ.get("ALT") else ""), ",".join(J["classes"]), J.get("n_ref"), os.environ.get("ALT") or ("fmnist_clfL_" if t.endswith("_cL") else fam + "_clf_")))
for fam, t, spec, nref, prefix in jobs:
    os.environ["FMNIST_ROOT"] = os.path.join(RR, "data", {"mnist": "mnist", "kmnist": "kmnist"}.get(fam, "fashion_mnist"))
    o = blend(spec, nref, prefix)
    if o is None: print(f"{fam:6s} {t:26s} no classifier at prefix {prefix}", flush=True); continue
    o.update(fam=fam, tag=t); out.write(json.dumps(o) + "\n"); out.flush()
    print(f"{fam:6s} {t:26s} k {o['k']:2d} acc {o['acc']:.3f} | train {o['train']:.3f} same {o['same']:.3f} | cross " + " ".join(f"{t_}:{o[f'cross_{t_}']:.3f}" for t_ in TS) + f" | gap ratio {o['gap_ratio']:.2f}", flush=True)
print("DONE", flush=True)
