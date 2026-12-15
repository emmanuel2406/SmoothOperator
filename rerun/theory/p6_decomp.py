"""Part 6 desk check. Takes the classifier out of the flip count, from saved outputs only.
For each image set with saved outputs, at the stored onsets nearest 0.6 and 0.77 half-gaps (kappa 0.5, seed 0):
  clf    flips as counted: classifier(S-PL output) != classifier(exact output)
  nn     flips by nearest training image: true label of the S-PL output's nearest image != true label of the exact output's nearest image
  refmis classifier(exact output) != true label of its nearest image     outmis the same for the S-PL output
  cross  the S-PL output's two nearest images differ in class            dref   distance of the exact output to its nearest image, in half-gaps
q comes from theory/p5_qcurve.jsonl at the same onset. Writes theory/p6_decomp.jsonl.
ALT=<classifier prefix> rescored the same saved outputs with out/<prefix><names>.pt, with no sampler: rows tagged <tag>@<prefix> are appended to
theory/p6_decomp_alt.jsonl, with the rescored flip curve at every stored onset from 0.3 to 2 half-gaps. ONLY=<regex> picks sets."""
import glob, json, math, os, re, sys, numpy as np, torch
torch.set_num_threads(1); HERE = os.path.dirname(os.path.abspath(__file__)); RR = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(RR, "..", "SmoothOperator", "experiments", "fmnist"))
import data as fm
from esf import load_reference
from classifier import SmallCNN
ALT = os.environ.get("ALT", "")
Q = {r["tag"]: r for r in map(json.loads, open(os.path.join(HERE, "p5_qcurve.jsonl")))}
out = open(os.path.join(HERE, "p6_decomp_alt.jsonl" if ALT else "p6_decomp.jsonl"), "a" if ALT else "w"); ONLY = os.environ.get("ONLY", "")
for f in sorted(glob.glob(os.path.join(RR, "out", "fmnist_cond_*_d17*_outputs.npz"))):
    t = os.path.basename(f)[12:-12]; J = json.load(open(f[:-12] + ".json")); fam = "kmnist" if t.startswith("kmnist") else "mnist" if t.startswith("mnist") else "fmnist"
    if ONLY and not re.search(ONLY, t): continue
    os.environ["FMNIST_ROOT"] = os.path.join(RR, "data", {"mnist": "mnist", "kmnist": "kmnist"}.get(fam, "fashion_mnist"))
    _, cidx = fm.parse_classes(",".join(J["classes"])); Yi, lab = load_reference(cidx, J.get("n_ref"), J.get("seed", 0)); Y = Yi.reshape(len(Yi), -1).float(); lab = lab.numpy(); y2 = (Y ** 2).sum(1)
    if ALT:
        if re.search(r"_s\d$|_cL$", t): continue
        names, _ = fm.parse_classes(",".join(J["classes"])); cp = os.path.join(RR, "out", ALT + "-".join(n.lower().replace("/", "").replace(" ", "_") for n in names) + ".pt")
        if not os.path.exists(cp): continue
        clf = SmallCNN(len(cidx)); ck = torch.load(cp, map_location="cpu"); clf.load_state_dict(ck["state"]); clf.eval()
        with torch.no_grad(): rd = lambda a: torch.cat([clf(torch.from_numpy(a[i:i + 256]).float().reshape(-1, *Yi.shape[1:]).clamp(-1, 1)).argmax(1) for i in range(0, len(a), 256)]).numpy()
    h = J["scales"]["h_fine"]; z = np.load(f); rs = sorted({r["r0"] for r in J["rows"] if r["kappa"] == 0.5}); qr = Q.get(re.sub(r"_s\d$", "", t))
    for X in (0.6, 0.77):
        r0 = min(rs, key=lambda r: abs(math.log(r / (X * h)))); key = f"k0.5_r{r0:.3f}"
        if key + "_pred" not in z.files: continue
        pred, idx, rp = z[key + "_pred"], z[key + "_idx"], z[f"ref_r{r0:.3f}_pred"]
        if ALT: pred, rp = rd(z[key]), rd(z[f"ref_r{r0:.3f}"])
        ref = torch.from_numpy(z[f"ref_r{r0:.3f}"]).float().reshape(len(pred), -1)
        d2 = ((ref ** 2).sum(1, keepdim=True) - 2 * ref @ Y.T + y2[None]).clamp_min_(0); m = d2.min(1); lr = lab[m.indices.numpy()]; ls = lab[idx[:, 0]]; l2 = lab[idx[:, 1]]
        row = next(r for r in J["rows"] if r["kappa"] == 0.5 and r["r0"] == r0)
        o = dict(fam=fam, tag=t, k=len(cidx), acc=J.get("clf_acc"), X=X, x=r0 / h, clf=float((pred != rp).mean()), nn=float((ls != lr).mean()), refmis=float((rp != lr).mean()), outmis=float((pred != ls).mean()),
                 cross=float((ls != l2).mean()), dref=float(m.values.sqrt().median() / h), Lrow=row.get("L_flip"), q=float(np.interp(math.log(r0 / h), np.log(qr["xs"]), qr["q"])) if qr else None)
        if ALT:
            o["tag"] = t + "@" + ALT; o["acc"] = ck["acc"]
            if X == 0.6: o["curve"] = [(r / h, float((rd(z[f"k0.5_r{r:.3f}"]) != rd(z[f"ref_r{r:.3f}"])).mean())) for r in rs if 0.3 <= r / h <= 2.0 and f"k0.5_r{r:.3f}" in z.files]
        out.write(json.dumps(o) + "\n"); out.flush()
        print(f"{fam:6s} {t:26s} k {o['k']:2d} x {o['x']:.2f} q {o['q'] if o['q'] is None else round(o['q'], 3)} | clf {o['clf']:.3f} nn {o['nn']:.3f} | refmis {o['refmis']:.3f} outmis {o['outmis']:.3f} cross {o['cross']:.3f} dref {o['dref']:.2f}", flush=True)
print("DONE", flush=True)
