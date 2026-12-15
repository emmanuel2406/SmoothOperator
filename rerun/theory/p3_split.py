"""Part 3 desk check. Splits flips at the flips-only peak (kappa 0.5, seed 0, saved outputs) by the true labels of the
output's two nearest training images: cross-class pair, or same-class pair. A flip inside a same-class pair is the
classifier changing its mind between two images of one class. Reads saved outputs only."""
import glob, json, os, sys, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); RR = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(RR, "..", "SmoothOperator", "experiments", "fmnist"))
import data as fm
from esf import load_reference
for f in sorted(glob.glob(os.path.join(RR, "out", "fmnist_cond_*_d17*_outputs.npz"))):
    t = os.path.basename(f)[12:-12]; J = json.load(open(f[:-12] + ".json"))
    os.environ["FMNIST_ROOT"] = os.path.join(RR, "data", "mnist" if t.startswith("mnist") else "fashion_mnist")
    _, cidx = fm.parse_classes(",".join(J["classes"])); _, lab = load_reference(cidx, J.get("n_ref"), 0); lab = lab.numpy()
    rr = [r for r in J["rows"] if r["kappa"] == 0.5 and r["r0"] < 3 * J["windows"]["fine"]]
    b = max(rr, key=lambda r: r.get("I_flip", r["I"])); z = np.load(f); key = f"k0.5_r{b['r0']:.3f}"
    pred, idx, rp = z[key + "_pred"], z[key + "_idx"], z[f"ref_r{b['r0']:.3f}_pred"]
    l1, l2 = lab[idx[:, 0]], lab[idx[:, 1]]; cross = l1 != l2; flip = pred != rp
    same_flip = flip & ~cross; ref_wrong = same_flip & (rp != l1); out_wrong = same_flip & (pred != l1)
    print(f"{t:20s} acc {J['clf_acc']:.3f} cw {J['windows']['class'] / J['scales']['h_fine']:.2f} h | flips {flip.mean():.3f} = cross-pair {(flip & cross).mean():.3f} + same-pair {same_flip.mean():.3f} "
          f"(reference misread {ref_wrong.mean():.3f}, output misread {out_wrong.mean():.3f}) | cross pairs {cross.mean():.3f} flip rate in them {flip[cross].mean() if cross.any() else 0:.2f}", flush=True)
