"""D3: split the damage of a switched U-Net run into class change and confidence loss.
For each onset, from out/fmnist_net_switch_{tag}_outputs.npz: share of outputs whose classifier confidence is below 0.8,
and share whose predicted class differs from the class of the nearest training image."""
import json, os, sys
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.setdefault("FMNIST_ROOT", os.path.join(HERE, "data", "fashion_mnist"))
sys.path.insert(0, os.path.join(HERE, "..", "SmoothOperator", "experiments", "fmnist"))
import data as fm
from esf import load_reference
from classifier import SmallCNN

tag = sys.argv[1] if len(sys.argv) > 1 else "d3"; npc = int(sys.argv[2]) if len(sys.argv) > 2 else 0
names, class_idx = fm.parse_classes("Sneaker,Sandal,Shirt,Coat")
Y, lab = load_reference(class_idx, npc or None, 0); Yf = Y.reshape(len(Y), -1)
clf = SmallCNN(len(names)); ck = torch.load(os.path.join(HERE, "out", "fmnist_clf_sneaker-sandal-shirt-coat.pt"), map_location="cpu")
clf.load_state_dict(ck["state"]); clf.eval()
Z = np.load(os.path.join(HERE, "out", f"fmnist_net_switch_{tag}_outputs.npz")); S = json.load(open(os.path.join(HERE, "out", f"fmnist_net_switch_{tag}.json")))
out = []
with torch.no_grad():
    pY = torch.softmax(torch.cat([clf(Y[i:i + 2000].clamp(-1, 1)) for i in range(0, len(Y), 2000)]), 1); cY, yY = pY.max(1)
    for row in S["rows"]:
        x = torch.tensor(Z[f"k0_r{row['r0']:.3f}"].astype(np.float32)); n = len(x)
        prob = torch.softmax(clf(x.reshape(n, 1, 32, 32).clamp(-1, 1)), 1); conf, pred = prob.max(1)
        nn = torch.cdist(x, Yf).argmin(1); off = (pred != yY[nn]); lost = (pred == yY[nn]) & (conf < 0.8) & (cY[nn] >= 0.8)
        out.append(dict(r0=row["r0"], L=row["L"], low_conf=float((conf < 0.8).float().mean()), class_change=float(off.float().mean()),
                        conf_lost=float(lost.float().mean()), conf_med=float(conf.median()), same_nn=row["same_top1"]))
        print(f"onset {row['r0']:6.2f}: L {row['L']:.3f} | vs nearest image: class changed {out[-1]['class_change']:.3f}, confidence lost {out[-1]['conf_lost']:.3f}, "
              f"sum {out[-1]['class_change'] + out[-1]['conf_lost']:.3f} | same nearest image as exact {row['same_top1']:.2f}")
json.dump(out, open(os.path.join(HERE, "out", f"d3_split_{tag}.json"), "w"), indent=1)
