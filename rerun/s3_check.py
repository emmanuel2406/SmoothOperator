"""Stop rule S3 in QUEUE_next.md part 2: under flips alone, do 3 or more of the 5 Q13 sets below 0.9 half-gaps have
L_flip under 0.08 at the peak of I_flip (K1's parabola, below 3 fine windows)? Prints one line per set. Exit 3 if S3 fires."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sets = sys.argv[1:] or ["tops4_d17", "shirt_pull_d17", "pull_coat_d17", "shirt_coat_d17", "tops5_d17"]
low = 0
for t in sets:
    d = json.load(open(os.path.join(HERE, "out", f"fmnist_cond_{t}.json"))); wf, h = d["windows"]["fine"], d["scales"]["h_fine"]
    rows = sorted([r for r in d["rows"] if r["kappa"] == 0.5 and r["r0"] < 3 * wf], key=lambda r: r["r0"])
    I = np.array([r["I_flip"] for r in rows]); j = int(I.argmax())
    Lf = rows[j]["L_flip"]; low += Lf < 0.08
    print(f"{t}: class window {d['windows']['class'] / h:.2f} h, peak {rows[j]['r0'] / h:.2f} h, I_flip {I[j]:.3f}, L_flip at the peak {Lf:.3f}")
print(f"{low} of {len(sets)} sets have L_flip under 0.08 at the peak: S3 {'fires' if low >= 3 else 'does not fire'}")
sys.exit(3 if low >= 3 else 0)
