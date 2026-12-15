"""Stop rules S5 and S6 of QUEUE_next.md part 3. Exit 3 if the rule fires, 0 if not.

S5  The 11 MNIST sets of Q19: flips at the flips-only peak miss the hierarchy curve exp(-1.00 - 1.98 c) - 0.003 by more
    than 0.03 in 4 sets or more. c = class window in half-gaps. The curve is fixed from theory/p3_curve.log.
S6  Sets with a class window of 1.1 half-gaps or more among Q20's 4 large sets (seeds 0 to 2) and all 10 classes
    (seeds 0 to 3): L_flip passes 0.1 at or before the flips-only peak in 2 of 3 seeds or more.
Peak and limit-first as in theory/p3_curve.py: grid argmax of I_flip below 3 fine windows at kappa 0.5.
"""
import glob, json, math, os, re, sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
curve = lambda c: math.exp(-1.00 - 1.98 * c) - 0.003


def point(f):
    d = json.load(open(f)); h = d["scales"]["h_fine"]
    rr = [r for r in d["rows"] if r["kappa"] == 0.5 and r["r0"] < 3 * d["windows"]["fine"] and "L_flip" in r]
    if not rr: return None
    b = max(rr, key=lambda r: r["I_flip"]); cr = [r["r0"] for r in rr if r["L_flip"] > 0.1]
    return d["windows"]["class"] / h, b["L_flip"], bool(cr and min(cr) <= b["r0"])


rule = sys.argv[1]
if rule == "S5":
    tags = ["49", "35", "38", "23", "58", "79", "17", "479", "3589", "13579", "all10"]
    miss = 0
    for t in tags:
        f = os.path.join(OUT, f"fmnist_cond_mnist_{t}_d17.json")
        if not os.path.exists(f): print(f"S5 mnist_{t}: missing"); sys.exit(1)
        cw, fl, first = point(f); ex = fl - curve(cw); miss += abs(ex) > 0.03
        print(f"S5 mnist_{t}: class window {cw:.2f} h, flips {fl:.3f}, curve {curve(cw):.3f}, excess {ex:+.3f}, limit first {first}")
    print(f"S5: {miss} of {len(tags)} sets miss by over 0.03; {'fires' if miss >= 4 else 'holds'}")
    sys.exit(3 if miss >= 4 else 0)
if rule == "S6":
    fire = False
    for base in ["tops_shoes7", "no_trouser_bag8", "shoes_tops6", "tops5_bag", "all10"]:
        fs = [f for f in glob.glob(os.path.join(OUT, f"fmnist_cond_{base}_d17*.json")) if re.search(rf"{base}_d17(_s\d)?\.json$", f)]
        pts = [p for p in map(point, sorted(fs)) if p]
        if not pts: print(f"S6 {base}: no runs"); continue
        cw = sum(p[0] for p in pts) / len(pts); n1 = sum(p[2] for p in pts)
        hit = cw >= 1.1 and n1 >= 2 and n1 / len(pts) >= 2 / 3; fire |= hit
        print(f"S6 {base}: class window {cw:.2f} h, flips {' '.join(f'{p[1]:.3f}' for p in pts)}, limit first {n1} of {len(pts)}{' FIRES' if hit else ''}")
    print(f"S6: {'fires' if fire else 'holds'}")
    sys.exit(3 if fire else 0)
sys.exit(2)
