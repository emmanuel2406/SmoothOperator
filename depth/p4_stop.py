"""Stop rule S7 of QUEUE_next.md part 4. Exit 3 if it fires, 0 if not, 1 if a run is missing.

S7  The 4 easy many-class FashionMNIST sets of Q26 all land 0.02 or more above the class-doubt line 0.244 q + 0.027.
    q comes from theory/p4_cand.jsonl, computed from distances before the runs. Flips at the flips-only peak by the
    grid rule of p3_stop.py.
"""
import json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
src = open(os.path.join(HERE, "p3_stop.py")).read().split("rule = sys.argv[1]")[0]
ns = {"__file__": os.path.join(HERE, "p3_stop.py")}; exec(src, ns)
q = {}
for l in open(os.path.join(HERE, "theory", "p4_cand.jsonl")):
    d = json.loads(l)
    if d.get("n_ref") is None: q.setdefault(d["name"], d["q"])
above = 0
for t in ["no_shirt9", "no_shirt_pull8", "easy6", "easy5"]:
    f = os.path.join(HERE, "out", f"fmnist_cond_{t}_d17.json")
    if not os.path.exists(f): print(f"S7 {t}: missing"); sys.exit(1)
    cw, fl, first = ns["point"](f); line = 0.244 * q[t] + 0.027; ex = fl - line; above += ex >= 0.02
    print(f"S7 {t}: class window {cw:.2f} h, q {q[t]:.3f}, flips {fl:.3f}, class-doubt line {line:.3f}, excess {ex:+.3f}, "
          f"window curve {ns['curve'](cw) + 0.027:.3f}, limit first {first}")
print(f"S7: {above} of 4 sets 0.02 or more above the line; {'fires' if above == 4 else 'holds'}")
sys.exit(3 if above == 4 else 0)
