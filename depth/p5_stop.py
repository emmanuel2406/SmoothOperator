"""Stop rules S9 and S10 of QUEUE_next.md part 5. Exit 3 if the rule fires, 0 if not, 1 if the check cannot run.

S9   After Q32: the line "SUM fmnist line H" of theory/p5_fit.py has 5 or fewer of 9 sets within 0.03 at 0.6 half-gaps.
S10  After Q33: the line "SUM mnist line O" has 5 or fewer of 9 within 0.03 at 0.77 half-gaps, or a mean residual at
     0.77 beyond +-0.02.
Reads theory/p5_qcurve.jsonl as the last p5_qcurve.py run left it. Saves the full p5_fit.py output to
theory/p5_fit_<rule>.log. Never sets FREEZE.
"""
import os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
rule = sys.argv[1]
if rule not in ("S9", "S10"): sys.exit(2)
env = {k: v for k, v in os.environ.items() if k != "FREEZE"}
p = subprocess.run([sys.executable, os.path.join(HERE, "theory", "p5_fit.py")], capture_output=True, text=True, env=env, cwd=HERE)
open(os.path.join(HERE, "theory", f"p5_fit_{rule}.log"), "w").write(p.stdout + p.stderr)
if p.returncode: print(f"{rule}: p5_fit.py failed, exit {p.returncode}"); sys.exit(1)
fam, line = ("fmnist", "H") if rule == "S9" else ("mnist", "O")
m = re.search(rf"SUM {fam}\s+line {line}: n (\d+) \| within 0.03 at 0.6 h: (\d+), at 0.77 h: (\d+) \| mean resid at 0.77 ([+-]?[\d.]+)", p.stdout)
if not m: print(f"{rule}: no SUM {fam} line {line} in p5_fit.py output"); sys.exit(1)
n, in6, in7, mr = int(m[1]), int(m[2]), int(m[3]), float(m[4])
print(f"{rule}: {m[0].strip()}")
if n != 9: print(f"{rule}: expected 9 new sets, found {n}"); sys.exit(1)
fire = in6 <= 5 if rule == "S9" else (in7 <= 5 or abs(mr) > 0.02)
print(f"{rule}: {'fires' if fire else 'holds'}")
sys.exit(3 if fire else 0)
