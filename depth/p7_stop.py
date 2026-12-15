"""Stop rules S13 and S14 of QUEUE_next.md part 7, read from a saved theory/p7_rule.py log.
Usage: p7_stop.py S13|S14 LOG.  Exit 3 = rule fires, 0 = holds, 1 = SUM line missing."""
import re, sys

rule, log = sys.argv[1], sys.argv[2]
txt = open(log).read()
if rule == "S13":
    m = re.search(r"SUM blind rule HB: n (\d+), flips over 0\.12 in (\d+), max ([\d.]+), loss of I median ([\d.]+) max ([\d.]+) \| fixed 0\.77: flips over 0\.12 in (\d+), max ([\d.]+)", txt)
    if not m: print("S13: no SUM blind rule line"); sys.exit(1)
    n, over = int(m[1]), int(m[2])
    fire = over * 13 >= 4 * n
    print(f"S13: the rule leaves {over} of {n} blind sets above 12% flips (max {m[3]}, loss of I median {m[4]} max {m[5]}); fixed 0.77 leaves {m[6]} (max {m[7]}) -> {'FIRES' if fire else 'holds'}")
elif rule == "S14":
    m = re.search(r"SUM seed means kmnist onset 0\.77 HB: n (\d+), within 0\.03 (\d+), mean ([+-][\d.]+), 0\.03 or more above the line (\d+)(.*)", txt)
    if not m: print("S14: no SUM seed means kmnist line at 0.77"); sys.exit(1)
    n, above = int(m[1]), int(m[4])
    fire = above * 6 >= 4 * n
    print(f"S14: KMNIST seed means at 0.77 h: {m[2]} of {n} within 0.03, mean {m[3]}, {above} at 0.03 or more above line HB;{m[5]} -> {'FIRES' if fire else 'holds'}")
else:
    print("rule must be S13 or S14"); sys.exit(1)
sys.exit(3 if fire else 0)
