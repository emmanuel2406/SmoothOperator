"""Stop rules S11 and S12 of QUEUE_next.md part 6, read from a saved theory/p6_fit.py log.
Usage: p6_stop.py S11|S12 LOG.  Exit 3 = rule fires, 0 = holds, 1 = SUM line missing."""
import re, sys

rule, log = sys.argv[1], sys.argv[2]
txt = open(log).read()
STAT = r"n\s+(\d+) mean ([+-][\d.]+) rms ([\d.]+) within 0\.03\s+(\d+)"
if rule == "S11":
    m = re.search(r"SUM new sets kmnist onset 0\.6 HB: " + STAT + r" \| H: " + STAT + r" \| family slope ([\d.]+) from the stored sets: " + STAT, txt)
    if not m: print("S11: no SUM line for new KMNIST sets at 0.6"); sys.exit(1)
    n, hb, h, k = int(m[1]), int(m[4]), int(m[8]), int(m[13])
    fire = hb * 9 <= 4 * n
    print(f"S11: line HB within 0.03 at 0.6 h in {hb} of {n} (mean {m[2]}, rms {m[3]}); line H {h} of {n}; line K ({m[9]}) {k} of {n} -> {'FIRES' if fire else 'holds'}")
elif rule == "S12":
    m = re.search(r"SUM new classifiers onset 0\.77 HB: " + STAT, txt)
    if not m: print("S12: no SUM line for new classifiers at 0.77"); sys.exit(1)
    n, hb = int(m[1]), int(m[4])
    d = re.search(r"SUM new classifiers onset 0\.77 change in flips against change in HB: n (\d+), within 0\.03 (\d+), correlation ([+-]?[\w.]+)", txt)
    fire = hb * 16 <= 7 * n
    print(f"S12: line HB within 0.03 at 0.77 h in {hb} of {n} (mean {m[2]}, rms {m[3]})" + (f"; change within 0.03 in {d[2]} of {d[1]}, correlation {d[3]}" if d else "") + f" -> {'FIRES' if fire else 'holds'}")
else:
    print("rule must be S11 or S12"); sys.exit(1)
sys.exit(3 if fire else 0)
