"""Turn sd_critical_windows.py CSVs into critical windows and a commitment tree (stdlib only).

    python experiments/analyze_windows.py experiments/sd_out/windows_A.csv [experiments/sd_out/windows_B.csv]

Protocol A: for each (leaf, reverse prompt, tree level), the retention curve against r = sigma/alpha,
and its halfway point between the clean value (r = 0) and the large-r plateau.
Protocol B: for each leaf pair, the switch noise level r at which P(result looks like A) = 1/2.
Leaves are then merged bottom-up, closest pair (latest commitment) first.  If commitment follows
the semantic tree, the merge order is (labrador, poodle) -> + cat -> + helicopter.
"""

import csv
import math
import sys
from collections import defaultdict

# level -> leaf -> node name; CLIP's distractor labels are mapped onto the tree where they fit
NODE = {
    "L1": {"helicopter": "vehicle", "cat": "animal", "labrador": "animal", "poodle": "animal", "other_dog": "animal"},
    "L2": {"helicopter": "vehicle", "cat": "cat", "labrador": "dog", "poodle": "dog", "other_dog": "dog"},
    "L3": {"helicopter": "helicopter", "cat": "cat", "labrador": "labrador", "poodle": "poodle"},
}
LEVEL_NAME = {"L1": "vehicle vs animal", "L2": "cat vs dog", "L3": "breed"}
# levels at which a leaf actually splits from something (helicopter only has the top split)
LEVELS_OF = {"helicopter": ["L1"], "cat": ["L1", "L2"], "labrador": ["L1", "L2", "L3"], "poodle": ["L1", "L2", "L3"]}


def halfway(rs, ys, top, bottom):
    """r where a curve decreasing in r crosses (top+bottom)/2; log-linear interpolation."""
    target = (top + bottom) / 2
    pts = sorted(zip(rs, ys))
    for (r1, y1), (r2, y2) in zip(pts, pts[1:]):
        if (y1 - target) * (y2 - target) <= 0 and y1 != y2 and r1 > 0:
            f = (y1 - target) / (y1 - y2)
            return math.exp(math.log(r1) + f * (math.log(r2) - math.log(r1)))
    return float("nan")


def analyze_A(path):
    rows = list(csv.DictReader(open(path)))
    clean = defaultdict(list)   # leaf -> top labels of the source images
    curves = defaultdict(list)  # (leaf, rev) -> [(r, top)]
    for row in rows:
        if row["rev"] == "none":
            clean[row["leaf"]].append(row["top"])
        else:
            curves[(row["leaf"], row["rev"])].append((float(row["r"]), row["top"]))
    print("Protocol A: forward-reverse retention windows")
    print(f"{'leaf':<11} {'reverse':<8} {'level':<18} {'clean':>6} {'plateau':>8} {'r_half':>7}")
    out = {}
    for (leaf, rev), pts in sorted(curves.items()):
        by_r = defaultdict(list)
        for r, top in pts:
            by_r[r].append(top)
        rs = sorted(by_r)
        for lv in LEVELS_OF[leaf]:
            want = NODE[lv].get(leaf)
            keep = lambda tops: sum(NODE[lv].get(t) == want for t in tops) / len(tops)
            ys = [keep(by_r[r]) for r in rs]
            top_ = keep(clean[leaf]) if clean[leaf] else 1.0
            bottom = ys[-1]
            if top_ - bottom < 0.1:  # level not informative for this leaf/reverse prompt
                continue
            rh = halfway([0.0] + rs, [top_] + ys, top_, bottom)
            out[(leaf, rev, lv)] = rh
            print(f"{leaf:<11} {rev:<8} {LEVEL_NAME[lv]:<18} {top_:6.2f} {bottom:8.2f} {rh:7.3f}")
    return out


def analyze_B(path):
    rows = list(csv.DictReader(open(path)))
    by = defaultdict(lambda: defaultdict(list))
    for row in rows:
        by[(row["a"], row["b"])][float(row["r"])].append(row["top"] == row["a"])
    commit = {}
    print("\nProtocol B: prompt-switch commitment (r at which P(looks like A) = 1/2)")
    for (a, b), d in sorted(by.items()):
        rs = sorted(d)
        ys = [sum(d[r]) / len(d[r]) for r in rs]
        # switching at large r = early: little of A survives; P(A) rises as r_switch decreases
        rc = halfway(rs, ys, 1.0, 0.0)
        commit[(a, b)] = rc
        print(f"  {a:>10} -> {b:<10} r_commit = {rc:.3f}")
    leaves = sorted({a for a, _ in commit})
    dist = {}
    for x in leaves:
        for y in leaves:
            if x < y:
                v = [commit.get((x, y), float("nan")), commit.get((y, x), float("nan"))]
                v = [u for u in v if not math.isnan(u)]
                dist[(x, y)] = sum(v) / len(v) if v else float("nan")
    # average-linkage agglomeration; a later merge = an earlier commitment
    clusters = {x: [x] for x in leaves}
    print("\nCommitment tree (merge order, latest-committing pair first):")
    while len(clusters) > 1:
        best = None
        for c1 in clusters:
            for c2 in clusters:
                if c1 < c2:
                    ds = [dist[tuple(sorted((u, v)))] for u in clusters[c1] for v in clusters[c2]]
                    ds = [x for x in ds if not math.isnan(x)]
                    if ds and (best is None or sum(ds) / len(ds) < best[0]):
                        best = (sum(ds) / len(ds), c1, c2)
        if best is None:
            break
        dval, c1, c2 = best
        merged = clusters.pop(c1) + clusters.pop(c2)
        clusters["+".join(sorted(merged))] = merged
        print(f"  merge {sorted(merged)} at r = {dval:.3f}")
    return commit


if __name__ == "__main__":
    for path in sys.argv[1:]:
        with open(path) as f:
            proto = next(csv.DictReader(f))["protocol"]
        (analyze_A if proto == "A" else analyze_B)(path)
