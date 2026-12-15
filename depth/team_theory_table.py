"""Tables for the RESULTS_plan.md section on the team theory report. Reads out/team_theory_check.json."""
import json, os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(HERE, "out", "team_theory_check.json")))
P1, P2 = R.get("part1", []), R.get("part2", [])


def f(x, d=3):
    if x is None:
        return "none"
    if x == 0:
        return "0"
    return f"{x:.{d}f}" if abs(x) >= 10 ** -d else f"{x:.0e}"


print("Part 1, M = 50: terminal bridge mass, stay-in-bridge mass and the Theorem 5.1 bound")
for beta in (0.95, 0.5):
    for lam in (0.0, 0.25, 0.5):
        rows = [r for r in P1 if r["M"] == 50 and r["lam"] == lam]
        print(f"beta {beta} lam {lam}")
        print("  c      ", " ".join(f"{r['c']:>7}" for r in rows))
        print("  end    ", " ".join(f"{f(r[f'end_{beta}']):>7}" for r in rows))
        print("  stay   ", " ".join(f"{f(r[f'stay_{beta}']):>7}" for r in rows))
        print("  p*     ", " ".join(f"{f(r[f'pstar_{beta}']):>7}" for r in rows))
        print("  ratio  ", " ".join(f"{r[f'stay_{beta}'] / r[f'pstar_{beta}']:>7.0f}" if r[f'pstar_{beta}'] > 0 else "    inf" for r in rows))
        print("  L      ", " ".join(f"{f(r['Lcoarse']):>7}" for r in rows))
        print("  eps_d  ", " ".join(f"{f(r['eps_d']):>7}" for r in rows))

print("\nPart 1, separation: lam 0.5, beta 0.95")
for M in (3, 5, 10, 50):
    rows = [r for r in P1 if r["M"] == M and r["lam"] == 0.5]
    print(f"M {M:>3} end", " ".join(f"{f(r['end_0.95']):>7}" for r in rows), " L", " ".join(f"{f(r['Lcoarse']):>7}" for r in rows),
          " cert", "".join("y" if r["cert19_0.95"] else "n" for r in rows), " eps_d", " ".join(f(r["eps_d"]) for r in rows))

print("\nPart 1, best onset per lam (beta 0.95, M 50)")
for lam in (0.0, 0.25, 0.5):
    rows = [r for r in P1 if r["M"] == 50 and r["lam"] == lam]
    b = max(rows, key=lambda r: r["end_0.95"])
    print(f"lam {lam}: best c {b['c']} end {b['end_0.95']:.3f}; range over c {min(r['end_0.95'] for r in rows):.3f} to {max(r['end_0.95'] for r in rows):.3f}")

print("\nPart 2: path probability (min over source leaves), coarse loss, certificate, bound")
for K in (3, 4):
    print(f"K {K}")
    ms = sorted({r["m"] for r in P2 if r["K"] == K})
    cs = sorted({r["c"] for r in P2 if r["K"] == K})
    print("   m \\ c " + " ".join(f"{c:>8}" for c in cs))
    for m in ms:
        cells = []
        for c in cs:
            rr = [r for r in P2 if r["K"] == K and r["m"] == m and r["c"] == c and r["s0"] == 1]
            cells.append(f"{rr[0]['path_min']:.4f}{'*' if rr[0]['certified'] else ' '}" if rr else "       -")
        print(f"  {m:>6} " + " ".join(f"{x:>8}" for x in cells))
    print("  coarse loss max over the grid:", f(max(r["Lcoarse_max"] for r in P2 if r["K"] == K), 4),
          "| at m >= 30:", f(max(r["Lcoarse_max"] for r in P2 if r["K"] == K and r["m"] >= 30), 4))
    for r in P2:
        if r["K"] == K and r["certified"]:
            print(f"  certified m {r['m']} c {r['c']} s0 {r['s0']}: path {r['path_min']:.4f} bound {r['bound']:.4f} ratio {r['path_min'] / r['bound']:.1f}, L {f(r['Lcoarse_max'], 4)}, exact {f(r['exact_bound'])}")
