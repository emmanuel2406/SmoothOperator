"""Corollary 15.2 numbers. Merges the fine grid (jac_fine.json) with the 0.003 and 0.03 rows of jac_tail.json for 4 nets.
Per net: measured copy onset (copy share 0.5, log-linear in the onset), the Jacobian rule's onset (share of r0 sqrt(tr J)
over the gap below 0.025), the growth exponent alpha (half the slope of ln r0^2 tr J between the grid points around the
measured onset), the overshoot kappa (median tail distance over the formula's, interpolated at the onset), kappa^(1/alpha),
the rule moved by kappa^(1/alpha) against the measured copy share in cells with tr J >= 100, the slope of the median copy
ratio against alpha on every interval, and the draw scatter 1/sqrt(2 alpha T). Adds the 4-draw summaries of
copy_onset.json when present. Writes out/copy_onset_table.json."""
import json, math, os
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "out")
A = json.load(open(os.path.join(OUT, "jac_tail.json"))); B = json.load(open(os.path.join(OUT, "jac_fine.json")))
CO = os.path.join(OUT, "copy_onset.json"); D = json.load(open(CO)) if os.path.exists(CO) else {}
L = math.log


def interp(rows, key, x):
    if x <= rows[0]["r0_w"]: return rows[0][key]
    if x >= rows[-1]["r0_w"]: return rows[-1][key]
    for r1, r2 in zip(rows, rows[1:]):
        if r1["r0_w"] <= x <= r2["r0_w"]:
            t = (L(x) - L(r1["r0_w"])) / (L(r2["r0_w"]) - L(r1["r0_w"])); return r1[key] + t * (r2[key] - r1[key])


def cross(rows, key, lvl=0.5):
    for r1, r2 in zip(rows, rows[1:]):
        if r1[key] >= lvl > r2[key]:
            t = (r1[key] - lvl) / (r1[key] - r2[key]); return math.exp(L(r1["r0_w"]) + t * (L(r2["r0_w"]) - L(r1["r0_w"])))


res = {}
for nm in B:
    rows = sorted([r for r in A[nm]["rows"] if r["r0_w"] in (0.003, 0.03)] + B[nm]["rows"], key=lambda r: r["r0_w"])
    for r in rows: r["m"] = r["r0"] ** 2 * r["trJ_med"]; r["lk"] = L(r["ratio_med"]); r["lT"] = L(r["trJ_med"])
    meas, rule = cross(rows, "copies"), cross(rows, "copies_pred")
    i = max(j for j, r in enumerate(rows) if r["r0_w"] <= meas); r1, r2 = rows[i], rows[i + 1]
    al = 0.5 * (L(r2["m"]) - L(r1["m"])) / (L(r2["r0_w"]) - L(r1["r0_w"]))
    kap = math.exp(interp(rows, "lk", meas)); sh = kap ** (1 / al); T = math.exp(interp(rows, "lT", meas))
    cells = [dict(r0_w=r["r0_w"], trJ=r["trJ_med"], copies=r["copies"], rule=r["copies_pred"],
                  shifted=interp(rows, "copies_pred", r["r0_w"] * sh)) for r in rows]
    slopes = [dict(lo=a["r0_w"], hi=b["r0_w"],
                   alpha=0.5 * (L(b["m"]) - L(a["m"])) / (L(b["r0_w"]) - L(a["r0_w"])),
                   rho=(L(b["rho_med"]) - L(a["rho_med"])) / (L(b["r0_w"]) - L(a["r0_w"]))) for a, b in zip(rows, rows[1:])]
    big = [c for c in cells if c["trJ"] >= 100]
    res[nm] = dict(onset_meas=meas, onset_rule=rule, rule_over_meas=rule / meas, alpha=al, kappa=kap, shift=sh,
                   onset_shifted=rule / sh, trJ_at_onset=T, draw_scatter=1 / math.sqrt(2 * al * T),
                   cells=cells, slopes=slopes, n_big=len(big),
                   rule_within05=sum(abs(c["rule"] - c["copies"]) <= 0.05 for c in big),
                   rule_maxerr=max(abs(c["rule"] - c["copies"]) for c in big),
                   shifted_maxerr=max(abs(c["shifted"] - c["copies"]) for c in big),
                   low_T=[dict(r0_w=r["r0_w"], trJ=r["trJ_med"], corr=r["corr_log"], copies=r["copies"], rule=r["copies_pred"],
                               scatter=1 / math.sqrt(2 * s["alpha"] * r["trJ_med"]))
                          for r, s in zip(rows[1:], slopes) if r["trJ_med"] < 100])
    if nm in D: res[nm]["draws"] = {k: v for k, v in D[nm].items() if k not in ("D", "trJ", "gap")}
    x = res[nm]
    print(f"{nm:9s} onset {meas:.4f} rule {rule:.4f} ({rule / meas:.3f}) alpha {al:.2f} kappa {kap:.3f} shift {sh:.3f} "
          f"shifted {rule / sh:.4f} | T {T:.0f} scatter {x['draw_scatter']:.3f} | cells T>=100 {len(big)}: rule within .05 "
          f"{x['rule_within05']}, max {x['rule_maxerr']:.2f}, shifted max {x['shifted_maxerr']:.2f} | slope diffs "
          f"{[round(s['rho'] - s['alpha'], 2) for s in slopes]}")
    for c in x["low_T"]: print("   low T", c)
json.dump(res, open(os.path.join(OUT, "copy_onset_table.json"), "w"), indent=1)
