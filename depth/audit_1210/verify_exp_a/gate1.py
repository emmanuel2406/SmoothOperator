import json, math, numpy as np
OUT = "/Users/davinyin1/Downloads/CS 2243/project/depth/out/"
s = json.load(open(OUT + "fmnist_cond_gate1.json"))
print("r0s", [round(x, 3) for x in s["r0s"]], "kappas", s["kappas"], "n", s["n"], "cells", len(s["rows"]))
print("err", {k: (round(v["mean"], 4), round(v["max"], 4)) for k, v in s["err"].items()})
print("agree_event", s["agree_event"], "agree_snap", s["agree_snap"])
rows = s["rows"]
print("dev_event_med: max over cells %.2e ; median over cells %.2e; q90 max %.3f" % (max(r["dev_event_med"] for r in rows), np.median([r["dev_event_med"] for r in rows]), max(r["dev_event_q90"] for r in rows)))
for kp in s["kappas"]:
    rr = [r for r in rows if r["kappa"] == kp]
    print(f"kappa {kp}")
    for r in rr:
        print(f"   r0 {r['r0']:7.3f} I {r['I']:.3f} ev {r['I_event']:.3f} snap {r['I_snap']:.3f} evfwd {r['I_event_fwd']:.3f} | L {r['L']:.3f} ev {r['L_event']:.3f} evfwd {r['L_event_fwd']:.3f} | events {r['events']:.2f} agree {r['agree_event']:.3f} devq90 {r['dev_event_q90']:.3f}")
    b = s["best"][f"{kp:g}"]
    print("   best measured", b["measured"], "\n   best events  ", b["events"], "\n   best events_forward", b["events_forward"], "\n   snapshot", b["snapshot"])
ev = [r["events"] for r in rows if r["r0"] <= 2.15]
print("partner changes for onsets <= 2.14: min %.2f max %.2f" % (min(ev), max(ev)))
lo = [r for r in rows if r["r0"] <= 3.07]
print("forward events: onsets<=3.06: max |I - I_event_fwd| %.4f, max |L - L_event_fwd| %.4f" % (max(abs(r["I"] - r["I_event_fwd"]) for r in lo), max(abs(r["L"] - r["L_event_fwd"]) for r in lo)))
hi = [r for r in rows if 3.07 < r["r0"]]
print("   above: max |I - I_event_fwd| %.4f, max |L - L_event_fwd| %.4f" % (max(abs(r["I"] - r["I_event_fwd"]) for r in hi), max(abs(r["L"] - r["L_event_fwd"]) for r in hi)))
# cells err recompute
R = np.array([[r["I"], r["I_event"], r["I_snap"], r["L"], r["L_event"], r["L_snap"]] for r in rows])
print("recomputed: I event mean %.4f max %.4f | I snap mean %.4f max %.4f | L event mean %.4f max %.4f | L snap mean %.4f max %.4f | signed I_event - I mean %+.4f" % (
    np.abs(R[:,0]-R[:,1]).mean(), np.abs(R[:,0]-R[:,1]).max(), np.abs(R[:,0]-R[:,2]).mean(), np.abs(R[:,0]-R[:,2]).max(),
    np.abs(R[:,3]-R[:,4]).mean(), np.abs(R[:,3]-R[:,4]).max(), np.abs(R[:,3]-R[:,5]).mean(), np.abs(R[:,3]-R[:,5]).max(), (R[:,1]-R[:,0]).mean()))
for t in ("hier_G2C2_ratio1.5_d32", "hier_G2C2_ratio2_d32", "hier_G2C2_ratio3_d32"):
    h = json.load(open(OUT + t + ".json")); print(t, "err I_event", h["err"]["I_event"], "L_event", h["err"]["L_event"], "agree", h["agree_event"])
# all 27(+4+14) sets: err_I_event mean range, agree
import glob, os
vals = []
for fn in sorted(glob.glob(OUT + "fmnist_cond_*.json") + glob.glob(OUT + "hier_*.json")):
    h = json.load(open(fn)); vals.append((os.path.basename(fn), h["err"]["I_event"]["mean"], h["err"]["I_event"]["max"], h["err"]["L_event"]["mean"], h["err"]["L_event"]["max"], h.get("agree_event")))
for v in vals: print("  %-36s errI mean %.4f max %.4f errL mean %.4f max %.4f agree %.4f" % v)
