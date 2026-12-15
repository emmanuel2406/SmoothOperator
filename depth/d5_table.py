"""Rewrite the D5 ladder table in RESULTS_plan.md from out/d5_ladder.json and the training log."""
import json, re
d = json.load(open("out/d5_ladder.json"))
loss = {int(a): float(b) for a, b in re.findall(r"step (\d+)/\d+ loss ([\d.]+)", open("out/fmnist_net_train_mem.log").read())}
f = lambda x: f"{x:+.2f}".replace("-", "−")
rows = ["| Step | Training loss | Copies, ratio < 0.025 | Near copies, ratio < 1/3 | Copy ratio, median | Onset (fine windows) | Gain = 1 (fine windows) | Gain at 0.15 fine windows | Γ |",
        "|---|---|---|---|---|---|---|---|---|"]
for r in d["rows"]:
    s = r["step"]
    rows.append(f"| {s:,} | {loss[s]:.3f} | {r['share']:.0f} | {r['share_third']:.2f} | {r['rho_med']:.2f} | {r['onset_w']:.2f} | "
                f"{r['cross1_w']:.2f} | {r['g_low']:.2f} | {f(r['gamma'])} |")
p = "RESULTS_plan.md"; s = open(p).read()
i = s.index("## D5 on the Mac"); a = s.index("| Step |", i); b = s.index("The onset is where the net's gain leaves", i)
s = s[:a] + "\n".join(rows) + "\n\n" + s[b:]
open(p, "w").write(s)
print("\n".join(rows))
