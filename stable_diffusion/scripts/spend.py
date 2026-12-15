"""Spend monitor for this project on the shared Modal workspace.

Sums `modal environment billing report` (hourly) for the Diffusion-Creativity environment,
separating this project's apps from anything else in that environment. The current hour
is included as a partial (lagging by a few minutes).

    python scripts/spend.py                 # since project start
    python scripts/spend.py --cap 125 --pending 12.5   # exit 1 if billed + pending > cap
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import defaultdict

ENV = "Diffusion-Creativity"
OUR_APPS = {"kmode-two-mode", "kmode-toy"}
START = "2026-12-05"
MODAL = os.path.expanduser("~/.venvs/stable_diffusion/bin/modal")


def report(start: str) -> list[dict]:
    """Hourly rows since `start`, fetched in windows of 6 days (Modal rejects hourly ranges > 7 days).
    The environment-level report includes the current (partial) hour, unlike the workspace report."""
    import datetime as _dt
    lo = _dt.date.fromisoformat(start)
    end = _dt.datetime.now(_dt.timezone.utc).date() + _dt.timedelta(days=1)
    rows = []
    while lo < end:
        hi = min(lo + _dt.timedelta(days=6), end)
        rows += json.loads(subprocess.run(
            [MODAL, "environment", "billing", "report", ENV, "--start", lo.isoformat(), "--end", hi.isoformat(),
             "-r", "h", "--json"], capture_output=True, text=True, check=True).stdout)
        lo = hi
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default=START)
    ap.add_argument("--cap", type=float, default=125.0)
    ap.add_argument("--pending", type=float, default=0.0, help="estimated cost of runs about to launch")
    a = ap.parse_args()
    rows = [r for r in report(a.start) if r.get("environment") == ENV]
    ours, others = defaultdict(float), defaultdict(float)
    last_hour = None
    for r in rows:
        (ours if r["description"] in OUR_APPS else others)[r["description"]] += float(r["cost"])
        last_hour = max(last_hour or r["interval_start"], r["interval_start"])
    total_ours = sum(ours.values())
    print(f"[{ENV}] billed through hour starting {last_hour or '-'} (UTC), latest hour partial")
    for k, v in sorted(ours.items()):
        print(f"  ours   {k:24s} ${v:8.2f}")
    for k, v in sorted(others.items()):
        print(f"  other  {k:24s} ${v:8.2f}   (not this project)")
    print(f"  this project billed: ${total_ours:.2f}   pending estimate: ${a.pending:.2f}   cap: ${a.cap:.2f}")
    if total_ours + a.pending > a.cap:
        print("  OVER CAP: do not launch")
        return 1
    print(f"  headroom after pending: ${a.cap - total_ours - a.pending:.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
