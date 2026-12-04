#!/usr/bin/env python3
"""Wait until Claude plan usage crosses a threshold, then print one line and exit.

Reads the usage samples that the Claude desktop app records about every 15
minutes in ~/.config/Claude/plan-usage-history.json. Each sample holds
percentages per limit window: "sd" is the weekly (seven-day) window and "fh"
the five-hour window, when the plan has one. The highest window counts.

    claude_usage_wait.py --above 99   # exit 0 once usage >= 99%
    claude_usage_wait.py --below 90   # exit 0 once usage < 90% (after a reset)
    claude_usage_wait.py --show       # print the latest sample and exit

The app sometimes stops recording for hours. With --above, a gap is tolerated
as long as usage rising at --max-rate percent per hour could not yet have
reached the threshold; exit 2 (STALE) means it could have, so check usage
another way and restart with --checked PCT, the percentage just read, which
counts as a sample taken at start-up. Run it in the background; it prints
nothing until it exits.
"""

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

DEFAULT_FILE = Path.home() / ".config/Claude/plan-usage-history.json"
WINDOW_NAMES = {"sd": "weekly", "fh": "5-hour"}


def latest_sample(path):
    """Return (time, {window: percent}) of the newest sample, or None if unreadable."""
    try:
        samples = json.loads(path.read_text())["samples"]
    except (OSError, ValueError, KeyError):
        return None  # missing, or caught mid-write
    if not samples:
        return None
    newest = max(samples, key=lambda s: s["t"])
    return datetime.fromtimestamp(newest["t"] / 1000), newest["u"]


def describe(when, usage):
    windows = ", ".join(f"{WINDOW_NAMES.get(k, k)} {v}%" for k, v in sorted(usage.items()))
    return f"{windows} (sample {when:%Y-%m-%d %H:%M})"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--above", type=float, help="exit once usage >= this percent")
    mode.add_argument("--below", type=float, help="exit once usage < this percent")
    mode.add_argument("--show", action="store_true", help="print the latest sample")
    parser.add_argument("--interval", type=float, default=60, help="seconds between checks")
    parser.add_argument("--stale-minutes", type=float, default=20,
                        help="report a gap in samples longer than this (minutes)")
    parser.add_argument("--max-rate", type=float, default=12,
                        help="with --above, also tolerate a gap as long as usage rising "
                             "this many percent per hour could not yet reach the threshold")
    parser.add_argument("--checked", type=float, metavar="PCT",
                        help="usage just read elsewhere; counts as a sample taken now")
    parser.add_argument("--file", type=Path, default=DEFAULT_FILE)
    args = parser.parse_args()

    started = datetime.now()
    checked = None if args.checked is None else (started, {"checked": args.checked})
    while True:
        sample = latest_sample(args.file)
        if checked is not None and (sample is None or sample[0] < checked[0]):
            sample = checked
        now = datetime.now()
        if sample is None and (now - started).total_seconds() > args.stale_minutes * 60:
            print(f"STALE: no readable usage samples in {args.file}")
            return 2
        if sample is not None:
            when, usage = sample
            if args.show:
                print(describe(when, usage))
                return 0
            peak = max(usage.values(), default=0)
            if args.above is not None and peak >= args.above:
                print(f"ABOVE {args.above:g}%: {describe(when, usage)}")
                return 0
            if args.below is not None and peak < args.below:
                print(f"BELOW {args.below:g}%: {describe(when, usage)}")
                return 0
            allowed_minutes = args.stale_minutes
            if args.above is not None:
                # Tolerate a gap until usage could have reached the threshold.
                allowed_minutes = max(allowed_minutes, (args.above - peak) / args.max_rate * 60)
            if (now - when).total_seconds() > allowed_minutes * 60:
                print(f"STALE: no usage sample since {when:%Y-%m-%d %H:%M} "
                      f"(last: {describe(when, usage)})")
                return 2
        elif args.show:
            print(f"no readable samples in {args.file}")
            return 1
        time.sleep(args.interval)


if __name__ == "__main__":
    sys.exit(main())
