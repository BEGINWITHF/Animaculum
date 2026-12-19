"""
M6 evaluation report - read only.

    python evaluate.py                 # the host's data/
    python evaluate.py --data data/world_run/run-...
    python evaluate.py --live          # read a running host's /api/status
    python evaluate.py --json
    python evaluate.py --live --record data/evaluation_history.jsonl
    python evaluate.py --trend data/evaluation_history.jsonl

Prints the same ratios the IO plan names as long-run indicators (naming
stability, known-form comprehension, imitation success, memory selectivity)
from saved state, or from the live operator API when `--live` is given.
`--record` appends snapshots for multi-day trends; `--trend` summarizes them.
It never touches hardware.
"""

import argparse
import json

from core.evaluation import (
    append_history,
    evaluate,
    fetch_status,
    format_live_report,
    format_report,
    format_trend,
    load_history,
    summarize_live,
)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data",
                        help="host or world-run data root")
    parser.add_argument("--json", action="store_true",
                        help="print the metrics as JSON")
    parser.add_argument("--live", action="store_true",
                        help="read a running host through /api/status")
    parser.add_argument("--config", default="configs/control.json",
                        help="control config for --live (host/port/token)")
    parser.add_argument("--record", default=None, metavar="PATH",
                        help="append this snapshot to a JSONL history file")
    parser.add_argument("--trend", nargs="?", const="data/evaluation_history.jsonl",
                        default=None, metavar="PATH",
                        help="print a trend from a JSONL history file")
    args = parser.parse_args(argv)
    if args.trend is not None:
        rows = load_history(args.trend)
        if args.json:
            print(json.dumps(rows, indent=2, ensure_ascii=False))
        else:
            print(format_trend(rows, args.trend))
        return 0 if rows else 1
    if args.live:
        try:
            payload = fetch_status(args.config)
        except Exception as exc:        # noqa: BLE001 - operator tool reports it
            print("live evaluation failed: %s: %s"
                  % (type(exc).__name__, exc))
            return 1
        metrics = summarize_live(payload)
        if args.record:
            append_history(metrics, args.record)
        if args.json:
            print(json.dumps(metrics, indent=2, ensure_ascii=False))
        else:
            print(format_live_report(metrics, args.config))
        return 0
    metrics = evaluate(args.data)
    if args.record:
        append_history(metrics, args.record)
    if args.json:
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
    else:
        print(format_report(metrics, args.data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
