"""
M6 evaluation report - read only.

    python evaluate.py                 # the host's data/
    python evaluate.py --data data/world_run/run-...
    python evaluate.py --live          # read a running host's /api/status
    python evaluate.py --json

Prints the same ratios the IO plan names as long-run indicators (naming
stability, known-form comprehension, imitation success, memory selectivity)
from saved state, or from the live operator API when `--live` is given.
It never writes and never touches hardware.
"""

import argparse
import json

from core.evaluation import (
    evaluate,
    fetch_status,
    format_live_report,
    format_report,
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
    args = parser.parse_args(argv)
    if args.live:
        try:
            payload = fetch_status(args.config)
        except Exception as exc:        # noqa: BLE001 - operator tool reports it
            print("live evaluation failed: %s: %s"
                  % (type(exc).__name__, exc))
            return 1
        metrics = summarize_live(payload)
        if args.json:
            print(json.dumps(metrics, indent=2, ensure_ascii=False))
        else:
            print(format_live_report(metrics, args.config))
        return 0
    metrics = evaluate(args.data)
    if args.json:
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
    else:
        print(format_report(metrics, args.data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
