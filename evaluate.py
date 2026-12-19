"""
M6 evaluation report - read only.

    python evaluate.py                 # the host's data/
    python evaluate.py --data data/world_run/run-...
    python evaluate.py --json

Prints the same ratios the IO plan names as long-run indicators (naming
stability, known-form comprehension, imitation success, memory selectivity)
from saved state.  It never writes and never touches hardware; action success
and live forward-model error are only available in the operator panel.
"""

import argparse
import json

from core.evaluation import evaluate, format_report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data",
                        help="host or world-run data root")
    parser.add_argument("--json", action="store_true",
                        help="print the metrics as JSON")
    args = parser.parse_args(argv)
    metrics = evaluate(args.data)
    if args.json:
        print(json.dumps(metrics, indent=2, ensure_ascii=False))
    else:
        print(format_report(metrics, args.data))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
