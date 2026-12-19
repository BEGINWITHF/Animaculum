"""
Inventory and calibrate the assumptions that the bot's own data can reach.

    python calibrate.py                 scan data/**/decisions.jsonl
    python calibrate.py --root data --json
    python calibrate.py --log path.jsonl

Two different questions are kept apart:

* **Identifiable**: read an input distribution and a constant with an
  external human target (currently only FATIGUE_GATE, anchored to Haubert
  et al. 2018).  A fit is only adoptable when it also crosses the target
  within tolerance and the bootstrap range is not degenerate.
* **Not identifiable**: constants that generated the log (boredom, curiosity,
  habituation, the fatigue rate vs gate scale) or that need a target nobody
  has measured.  They are listed explicitly instead of being fitted to
  themselves, which would only return the number already in parameters.py.

The report is read-only: it never changes parameters.py or writes state.
"""

import argparse
import json
import os
import re

import fit_params
from core import parameters as P

DATA_DRIVEN = (
    "FATIGUE_GATE",
)

NOT_IDENTIFIABLE = {
    "BOREDOM_GATE": "generates the log; no external target for the bar drop",
    "BOREDOM_RISE_S": "generates the log; no published onset constant",
    "CURIOSITY_GAIN": "generates the log; no measured effect-size unit",
    "ACTION_CURIOSITY_GAIN": "generates the log; no measured effect-size unit",
    "HABITUATION_STRENGTH": "generates the log; Rankin gives shape, no value",
    "HABITUATION_SATURATION": "generates the log; Rankin gives shape, no value",
    "FATIGUE_PER_SECOND": "only the product with FATIGUE_GATE is identified",
    "TAU_FATIGUE_REST_S": "decay of the model-generated f value is a mirror",
    "PRESSURE_PER_EVENT": "needs a sleep-pressure target from a real day",
    "BOREDOM_GATE": "generates the log; no external target for the bar drop",
}

# The entries above that need a real day or a different experiment rather
# than only an external number.
NEEDS_LIVE_DATA = (
    "FATIGUE_GATE (needs continuous-work decisions spanning the fatigue range)",
    "MAX_UNIT_MS (needs a real speech syllable-duration distribution)",
    "TAU_AROUSAL_S (no human effect size; needs the bot's own audio history)",
    "PRESSURE_PER_EVENT (needs sleep-onset data from a real day)",
)


def discover_logs(root="data"):
    """All decisions.jsonl files (including rotated .1/.2) under `root`."""
    found = []
    for directory, _dirs, files in os.walk(str(root)):
        for name in files:
            if name == "decisions.jsonl" or name.startswith("decisions.jsonl."):
                found.append(os.path.join(directory, name))
    return sorted(found)


def assumption_sites(core_root="core"):
    """Count comments and capture constant names next to `# ASSUMPTION`."""
    counts = {}
    constants = set()
    if not os.path.isdir(core_root):
        return {"files": counts, "constants": sorted(constants), "lines": 0}
    for name in sorted(os.listdir(core_root)):
        if not name.endswith(".py"):
            continue
        path = os.path.join(core_root, name)
        try:
            lines = open(path, encoding="utf-8").read().splitlines()
        except OSError:
            continue
        hits = 0
        for index, line in enumerate(lines):
            if "ASSUMPTION" not in line:
                continue
            hits += 1
            # An inline `NAME = value  # ASSUMPTION` or a comment block
            # directly above an assignment.
            match = re.match(r"\s*([A-Z][A-Z0-9_]*)\s*=", line)
            if match:
                constants.add(match.group(1))
            elif line.lstrip().startswith("#"):
                for nxt in lines[index + 1:index + 16]:
                    match = re.match(r"\s*([A-Z][A-Z0-9_]*)\s*=", nxt)
                    if match:
                        constants.add(match.group(1))
                        break
                    if nxt.strip() and not nxt.lstrip().startswith("#"):
                        break
        if hits:
            counts[name] = hits
    return {"files": counts, "constants": sorted(constants),
            "lines": sum(counts.values())}


def build_report(root="data", log=None, core_root="core", rounds=200):
    paths = [log] if log else discover_logs(root)
    logs = []
    for path in paths:
        try:
            rows = fit_params.load(path)
        except OSError as exc:
            logs.append({"path": path, "status": "unreadable",
                         "error": str(exc), "summary": {}})
            continue
        report = fit_params.fit(rows, rounds=rounds)
        logs.append({
            "path": path,
            "status": report["status"],
            "reason": report["reason"],
            "adopt": report["adopt"],
            "estimate": report["estimate"],
            "bootstrap_90": report["bootstrap_90"],
            "achieved_drop": report["achieved_drop"],
            "target_drop": report["target_drop"],
            "summary": report["summary"],
            "current": report["current"],
        })
    fitted = [row for row in logs if row.get("adopt")]
    return {
        "root": str(root),
        "logs": logs,
        "adoptable": [
            {"path": row["path"], "FATIGUE_GATE": row["estimate"],
             "bootstrap_90": row["bootstrap_90"]}
            for row in fitted
        ],
        "current": {"FATIGUE_GATE": float(P.FATIGUE_GATE)},
        "data_driven": list(DATA_DRIVEN),
        "not_identifiable": NOT_IDENTIFIABLE,
        "needs_live_data": list(NEEDS_LIVE_DATA),
        "assumption_sites": assumption_sites(core_root),
    }


def format_report(report):
    lines = ["Animaculum calibration scan - %s" % report["root"], "=" * 40]
    logs = report["logs"]
    if not logs:
        lines.append("no decisions.jsonl found under %s" % report["root"])
    for row in logs:
        lines += ["", row["path"]]
        summary = row.get("summary") or {}
        if summary.get("awake"):
            lines.append(fit_params.format_summary(summary))
        lines.append("  FIT: %s%s%s" % (
            row["status"],
            "" if row.get("estimate") is None
            else "   estimate %.4f   achieved drop %.1f%% (target %.1f%%)"
            % (row["estimate"], 100.0 * (row.get("achieved_drop") or 0.0),
               100.0 * (row.get("target_drop") or 0.0)),
            "" if row.get("adopt") else "   NOT adopted"))
        if row.get("reason"):
            lines.append("  reason: %s" % row["reason"])
    lines += ["", "ADOPTABLE FITS"]
    if report["adoptable"]:
        for item in report["adoptable"]:
            lines.append("  %s -> FATIGUE_GATE = %.4f (90%% %s)"
                         % (item["path"], item["FATIGUE_GATE"],
                            item["bootstrap_90"]))
    else:
        lines.append("  none - keep current FATIGUE_GATE = %.3f"
                     % report["current"]["FATIGUE_GATE"])
    lines += ["", "NOT IDENTIFIABLE FROM THIS LOG (kept as # ASSUMPTION)"]
    for name in sorted(report["not_identifiable"]):
        lines.append("  %-24s %s" % (name, report["not_identifiable"][name]))
    lines += ["", "STILL NEEDS REAL RUN DATA / A NEW TARGET"]
    for item in report["needs_live_data"]:
        lines.append("  - %s" % item)
    sites = report["assumption_sites"]
    lines += [
        "",
        "ASSUMPTION MARKERS IN %s" % "core/",
        "  %d comment lines across %d files; %d named constants found"
        % (sites["lines"], len(sites["files"]), len(sites["constants"])),
        "  files: " + ", ".join("%s:%d" % pair
                                for pair in sorted(sites["files"].items())),
    ]
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--root", default="data",
                        help="scan this data directory for decisions.jsonl")
    parser.add_argument("--log", default=None,
                        help="scan one explicit decision log instead")
    parser.add_argument("--core", default="core",
                        help="directory to count assumption markers")
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    report = build_report(args.root, log=args.log, core_root=args.core,
                          rounds=args.rounds)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(format_report(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
