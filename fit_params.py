"""
Calibrate the attention gate against the one human number we actually have.

Why this file exists (2026-10-30)
---------------------------------
The body constants in `core/parameters.py` are guesses.  The author asked for
them to be fitted rather than guessed, and this is what can honestly be fitted
today - and, just as important, what cannot.

WHAT CANNOT BE FITTED FROM THE BOT'S OWN LOG
--------------------------------------------
FATIGUE_GATE, BOREDOM_GATE, CURIOSITY_GAIN and HABITUATION_SATURATION all
*generate* the behaviour that the log records.  Fitting them to that log
recovers the numbers they were set to and nothing else: it is a mirror, not a
measurement.  This is the identifiability problem, and no amount of data fixes
it.  What is identifiable is the *input distribution* - how salience is spread,
how fast observations arrive, how much work each one is - and that is what this
file measures from the log.

WHAT IS FITTED
--------------
One constant has an external anchor: the vigilance decrement.  Haubert et al.
2018 (Front Psychol 9:237) measured sensitivity falling from d' 3.88 to 3.13
over three ten-minute blocks - a 19% drop in thirty minutes.  If the bot is to
be "as tired after half an hour of watching as a person is", then FATIGUE_GATE
must be the value that makes its acceptance rate fall by 19% over the same
thirty minutes, given the salience it actually receives.

That is a real fit: the target comes from outside the system, and the input
distribution comes from the system.  The result is an estimate with a
bootstrap range, not a point to trust blindly.

WHAT IS REPORTED BUT NOT CHOSEN
-------------------------------
The other three constants are printed alongside the measured input
distribution, so that changing them is an informed choice instead of a guess
with a decimal point.

Usage
-----
    python fit_params.py                  read data/memory/decisions.jsonl
    python fit_params.py path.jsonl        read another file
    python fit_params.py --target 0.15     require a 15% drop instead of 19%
    python fit_params.py --json            machine-readable report
    python calibrate.py                    scan every decisions.jsonl under data/

The log is written by MemoryPipeline._log_decision, one line per gate
decision, and contains no content - a salience, a threshold, body numbers,
a work amount and a boolean.
"""

import argparse
import functools
import json
import math
import os
import random
import sys

from core import parameters as P
from core.body import Body

DEFAULT_LOG = os.path.join("data", "memory", "decisions.jsonl")

# Haubert et al. 2018: d' 3.88 -> 3.13 over 30 min.
HUMAN_DROP_30MIN = 1.0 - (3.13 / 3.88)

# Below this many decisions the salience distribution is noise and the file
# says so instead of producing a confident-looking number.
MIN_DECISIONS = 200

WINDOW_S = 30 * 60


def load(path):
    """Read the decision log; ignore lines that do not parse."""
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if all(k in row for k in ("t", "s", "g", "f", "w", "ok")):
                rows.append(row)
    return rows


def observed_rate(rows):
    """Median seconds between decisions, and median work per decision."""
    gaps = sorted(
        b["t"] - a["t"] for a, b in zip(rows, rows[1:])
        if 0.0 < b["t"] - a["t"] < 3600
    )
    if not gaps:
        return None, None
    gap = gaps[len(gaps) // 2]
    work = sorted(r["w"] for r in rows)
    return gap, work[len(work) // 2]


@functools.lru_cache(maxsize=64)
def fatigue_after(seconds, gap, work):
    """Fatigue after `seconds` of continuous work at the observed rate."""
    body = Body(now=0.0)
    t = 0.0
    step = max(gap, 0.05)
    while t < seconds:
        t += step
        body.work(t, amount=work)
    return body.fatigue(seconds)


def _acceptance_sorted(saliences, fatigue, boredom, k, base):
    """Share of an ascending salience list that clears the gate."""
    import bisect

    if not saliences:
        return 0.0
    gate = max(0.21, min(0.95, base + k * fatigue - P.BOREDOM_GATE * boredom))
    index = bisect.bisect_left(saliences, gate)
    return (len(saliences) - index) / float(len(saliences))


def acceptance(saliences, fatigue, boredom, k, base):
    """Share of observations that clear the gate at this fatigue."""
    return _acceptance_sorted(sorted(saliences), fatigue, boredom, k, base)


def implied_gate(saliences, gap, work, base=0.25, boredom=0.0,
                 target_drop=HUMAN_DROP_30MIN, steps=200):
    """
    The FATIGUE_GATE that reproduces the human drop, or None.

    Binary search on k in [0, 1]: acceptance is monotonically non-increasing
    in k, so the ratio falls monotonically and one crossing exists at most.
    """
    ordered = sorted(float(value) for value in saliences)
    fresh = fatigue_after(0.0, gap, work)
    tired = fatigue_after(WINDOW_S, gap, work)

    def ratio(k):
        start = _acceptance_sorted(ordered, fresh, boredom, k, base)
        end = _acceptance_sorted(ordered, tired, boredom, k, base)
        if start <= 0:
            return 1.0
        return end / start

    want = 1.0 - target_drop
    if ratio(1.0) > want:
        # Even a full-strength fatigue term cannot move acceptance that far
        # on this salience spread: everything is either far above every
        # possible gate or the sample is too uniform.  Nothing to identify.
        return None

    lo, hi = 0.0, 1.0
    for _ in range(steps):
        mid = (lo + hi) / 2.0
        if ratio(mid) > want:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0, fresh, tired, ratio((lo + hi) / 2.0)


def bootstrap(saliences, gap, work, rounds=200, seed=7, base=0.25,
              target_drop=HUMAN_DROP_30MIN):
    """A crude range for the estimate: resample the salience distribution."""
    rng = random.Random(seed)
    values = []
    for _ in range(rounds):
        sample = [saliences[rng.randrange(len(saliences))]
                  for _ in saliences]
        got = implied_gate(sample, gap, work, base=base,
                           target_drop=target_drop)
        if got is not None:
            values.append(got[0])
    if not values:
        return None
    values.sort()
    return values[int(0.05 * len(values))], values[int(0.95 * len(values))]


# A fitted value is only worth adopting when the discrete gate can actually
# land within this many percentage points of the external target.  A log whose
# saliences cluster on one gate value makes acceptance jump past the target;
# returning the jump's boundary as if it were a fit is not calibration.
FIT_DROP_TOLERANCE = 0.02


def _percentile(sorted_values, fraction):
    if not sorted_values:
        return None
    index = int(round((len(sorted_values) - 1) * fraction))
    return float(sorted_values[max(0, min(len(sorted_values) - 1, index))])


def summarize(rows):
    """Input distribution the bot actually saw in one decision log."""
    awake = [r for r in rows if "f" in r]
    if not awake:
        return {"total": len(rows), "awake": 0}
    saliences = sorted(float(r["s"]) for r in awake)
    times = sorted(float(r["t"]) for r in awake)
    works = sorted(float(r["w"]) for r in awake)
    gaps = sorted(b - a for a, b in zip(times, times[1:])
                  if 0.0 < b - a < 3600.0)
    kinds = {}
    for kind in sorted({str(r.get("k", "?")) for r in awake}):
        subset = [r for r in awake if str(r.get("k", "?")) == kind]
        kinds[kind] = {
            "n": len(subset),
            "passed": sum(1 for r in subset if r.get("ok")),
            "pass_rate": round(
                sum(1 for r in subset if r.get("ok")) / float(len(subset)), 4),
        }
    pass_rate = sum(1 for r in awake if r.get("ok")) / float(len(awake))
    def span(field):
        values = [float(r[field]) for r in awake if field in r]
        return (round(min(values), 4), round(max(values), 4)) if values else (None, None)
    fatigue_min, fatigue_max = span("f")
    boredom_min, boredom_max = span("b")
    arousal_min, arousal_max = span("a")
    return {
        "total": len(rows),
        "awake": len(awake),
        "span_s": round(times[-1] - times[0], 3) if len(times) > 1 else 0.0,
        "gap_s": round(gaps[len(gaps) // 2], 4) if gaps else None,
        "observations_per_minute": round(60.0 / gaps[len(gaps) // 2], 2)
        if gaps and gaps[len(gaps) // 2] > 0 else None,
        "work_median": works[len(works) // 2],
        "work_histogram": {
            str(value): sum(1 for w in works if w == value)
            for value in sorted(set(works))
        },
        "pass_rate": round(pass_rate, 4),
        "kinds": kinds,
        "salience": {
            "p10": round(_percentile(saliences, 0.10), 4),
            "median": round(_percentile(saliences, 0.50), 4),
            "p90": round(_percentile(saliences, 0.90), 4),
            "min": round(saliences[0], 4),
            "max": round(saliences[-1], 4),
        },
        "fatigue": {"min": fatigue_min, "max": fatigue_max},
        "boredom": {"min": boredom_min, "max": boredom_max},
        "arousal": {"min": arousal_min, "max": arousal_max},
    }


def fit(rows, base=0.25, target_drop=HUMAN_DROP_30MIN, rounds=200,
        min_decisions=MIN_DECISIONS):
    """Run the FATIGUE_GATE calibration and classify whether it can be adopted."""
    summary = summarize(rows)
    awake = [r for r in rows if "f" in r]
    result = {
        "summary": summary,
        "current": float(P.FATIGUE_GATE),
        "target_drop": float(target_drop),
        "base": float(base),
        "estimate": None,
        "bootstrap_90": None,
        "achieved_drop": None,
        "status": "no_timing",
        "reason": "no usable timing in the log",
        "adopt": False,
    }
    if not awake:
        result["reason"] = "no body-state decisions in the log"
        return result
    gap, work = observed_rate(awake)
    if gap is None or work is None:
        return result
    saliences = [float(r["s"]) for r in awake]
    got = implied_gate(saliences, gap, work, base=base,
                       target_drop=target_drop)
    if got is None:
        result["status"] = "not_identifiable"
        result["reason"] = (
            "even full fatigue cannot change acceptance by the target amount "
            "on this salience spread")
        return result
    k, fresh, tired, achieved = got
    achieved_drop = 1.0 - achieved
    band = bootstrap(saliences, gap, work, rounds=rounds, base=base,
                     target_drop=target_drop)
    result.update({
        "estimate": round(k, 5),
        "bootstrap_90": [round(band[0], 5), round(band[1], 5)] if band else None,
        "achieved_drop": round(achieved_drop, 4),
        "fatigue_after_30min": round(tired, 4),
        "fatigue_fresh": round(fresh, 4),
    })
    if len(awake) < min_decisions:
        result["status"] = "insufficient"
        result["reason"] = "%d decisions is below %d" % (
            len(awake), min_decisions)
    elif abs(achieved_drop - target_drop) > FIT_DROP_TOLERANCE:
        result["status"] = "not_identifiable_mismatch"
        result["reason"] = (
            "closest achievable drop is %.1f%%, target is %.1f%% "
            "(salience clusters on a gate jump)"
            % (100.0 * achieved_drop, 100.0 * target_drop))
    elif k <= 1e-6 or k >= 1.0 - 1e-6:
        result["status"] = "boundary"
        result["reason"] = "estimate sits on a calibration boundary"
    elif band is not None and band[1] - band[0] < 0.001:
        result["status"] = "degenerate"
        result["reason"] = "bootstrap range is degenerate"
    else:
        result["status"] = "fitted"
        result["reason"] = "within tolerance of the external target"
        result["adopt"] = True
    return result


def format_summary(summary):
    """Human lines for the observed distribution."""
    if not summary.get("awake"):
        return "decisions: %d (no body state)" % summary.get("total", 0)
    kinds = "  ".join(
        "%s %d/%d" % (name, row["passed"], row["n"])
        for name, row in summary.get("kinds", {}).items())
    fatigue = summary.get("fatigue") or {}
    boredom = summary.get("boredom") or {}
    arousal = summary.get("arousal") or {}
    return "\n".join([
        "decisions: %d (%d with body state)"
        % (summary["total"], summary["awake"]),
        "observed: %.3f s between observations, work %.2f per observation "
        "(%.1f/min)"
        % (summary.get("gap_s") or 0.0, summary.get("work_median") or 0.0,
           summary.get("observations_per_minute") or 0.0),
        "salience: median %.3f, p10 %.3f, p90 %.3f (range %.3f..%.3f)"
        % (summary["salience"]["median"], summary["salience"]["p10"],
           summary["salience"]["p90"], summary["salience"]["min"],
           summary["salience"]["max"]),
        "fatigue %.3f..%.3f   boredom %.3f..%.3f   arousal %.3f..%.3f"
        % (fatigue.get("min") or 0.0, fatigue.get("max") or 0.0,
           boredom.get("min") or 0.0, boredom.get("max") or 0.0,
           arousal.get("min") or 0.0, arousal.get("max") or 0.0),
        "passed: %d/%d (%.1f%%)   by kind: %s"
        % (sum(row["passed"] for row in summary.get("kinds", {}).values()),
           summary["awake"], 100.0 * summary["pass_rate"], kinds),
    ])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("log", nargs="?", default=DEFAULT_LOG)
    parser.add_argument("--target", type=float, default=HUMAN_DROP_30MIN,
                        help="required drop over 30 min (default 0.193)")
    parser.add_argument("--base", type=float, default=0.25,
                        help="min_salience the gate starts from")
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--json", action="store_true",
                        help="print the calibration report as JSON")
    args = parser.parse_args(argv)

    if not os.path.exists(args.log):
        if args.json:
            print(json.dumps({"status": "missing_log", "path": args.log}))
        else:
            print("no log at %s" % args.log)
            print("the bot writes one line per gate decision while it is awake;")
            print("let it run for a while, then come back.")
        return 2

    rows = load(args.log)
    report = fit(rows, base=args.base, target_drop=args.target,
                 rounds=args.rounds)
    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0 if report["summary"].get("awake") else 2

    summary = report["summary"]
    if not summary.get("awake"):
        print("decisions: %d (%d with body state)"
              % (summary.get("total", 0), summary.get("awake", 0)))
        print("nothing to fit yet.")
        return 2
    print(format_summary(summary))
    if summary["awake"] < MIN_DECISIONS:
        print()
        print("NOTE: %d decisions is below the %d this file wants before a fit "
              "means anything." % (summary["awake"], MIN_DECISIONS))
        print("      The numbers below are what the data would say, not what "
              "the bot is.")

    if report["status"] == "no_timing":
        print("no usable timing in the log - cannot simulate fatigue.")
        return 2

    print()
    if report["estimate"] is None:
        print("FATIGUE_GATE: not identifiable from this sample.")
        print("  %s." % report["reason"])
        print("  current value in parameters.py: %.3f (kept)" % report["current"])
        return 0

    k = report["estimate"]
    print("FATIGUE_GATE: %.4f (achievable drop %.1f%%, target %.1f%%)"
          % (k, 100.0 * report["achieved_drop"],
             100.0 * report["target_drop"]))
    print("  fatigue after 30 min of this input: %.3f (from %.3f)"
          % (report["fatigue_after_30min"], report["fatigue_fresh"]))
    band = report["bootstrap_90"]
    if band:
        print("  90%% bootstrap range: %.4f .. %.4f" % tuple(band))
    print()
    print("  current value in parameters.py: %.3f" % report["current"])
    if report["adopt"]:
        print("  to adopt: FATIGUE_GATE = %.4f   # fitted, see fit_params.py"
              % k)
    else:
        print("  NOT adopted (%s): keep FATIGUE_GATE = %.3f"
              % (report["status"], report["current"]))
        print("  reason: %s" % report["reason"])
    print()
    print("measured, not chosen:")
    print("  observations per minute: %.1f"
          % (summary.get("observations_per_minute") or 0.0))
    print("  median work per observation: %.2f"
          % (summary.get("work_median") or 0.0))
    print("  share of observations that pass: %.1f%%"
          % (100.0 * summary["pass_rate"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
