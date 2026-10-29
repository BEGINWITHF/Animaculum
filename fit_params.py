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

The log is written by MemoryPipeline._log_decision, one line per gate
decision, and contains no content - a salience, a threshold, two body numbers,
a work amount and a boolean.
"""

import argparse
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


def fatigue_after(seconds, gap, work):
    """Fatigue after `seconds` of continuous work at the observed rate."""
    body = Body(now=0.0)
    t = 0.0
    step = max(gap, 0.05)
    while t < seconds:
        t += step
        body.work(t, amount=work)
    return body.fatigue(seconds)


def acceptance(saliences, fatigue, boredom, k, base):
    """Share of observations that clear the gate at this fatigue."""
    gate = max(0.21, min(0.95, base + k * fatigue - P.BOREDOM_GATE * boredom))
    if not saliences:
        return 0.0
    return sum(1 for s in saliences if s >= gate) / float(len(saliences))


def implied_gate(saliences, gap, work, base=0.25, boredom=0.0,
                 target_drop=HUMAN_DROP_30MIN, steps=200):
    """
    The FATIGUE_GATE that reproduces the human drop, or None.

    Binary search on k in [0, 1]: acceptance is monotonically non-increasing
    in k, so the ratio falls monotonically and one crossing exists at most.
    """
    fresh = fatigue_after(0.0, gap, work)
    tired = fatigue_after(WINDOW_S, gap, work)

    def ratio(k):
        start = acceptance(saliences, fresh, boredom, k, base)
        end = acceptance(saliences, tired, boredom, k, base)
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


def bootstrap(saliences, gap, work, rounds=200, seed=7):
    """A crude range for the estimate: resample the salience distribution."""
    rng = random.Random(seed)
    values = []
    for _ in range(rounds):
        sample = [saliences[rng.randrange(len(saliences))]
                  for _ in saliences]
        got = implied_gate(sample, gap, work)
        if got is not None:
            values.append(got[0])
    if not values:
        return None
    values.sort()
    return values[int(0.05 * len(values))], values[int(0.95 * len(values))]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("log", nargs="?", default=DEFAULT_LOG)
    parser.add_argument("--target", type=float, default=HUMAN_DROP_30MIN,
                        help="required drop over 30 min (default 0.193)")
    parser.add_argument("--base", type=float, default=0.25,
                        help="min_salience the gate starts from")
    parser.add_argument("--rounds", type=int, default=200)
    args = parser.parse_args(argv)

    if not os.path.exists(args.log):
        print("no log at %s" % args.log)
        print("the bot writes one line per gate decision while it is awake;")
        print("let it run for a while, then come back.")
        return 2

    rows = load(args.log)
    awake = [r for r in rows if "f" in r]
    print("decisions: %d (%d with body state)" % (len(rows), len(awake)))
    if not awake:
        print("nothing to fit yet.")
        return 2

    saliences = [r["s"] for r in awake]
    passes = sum(1 for r in awake if r["ok"])
    gap, work = observed_rate(awake)
    print("observed: %.1f s between observations, work %.2f per observation"
          % (gap or 0.0, work or 0.0))
    print("salience: median %.3f, p10 %.3f, p90 %.3f"
          % (sorted(saliences)[len(saliences) // 2],
             sorted(saliences)[max(0, int(0.1 * len(saliences)) - 1)],
             sorted(saliences)[min(len(saliences) - 1,
                                   int(0.9 * len(saliences)))]))
    print("passed: %d/%d (%.1f%%)"
          % (passes, len(awake), 100.0 * passes / len(awake)))

    if len(awake) < MIN_DECISIONS:
        print()
        print("NOTE: %d decisions is below the %d this file wants before a fit "
              "means anything." % (len(awake), MIN_DECISIONS))
        print("      The numbers below are what the data would say, not what "
              "the bot is.")

    if gap is None or work is None:
        print("no usable timing in the log - cannot simulate fatigue.")
        return 2

    got = implied_gate(saliences, gap, work, base=args.base,
                       target_drop=args.target)
    print()
    if got is None:
        print("FATIGUE_GATE: not identifiable from this sample.")
        print("  A full-strength fatigue term would still not move acceptance "
              "by %.1f%% over 30 min" % (100.0 * args.target))
        print("  on the salience this bot actually received - either the "
              "sample is too uniform,")
        print("  or the scenes were all either obviously worth keeping or "
              "obviously not.")
        return 0

    k, fresh, tired, achieved = got
    print("FATIGUE_GATE: %.3f" % k)
    print("  fatigue after 30 min of this input: %.3f (from %.3f)"
          % (tired, fresh))
    print("  acceptance would fall %.1f%% over those 30 min (target %.1f%%)"
          % (100.0 * (1.0 - achieved), 100.0 * args.target))
    band = bootstrap(saliences, gap, work, rounds=args.rounds)
    if band:
        print("  90%% bootstrap range: %.3f .. %.3f" % band)
        if band[1] - band[0] < 0.001:
            print("  ⚠ degenerate: every resample gives the same value.  The")
            print("    salience this bot received is clustered, so the gate")
            print("    moves acceptance in jumps and k cannot be placed more")
            print("    finely than one jump.  Do not treat this as a fit.")
    if abs(achieved - (1.0 - args.target)) > 0.02:
        print("  ⚠ the closest achievable drop is %.1f%%, not the %.1f%% "
              "target:" % (100.0 * (1.0 - achieved), 100.0 * args.target))
        print("    the estimate sits on a jump between two groups of frames.")
    print()
    print("  current value in parameters.py: %.3f" % P.FATIGUE_GATE)
    print("  to adopt: FATIGUE_GATE = %.3f   # fitted, see fit_params.py" % k)

    print()
    print("measured, not chosen:")
    print("  observations per minute: %.1f" % (60.0 / gap if gap else 0.0))
    print("  median work per observation: %.2f" % work)
    print("  share of observations that pass: %.1f%%"
          % (100.0 * passes / len(awake)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
