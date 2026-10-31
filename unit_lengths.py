"""
What the energy segmenter actually cuts, measured on real audio.

Why this exists
---------------
`words.MAX_UNIT_MS = 400` is marked `# ASSUMPTION` with "no paper gives these
for a robot".  The first literature review suggested raising it to 600 so that
long syllables are not thrown away.  Before changing a behaviour constant on a
suggestion, measure what is being thrown away: this prints the run-length
distribution that `words.units_in` works on, and how many runs each candidate
cap would keep.

What the four minutes of film dialogue showed (2026-10-31):

    <80 ms      24.6%    consonant bursts, clicks - dropped on purpose
    80-400 ms   47.1%    kept
    400-600 ms   4.8%    the only runs a 600 ms cap would rescue
    >=800 ms    21.0%    and 20.4% span the whole 1 s chunk: continuous
                         sound whose energy never dips below 25% of the
                         chunk's own peak

So raising the cap to 600 recovers 24 of 505 runs (+10%) and files everything
above it - a fifth of the runs, half the clip's duration - as one one-second
"word", which is worse than dropping it.  The failure is the fixed relative
floor on continuous sound, not the cap.

What was done instead: `words.units_in` cuts a too-long run at the valleys
inside it, all at once, where a valley is at most `SPLIT_DEPTH` (0.5) of the
quieter of the two nuclei on either side of it - Mermelstein (1975, JASA
58:880-883) puts syllabic boundaries at energy minima.  On this clip that took
the raw run count from 238 to 353 units, median 180 ms, none longer than
400 ms; through the gate, 221 became 309 (four minutes of film, 241 one-second
chunks) and the word vocabulary 8 categories became 11, the largest holding 74.
It also broke the layer above at first: more, more varied units made one
category's tolerance grow until it held the whole film (7 categories became
1), which is why `CATEGORY_CEILING` exists.

No constant is changed by this script.  It measures.

Usage:
    python unit_lengths.py path/to/audio.wav [chunk_seconds]

The wav must be the rate the pipeline uses (16 kHz, mono, s16le); anything
else is refused rather than silently resampled, because the numbers below are
about this segmenter at that rate.
"""

import sys
import wave

import numpy as np

from core import words


def runs_in_chunk(piece, rate):
    """Energy runs in one chunk, in milliseconds, before the length filter."""
    frames, size = words._frames(piece, rate)
    if frames is None:
        return []
    energy = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1))
    peak = float(energy.max())
    if peak <= 0:
        return []
    floor = peak * words.RELATIVE_FLOOR

    out = []
    start = None
    for index, value in enumerate(energy):
        loud = value >= floor
        if loud and start is None:
            start = index
        elif not loud and start is not None:
            out.append((index - start) * size / rate * 1000.0)
            start = None
    if start is not None:
        out.append((len(energy) - start) * size / rate * 1000.0)
    return out


def main(argv):
    if len(argv) < 2:
        print(__doc__.strip())
        return 2
    path = argv[1]
    chunk_seconds = float(argv[2]) if len(argv) > 2 else 1.0

    with wave.open(path, "rb") as handle:
        rate = handle.getframerate()
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        count = handle.getnframes()
        data = np.frombuffer(handle.readframes(count), dtype=np.int16)

    if rate != 16000 or channels != 1 or width != 2:
        print("refusing: expected 16000 Hz mono s16le, got %d Hz %d ch %d bit"
              % (rate, channels, width * 8))
        return 2

    chunk = int(rate * chunk_seconds)
    chunks = [data[start:start + chunk]
              for start in range(0, len(data) - chunk + 1, chunk)]
    durations = []
    for piece in chunks:
        durations.extend(runs_in_chunk(piece, rate))

    if not durations:
        print("no runs: the file is silent or shorter than one chunk")
        return 1

    d = np.array(durations)
    print("%s: %.1f s, %d runs of energy" % (path, len(data) / float(rate), d.size))

    edges = [(0, 80), (80, 200), (200, 300), (300, 400), (400, 500),
             (500, 600), (600, 800), (800, 10 ** 9)]
    print("\n  run length      count    share")
    for low, high in edges:
        n = int(((d >= low) & (d < high)).sum())
        label = "%d-%d ms" % (low, high) if high < 10 ** 9 else ">= 800 ms"
        print("  %-14s %6d   %5.1f%%" % (label, n, 100.0 * n / d.size))

    print("\n  what a cap would keep, with the current %d ms floor:"
          % words.MIN_UNIT_MS)
    for cap in (400, 500, 600, 800, 1200):
        n = int(((d >= words.MIN_UNIT_MS) & (d <= cap)).sum())
        print("    %4d ms -> %4d runs (%.1f%% of all runs)"
              % (cap, n, 100.0 * n / d.size))

    spanning = int((d >= 1000.0 * chunk_seconds * 0.9).sum())
    print("\n  runs spanning >= 90%% of a %.1f s chunk: %d (%.1f%%)"
          % (chunk_seconds, spanning, 100.0 * spanning / d.size))
    print("  those are continuous sound, not long syllables: raising the cap")
    print("  would file each of them as one unit")

    # The splitter's constant is a dip in disguise: valley <= depth *
    # min(left_peak, right_peak) is "the valley sits at least -20log10(depth)
    # dB below *both* adjacent peaks", which is the quantity de Jong & Wempe
    # (2009) call the minimum dip near peak.  So the published numbers can be
    # read straight off this table (2026-10-31).
    print("\n  the split decision in the units the literature uses:")
    print("    dip dB   depth   units   units/s   source")
    original = words.SPLIT_DEPTH
    published = (
        (6.02, "current value, no source"),
        (4.0, "de Jong & Wempe 2009, filtered sound"),
        (3.0, "Mermelstein 1975: beyond this, points are missed"),
        (2.0, "Mermelstein 1975 / Mertens 1987 / de Jong & Wempe 2009"),
        (0.30, "Arzbecker et al. 2025 optimum (PD speech)"),
    )
    total_seconds = len(data) / float(rate)
    try:
        for db, source in published:
            words.SPLIT_DEPTH = 10 ** (-db / 20.0)
            n = sum(len(words.units_in(piece, rate)) for piece in chunks)
            print("    %5.2f    %.3f   %5d   %5.1f     %s"
                  % (db, words.SPLIT_DEPTH, n, n / total_seconds, source))
    finally:
        words.SPLIT_DEPTH = original
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
