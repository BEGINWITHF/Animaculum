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

The obvious repair is to cut a long run at the valleys inside it: Mermelstein
(1975, JASA 58:880-883, "Automatic segmentation of speech into syllabic
units") puts syllabic boundaries exactly at energy minima.  That was
implemented and measured on the same clip, and it does what it promises -
238 units became 429, median 160 ms, none longer than 400 ms - but the
vocabulary it feeds collapsed from 7 categories to one, through the real
pipeline as well as a bare `Words()`:

    tolerance = 3 * (mean member distance) + MIN_SPREAD

with a single category that mean grows as the category absorbs more varied
tokens and the tolerance grows with it: 0.16 becomes 0.29, and 0.29 is wider
than the distance between two different vowels (>= 0.10 measured).  One
category then swallows the film.  With `CATEGORY_SIGMAS` at 1.5 instead of
3.0 the same 429 units give 12 categories, so the splitter is not what
breaks - the tolerance is, and what to do about it is a design decision, not
a parameter tweak.  So the splitter is held (2026-10-31); this script keeps
the evidence for the segmenter half of the question.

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
    durations = []
    for start in range(0, len(data) - chunk + 1, chunk):
        durations.extend(runs_in_chunk(data[start:start + chunk], rate))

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
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
