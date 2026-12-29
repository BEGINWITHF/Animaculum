"""
Which key is this in, and is it major or minor?

Why this exists (2026-10-30, OPEN-24)
-------------------------------------
Gu, Shao, Li & Fan 2026 found *harmonic complexity and musical mode* the key
predictors of valence across 1,802 music excerpts.  Færøvik & Specht 2026
give the direction: "Major modes typically convey a sense of happiness, while
minor modes are linked to feelings of sadness", and in their data minor-mode
compositions were rated consistently higher on unease.  So if the body is
going to have a valence at all, it needs to know which mode it is hearing.

How a key is found here
-----------------------
The classic probe-tone result: listeners rate how well each of the twelve
pitch classes fits a key, and those ratings form a stable profile for major
and for minor (Krumhansl & Kessler 1982, Psychological Review 89:334-368).
So the audio is reduced to a twelve-bin chroma vector, and every one of the
24 candidate keys (12 tonics x 2 modes) is scored by correlating that vector
with a rotated profile.  The best correlation wins.

That is a *correlational* key finder, not a generative model of harmony: it
answers "which key does this resemble" and makes no claim about the notes
being played.  It is also the reason the answer comes with a confidence -
a single sustained tone correlates about equally with every key, and the
confidence says so instead of inventing one.
"""

import numpy as np

# Krumhansl & Kessler 1982, probe-tone ratings for the major and minor keys,
# tonic first.  These are measured listener judgements, not a hand-made
# template.
MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

# # ASSUMPTION: the band the chroma is taken from.  Below 55 Hz there is
#               little pitch to speak of, and above 2 kHz harmonics dominate
#               the energy without adding pitch classes.
LOW_HZ = 55.0
HIGH_HZ = 2000.0

# # ASSUMPTION: how much better the winning key must fit before the answer
#               counts.  A single sustained tone scored a spread of 0.0003
#               between its best and second-best key; a triad scores 0.07 or
#               more.  0.02 sits between them and is a convention, not a
#               measured threshold.
MIN_KEY_SPREAD = 0.02

NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def chroma(samples, rate):
    """
    Twelve pitch-class energies, normalised to sum to one.

    Each FFT bin is folded onto the nearest semitone.  Squaring the magnitude
    first keeps a loud bass note from being outvoted by a crowd of quiet
    harmonics.
    """
    data = np.asarray(samples, dtype=np.float64)
    if data.size < 512:
        return None
    data = data - data.mean()
    window = np.hanning(len(data))
    spectrum = np.abs(np.fft.rfft(data * window))
    freqs = np.fft.rfftfreq(len(data), 1.0 / float(rate))

    inside = (freqs >= LOW_HZ) & (freqs <= min(HIGH_HZ, rate / 2.0))
    if not np.any(inside):
        return None

    pitch = 69.0 + 12.0 * np.log2(freqs[inside] / 440.0)
    classes = np.round(pitch).astype(int) % 12
    energy = spectrum[inside] ** 2

    out = np.zeros(12)
    for index, value in zip(classes, energy):
        out[index] += float(value)
    total = float(out.sum())
    if total <= 0.0:
        return None
    return out / total


def _correlate(a, b):
    a = a - a.mean()
    b = b - b.mean()
    denominator = float(np.sqrt((a * a).sum() * (b * b).sum()))
    if denominator <= 0.0:
        return 0.0
    return float((a * b).sum() / denominator)


def analyse(vector):
    """
    (mode_value, confidence, tonic) for one chroma vector.

    mode_value is 1.0 for major and 0.0 for minor; confidence is how much
    better the winning key fits than the runner-up, 0..1.  When nothing is
    pitched, confidence is 0 and mode_value is 0.5 - the neutral answer,
    because "no key" is not the same as "minor".
    """
    if vector is None or float(np.sum(vector)) <= 0.0:
        return 0.5, 0.0, None

    vector = np.asarray(vector, dtype=np.float64)

    scores = []
    for tonic in range(12):
        for mode, profile in ((1.0, MAJOR_PROFILE), (0.0, MINOR_PROFILE)):
            rotated = np.roll(profile, tonic)
            scores.append((_correlate(vector, rotated), mode, tonic))

    scores.sort(key=lambda item: -item[0])
    best, second = scores[0], scores[1]
    spread = best[0] - second[0]
    if spread < MIN_KEY_SPREAD:
        return 0.5, 0.0, None
    confidence = max(0.0, min(1.0, spread / 0.10))
    return best[1], confidence, best[2]


def name(tonic):
    return None if tonic is None else NOTE_NAMES[int(tonic) % 12]
