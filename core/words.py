"""
The hearing half of learning words: cut speech into units, and count which
unit keeps arriving with which thing on screen.

WHY THIS SHAPE (CAP-11, 2026-10-30)
-----------------------------------
The author's reading of IO-6, which this file takes as given: the clause
forbids language as the *substrate of thought*, not words leaving the mouth.
The inside of this bot holds categories - prototypes and counts - and never a
word.  What lives here is at the periphery: a sound, and the thing that was
in front of it at the time.

Two mechanisms, both from infant work:

* **cutting** the stream into syllable-like units, by the envelope rather than
  by a dictionary.  An infant does not need to know the words to hear where
  one stops; the amplitude dips are enough.
* **cross-situational statistics** (Yu & Smith 2007, Psychological Science
  18:414-420): "they calculate cross-trial statistics with sufficient
  fidelity and by doing so rapidly learn word-referent pairs even in highly
  ambiguous learning contexts."  One moment is hopeless - several sounds,
  several objects - but across many moments the pair that keeps co-occurring
  is the pair.

WHAT THIS DOES NOT DO
---------------------
It does not produce a word, and it does not know any text.  A unit here is a
spectral template with a count, not a string.  Turning it into something the
bot can *say* needs a vocal tract that can imitate it - the next stage, and
one this file deliberately does not fake by pasting text-to-speech on top
(that would put a written word back into the loop).
"""

import collections
import math
import time

import numpy as np

# # ASSUMPTION: segmentation parameters.  No paper gives these for a robot;
# they are the usual values for syllable-sized energy bursts in speech.
FRAME_MS = 20
MIN_UNIT_MS = 80
MAX_UNIT_MS = 400
RELATIVE_FLOOR = 0.25        # a unit has to reach a quarter of the peak
BANDS = 8
BAND_LOW_HZ = 100.0
BAND_HIGH_HZ = 7000.0
SAME_UNIT = 0.90             # cosine similarity to count as the same unit


def _frames(samples, rate):
    size = max(1, int(rate * FRAME_MS / 1000))
    usable = len(samples) // size
    if usable < 2:
        return None, size
    return samples[:usable * size].reshape(usable, size), size


def units_in(samples, rate):
    """
    Cut one stretch of audio into syllable-like runs, by energy only.

    Returns a list of (start_sample, end_sample).  Loudness alone decides
    where a unit begins and ends, which is why a word it has never heard is
    still cut the same way a word it knows is.
    """
    frames, size = _frames(samples, rate)
    if frames is None:
        return []

    energy = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1))
    peak = float(energy.max())
    if peak <= 0:
        return []
    floor = peak * RELATIVE_FLOOR

    out = []
    start = None
    for index, value in enumerate(energy):
        loud = value >= floor
        if loud and start is None:
            start = index
        elif not loud and start is not None:
            out.append((start * size, index * size))
            start = None
    if start is not None:
        out.append((start * size, len(energy) * size))

    min_len = int(rate * MIN_UNIT_MS / 1000)
    max_len = int(rate * MAX_UNIT_MS / 1000)
    return [(a, b) for a, b in out if max_len >= (b - a) >= min_len]


def profile(samples):
    """
    Eight log-spaced band energies, normalised - a crude syllable identity.

    Not a phoneme: there are no formants here.  It is enough to tell one
    repeated utterance from another, which is all a first count needs.
    """
    if len(samples) < 64:
        return None
    spectrum = np.abs(np.fft.rfft(samples.astype(np.float64)))
    freqs = np.fft.rfftfreq(len(samples), 1.0 / 16000.0)

    edges = np.geomspace(BAND_LOW_HZ, BAND_HIGH_HZ, BANDS + 1)
    values = []
    for low, high in zip(edges[:-1], edges[1:]):
        band = spectrum[(freqs >= low) & (freqs < high)]
        values.append(float(band.mean()) if band.size else 0.0)
    total = sum(values)
    if total <= 0:
        return None
    return np.array([v / total for v in values], dtype=np.float64)


def cosine(a, b):
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na <= 0 or nb <= 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class Words:
    """
    Word-shaped sounds, and what was on screen when they arrived.

    `observe` is called with one stretch of audio and the visual categories
    that were in mind at that moment.  It cuts, names the unit by the nearest
    template it already has (or starts a new one), and adds one to the count
    for (unit, scene).  `guess` reads the counts the other way round.
    """

    def __init__(self):
        self.templates = []                  # [np.ndarray]
        self.pairs = collections.Counter()   # (unit, scene) -> count
        self.scenes = collections.Counter()  # scene -> count
        self.units = collections.Counter()   # unit -> count
        self.seen = 0

    def _unit_for(self, vector):
        best, best_sim = None, 0.0
        for index, template in enumerate(self.templates):
            sim = cosine(vector, template)
            if sim > best_sim:
                best, best_sim = index, sim
        if best is not None and best_sim >= SAME_UNIT:
            return best
        self.templates.append(vector)
        return len(self.templates) - 1

    def observe(self, samples, rate, scene, now=None):
        """
        One stretch of audio, and the scene it happened in.

        Returns the units found, which is what a caller needs to log and a
        test needs to assert on.
        """
        if samples is None:
            return []
        samples = np.asarray(samples)
        if samples.dtype != np.int16:
            samples = samples.astype(np.int16)

        found = []
        for start, end in units_in(samples, rate):
            vector = profile(samples[start:end])
            if vector is None:
                continue
            unit = self._unit_for(vector)
            key = scene or "?"
            self.pairs[(unit, key)] += 1
            self.scenes[key] += 1
            self.units[unit] += 1
            found.append(unit)

        self.seen += 1
        return found

    def guess(self, scene, top=3, minimum=2):
        """
        The units that co-occurred with this scene more than chance would.

        Scored by pointwise mutual information: P(unit, scene) divided by
        P(unit) P(scene).  A sound that is everywhere cancels out; a sound
        that only turns up here gets a score above one.  That division is
        what makes "kept arriving together" different from "was present".
        """
        total = max(1, sum(self.units.values()))
        if scene not in self.scenes:
            return []
        p_scene = self.scenes[scene] / float(total)

        scored = []
        for (unit, seen_in), count in self.pairs.items():
            if seen_in != scene or count < minimum:
                continue
            p_joint = count / float(total)
            p_unit = self.units[unit] / float(total)
            lift = p_joint / max(p_unit * p_scene, 1e-9)
            scored.append((round(lift, 3), unit, count))
        scored.sort(reverse=True)
        return scored[:top]

    def render(self, unit, ms=250):
        """
        Turn a learned unit into something a mouth could produce.

        The template is eight band energies; a crude vocal tract is eight
        partials at those bands, each at its own loudness. That is not speech
        and it is not a word in any language - it is a vowel-shaped sound
        whose *shape* is the one that kept arriving with that thing. A baby
        does the same thing before it has phonemes: it reproduces the
        envelope of what it heard.

        Returns [[hz, amplitude], ...] with amplitudes summing to one, or
        None if there is no such unit.
        """
        if not (0 <= unit < len(self.templates)):
            return None
        template = self.templates[unit]
        edges = np.geomspace(BAND_LOW_HZ, BAND_HIGH_HZ, BANDS + 1)
        centres = np.sqrt(edges[:-1] * edges[1:])
        total = float(template.sum())
        if total <= 0:
            return None
        return [[round(float(hz), 1), round(float(amp / total), 3)]
                for hz, amp in zip(centres, template)]

    def state(self):
        """Everything learned, as plain JSON - word learning must survive a
        restart, or every deploy wipes the vocabulary."""
        return {
            "templates": [[float(x) for x in row] for row in self.templates],
            "pairs": [[unit, scene, count]
                      for (unit, scene), count in self.pairs.items()],
            "scenes": dict(self.scenes),
            "units": {str(k): v for k, v in self.units.items()},
            "seen": self.seen,
        }

    def load(self, state):
        if not isinstance(state, dict):
            return
        try:
            self.templates = [np.array(row, dtype=np.float64)
                              for row in state.get("templates", [])]
            self.pairs = collections.Counter({
                (int(unit), scene): int(count)
                for unit, scene, count in state.get("pairs", [])})
            self.scenes = collections.Counter(state.get("scenes", {}))
            self.units = collections.Counter(
                {int(k): int(v) for k, v in state.get("units", {}).items()})
            self.seen = int(state.get("seen", 0))
        except (TypeError, ValueError):
            self.templates, self.pairs = [], collections.Counter()

    def stats(self):
        """
        What it has heard, and what it thinks each scene is called.

        `scenes` is the part that matters after a crossed design: for each
        scene, the units ranked by lift. A word that arrived in every scene
        sits near 1; the one that arrived only here sits above it.
        """
        scenes = {}
        seen = sorted(self.scenes, key=self.scenes.get, reverse=True)[:6]
        for scene in seen:
            scenes[scene] = self.guess(scene, top=3)
        return {
            "units": len(self.templates),
            "associations": len(self.pairs),
            "auditions": self.seen,
            "best": self.guess(max(self.scenes, key=self.scenes.get))
            if self.scenes else [],
            "scenes": scenes,
        }
