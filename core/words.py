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

from core import formants

# # ASSUMPTION: segmentation parameters.  No paper gives these for a robot;
# they are the usual values for syllable-sized energy bursts in speech.
FRAME_MS = 20
MIN_UNIT_MS = 80
MAX_UNIT_MS = 400
RELATIVE_FLOOR = 0.25        # a unit has to reach a quarter of the peak
BANDS = 8
BAND_LOW_HZ = 100.0
BAND_HIGH_HZ = 7000.0
SAME_UNIT = 0.95            # mean absolute difference, formants weighted 3x
FORMANT_WEIGHT = 3.0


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


def profile(samples, rate=16000):
    """
    What a sound *is*, for the purpose of telling it from another.

    Eight band shares (the shape of the spectrum) plus F1 and F2 on the
    ERB-rate scale (where its resonances sit).  Both parts are bounded
    0..1, which is what lets the similarity below be a difference rather
    than an angle.
    """
    if len(samples) < 64:
        return None
    data = np.asarray(samples, dtype=np.float64)
    spectrum = np.abs(np.fft.rfft(data))
    freqs = np.fft.rfftfreq(len(data), 1.0 / float(rate))

    edges = np.geomspace(BAND_LOW_HZ, BAND_HIGH_HZ, BANDS + 1)
    values = []
    for low, high in zip(edges[:-1], edges[1:]):
        band = spectrum[(freqs >= low) & (freqs < high)]
        values.append(float(band.mean()) if band.size else 0.0)
    total = sum(values)
    if total <= 0:
        return None
    bands = np.array([v / total for v in values], dtype=np.float64)

    f1, f2 = formants.normalised(data, rate)
    return np.concatenate([bands, np.array([f1, f2], dtype=np.float64)])


def similarity(a, b):
    """
    How alike two profiles are: one minus a weighted mean absolute
    difference, on the same rule vision and hearing use (Barsalou 1999 -
    a simulation is matched by how close it is, not by its angle).

    Cosine was tried first and was the wrong tool: every component is
    non-negative, so a weighted-up positive sub-vector drags every pair
    toward the same direction and four different vowels scored 0.93 with
    each other.  Formants are weighted up because they are what a person
    hears a vowel by (Peterson & Barney 1952), and eight coarse bands are
    nearly the same for every voiced sound.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or not a.size:
        return 0.0
    difference = np.abs(a - b)
    # Bands weigh 1, the two formants weigh FORMANT_WEIGHT each.
    total = difference[:BANDS].sum() + FORMANT_WEIGHT * difference[BANDS:].sum()
    return 1.0 - float(total) / (BANDS + 2.0 * FORMANT_WEIGHT)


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
            sim = similarity(vector, template)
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
            vector = profile(samples[start:end], rate)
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

    def render(self, unit):
        """
        The two resonances of a learned unit - all a mouth needs to say it.

        Not partials any more: a person does not emit band energies, they
        drive a glottal source through a vocal tract, and what makes the
        vowel is where the tract resonates (Fant 1960).  So the host sends
        F1 and F2 and the device does the filtering; the sound it makes is
        the shape of the one it heard.
        """
        if not (0 <= unit < len(self.templates)):
            return None
        template = self.templates[unit]
        if len(template) < 10:
            return None
        f1 = formants.hz_from_fraction(template[8])
        f2 = formants.hz_from_fraction(template[9])
        if f1 <= 0 or f2 <= 0:
            return None
        return {"f1": round(f1), "f2": round(f2)}

    def state(self):
        """Everything learned, as plain JSON - word learning must survive a
        restart, or every deploy wipes the vocabulary.

        `format` 2 (2026-10-30): the last two numbers of a template used to
        be F1/F2 as ratios of 8000 Hz; they are now positions on the ERB
        scale.  Same length, different meaning - a format-1 row would be
        read as the wrong vowel, so `load` drops those and says how many.
        """
        return {
            "format": 2,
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
            if state.get("format", 1) < 2:
                old = len(state.get("templates", []))
                if old:
                    print("[words] dropping %d template(s) written when the "
                          "formants were ratios and not ERB: the numbers "
                          "changed meaning, not just value" % old)
                self.templates, self.pairs = [], collections.Counter()
                self.scenes, self.units = (collections.Counter(),
                                           collections.Counter())
                self.seen = 0
                return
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
