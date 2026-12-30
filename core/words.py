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
from core import parameters as P

# # ASSUMPTION: segmentation parameters.  No paper gives these for a robot;
# they are the usual values for syllable-sized energy bursts in speech.
#
# Revised 2026-10-31: a run longer than MAX_UNIT_MS is no longer thrown away
# whole.  Measured on four minutes of film dialogue, a fifth of the runs span a
# whole one-second chunk - continuous sound whose energy never falls below a
# quarter of the chunk's own peak - and dropping them meant "cannot hear words
# while somebody is talking".  A bigger cap is not the fix (400 -> 600 rescues
# 5% of the runs and would file a second of speech as one word); a cut at the
# valley between two nuclei is.
#
# MECHANISM: Mermelstein (1975), "Automatic segmentation of speech into
#         syllabic units", JASA 58(4):880-883 - syllabic boundaries are taken
#         at minima of the energy/spectral-change curve.
FRAME_MS = 20
MIN_UNIT_MS = 80
MAX_UNIT_MS = 400
RELATIVE_FLOOR = 0.25        # a unit has to reach a quarter of the peak
# How deep a valley must be before it separates two syllables inside one long
# run.  The rule below is a dip, not a ratio: valley <= SPLIT_DEPTH *
# min(left_peak, right_peak) says the valley sits at least d dB below *both*
# adjacent peaks, with d = -20*log10(SPLIT_DEPTH).  0.794 is 2 dB.
#
# SOURCE: Mertens (1987), "Automatic segmentation of speech into syllables",
#         European Conference on Speech Technology, p.881: "If the intensity
#         difference at the largest dip exceeds the 2 dB threshold" - 25 ms
#         RMS, 5 ms step, band 500-3000 Hz, Mermelstein's convex-hull method.
#         de Jong & Wempe (2009), Behav Res Methods 41:385-390, made 2 dB the
#         default of the Praat syllable-nuclei script (4 dB for filtered
#         sound).  Mermelstein (1975) reports every result at d = 2 dB and
#         says d > 3 dB misses significant segmentation points.
# CANDIDATE: Arzbecker, Stipancic, Greenlee & Tjaden (2025), JASA Express
#         Letters 5, doi:10.1121/10.0036021, optimised this very dip over 120
#         recordings by 60 speakers against manual syllable counts: 0.30 dB
#         (SD 0.36).  Not taken as the default because on this ear's 20 ms
#         broadband envelope it is already "cut at every local minimum" -
#         1141 units against a ceiling of 1161 on four minutes of film, and
#         it doubles the sub-80 ms fragments the length filter throws away.
#         It is the value to re-fit against real phone speech.
# SWAP:   any published dB figure; only _split_long reads it.  The effective
#         range is (0.25, 1.0] - below RELATIVE_FLOOR nothing can qualify.
SPLIT_DEPTH = 0.794          # 2 dB below both adjacent peaks
BANDS = 8
BAND_LOW_HZ = 100.0
BAND_HIGH_HZ = 7000.0
# Categorical perception (2026-10-30)
# -----------------------------------
# A single similarity threshold for the whole vocabulary is not how a vowel
# is heard.  What a person has is categories with a *boundary* between them:
# identification flips sharply once a token crosses it (Liberman et al.
# 1957), while tokens on the same side are pulled toward the prototype and
# become hard to tell apart (Kuhl 1991's perceptual magnet; Feldman,
# Griffiths & Morgan 2009 show that the pull is what optimal inference under
# category noise produces).  So the decision is made *between* prototypes -
# nearest wins, and the boundary is wherever two of them are equally close -
# and a new category is built only when the token falls outside what the
# nearest category has actually contained.
#
# That last part needs a number, and one is not in the literature: how far
# outside counts as a different sound.  It is the ordinary outlier rule here
# (three spreads), and the spread is learned from the category's own members
# rather than set by hand.
# # ASSUMPTION: three spreads, and a floor under a category that has only
#               been heard once.  The floor comes from measurement, not
#               taste: the widest same-vowel difference between voices
#               (pitch 105-135 Hz, 220-280 ms) was 0.018 on this scale,
#               while every cross-vowel difference was at least 0.10, so
#               0.05 is 2.7x the widest within-vowel difference and half the
#               narrowest between-vowel one.
CATEGORY_SIGMAS = 3.0
MIN_SPREAD = 0.05
# How wide a category is ever allowed to get.  Found 2026-10-31: the rule above
# is unbounded in one direction, and the bound it needs is already measured.
# A category's spread is the mean distance of its members from its prototype,
# so absorbing a distant token widens the category, which raises the tolerance,
# which admits still more distant tokens - with a single category there is no
# nearest neighbour to stop it, and on four minutes of film dialogue it grew
# from 0.16 to 0.29 while two different vowels are only 0.10 apart.  One
# category then swallowed the entire clip.
#
# The ceiling is the same measurement that set MIN_SPREAD: MIN_SPREAD is *half*
# the narrowest distance between two different sounds, so twice it is that
# distance itself.  Past that, a token is as far from the prototype as another
# sound is - by measurement, not by taste - and it gets a category of its own.
# # ASSUMPTION: that a vowel's between-sound distance is the right ceiling for
#               every sound a robot hears.  Vowels are what was measured; music
#               and noise are not in that sample.
CATEGORY_CEILING = 2.0 * MIN_SPREAD
# Measured across the same voices: weighting the formants 10x widens the
# gap between the widest within-vowel difference and the narrowest
# between-vowel one from 0.062 to 0.084.  Peterson & Barney 1952 is why the
# formants get to dominate at all - they are what places a vowel.
FORMANT_WEIGHT = 10.0
# CAP-11 stage 3: hearing one's own voice back.  The window and the two
# numbers are ours; the mechanism is DIVA's (Guenther: feedforward plus
# auditory feedback, the feedback keeping the map calibrated).
# # ASSUMPTION: 15% formant distance is still "my voice"; 0.1 is the same
#               learning rate the hearing ledger drifts with.
SELF_TOLERANCE = 0.15
SELF_FEEDBACK_GAIN = 0.10
# A two-syllable utterance crosses a 0.5 s microphone chunk boundary: the tail
# of the second syllable arrives in the next chunk after its armed target was
# already consumed.  Keep a short trace of the emitted formant pair and treat
# a short (< SELF_TAIL_MAX_S) residual matching it as self-hearing, not as an
# external word.  Full teacher repetitions are longer than the residual
# threshold, so they still get heard as external social feedback.
SELF_TAIL_WINDOW_S = 2.5
SELF_TAIL_MAX_S = 0.245
# Imitation motor corrections are small vocal-tract adjustments, not a new
# formant target.  A correction beyond 35% of the template or pushing the
# output outside vowel range is drift (observed live after long runs: offsets
# of -1000 Hz made render() return None or an unhearable sound); drop it and
# fall back to the template target.  # ASSUMPTION (engineering)
MOTOR_OFFSET_LIMIT = 0.35
MIN_F1_HZ = 100.0
MIN_F2_HZ = 200.0
# When the caregiver repeatedly answers a produced form with another known
# sound in the contingency window, treat it as corrective evidence: after
# this many consistent corrections (within the evidence window) rebind that
# scene's word form to the heard form instead of only eroding the old habit.
# # ASSUMPTION (engineering): two consistent corrections; avoids a single
# noise/room-loop misclassification renaming a settled word.
REBIND_CORRECTIONS_REQUIRED = 2
REBIND_UNKNOWN_SCENE_REQUIRED = 3
REBIND_CORRECTION_WINDOW_S = 300.0
# Imitation is a sensorimotor correction, not a second vocabulary.  The
# perceptual template stays the external target; a separate motor offset is
# what the mouth adds to it.  The feedback loop moves that offset, so the
# next attempt comes out closer to what was heard (DIVA's feedforward map,
# Guenther 2016).
# # ASSUMPTION: 35% of the formant error per attempt, and 12% relative
#               distance counts as "close enough".  The tolerance is the
#               same order as SELF_TOLERANCE; the gain is a stable step for
#               a first-order loop and is not from a paper.
IMITATION_GAIN = 0.35
IMITATION_TOLERANCE = 0.12


def _frames(samples, rate):
    size = max(1, int(rate * FRAME_MS / 1000))
    usable = len(samples) // size
    if usable < 2:
        return None, size
    return samples[:usable * size].reshape(usable, size), size


def _split_long(energy, start, stop, size, rate):
    """
    Cut a run that is too long at the valleys between its syllable nuclei.

    The floor that found the run was `RELATIVE_FLOOR` of the *chunk's* peak,
    which is why a run can be a whole second of speech: every frame in it is
    above that line.  Inside such a run the energy falls between nuclei -
    Mermelstein (1975) puts syllabic boundaries exactly at those minima - and
    every minimum that is at most `SPLIT_DEPTH` of the peaks on both sides of
    it is taken as a boundary, all at once.

    All at once, not one at a time: cutting at the deepest valley first would
    leave each half holding that same valley on its edge, whose neighbour on
    that side is the valley itself - so the halves could never be cut again.

    A sustained note has no minimum that deep anywhere inside it, so it comes
    back whole: still too long, still dropped.
    """
    max_len = int(rate * MAX_UNIT_MS / 1000)
    if (stop - start) * size <= max_len or stop - start < 5:
        return [(start, stop)]

    # Both sides of a candidate valley are measured where they actually are.
    # The first version of this used the run's overall maximum as the left
    # peak, which is not a left peak at all: it made the quieter side decide
    # every cut, and a sound that only decays could be chopped into pieces
    # with no two nuclei in it.
    prefix = np.maximum.accumulate(energy[start:stop])
    suffix = np.maximum.accumulate(energy[start:stop][::-1])[::-1]
    cuts = []
    for index in range(start + 1, stop - 1):
        value = float(energy[index])
        if value > float(energy[index - 1]) or value > float(energy[index + 1]):
            continue
        if cuts and index - cuts[-1] <= 2:
            # One dip, several flat frames: keep the lower of the two.
            if value < float(energy[cuts[-1]]):
                cuts[-1] = index
            continue
        left_peak = float(prefix[index - start - 1])
        right_peak = float(suffix[index - start + 1])
        if value <= SPLIT_DEPTH * min(left_peak, right_peak):
            cuts.append(index)

    if not cuts:
        return [(start, stop)]

    edges = [start] + cuts + [stop]
    return [(a, b) for a, b in zip(edges[:-1], edges[1:])]


def units_in(samples, rate):
    """
    Cut one stretch of audio into syllable-like runs, by energy only.

    Returns a list of (start_sample, end_sample).  Loudness alone decides
    where a unit begins and ends, which is why a word it has never heard is
    still cut the same way a word it knows is.

    A run begins and ends where the energy crosses a quarter of the whole
    stretch's peak; a run that comes out too long to be a syllable is cut
    again at the valleys inside it.  On four minutes of film dialogue the
    second cut is what recovered the syllables inside continuous speech, which
    the single scale threw away whole (2026-10-31).
    """
    frames, size = _frames(samples, rate)
    if frames is None:
        return []

    energy = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1))
    peak = float(energy.max())
    if peak <= 0:
        return []
    floor = peak * RELATIVE_FLOOR

    runs = []
    start = None
    for index, value in enumerate(energy):
        loud = value >= floor
        if loud and start is None:
            start = index
        elif not loud and start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(energy)))

    min_len = int(rate * MIN_UNIT_MS / 1000)
    max_len = int(rate * MAX_UNIT_MS / 1000)
    out = []
    for start, stop in runs:
        for a, b in _split_long(energy, start, stop, size, rate):
            if max_len >= (b - a) * size >= min_len:
                out.append((a * size, b * size))
    return out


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
    if f2 <= 0.0:
        # No second resonance: no vocal tract, so no vowel.  The ear still
        # describes this sound (OPEN-24 gave it flux, onset rate,
        # harmonicity and pitch for exactly this case); a word does not.
        # On four minutes of film dialogue 19 of 1,093 windows were like
        # this and each one used to open a category of its own.
        return None
    if formants.hz_from_fraction(f1) > formants.MAX_F1_HZ:
        # A "first formant" above any human vocal tract is a film score, a
        # violin, or a bad fit - not a vowel.  On the same clip one cluster
        # at F1 1693 Hz held 92 windows and was being stored as a vowel.
        return None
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
        self.spreads = []                    # [float] how varied each has been
        self.last_heard = {}                 # unit -> wall clock, for forgetting
        self.pairs = collections.Counter()   # (unit, scene) -> count
        self.scenes = collections.Counter()  # scene -> count
        self.units = collections.Counter()   # unit -> count
        # A word form is a scene plus the syllable sequence the mouth has
        # used for it: (scene, (unit, ...)) -> times said.  This is a motor
        # habit for a referent, not a label we supplied (2026-11-02).
        self.phrases = collections.Counter()
        # Candidate forms heard while a scene was present, before there is
        # enough evidence to bind one: (scene, (unit, ...)) -> hearings.
        self.phrase_votes = collections.Counter()
        # One-trial fast maps: (scene, (unit, ...)) -> when last heard.
        # They guide comprehension briefly, but are not yet a settled form
        # and are not available to production (Bion et al. 2013).
        self.fast_maps = {}
        # Which order two scenes have been named in: (first, second) -> times.
        # Usage-based order, not a grammatical rule (Tomasello 2003).
        self.order = collections.Counter()
        self.seen = 0
        self.feedback_count = 0              # own voice heard back
        # Unit -> [F1 offset, F2 offset] in Hz.  The mouth adds this to the
        # perceptual template; imitation moves it, so the heard output can
        # approach the external target even if the synthesizer is biased.
        self.motor = {}
        # The external unit being practised now, and what happened last time.
        self._imitation = None
        self.imitation_attempts = 0
        self.imitation_successes = 0
        self.last_imitation = None
        # Self-hearing targets still owed a sound: [(f1, f2, at, window)].
        # A phrase arms one per syllable, in playback order (2026-11-02).
        self._expected = []
        self._expected_ears = []
        # Recently emitted formant pairs: [(f1_fraction, f2_fraction, at, ear)].
        # Used only to ignore short own-voice residuals after a chunk boundary.
        self._recent_self = []
        # Optional callable (samples, rate) -> 10-d profile for the neural
        # self-ear; None resolves core.voice_neural.neural_profile lazily.
        self.neural_profile = None
        # M5: the last phrase just spoken, waiting for a contingent answer
        # from the caregiver; ephemeral, never persisted.
        self._expected_understanding = None
        self.social_confirmed = 0
        # Contingent mismatch: the caregiver answered a produced form with a
        # different known form inside the same window.  Counted as corrective
        # evidence, never stored in memory (M5, 2026-12-20).
        self.social_mismatches = 0
        # Short-lived (scene, heard_form) -> timestamps of corrective replies
        # used to re-anchor a drifted phrase after repeated evidence.
        self._correction_evidence = {}
        self.drift_rebinds = 0

    def _unit_for(self, vector):
        """
        Which category this token falls in - or none, and then it makes one.

        The choice is made between prototypes (nearest wins), so the
        boundary is sharp without a threshold: crossing the midpoint between
        two categories changes the answer completely, which is the stair-step
        identification function category perception means.  A token that is
        farther than `CATEGORY_SIGMAS` spreads from the nearest category is
        not a bad example of it; it is a new sound.
        """
        best, best_distance = None, float("inf")
        for index, template in enumerate(self.templates):
            distance = 1.0 - similarity(vector, template)
            if distance < best_distance:
                best, best_distance = index, distance

        if best is None:
            self.templates.append(vector)
            self.spreads.append(0.0)
            return 0

        # A category may widen as it hears variation, but not past the point
        # where a token is as far away as a different sound is
        # (CATEGORY_CEILING).  Without that cap the widening feeds itself and
        # one category swallows everything.
        tolerance = min(CATEGORY_SIGMAS * self.spreads[best] + MIN_SPREAD,
                        CATEGORY_CEILING)
        if len(self.templates) > 1:
            # Between two categories, a token is an instance of the nearer
            # one - a person hears an /a/ at the middle of an /a/-/i/
            # continuum as one or the other, never as a third sound.  New
            # categories come from outside the region the known ones span,
            # and half the distance to the nearest other prototype is
            # exactly that region.  This deliberately overrides the ceiling:
            # the midpoint between two known sounds is still not a third.
            tolerance = max(tolerance, 0.5 * self._spacing(best))
        if best_distance <= tolerance:
            self._assimilate(best, vector, best_distance)
            return best

        self.templates.append(vector)
        self.spreads.append(0.0)
        return len(self.templates) - 1

    def _spacing(self, index):
        """Distance from this prototype to the nearest other one."""
        template = self.templates[index]
        return min(1.0 - similarity(template, other)
                   for other_index, other in enumerate(self.templates)
                   if other_index != index)

    def _assimilate(self, index, vector, distance):
        """
        Drift the prototype toward the token that matched it, and widen by
        how far that token was.

        Barsalou's rule for a simulation that matches (drift toward the
        instance), and the reason a category that has heard variation is
        easier to join - the perceptual magnet is the same fact seen from
        the listener's side.
        """
        count = max(1, self.units.get(index, 0))
        self.templates[index] = (self.templates[index] * count + vector) / (
            count + 1)
        self.spreads[index] = (self.spreads[index] * count + distance) / (
            count + 1)

    def expect_self(self, f1, f2, now=None, window=2.0, ear="default"):
        """
        The mouth just said something; the ear may hear it back.

        CAP-11 stage 3, the feedback half of DIVA (Guenther): speech learning
        is feedforward plus auditory feedback, and the feedback is what keeps
        the feedforward map calibrated.  The bot's own sound comes back
        through the room (the phone's mic, or the panel's), and if the
        formants are close to what was emitted, the template is nudged toward
        what was actually heard - the same drift rule as any other match.

        Since 2026-11-02 a name is two syllables, and the device takes both
        commands in one poll.  Arming a single target would leave only the
        last syllable recognisable, so the window is a small queue; each
        syllable that comes back consumes its own target.

        `ear` tags the self-hearing path for this utterance: "default" uses
        ``profile``/``formants.estimate`` (source-filter body) and "neural"
        uses ``core.voice_neural.neural_profile`` (optional neural body).
        Targets of one ear never match audio measured by the other.

        `window` is how long the sound is still "mine"; # ASSUMPTION: two
        seconds, because the command has a 60 s TTL but a voice in a room is
        gone in about that long.
        """
        now = time.time() if now is None else now
        self._prune_expected(now)
        self._expected.append(
            (float(f1), float(f2), float(now), float(window)))
        if not isinstance(self._expected_ears, list):
            self._expected_ears = []
        while len(self._expected_ears) < len(self._expected) - 1:
            self._expected_ears.append("default")
        self._expected_ears.append(self._ear_name(ear))
        if len(self._expected) > 8:
            del self._expected[:-8]
            self._expected_ears = self._expected_ears[-8:]

    @staticmethod
    def _ear_name(ear):
        return "neural" if str(ear or "default").strip().lower() == "neural" \
            else "default"

    def _expected_ear(self, index):
        ears = getattr(self, "_expected_ears", None)
        if isinstance(ears, list) and index < len(ears):
            return self._ear_name(ears[index])
        return "default"

    def _prune_expected(self, now):
        """Forget self-hearing targets whose sound is already over."""
        if not isinstance(self._expected, list):
            self._expected = []
        if not isinstance(self._expected_ears, list):
            self._expected_ears = []
        while len(self._expected_ears) < len(self._expected):
            self._expected_ears.append("default")
        keep = [index for index, target in enumerate(self._expected)
                if now - target[2] <= target[3]]
        self._expected = [self._expected[index] for index in keep]
        self._expected_ears = [self._expected_ears[index] for index in keep]

    def _remove_expected(self, index):
        if 0 <= index < len(self._expected):
            del self._expected[index]
        if isinstance(self._expected_ears, list) \
                and 0 <= index < len(self._expected_ears):
            del self._expected_ears[index]

    def expected_self(self, now=None):
        """The oldest target still live, for diagnostics; None when idle."""
        if not isinstance(self._expected, list):
            return None
        now = time.time() if now is None else now
        self._prune_expected(now)
        return self._expected[0] if self._expected else None

    def clear_expected(self):
        """Drop every armed target (the direct loopback already calibrated)."""
        self._expected = []
        self._expected_ears = []

    def target_formants(self, unit):
        """The external formants this unit is trying to match, in Hz."""
        if not (0 <= int(unit) < len(self.templates)):
            return None
        template = self.templates[int(unit)]
        if len(template) < 10:
            return None
        return (float(formants.hz_from_fraction(template[8])),
                float(formants.hz_from_fraction(template[9])))

    def expect_imitation(self, unit, f1, f2, now=None, window=6.0):
        """Arm one external target for the next self-hearing."""
        now = time.time() if now is None else now
        self._imitation = {
            "unit": int(unit), "f1": float(f1), "f2": float(f2),
            "at": float(now), "window": float(window)}

    def imitation_target(self, now=None):
        """The live imitation target, or None when there is none."""
        if not isinstance(self._imitation, dict):
            self._imitation = None
            return None
        now = time.time() if now is None else now
        if now - self._imitation["at"] > self._imitation["window"]:
            self._imitation = None
            return None
        return self._imitation

    def _apply_imitation(self, vector, now):
        """
        Compare what came out with the external target, and move the motor
        offset so the next attempt is closer.

        The perceptual template is not rewritten here: it is the target.
        What changes is `motor[unit]`, the bias between the target and the
        mouth's actual output.  That keeps "what I heard" and "how I say it"
        separate, which is the DIVA distinction the self-hearing path did not
        have before.
        """
        target = self.imitation_target(now)
        if target is None:
            return None
        fractions = self._formant_fractions(vector)
        if fractions is None:
            return None
        heard_f1 = float(formants.hz_from_fraction(fractions[0]))
        heard_f2 = float(formants.hz_from_fraction(fractions[1]))
        error = (abs(heard_f1 - target["f1"]) / max(target["f1"], 1.0)
                 + abs(heard_f2 - target["f2"]) / max(target["f2"], 1.0))
        self.imitation_attempts += 1
        self.last_imitation = {
            "unit": target["unit"],
            "error": round(float(error), 4),
            "heard_f1": round(heard_f1, 1),
            "heard_f2": round(heard_f2, 1),
            "target_f1": round(target["f1"], 1),
            "target_f2": round(target["f2"], 1),
            "at": now,
        }
        unit = target["unit"]
        if 0 <= unit < len(self.templates):
            if error <= IMITATION_TOLERANCE:
                self.imitation_successes += 1
            else:
                offset = list(self.motor.get(unit, [0.0, 0.0]))
                offset[0] += IMITATION_GAIN * (target["f1"] - heard_f1)
                offset[1] += IMITATION_GAIN * (target["f2"] - heard_f2)
                # A motor command has limits; do not let one bad room
                # reflection push the next attempt outside the formant range.
                self.motor[unit] = self._bounded_motor_offset(unit, offset)
        self._imitation = None
        return float(error)

    @staticmethod
    def _formant_fractions(vector):
        """
        F1/F2 fractions from either kind of ear vector.

        `profile()` vectors are 8 band shares followed by F1/F2 (length 10,
        formants at [8], [9]).  A hearing stream descriptor has centroid,
        flatness, level, attack, then F1/F2 at [4], [5] (length 11).  The
        host-ingest self check receives the latter, so accepting both here
        keeps the two ears using the same formant test instead of silently
        reading harmonicity/F0 as formants.
        """
        if vector is None:
            return None
        try:
            values = list(vector)
        except TypeError:
            return None
        if len(values) == 10:
            f1, f2 = values[8], values[9]
        elif len(values) >= 11:
            f1, f2 = values[4], values[5]
        else:
            return None
        try:
            f1, f2 = float(f1), float(f2)
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(f1) and math.isfinite(f2)):
            return None
        return f1, f2

    def is_self(self, vector, now=None, ear="default", fallback=False):
        """
        Is this descriptor the bot's own voice, right now?

        Read-only: the window and the formant tolerance only, no drift.
        `_self_heard` uses it and then calibrates the template; the host ingest
        uses it to decide that a sound is not an observation of the world at
        all (2026-10-31).  Only targets armed for the same ear mode match;
        ``fallback=True`` lets the default profile match a neural target that
        lies outside the calibrated neural-ear envelope.
        """
        return self._match_expected(vector, now, ear=ear,
                                    fallback=fallback) is not None

    @staticmethod
    def _neural_supported(f1, f2):
        try:
            from core.voice_neural import neural_ear_supports
            return bool(neural_ear_supports(f1, f2))
        except Exception:                     # noqa: BLE001 - optional backend
            return False

    def _has_unsupported_neural_target(self, now):
        self._prune_expected(now)
        for index, (f1, f2, _at, _window) in enumerate(self._expected):
            if self._expected_ear(index) == "neural" \
                    and not self._neural_supported(f1, f2):
                return True
        return False

    def neural_self_guard(self):
        """Read-only report of templates outside the neural-ear envelope."""
        rows = []
        for index in range(len(self.templates)):
            target = self.target_formants(index)
            if target is None:
                continue
            if not self._neural_supported(target[0], target[1]):
                rows.append({"unit": index,
                             "f1": round(float(target[0]), 1),
                             "f2": round(float(target[1]), 1)})
        return {"units": len(self.templates),
                "supported": len(self.templates) - len(rows),
                "unsupported": rows}

    def _match_expected(self, vector, now=None, ear="default",
                        fallback=False):
        """Index of the armed target this sound matches, or None."""
        fractions = self._formant_fractions(vector)
        if fractions is None:
            return None
        if not isinstance(self._expected, list):
            return None
        now = time.time() if now is None else now
        self._prune_expected(now)
        ear = self._ear_name(ear)
        heard_f1 = formants.hz_from_fraction(fractions[0])
        heard_f2 = formants.hz_from_fraction(fractions[1])
        best, best_distance = None, float("inf")
        for index, (f1, f2, _at, _window) in enumerate(self._expected):
            if self._expected_ear(index) != ear:
                continue
            if ear == "neural":
                supported = self._neural_supported(f1, f2)
                if fallback and supported:
                    continue
                if not fallback and not supported:
                    continue
            elif fallback:
                continue
            distance = (abs(heard_f1 - f1) / max(f1, 1.0)
                        + abs(heard_f2 - f2) / max(f2, 1.0))
            if distance <= 2.0 * SELF_TOLERANCE and distance < best_distance:
                best, best_distance = index, distance
        return best

    def _remember_self(self, vector, now, ear="default"):
        fractions = self._formant_fractions(vector)
        if fractions is None:
            return
        now = time.time() if now is None else float(now)
        self._prune_recent_self(now)
        self._recent_self.append((float(fractions[0]),
                                  float(fractions[1]), now,
                                  self._ear_name(ear)))
        del self._recent_self[:-8]

    def _prune_recent_self(self, now):
        if not isinstance(self._recent_self, list):
            self._recent_self = []
        kept = []
        for row in self._recent_self:
            if not isinstance(row, (list, tuple)) or len(row) < 3:
                continue
            if now - row[2] > SELF_TAIL_WINDOW_S:
                continue
            if len(row) < 4:
                row = (row[0], row[1], row[2], "default")
            kept.append(tuple(row))
        self._recent_self = kept

    def _matches_recent_self(self, vector, duration_s, now, ear="default"):
        """Is a short residual fragment of our own just-spoken sound?"""
        if duration_s is None or float(duration_s) > SELF_TAIL_MAX_S:
            return False
        fractions = self._formant_fractions(vector)
        if fractions is None:
            return False
        now = time.time() if now is None else float(now)
        self._prune_recent_self(now)
        if not self._recent_self:
            return False
        ear = self._ear_name(ear)
        heard_f1 = formants.hz_from_fraction(fractions[0])
        heard_f2 = formants.hz_from_fraction(fractions[1])
        for row in self._recent_self:
            mode = row[3] if len(row) >= 4 else "default"
            if self._ear_name(mode) != ear:
                continue
            target_f1 = formants.hz_from_fraction(row[0])
            target_f2 = formants.hz_from_fraction(row[1])
            distance = (abs(heard_f1 - target_f1) / max(target_f1, 1.0)
                        + abs(heard_f2 - target_f2) / max(target_f2, 1.0))
            if distance <= 2.0 * SELF_TOLERANCE:
                return True
        return False

    def consume_self_target(self, vector, now=None, ear="default",
                            fallback=False):
        """
        Consume one armed self-hearing target without drifting templates.

        The host ingests its own voice and drops it from memory, but the
        target must still be consumed so a caregiver's later repetition of
        the same form is heard as external social feedback.  Unlike
        `_self_heard` this leaves learned templates alone: the host-side
        self path should not move the prototypes teacher words map to.
        Imitation attempts still use `_self_heard` so their motor offset
        keeps being learned.
        """
        ear = self._ear_name(ear)
        matched = self._match_expected(vector, now, ear=ear,
                                       fallback=fallback)
        if matched is None:
            return False
        if self.imitation_target(now) is not None:
            result = self._self_heard(vector, now, ear=ear)
            if result:
                self._remember_self(vector, now, ear=ear)
            return result
        self._remove_expected(matched)
        self.feedback_count += 1
        self._remember_self(vector, now, ear=ear)
        return True

    def _profile_for_ear(self, ear):
        """Profile callable for one self-hearing ear mode."""
        if self._ear_name(ear) != "neural":
            return profile
        custom = getattr(self, "neural_profile", None)
        if callable(custom):
            return custom
        from core.voice_neural import neural_profile
        return neural_profile

    def _audio_units(self, samples, rate, profile_fn=None):
        """(profile, duration_s) for each syllable unit in raw PCM."""
        if samples is None:
            return []
        data = np.asarray(samples)
        if data.dtype != np.int16:
            data = data.astype(np.int16)
        reader = profile_fn if profile_fn is not None else profile
        units = []
        for start, end in units_in(data, rate):
            vector = reader(data[start:end], rate)
            if vector is not None:
                units.append((vector, (end - start) / float(rate)))
        return units

    def _audio_profiles(self, samples, rate):
        """Profiles of the syllable units in one raw PCM buffer."""
        return [vector for vector, _duration in self._audio_units(samples, rate)]

    def is_self_audio(self, samples, rate, now=None, ear="default",
                      profile_fn=None):
        """
        Is this raw buffer the bot's own voice, read through the same unit
        cut and profile the word learner uses?  Read-only.
        """
        now = time.time() if now is None else now
        ear = self._ear_name(ear)
        if profile_fn is None:
            try:
                profile_fn = self._profile_for_ear(ear)
            except Exception:                 # noqa: BLE001 - optional backend
                return False
        for vector, duration in self._audio_units(samples, rate,
                                                  profile_fn=profile_fn):
            if (self.is_self(vector, now=now, ear=ear)
                    or self._matches_recent_self(vector, duration, now,
                                                 ear=ear)):
                return True
        return False

    def consume_self_audio(self, samples, rate, now=None, ear="default",
                           profile_fn=None):
        """
        Consume the armed target(s) matched by this raw buffer's syllables.

        A buffer can contain the end of syllable 1 and the start of syllable
        2, while the next 0.5 s buffer contains the residual tail of syllable
        2 with no armed target left.  Full units are matched to targets
        first; remaining short fragments that match a recently emitted
        formant pair are treated as own-voice tails, without touching the
        pending understanding.  Returns how many self-heard events matched.

        ``ear="neural"`` reads the buffer with the calibrated neural ear and
        only matches targets armed for that ear; default behavior is
        unchanged (source-filter body / ``formants.estimate``).
        """
        now = time.time() if now is None else now
        ear = self._ear_name(ear)
        if profile_fn is None:
            try:
                profile_fn = self._profile_for_ear(ear)
            except Exception:                 # noqa: BLE001 - optional backend
                return 0
        units = self._audio_units(samples, rate, profile_fn=profile_fn)
        handled = [False] * len(units)
        consumed = 0
        # Full syllables first so a short fragment cannot eat the target
        # that the complete syllable in this buffer still needs.
        for index, (vector, duration) in enumerate(units):
            if duration > SELF_TAIL_MAX_S and self.consume_self_target(
                    vector, now=now, ear=ear):
                consumed += 1
                handled[index] = True
        for index, (vector, duration) in enumerate(units):
            if handled[index]:
                continue
            if self.consume_self_target(vector, now=now, ear=ear):
                consumed += 1
            elif self._matches_recent_self(vector, duration, now, ear=ear):
                consumed += 1
        if consumed or ear != "neural":
            return consumed
        # Legacy drifted templates can lie outside the neural-ear envelope
        # (e.g. F1~1050/F2~1196).  If such a neural target is pending, fall
        # back to the default ear for matching it; no template drift occurs
        # because the target's ear remains "neural".
        if not self._has_unsupported_neural_target(now):
            return 0
        fallback_units = self._audio_units(samples, rate, profile_fn=profile)
        for index, (vector, duration) in enumerate(fallback_units):
            if self.consume_self_target(vector, now=now, ear="neural",
                                        fallback=True):
                consumed += 1
            elif self._matches_recent_self(vector, duration, now,
                                           ear="neural"):
                consumed += 1
        return consumed

    def consume_self_audio_auto(self, samples, rate, now=None):
        """Try only the ear mode(s) that actually have live self state.

        This keeps the default source-filter path equivalent (it only invokes
        the default ear) while allowing neural-armed targets and neural self
        tails to be consumed through the neural ear.
        """
        now = time.time() if now is None else now
        self._prune_expected(now)
        self._prune_recent_self(now)
        modes = []
        for index in range(len(self._expected)):
            mode = self._expected_ear(index)
            if mode not in modes:
                modes.append(mode)
        for row in self._recent_self:
            mode = self._ear_name(row[3] if len(row) >= 4 else "default")
            if mode not in modes:
                modes.append(mode)
        for mode in modes:
            consumed = self.consume_self_audio(samples, rate, now=now, ear=mode)
            if consumed:
                return consumed
        return 0

    def _self_heard(self, vector, now, ear="default", fallback=False):
        """
        If this unit is the bot's own voice, nudge it and return True.

        "Own voice" is formant proximity, not a label: the sound must arrive
        inside the window and within SELF_TOLERANCE of the emitted pair.
        Neural-ear self matches never drift templates: their band shares come
        from a different renderer, so they consume the target and remember
        the tail only.
        """
        ear = self._ear_name(ear)
        matched = self._match_expected(vector, now, ear=ear,
                                       fallback=fallback)
        if matched is None:
            return False
        if self._apply_imitation(vector, now) is not None:
            # An imitation attempt has its own target and its own correction;
            # do not also drift the perceptual template toward the output.
            self._remove_expected(matched)
            self.feedback_count += 1
            self._remember_self(vector, now, ear=ear)
            return True
        if ear == "neural":
            self._remove_expected(matched)
            self.feedback_count += 1
            self._remember_self(vector, now, ear=ear)
            return True
        # It is mine: drift the unit toward what actually came out.  The
        # nearest existing unit, never a new one - the mouth is trying to say
        # something it already knows, and a self-hearing must not invent a
        # word.
        best, best_sim = None, -1.0
        for index, template in enumerate(self.templates):
            value = similarity(vector, template)
            if value > best_sim:
                best, best_sim = index, value
        if best is None:
            return False
        self.templates[best] = ((1.0 - SELF_FEEDBACK_GAIN)
                                * self.templates[best]
                                + SELF_FEEDBACK_GAIN * vector)
        self._remove_expected(matched)
        self.feedback_count += 1
        self._remember_self(vector, now, ear=ear)
        self.last_heard[best] = now
        return True

    def observe(self, samples, rate, scene, now=None):
        """
        One stretch of audio, and the scene it happened in.

        `now` is the clock the unit's last hearing is stamped with; it is a
        parameter for the same reason vision's is - anything that has to be
        tested has to be able to drive the clock.

        Returns the units found, which is what a caller needs to log and a
        test needs to assert on.
        """
        if samples is None:
            return []
        now = time.time() if now is None else now
        samples = np.asarray(samples)
        if samples.dtype != np.int16:
            samples = samples.astype(np.int16)

        found = []
        for start, end in units_in(samples, rate):
            vector = profile(samples[start:end], rate)
            if vector is None:
                continue
            if self._self_heard(vector, now):
                # My own voice is not a word from the world: it calibrates
                # the template and does not get filed as an observation.
                continue
            unit = self._unit_for(vector)
            key = scene or "?"
            self.pairs[(unit, key)] += 1
            self.scenes[key] += 1
            self.units[unit] += 1
            # A word heard again is rehearsed: the forgetting curve counts
            # from the last time it was heard, which is the same rule the
            # memory pipeline uses for episodes.
            self.last_heard[unit] = now
            found.append(unit)

        self.seen += 1
        return found

    def recognize(self, samples, rate):
        """
        Which units are in this stretch of sound?  Read-only.

        `observe` cuts the same syllables, learns from them and counts the
        scene; this is the other half of the loop (2026-11-02): it listens
        without learning, so a test can ask "did you hear what I said?"
        without changing the vocabulary.  Returns [(unit, similarity)].
        """
        if samples is None or not self.templates:
            return []
        data = np.asarray(samples)
        if data.dtype != np.int16:
            data = data.astype(np.int16)
        heard = []
        for start, end in units_in(data, rate):
            vector = profile(data[start:end], rate)
            if vector is None:
                continue
            best, best_sim = None, -1.0
            for index, template in enumerate(self.templates):
                value = similarity(vector, template)
                if value > best_sim:
                    best, best_sim = index, value
            if best is not None:
                heard.append((int(best), float(best_sim)))
        return heard

    def fast_map_for(self, scene, now=None):
        """The one-trial form remembered for a scene, if still fresh."""
        now = time.time() if now is None else float(now)
        best = None
        for (mapped_scene, units), at in list(self.fast_maps.items()):
            if mapped_scene != scene:
                continue
            if now - float(at) > float(P.FAST_MAP_WINDOW_S):
                self.fast_maps.pop((mapped_scene, units), None)
                continue
            if best is None or float(at) >= best[0]:
                best = (float(at), units)
        return list(best[1]) if best is not None else None

    def comprehend(self, units, candidates=None, now=None):
        """
        Which scene does this sequence of units name?

        The other direction of `guess`: it is the same learned association,
        read from sound to scene instead of scene to sound.  A bound word
        form is what a scene is called; a fresh fast map can stand in
        briefly before repetition settles it; otherwise a scene with no form
        yet is scored by its single best unit.  Returns [(score, scene)]
        highest first.

        The weights are ours (# ASSUMPTION): an exact sequence is a match;
        otherwise position and set overlap each carry part of the score.
        """
        if not units:
            return []
        heard = [int(unit) for unit in units]
        if candidates is None:
            candidates = list(self.scenes)
        scored = []
        for scene in candidates:
            form = self.phrase_for(scene, minimum=1)
            if not form:
                form = self.fast_map_for(scene, now)
            if not form:
                best = self.guess(scene, top=1)
                form = [best[0][1]] if best else []
            if not form:
                continue
            score = self._form_score(heard, form)
            if score <= 0.0:
                continue
            scored.append((score, scene))
        scored.sort(reverse=True)
        return scored

    def _units_equivalent(self, left, right):
        """Are two learned unit ids the same sound form (allowing drift)?"""
        left, right = int(left), int(right)
        if left == right:
            return True
        if (0 <= left < len(self.templates)
                and 0 <= right < len(self.templates)):
            try:
                return similarity(self.templates[left],
                                  self.templates[right]) >= float(
                                      P.WORD_UNIT_EQUIV_SIMILARITY)
            except Exception:               # noqa: BLE001
                return False
        return False

    def _units_all_equivalent(self, heard, expected):
        if len(heard) != len(expected):
            return False
        return all(self._units_equivalent(a, b)
                   for a, b in zip(heard, expected))

    def _form_score(self, heard, form):
        """How well a heard unit sequence matches a known word form."""
        heard = [int(unit) for unit in heard]
        form = [int(unit) for unit in form]
        if not heard or not form:
            return 0.0
        if self._units_all_equivalent(heard, form):
            return 1.0
        shared = sum(1 for unit in set(heard)
                     if any(self._units_equivalent(unit, other)
                            for other in set(form)))
        if not shared:
            return 0.0
        overlap = shared / max(len(set(heard)), len(set(form)))
        positions = sum(1 for a, b in zip(heard, form)
                        if self._units_equivalent(a, b))
        position = positions / max(len(heard), len(form))
        return round(float(0.4 * overlap + 0.6 * position), 4)

    def naming_prior(self):
        """Mutual-exclusivity pull toward an unnamed referent, by experience."""
        named = len({scene for (scene, _units) in self.phrases})
        experience = min(1.0, max(0, named - 1) / float(
            P.WORD_NAMING_EXPERIENCE_WORDS))
        return min(float(P.WORD_NAMING_PRIOR_MAX),
                   float(P.WORD_NAMING_PRIOR)
                   + float(P.WORD_NAMING_PRIOR_EXPERIENCE_GAIN) * experience)

    def resolve(self, units, candidates=None, now=None):
        """
        What does this heard sequence refer to, with the disambiguation bias?

        A sequence that matches a known form is that form.  One that does not
        is a *new word*, and then a scene with no name yet is preferred over a
        named one - the mutual-exclusivity bias (Markman & Wachtel 1988;
        Halberda 2003).  It is graded, not a switch: Frank, Goodman &
        Tenenbaum (2009) model reference as inference over the speaker's
        intention, and Lewis et al. (2020) show the bias's strength changes
        with linguistic experience, so the prior is a placeholder.

        Returns {"novel": bool, "scenes": [(score, scene)], "best": ...}.
        """
        heard = [int(unit) for unit in units]
        if not heard:
            return {"novel": False, "scenes": [], "best": None}
        ranked = self.comprehend(heard, candidates, now=now)
        best = ranked[0][0] if ranked else 0.0
        if best >= P.WORD_NOVELTY:
            return {"novel": False, "scenes": ranked,
                    "best": ranked[0] if ranked else None}

        pool = list(candidates) if candidates is not None else list(self.scenes)
        unnamed = [scene for scene in pool
                   if self.phrase_for(scene, minimum=1) is None]
        prior = self.naming_prior()
        merged = sorted(ranked + [(prior, scene) for scene in unnamed],
                        reverse=True)
        return {"novel": True, "scenes": merged,
                "best": merged[0] if merged else None}

    def listen(self, samples, rate, candidates=None):
        """
        Hear a phrase: cut it, name the units, and say which scene it is.

        One call for the closed loop the IO plan calls M3a.  It does not
        learn: hearing is not the same decision as remembering (PIPE-4).
        """
        heard = self.recognize(samples, rate)
        units = [unit for unit, _sim in heard]
        return {"units": units,
                "confidence": [round(sim, 4) for _unit, sim in heard],
                "scenes": self.comprehend(units, candidates)}

    def listen_pair(self, samples, rate, candidates=None, minimum=0.55):
        """
        Hear two word forms in one utterance, and say which two scenes.

        The first step of composition (M4): a sequence is tried at every
        split point, each half is resolved with `comprehend` into a ranked
        candidate list, and the split whose candidate pair scores highest
        wins.  The pair score is the mean acoustic meaning plus a small
        usage-based order bonus (`PAIR_ORDER_WEIGHT`; Tomasello 2003): when
        two readings are acoustically tied, the order that has been heard
        more often chooses.  The bonus is bounded so it cannot override a
        clear match.

        Returns {"units": [...], "pair": [(score, scene), (score, scene)],
        "split": k, "score": mean} or pair=None.
        """
        heard = self.listen(samples, rate)
        units = heard["units"]
        if len(units) < 2:
            return {"units": units, "pair": None, "split": None}
        best = None
        second = 0.0
        for split in range(1, len(units)):
            left = self.comprehend(units[:split], candidates)
            right = self.comprehend(units[split:], candidates)
            if not left or not right:
                continue
            for lscore, lscene in left:
                for rscore, rscene in right:
                    meaning = (lscore + rscore) / 2.0
                    order = self.order_score(lscene, rscene)
                    rank = meaning + P.PAIR_ORDER_WEIGHT * (order - 0.5)
                    candidate = (rank, meaning, order,
                                 (lscore, lscene), (rscore, rscene), split)
                    if best is None or candidate[0] > best[0]:
                        if best is not None and (
                                (best[3][1], best[4][1])
                                != (lscene, rscene)):
                            second = max(second, best[1], meaning)
                        best = candidate
                    elif (lscene, rscene) != (best[3][1], best[4][1]):
                        second = max(second, meaning)
        if best is None or best[1] < float(minimum):
            return {"units": units, "pair": None, "split": None}
        # Learn the order only when the parse is both good and unambiguous;
        # otherwise two equal readings would teach whichever came first.
        learned = False
        if best[1] >= 0.80 and best[1] - second >= 0.10:
            self.learn_order(best[3][1], best[4][1])
            learned = True
        return {"units": units, "pair": [best[3], best[4]],
                "split": best[5], "score": round(best[1], 4),
                "order": round(best[2], 3), "learned": learned}

    def listen_triple(self, samples, rate, candidates=None, minimum=0.55):
        """
        Hear three word forms in one utterance (M4 extended construction).

        Every pair of split points is tried; each segment is resolved with
        `comprehend` (top two candidates kept), and the triple with the best
        mean acoustic meaning plus adjacent usage-order bonus wins.  Three
        scenes must be distinct.  Order is learned only when the parse is
        good and unambiguous, the same rule `listen_pair` uses.
        """
        heard = self.listen(samples, rate)
        units = heard["units"]
        if len(units) < 3:
            return {"units": units, "triple": None, "splits": None}
        best = None
        second = 0.0
        for split1 in range(1, len(units) - 1):
            left = self.comprehend(units[:split1], candidates)[:2]
            if not left:
                continue
            for split2 in range(split1 + 1, len(units)):
                mid = self.comprehend(
                    units[split1:split2], candidates)[:2]
                right = self.comprehend(units[split2:], candidates)[:2]
                if not mid or not right:
                    continue
                for lscore, lscene in left:
                    for mscore, mscene in mid:
                        if mscene == lscene:
                            continue
                        for rscore, rscene in right:
                            if rscene in (lscene, mscene):
                                continue
                            meaning = (lscore + mscore + rscore) / 3.0
                            order = (
                                self.order_score(lscene, mscene)
                                + self.order_score(mscene, rscene)) / 2.0
                            rank = meaning + P.PAIR_ORDER_WEIGHT * (
                                order - 0.5)
                            candidate = (
                                rank, meaning, order,
                                (lscore, lscene), (mscore, mscene),
                                (rscore, rscene), split1, split2)
                            triple_names = (lscene, mscene, rscene)
                            if best is None or candidate[0] > best[0]:
                                if best is not None and (
                                        (best[3][1], best[4][1], best[5][1])
                                        != triple_names):
                                    second = max(second, best[1], meaning)
                                best = candidate
                            elif (lscene, mscene, rscene) != (
                                    best[3][1], best[4][1], best[5][1]):
                                second = max(second, meaning)
        if best is None or best[1] < float(minimum):
            return {"units": units, "triple": None, "splits": None}
        learned = False
        if best[1] >= 0.80 and best[1] - second >= 0.10:
            self.learn_order(best[3][1], best[4][1])
            self.learn_order(best[4][1], best[5][1])
            learned = True
        return {
            "units": units,
            "triple": [best[3], best[4], best[5]],
            "splits": (best[6], best[7]),
            "score": round(best[1], 4),
            "order": round(best[2], 3),
            "learned": learned,
        }

    def learn_order(self, first, second, count=1):
        """Count one time two scenes were named in this order."""
        if not first or not second or first == second:
            return
        self.order[(first, second)] += int(count)

    def _slot_fillers(self, anchor, fixed_position):
        """Scenes heard in the other slot while `anchor` filled this one."""
        if fixed_position == "first":
            return {second for (first, second), count in self.order.items()
                    if first == anchor and count > 0}
        return {first for (first, second), count in self.order.items()
                if second == anchor and count > 0}

    def _frame_strength(self, anchor, fixed_position):
        fillers = self._slot_fillers(anchor, fixed_position)
        if len(fillers) < int(P.CONSTRUCTION_MIN_FILLERS):
            return 0.0
        return min(1.0, (len(fillers) - 1) / 2.0)

    def construction_frames(self):
        """Productive anchor frames: anchor fixed in a slot, open fillers."""
        anchors = {scene for pair in self.order for scene in pair}
        frames = []
        for anchor in sorted(anchors):
            for position in ("first", "second"):
                strength = self._frame_strength(anchor, position)
                if strength > 0:
                    frames.append({
                        "anchor": anchor,
                        "position": position,
                        "fillers": sorted(
                            self._slot_fillers(anchor, position)),
                        "strength": round(float(strength), 3),
                    })
        return frames

    def order_score(self, first, second):
        """
        How much this direction is preferred, 0..1; 0.5 when unknown.

        Direct usage comes first: the order that keeps being heard wins.
        If this particular pair has never been heard, a productive frame
        with the anchor in one slot predicts where the other scene goes
        (`CONSTRUCTION_MIN_FILLERS`, `CONSTRUCTION_SLOT_GAIN`): an anchor
        heard in the same position with several fillers opens that slot for
        a new one (Tomasello 2003; Goldberg 2006).  When no frame is
        productive, the two scenes' own positional habits stand in
        (`ORDER_PRIOR_GAIN`): a scene that has mostly come first pulls its
        direction up, one that has mostly come second pulls it down.  This
        is item-based generalisation, not a grammatical rule.
        """
        forward = self.order[(first, second)]
        backward = self.order[(second, first)]
        total = forward + backward
        if total > 0:
            return forward / float(total)
        frame_forward = max(
            self._frame_strength(second, "second"),
            self._frame_strength(first, "first"))
        frame_backward = max(
            self._frame_strength(first, "second"),
            self._frame_strength(second, "first"))
        if frame_forward > 0 or frame_backward > 0:
            score = 0.5 + float(P.CONSTRUCTION_SLOT_GAIN) * (
                frame_forward - frame_backward)
            return max(0.0, min(1.0, score))
        return 0.5 + float(P.ORDER_PRIOR_GAIN) * (
            self._position_bias(first) - self._position_bias(second)) / 2.0

    def _position_bias(self, scene):
        """-1 (mostly second) .. +1 (mostly first), 0 when unseen."""
        first = sum(int(count) for (left, right), count in self.order.items()
                    if left == scene)
        second = sum(int(count) for (left, right), count in self.order.items()
                     if right == scene)
        total = first + second
        return 0.0 if total <= 0 else (first - second) / float(total)

    def best_pair(self, scenes):
        """
        Which two of the things in front of it can be named together.

        Only scenes that already have a form qualify; between the possible
        pairs, the direction with the stronger usage order wins.  None when
        fewer than two qualify.  This is what lets two-word speech fire when
        the first two induction keys are not the ones with forms.
        """
        keys = []
        for scene in scenes or []:
            key = str(scene)
            if key not in keys and self.phrase_for(key, minimum=1):
                keys.append(key)
        if len(keys) < 2:
            return None
        best = None
        for index, first in enumerate(keys):
            for second in keys[index + 1:]:
                forward = self.order_score(first, second)
                backward = self.order_score(second, first)
                if backward > forward:
                    first, second = second, first
                    forward = backward
                if best is None or forward > best[0]:
                    best = (forward, first, second)
        return None if best is None else (best[1], best[2])

    def best_triple(self, scenes):
        """Which three formed scenes make the best-ordered three-word phrase."""
        keys = []
        for scene in scenes or []:
            key = str(scene)
            if key not in keys and self.phrase_for(key, minimum=1):
                keys.append(key)
        if len(keys) < 3:
            return None
        best = None
        for first in keys:
            for second in keys:
                if second == first:
                    continue
                for third in keys:
                    if third in (first, second):
                        continue
                    order = (self.order_score(first, second)
                             + self.order_score(second, third)) / 2.0
                    if best is None or order > best[0]:
                        best = (order, first, second, third)
        return None if best is None else (best[1], best[2], best[3])

    def compose_sequence(self, scenes, minimum=1):
        """
        Units and word boundaries for two or more word forms in order.

        Returns None unless every scene has a form.  Boundaries are the
        syllable indices where words 2..n start; an empty list for one word.
        """
        scenes = [str(scene) for scene in (scenes or [])]
        if len(scenes) < 1:
            return None
        units = []
        boundaries = []
        for index, scene in enumerate(scenes):
            form = self.phrase_for(scene, minimum=minimum)
            if not form:
                return None
            units.extend(int(unit) for unit in form)
            if index < len(scenes) - 1:
                boundaries.append(len(units))
        return {"units": units, "boundaries": boundaries}

    def compose(self, first, second, minimum=1):
        """
        The units of two word forms, with the boundary between them.

        Returns None unless both scenes have a form.  Production still needs a
        mouth that keeps the boundary as a longer gap; this is the units half.
        """
        sequence = self.compose_sequence([first, second], minimum=minimum)
        if not sequence:
            return None
        return {"units": sequence["units"],
                "boundary": sequence["boundaries"][0]}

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

    def form_owner(self, units, minimum=1):
        """The scene already bound to this exact unit sequence, if any."""
        wanted = [int(unit) for unit in units]
        for scene in sorted({name for (name, _units) in self.phrases}):
            if self.phrase_for(scene, minimum=minimum) == wanted:
                return scene
        return None

    def phrase_for(self, scene, minimum=2):
        """
        The word form this scene has settled on, or None.

        A sequence is bound only after it has been said `minimum` times; one
        utterance is a shape, two is a habit.  When several compete, the most
        used wins (ties go to the longer one).
        """
        options = [(count, units) for (bound_scene, units), count
                   in self.phrases.items()
                   if bound_scene == scene and count >= minimum]
        if not options:
            return None
        options.sort(key=lambda row: (row[0], len(row[1])), reverse=True)
        return [int(unit) for unit in options[0][1]]

    def bind_phrase(self, scene, units, count=1):
        """Count one more use of this scene -> syllable-sequence form."""
        key = (scene, tuple(int(unit) for unit in units))
        self.phrases[key] += int(count)

    def expect_understanding(self, scene, units, now=None):
        """
        Remember a phrase just said, so a contingent repetition can confirm it.

        `Voice.name` calls this when a form is spoken.  The phrase itself is
        already counted by `bind_phrase`; this stores only the short window
        in which a heard repetition may count as social understanding (M5).
        """
        if not scene or not units:
            self._expected_understanding = None
            return
        now = time.time() if now is None else float(now)
        self._expected_understanding = {
            "scene": str(scene),
            "units": [int(unit) for unit in units],
            "at": now,
        }

    @staticmethod
    def _m1b_component_confirm_enabled():
        try:
            from core import multiword
            return bool(multiword.m1b_enabled())
        except Exception:                     # noqa: BLE001 - optional branch
            return False

    def expect_pair_understanding(self, first, second, units, boundary,
                                  now=None):
        """
        Remember a two-word phrase just said, waiting for its contingent repeat.

        Like `expect_understanding` for one name (M5), but the repayment has
        to reproduce the whole sequence: each half then counts one more use
        of its own scene's form.  The boundary is where one word ends and the
        other starts.
        """
        if not first or not second or not units:
            self._expected_understanding = None
            return
        units = [int(unit) for unit in units]
        boundary = int(boundary)
        if not (0 < boundary < len(units)):
            self._expected_understanding = None
            return
        now = time.time() if now is None else float(now)
        pending = {
            "scene": "%s|%s" % (first, second),
            "first": str(first),
            "second": str(second),
            "units": units,
            "boundary": boundary,
            "at": now,
        }
        if self._m1b_component_confirm_enabled():
            pending["component_confirm"] = True
            pending["confirmed_components"] = []
        self._expected_understanding = pending

    def expect_sequence_understanding(self, scenes, units, boundaries,
                                      now=None):
        """Remember a multi-word phrase waiting for its contingent repeat."""
        scenes = [str(scene) for scene in (scenes or [])]
        units = [int(unit) for unit in (units or [])]
        boundaries = [int(value) for value in (boundaries or [])]
        if len(scenes) < 2 or not units:
            self._expected_understanding = None
            return
        if len(boundaries) != len(scenes) - 1 or any(
                not (0 < value < len(units)) for value in boundaries):
            self._expected_understanding = None
            return
        if any(not (a < b) for a, b in zip(boundaries, boundaries[1:])):
            self._expected_understanding = None
            return
        now = time.time() if now is None else float(now)
        pending = {
            "scene": "|".join(scenes),
            "scenes": scenes,
            "units": units,
            "boundaries": boundaries,
            "at": now,
        }
        if self._m1b_component_confirm_enabled():
            pending["component_confirm"] = True
            pending["confirmed_components"] = []
        self._expected_understanding = pending

    @staticmethod
    def _sequence_edit_distance(left, right):
        """Small Levenshtein distance for two unit sequences."""
        a = [int(unit) for unit in left]
        b = [int(unit) for unit in right]
        if len(a) < len(b):
            a, b = b, a
        previous = list(range(len(b) + 1))
        for i, unit_a in enumerate(a, 1):
            current = [i]
            for j, unit_b in enumerate(b, 1):
                current.append(min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (unit_a != unit_b)))
            previous = current
        return previous[-1]

    def _sequence_unit_distance(self, left, right):
        """Edit distance where drifted duplicate unit ids are equivalent."""
        a = [int(unit) for unit in left]
        b = [int(unit) for unit in right]
        if len(a) < len(b):
            a, b = b, a
        previous = list(range(len(b) + 1))
        for i, unit_a in enumerate(a, 1):
            current = [i]
            for j, unit_b in enumerate(b, 1):
                replace = 0 if self._units_equivalent(unit_a, unit_b) else 1
                current.append(min(previous[j] + 1,
                                   current[j - 1] + 1,
                                   previous[j - 1] + replace))
            previous = current
        return previous[-1]

    def _sequence_matches(self, heard, expected):
        heard = [int(unit) for unit in (heard or [])]
        expected = [int(unit) for unit in (expected or [])]
        if not heard or not expected:
            return False
        if self._units_all_equivalent(heard, expected):
            return True
        if len(expected) >= int(P.PAIR_REPEAT_MIN_UNITS) and \
                self._sequence_unit_distance(heard, expected) <= int(
                    P.PAIR_REPEAT_MAX_EDITS):
            return True
        return False

    def _units_consistent(self, heard, expected):
        """
        Is a heard unit sequence a repetition of the form we produced?

        Exact/equivalent repetition, the noisy-phrase edit tolerance, or a
        homophone tie: if the pending form scores at least as high as the
        best scene `comprehend` ranks for the same heard units, the sound is
        consistent with the form we meant even when another scene shares
        its sound.
        """
        heard = [int(unit) for unit in (heard or [])]
        expected = [int(unit) for unit in (expected or [])]
        if not heard or not expected:
            return False
        if self._sequence_matches(heard, expected):
            return True
        # A caregiver's single-syllable repetition can confirm a reduplicated
        # or longer learner form if the heard units occur in order inside the
        # expected form (e.g. teacher /u/ against learner /u u/).
        if len(heard) <= len(expected):
            remaining = iter(expected)
            ordered_subset = True
            for unit in heard:
                found = False
                for candidate in remaining:
                    if self._units_equivalent(unit, candidate):
                        found = True
                        break
                if not found:
                    ordered_subset = False
                    break
            if ordered_subset:
                return True
        own = self._form_score(heard, expected)
        if own <= 0.0:
            return False
        ranked = self.comprehend(heard)
        best = float(ranked[0][0]) if ranked else 0.0
        return own >= best - 1e-6

    def acknowledge_hearing(self, scene=None, now=None, units=None):
        """
        Did the world just answer with the form we produced?  If so, confirm it.

        This is triggered by the *same* external sound that the ear already
        recognises, not by a text channel or a reward button.  A match inside
        `SOCIAL_CONTINGENCY_WINDOW_S` counts one extra use of the phrase and
        returns True; the pending phrase is consumed so one response cannot
        confirm repeatedly.

        For a multi-word phrase the pending record carries the component
        scenes and boundaries.  A repeat of the whole sequence confirms each
        component once.  A single-word repeat that names one of those
        components - the teacher confirming an ask after the learner answered
        with a pair/triple - confirms only that component, provided its scene
        is the one heard.  The pending phrase is consumed on either match so
        one reply confirms once.  A phrase of at least
        `PAIR_REPEAT_MIN_UNITS` syllables also accepts one edit (a dropped,
        added or substituted syllable) for a whole-sequence repeat so
        microphone noise does not lose a genuine repetition; shorter phrases
        require an exact match.
        """
        pending = getattr(self, "_expected_understanding", None)
        if not isinstance(pending, dict):
            return False
        now = time.time() if now is None else float(now)
        if now - float(pending.get("at", now)) > P.SOCIAL_CONTINGENCY_WINDOW_S:
            self._expected_understanding = None
            return False
        scenes = None
        boundaries = None
        if pending.get("first") and pending.get("second"):
            scenes = [str(pending["first"]), str(pending["second"])]
            boundaries = [int(pending.get("boundary", 0))]
        elif pending.get("scenes"):
            scenes = [str(value) for value in (pending.get("scenes") or [])]
            boundaries = [int(value)
                          for value in (pending.get("boundaries") or [])]
        if scenes:
            if units is None:
                return False
            expected = [int(unit) for unit in pending.get("units", [])]
            heard = [int(unit) for unit in units]
            ends = boundaries + [len(expected)]
            component_confirm = bool(pending.get("component_confirm"))
            confirmed = ([int(index) for index in (
                pending.get("confirmed_components") or [])]
                if component_confirm else [])
            if not self._units_all_equivalent(heard, expected):
                # The caregiver repeated one component word while the pending
                # utterance was a multi-word answer: confirm only that word.
                component = None
                scene_index = None
                if scene is not None and str(scene) in scenes:
                    scene_index = scenes.index(str(scene))
                if scene_index is not None and scene_index not in confirmed:
                    component = scene_index
                else:
                    # A homophone may make the top scene another visual
                    # scene sharing the sound; a heard slice consistent with
                    # one pending component still names that component.
                    best_index, best_score = None, -1.0
                    for index, end in enumerate(ends):
                        if component_confirm and index in confirmed:
                            continue
                        start = 0 if index == 0 else ends[index - 1]
                        part = expected[start:end]
                        exact = self._sequence_matches(heard, part)
                        if not exact and not (
                                scene is not None
                                and self._units_consistent(heard, part)):
                            continue
                        score = 1.0 if exact else self._form_score(heard, part)
                        if score > best_score:
                            best_index, best_score = index, score
                    component = best_index
                if component is not None:
                    start = 0 if component == 0 else ends[component - 1]
                    end = ends[component]
                    if component_confirm:
                        confirmed.append(component)
                        complete = len(set(confirmed)) >= len(scenes)
                        if complete:
                            self._expected_understanding = None
                        else:
                            pending["confirmed_components"] = sorted(
                                set(confirmed))
                            self._expected_understanding = pending
                        self.bind_phrase(scenes[component],
                                         expected[start:end], count=1)
                        if complete:
                            self.social_confirmed += 1
                        return True
                    self._expected_understanding = None
                    self.bind_phrase(scenes[component], expected[start:end],
                                     count=1)
                    self.social_confirmed += 1
                    return True
                if component_confirm and confirmed:
                    return False
                if len(expected) < int(P.PAIR_REPEAT_MIN_UNITS):
                    return False
                if self._sequence_unit_distance(heard, expected) > int(
                        P.PAIR_REPEAT_MAX_EDITS):
                    return False
            self._expected_understanding = None
            start = 0
            for index, (component, end) in enumerate(zip(scenes, ends)):
                if component_confirm and index in confirmed:
                    start = end
                    continue
                self.bind_phrase(component, expected[start:end], count=1)
                start = end
            self.social_confirmed += 1
            return True
        pending_scene = str(pending.get("scene") or "")
        expected = [int(unit) for unit in (pending.get("units") or [])]
        matches_scene = bool(scene) and str(scene) == pending_scene
        matches_units = (units is not None
                         and self._units_consistent(units, expected))
        if not (matches_scene or matches_units):
            return False
        self._expected_understanding = None
        self.bind_phrase(pending_scene, expected, count=1)
        self.social_confirmed += 1
        if isinstance(self._correction_evidence, dict):
            self._correction_evidence = {
                evidence_key: evidence_stamps
                for evidence_key, evidence_stamps
                in self._correction_evidence.items()
                if evidence_key[0] != str(pending_scene)}
        return True

    def _prune_correction_evidence(self, now):
        if not isinstance(self._correction_evidence, dict):
            self._correction_evidence = {}
        fresh = {}
        for key, stamps in self._correction_evidence.items():
            live = [float(stamp) for stamp in (stamps or [])
                    if now - float(stamp) <= REBIND_CORRECTION_WINDOW_S]
            if live:
                fresh[key] = live[-8:]
        self._correction_evidence = fresh

    def _record_correction_evidence(self, pending_scene, pending_units,
                                    heard_scene, heard_units, now):
        """
        Accumulate same-form corrective replies and conservatively rebind a
        drifted scene phrase after repeated consistent replies.

        A heard form that is itself a known form of a scene is strong
        evidence and needs REBIND_CORRECTIONS_REQUIRED replies.  A heard form
        of known units whose scene is not yet mapped (heard_scene None) is
        weaker evidence and needs REBIND_UNKNOWN_SCENE_REQUIRED replies.
        """
        if not heard_units:
            return False
        try:
            heard = [int(unit) for unit in heard_units]
        except (TypeError, ValueError):
            return False
        if any(not (0 <= unit < len(self.templates)) for unit in heard):
            return False
        if not (1 <= len(heard) <= max(1, int(P.VOICE_SYLLABLES_MAX))):
            return False
        if self._units_consistent(heard, pending_units):
            return False
        if heard_scene:
            heard_form = self.phrase_for(str(heard_scene), minimum=1)
            if not heard_form or not self._units_consistent(heard,
                                                             heard_form):
                return False
            needed = REBIND_CORRECTIONS_REQUIRED
        else:
            needed = REBIND_UNKNOWN_SCENE_REQUIRED
        self._prune_correction_evidence(now)
        key = (str(pending_scene), tuple(heard))
        stamps = self._correction_evidence.setdefault(key, [])
        stamps.append(float(now))
        if len(stamps) < needed:
            return False
        for (scene_key, form) in list(self.phrases):
            if str(scene_key) == str(pending_scene) \
                    and tuple(int(u) for u in form) != tuple(heard):
                self.phrases.pop((scene_key, form), None)
        key_form = (str(pending_scene), tuple(heard))
        self.phrases[key_form] = max(
            2, int(self.phrases.get(key_form, 0)) + 1)
        for other in [row for row in self.phrase_votes
                      if str(row[0]) == str(pending_scene)]:
            self.phrase_votes.pop(other, None)
        for other in [row for row in self.fast_maps
                      if str(row[0]) == str(pending_scene)]:
            self.fast_maps.pop(other, None)
        self._correction_evidence = {
            evidence_key: evidence_stamps
            for evidence_key, evidence_stamps in self._correction_evidence.items()
            if evidence_key[0] != str(pending_scene)}
        self.drift_rebinds += 1
        return True

    def acknowledge_correction(self, scene=None, now=None, units=None):
        """
        A different known form answered the form we just said, in time.

        This is the corrective counterpart of `acknowledge_hearing`: the
        pending utterance is consumed, one use of the produced form is
        removed (so a repeated correction can undo a habit), the corrective
        count rises, and True is returned.  The same scene is not a
        correction, an expired window is not one, and a two-word pending
        phrase is left to exact/noisy repetition so a different word does
        not silently undo both forms.
        """
        pending = getattr(self, "_expected_understanding", None)
        if not isinstance(pending, dict):
            return False
        now = time.time() if now is None else float(now)
        if now - float(pending.get("at", now)) > P.SOCIAL_CONTINGENCY_WINDOW_S:
            self._expected_understanding = None
            return False
        if pending.get("first") and pending.get("second"):
            return False
        pending_units = [int(unit) for unit in (pending.get("units") or [])]
        if (units is not None and pending_units
                and self._units_consistent(units, pending_units)):
            # A partially heard / misclassified repetition of the same sound
            # form is not corrective feedback; leave the pending word open
            # for the real repeat instead of undoing the produced form.
            return False
        if scene and str(scene) == pending.get("scene"):
            return False
        if scene:
            if self.phrase_for(str(scene), minimum=1) is None:
                return False
        elif not units:
            return False
        self._expected_understanding = None
        pending_scene = pending.get("scene")
        key = (pending_scene,
               tuple(int(unit) for unit in (pending.get("units") or [])))
        count = int(self.phrases.get(key, 0))
        if count <= 1:
            self.phrases.pop(key, None)
        else:
            self.phrases[key] = count - 1
        self.social_mismatches += 1
        self._record_correction_evidence(
            pending_scene, pending_units, scene, units, now)
        return True

    def learn_phrase(self, scene, units, needed=2, now=None):
        """
        Cross-situational word learning from hearing, not from saying.

        A sequence heard while a scene is present is a candidate; the first
        hearing also leaves a fresh one-trial fast map that can guide
        comprehension briefly (Bion, Borovsky & Fernald 2013), while the
        same pair heard `needed` times becomes that scene's settled form
        (Smith & Yu 2008; Yu & Smith 2007).  A scene that already has a form
        is not renamed - mutual exclusivity (Markman & Wachtel 1988) - and a
        candidate that loses to an existing form is simply not bound.

        Returns True when this hearing bound a new form.
        """
        if not scene or not units:
            return False
        if self.phrase_for(scene, minimum=1) is not None:
            return False
        # Mutual exclusivity across the vocabulary too: a sequence already
        # settled as another scene's form is not a fresh candidate for this
        # scene (Markman & Wachtel 1988; OPEN-43).
        if self.form_owner(units) is not None:
            return False

        now = time.time() if now is None else float(now)
        key = (scene, tuple(int(unit) for unit in units))
        self.phrase_votes[key] += 1
        # The table is for candidates, not an archive; keep it small.
        if len(self.phrase_votes) > 256:
            oldest = min(self.phrase_votes,
                         key=lambda row: self.phrase_votes[row])
            self.phrase_votes.pop(oldest, None)

        if self.phrase_votes[key] < int(needed):
            self.fast_maps[key] = now
            if len(self.fast_maps) > 256:
                oldest = min(self.fast_maps,
                             key=lambda row: float(self.fast_maps[row]))
                self.fast_maps.pop(oldest, None)
            return False
        self.bind_phrase(scene, units)
        unit_tuple = tuple(int(unit) for unit in units)
        for other in [row for row in self.phrase_votes if row[0] == scene]:
            self.phrase_votes.pop(other, None)
        for other in [row for row in self.fast_maps if row[0] == scene]:
            self.fast_maps.pop(other, None)
        # A settling form also clears other scenes' tentative claims to the
        # same sequence; they lost the competition for that sound.
        for other in [row for row in self.phrase_votes
                      if row[1] == unit_tuple and row[0] != scene]:
            self.phrase_votes.pop(other, None)
        for other in [row for row in self.fast_maps
                      if row[1] == unit_tuple and row[0] != scene]:
            self.fast_maps.pop(other, None)
        return True

    @staticmethod
    def _template_formants(template):
        if template is None or len(template) < 10:
            return None
        f1 = formants.hz_from_fraction(template[8])
        f2 = formants.hz_from_fraction(template[9])
        if not (math.isfinite(f1) and math.isfinite(f2)):
            return None
        return float(f1), float(f2)

    def _valid_motor_offset(self, unit, offset):
        """Return a safe [f1_offset, f2_offset] or None for a drifted motor."""
        if not (0 <= int(unit) < len(self.templates)):
            return None
        target = self._template_formants(self.templates[int(unit)])
        if target is None or offset is None or len(offset) < 2:
            return None
        try:
            off1, off2 = float(offset[0]), float(offset[1])
        except (TypeError, ValueError):
            return None
        if not (math.isfinite(off1) and math.isfinite(off2)):
            return None
        t1, t2 = target
        if abs(off1) > MOTOR_OFFSET_LIMIT * t1:
            return None
        if abs(off2) > MOTOR_OFFSET_LIMIT * t2:
            return None
        out1, out2 = t1 + off1, t2 + off2
        if not (MIN_F1_HZ <= out1 <= formants.MAX_F1_HZ):
            return None
        if not (MIN_F2_HZ <= out2 <= formants.HIGH_HZ):
            return None
        return [off1, off2]

    def _bounded_motor_offset(self, unit, offset):
        """Clamp a newly adapted offset to the same safe range as render."""
        target = self._template_formants(self.templates[int(unit)])
        if target is None:
            return [0.0, 0.0]
        t1, t2 = target
        off1, off2 = float(offset[0]), float(offset[1])
        lo1 = max(-MOTOR_OFFSET_LIMIT * t1, MIN_F1_HZ - t1)
        hi1 = min(MOTOR_OFFSET_LIMIT * t1, formants.MAX_F1_HZ - t1)
        lo2 = max(-MOTOR_OFFSET_LIMIT * t2, MIN_F2_HZ - t2)
        hi2 = min(MOTOR_OFFSET_LIMIT * t2, formants.HIGH_HZ - t2)
        if lo1 > hi1:
            lo1 = hi1 = 0.0
        if lo2 > hi2:
            lo2 = hi2 = 0.0
        return [max(lo1, min(hi1, off1)), max(lo2, min(hi2, off2))]

    def repair_drift(self):
        """Drop pathological motor offsets, restoring their template target.

        Healthy small corrections survive.  An offset that exceeds the safe
        range is cleared to zero; returns how many offsets were repaired.
        """
        repaired = 0
        for unit in list(self.motor):
            offset = self.motor.get(unit)
            if self._valid_motor_offset(unit, offset) is None:
                self.motor.pop(unit, None)
                repaired += 1
            else:
                self.motor[unit] = self._valid_motor_offset(unit, offset)
        return repaired

    def drift_report(self, similarity_threshold=0.95):
        """Operator-side dry-run diagnostic for long-run vocabulary drift.

        Reports near-duplicate prototypes, unrenderable units/phrases and
        invalid motor offsets without mutating the learned state.
        """
        threshold = float(similarity_threshold)
        duplicates = []
        units_n = len(self.templates)
        for left in range(units_n):
            for right in range(left + 1, units_n):
                value = similarity(self.templates[left],
                                   self.templates[right])
                if value >= threshold:
                    duplicates.append((left, right, round(float(value), 4)))
        unrenderable_units = [
            unit for unit in range(units_n) if self.render(unit) is None]
        unrenderable_phrases = [
            {"scene": scene, "units": [int(u) for u in units],
             "count": int(count)}
            for (scene, units), count in self.phrases.items()
            if any(self.render(unit) is None for unit in units)]
        invalid_motor = [
            int(unit) for unit, offset in self.motor.items()
            if self._valid_motor_offset(unit, offset) is None]
        return {
            "units": units_n,
            "phrases": len(self.phrases),
            "near_duplicates": duplicates,
            "unrenderable_units": unrenderable_units,
            "unrenderable_phrases": unrenderable_phrases,
            "invalid_motor": invalid_motor,
            "motor_offsets": len(self.motor),
            "neural_self": self.neural_self_guard(),
        }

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
        target = self._template_formants(template)
        if target is None:
            return None
        f1, f2 = target
        offset = self._valid_motor_offset(unit, self.motor.get(int(unit)))
        if offset is not None:
            f1 += offset[0]
            f2 += offset[1]
        # Keep the output in the range a vowel vocal tract can make.
        f1 = min(max(f1, MIN_F1_HZ), formants.MAX_F1_HZ)
        f2 = min(max(f2, MIN_F2_HZ), formants.HIGH_HZ)
        return {"f1": round(f1), "f2": round(f2)}

    def forget_pass(self, now=None, capacity=None, threshold=None):
        """
        Drop the words that have not been heard for long enough.

        The curve is the same one the memory pipeline uses (Murre & Dros;
        `parameters.accessibility`), and "heard again" is a rehearsal: the
        clock runs from the last time the unit arrived, not from when it was
        first built.  A vocabulary that only ever grows is not a person's -
        a word nobody has said for months goes.

        Returns how many units were dropped.  Called at sleep, like every
        other store's forget hook.
        """
        now = time.time() if now is None else now
        capacity = float(capacity if capacity is not None
                         else P.WORD_CAPACITY)
        threshold = (P.FORGET_THRESHOLD if threshold is None
                     else float(threshold))
        if not self.templates:
            return 0

        before = len(self.templates)
        load = len(self.templates) / max(1.0, capacity)
        keep = []
        for index in range(len(self.templates)):
            last = float(self.last_heard.get(index, now))
            if P.accessibility(now - last, load) >= threshold:
                keep.append(index)
        if len(keep) == len(self.templates):
            return 0

        mapping = {old: new for new, old in enumerate(keep)}
        self.templates = [self.templates[index] for index in keep]
        self.spreads = [self.spreads[index] if index < len(self.spreads)
                        else 0.0 for index in keep]
        self.last_heard = {mapping[index]: self.last_heard[index]
                           for index in keep if index in self.last_heard}
        self.units = collections.Counter(
            {mapping[unit]: count for unit, count in self.units.items()
             if unit in mapping})
        self.pairs = collections.Counter(
            {(mapping[unit], scene): count
             for (unit, scene), count in self.pairs.items()
             if unit in mapping})
        # A word form is made of units; if one of them was forgotten, the
        # form goes with it rather than pointing at a different sound.
        self.phrases = collections.Counter({
            (scene, tuple(mapping[unit] for unit in units)): count
            for (scene, units), count in self.phrases.items()
            if all(unit in mapping for unit in units)})
        self.phrase_votes = collections.Counter({
            (scene, tuple(mapping[unit] for unit in units)): count
            for (scene, units), count in self.phrase_votes.items()
            if all(unit in mapping for unit in units)})
        self.fast_maps = {
            (scene, tuple(mapping[unit] for unit in units)): at
            for (scene, units), at in self.fast_maps.items()
            if all(unit in mapping for unit in units)}
        return before - len(keep)

    def state(self):
        """Everything learned, as plain JSON - word learning must survive a
        restart, or every deploy wipes the vocabulary.

        `format` 2 (2026-10-30): the last two numbers of a template used to
        be F1/F2 as ratios of 8000 Hz; they are now positions on the ERB
        scale.  Same length, different meaning - a format-1 row would be
        read as the wrong vowel, so `load` drops those and says how many.

        `format` 3 (2026-11-02): word-form counts used to be incremented on
        every cycle instead of every utterance, so a form could claim 64
        uses after nine.  The counts in a format-2 file are not comparable,
        so `load` drops the forms and keeps the units and associations.
        """
        return {
            "format": 3,
            "templates": [[float(x) for x in row] for row in self.templates],
            "spreads": [float(x) for x in self.spreads],
            "last_heard": {str(k): float(v)
                           for k, v in self.last_heard.items()},
            "pairs": [[unit, scene, count]
                      for (unit, scene), count in self.pairs.items()],
            "scenes": dict(self.scenes),
            "units": {str(k): v for k, v in self.units.items()},
            "phrases": [[scene, [int(unit) for unit in units], count]
                        for (scene, units), count in self.phrases.items()],
            "phrase_votes": [[scene, [int(unit) for unit in units], count]
                             for (scene, units), count
                             in self.phrase_votes.items()],
            "fast_maps": [[scene, [int(unit) for unit in units], float(at)]
                          for (scene, units), at in self.fast_maps.items()],
            "order": [[first, second, count]
                      for (first, second), count in self.order.items()],
            "motor": [[int(unit), float(offset[0]), float(offset[1])]
                      for unit, offset in self.motor.items()],
            "imitation": {"attempts": self.imitation_attempts,
                          "successes": self.imitation_successes},
            "feedback": int(self.feedback_count),
            "social_confirmed": int(self.social_confirmed),
            "social_mismatches": int(self.social_mismatches),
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
                self.phrases = collections.Counter()
                self.phrase_votes = collections.Counter()
                self.fast_maps = {}
                self.order = collections.Counter()
                self.spreads = []
                self.last_heard = {}
                self.motor = {}
                self.seen = 0
                return
            self.templates = [np.array(row, dtype=np.float64)
                              for row in state.get("templates", [])]
            self.spreads = [float(x) for x in state.get("spreads", [])]
            while len(self.spreads) < len(self.templates):
                self.spreads.append(0.0)
            self.last_heard = {
                int(key): float(value)
                for key, value in (state.get("last_heard") or {}).items()}
            # A vocabulary written before 2026-10-31 has no stamps; those
            # units are treated as heard now rather than as ancient, because
            # "we did not record when" is not evidence that it was long ago.
            now = time.time()
            for index in range(len(self.templates)):
                self.last_heard.setdefault(index, now)
            self.pairs = collections.Counter({
                (int(unit), scene): int(count)
                for unit, scene, count in state.get("pairs", [])})
            self.scenes = collections.Counter(state.get("scenes", {}))
            self.units = collections.Counter(
                {int(k): int(v) for k, v in state.get("units", {}).items()})
            size = len(self.templates)
            self.motor = {}
            for row in state.get("motor", []):
                if not isinstance(row, (list, tuple)):
                    continue
                if len(row) == 3:
                    unit, f1, f2 = int(row[0]), float(row[1]), float(row[2])
                elif len(row) == 2 and isinstance(row[1], (list, tuple)) \
                        and len(row[1]) == 2:
                    unit = int(row[0])
                    f1, f2 = float(row[1][0]), float(row[1][1])
                else:
                    continue
                if 0 <= unit < size:
                    self.motor[unit] = [f1, f2]
            imitation = state.get("imitation") or {}
            self.imitation_attempts = int(imitation.get("attempts", 0))
            self.imitation_successes = int(imitation.get("successes", 0))
            self.feedback_count = int(state.get("feedback", 0))
            self.social_confirmed = int(state.get("social_confirmed", 0))
            self.social_mismatches = int(state.get("social_mismatches", 0))
            # Phrases were added on 2026-11-02.  A format-2 count came from
            # the per-cycle bug, so it is not a number of utterances and is
            # dropped rather than migrated.  In any format, a form that
            # points past the templates is dropped too: it would otherwise
            # silence the scene it belongs to.
            if state.get("format", 2) < 3:
                self.phrases = collections.Counter()
                self.phrase_votes = collections.Counter()
                self.fast_maps = {}
                self.order = collections.Counter()
            else:
                self.phrases = collections.Counter({
                    (scene, tuple(int(unit) for unit in units)): int(count)
                    for scene, units, count in state.get("phrases", [])
                    if all(0 <= int(unit) < size for unit in units)})
                self.phrase_votes = collections.Counter({
                    (scene, tuple(int(unit) for unit in units)): int(count)
                    for scene, units, count in state.get("phrase_votes", [])
                    if all(0 <= int(unit) < size for unit in units)})
                self.fast_maps = {
                    (scene, tuple(int(unit) for unit in units)): float(at)
                    for scene, units, at in state.get("fast_maps", [])
                    if all(0 <= int(unit) < size for unit in units)}
                self.order = collections.Counter({
                    (first, second): int(count)
                    for first, second, count in state.get("order", [])})
            self.seen = int(state.get("seen", 0))
            self.repair_drift()
        except (TypeError, ValueError):
            self.templates, self.pairs = [], collections.Counter()
            self.scenes, self.units = (collections.Counter(),
                                       collections.Counter())
            self.phrases = collections.Counter()
            self.phrase_votes = collections.Counter()
            self.fast_maps = {}
            self.order = collections.Counter()
            self.spreads = []
            self.last_heard = {}
            self.motor = {}
            self.seen = 0
            self.imitation_attempts = 0
            self.imitation_successes = 0
            self.feedback_count = 0
            self.social_confirmed = 0
            self.social_mismatches = 0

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
        named = {scene for (scene, _units) in self.phrases}
        settled = {scene for (scene, _units), count in self.phrases.items()
                   if count >= 2}
        return {
            "units": len(self.templates),
            "associations": len(self.pairs),
            "auditions": self.seen,
            "feedback": self.feedback_count,
            "named_scenes": len(named),
            "phrases": len(settled),
            "imitation": {"attempts": self.imitation_attempts,
                          "successes": self.imitation_successes,
                          "last": self.last_imitation},
            "social_confirmed": self.social_confirmed,
            "social_mismatches": self.social_mismatches,
            "best": self.guess(max(self.scenes, key=self.scenes.get))
            if self.scenes else [],
            "scenes": scenes,
        }
