"""
Hearing System - Processes sounds like a human ear with biological auditory processing
The AI hears sounds, not sentences

Biological auditory processing:
1. Cochlea: Frequency decomposition (tonotopic organization)
2. Brainstem: Basic sound processing
3. Auditory Cortex: Complex sound recognition
4. Wernicke's Area: Language comprehension
"""

import json
import os
import math
import sys
from datetime import datetime

from core import categories
from core import formants as formant_tools
from core import parameters as P
from core import parameters as P
from core import statefile
from core import tonality

# Attention's numbers, imported from vision rather than copied.  The hold
# and release rates were sourced from studies of attention itself, not of
# sight (Dugue et al. 2020: endogenous attention takes about 300 ms to
# deploy and can be sustained, exogenous about 100 ms and is transient), so
# they belong to attention and not to one sense.  The relaxation was
# measured once, in vision; there is no auditory measurement in the library,
# and making up a second number would be a second unmeasured number rather
# than a better one.
from core.seeing import (
    FOCUS_HOLD_TAU_S,
    FOCUS_RELEASE_TAU_S,
    FOCUS_THRESHOLD_RELAXATION,
)

# ---------------------------------------------------------------------------
# OPEN-22: from PCM to a `what`  -  Diary/articles/2026-10-28-hearing-design.md
# ---------------------------------------------------------------------------
#
# D1 hearing segregates into streams instead of only noticing change:
# Sussman 2017 L51 - "stream segregation occurs automatically and sets the
# basis for auditory event formation"; Calcus 2024 L37 - the mechanisms are
# "functional from birth", and L16 - newborns parse with "the same cues
# adults use".  That is hearing's IO-7: it happens without learning and
# without thinking, which is the only admission test IO-7 sets.
#
# D2 order of work: segregate first, describe afterwards.  Sussman 2017 L37
# - "Stream segregation occurs first, and then sound events are detected and
# identified on the already sorted streams."  So a stream is hearing's
# region, and the numbers below are its descriptor.
#
# D3 the cue that binds bands into one stream is spectral distance *and*
# temporal coherence.  Calcus 2024 L12 - "binding together coherent acoustic
# (spectral, spatial, and/or temporal) features into streams"; Shamma et al.
# 2011 and Teki et al. 2013 define the temporal half as the joint modulation
# of concurrent components, and Polver et al. 2026 shows newborns segregate
# on it.  Both are implemented now; spatial cues are not, because this ear
# has one channel.
#
# D7 four descriptors, not nineteen, and the reason is Burns 2019 L37's own
# redundancy rule - 19 objective measures cut to 7 by dropping one of any
# pair correlating at |r| >= 0.45.  What each of the four is, and the paper
# that puts it there, sits on `_describe_stream`.
#
# D7 revised 2026-10-30 (author's call): four became six, by adding F1 and
# F2.  Burns 2019 is a study of the timbre of *non-linguistic* sounds, and a
# centroid is a weighted average - it collapses F1 and F2 into one number,
# so two vowels with different formants can share a descriptor.  That is
# what merged two of four taught words into one unit.  Peterson & Barney
# 1952 (JASA 24:175-184) showed F1 and F2 alone place a vowel; the reason
# for the revision is that this hearing has to place vowels.  The formants
# are measured once per stream, on that stream filtered back out of the act
# (`core/formants.py`, LPC), because a formant belongs to one sound - shared
# formants made two simultaneous tones look alike.
#
# D8 no name for any of it.  A stream gets an index from the shared
# induction rule (core/categories.py) and nothing else; DATA-7 and IO-7
# already said so, and Burns 2019 L86 adds that identifying a sound's source
# "appears only partly to rely on objective measures" anyway.

# # ASSUMPTION: framing.  2048 samples is about 46 ms at 44.1 kHz; 512 hops
# give seven-eighths overlap.  Nothing in the library states a window for
# stream segregation, so both numbers are ours - swap them freely, no other
# line reads them.
FRAME_SAMPLES = 2048
HOP_SAMPLES = 512

# # ASSUMPTION: how much of the mixture a band or a stream must carry to
# count at all.  Calcus 2024 L9 gives frequency distance as the segregation
# cue and no cut; below this line a band is leftovers of the decomposition
# rather than something that caught the ear.  One number doing both jobs is
# deliberate - "worth hearing" should not mean two different things.
STREAM_MIN_SHARE = 0.05

# How different two sounds must be to be two categories.
#
# Not vision's INDUCTION_TAU, and the reason is arithmetic rather than taste:
# `categories.similarity` returns 1 - *mean* absolute difference, so what a
# shared 0.85 asks for is an average gap of 0.15 across the components.  The
# two descriptors are not the same shape - vision's carries raw magnitudes
# over nineteen components, hearing's four values bounded to 0..1 - so the
# same number cannot mean the same thing on both.  Sharing the rule does not
# mean sharing its calibration.
#
# # ASSUMPTION: 0.91.  Barsalou offers "similar enough" and no number, so
# this stays an assumption; what is not assumed is *where the edges are*.
# Re-measured 2026-10-30 after D7 grew to six numbers, pure tones again:
#
#   must separate  440 Hz from 3000 Hz, alone and inside a mixture -> 0.7488
#   must not split the same pitch at two loudnesses (20000 vs 6000) -> 0.9509
#
# which leaves the window (0.7488, 0.9509], and 0.91 sits in it - wider than
# the four-number window (0.9022, 0.9263] was, because F1 and F2 are per
# stream now and a stream knows its own pitch.  The old descriptor's
# documented blind spot is gone with them: 3000 Hz against 8000 Hz used to
# read 0.9565 and merge, and now reads 0.6578 and separates.
HEARING_TAU = 0.91

# OPEN-24 (2026-10-30): the pitch range searched for periodicity.  60-500 Hz
# is the human voice, male to child; a sound outside it can still be a sound,
# it is just not a voice.
PITCH_LOW_HZ = 60.0
PITCH_HIGH_HZ = 500.0
# # ASSUMPTION: 0.5.  A periodicity peak half as tall as the zero-lag one is
#               the usual voicing cut in pitch trackers; no paper in the
#               library measures it for this ear.
VOICED_MIN = 0.5
# # ASSUMPTION: an onset counts as a 1.25x rise, and 10 onsets/s is the top
#               of the scale (Gu 2026 gives the direction, not the units).
ONSET_RISE = 1.25
ONSET_RATE_TOP = 10.0

# OPEN-22 D3, completed 2026-10-31.  Temporal coherence: bands whose
# envelopes rise and fall together belong to one stream even when they are
# not neighbours (Shamma et al. 2011; Teki et al. 2013 - "the dynamic
# co-modulation of sounds"; Polver et al. 2026 shows newborns segregate on
# exactly this cue).  A band that barely modulates carries no coherence to
# share, and is left to the frequency-distance rule instead.
# # ASSUMPTION: the two cuts.  No paper gives a correlation coefficient for
#               a 24-band robot ear; 0.6 is "most of the slow shape agrees",
#               and 5% modulation is the floor below which an envelope is
#               flat enough that its correlation is noise.
COHERENCE_MIN = 0.6
MIN_MODULATION = 0.05

# D7 revised 2026-10-30, then OPEN-24 the same day: centroid, flatness,
# level, attack, F1, F2, flux, onset rate, harmonicity, F0, voiced.  The
# five after F2 are for affect (the body), not for identity - the ledger's
# simulation is only the first IDENTITY_LENGTH numbers.  A stored simulation
# of another length was written by an older rule and can no longer be
# matched; `_load_state` drops it and says how many.
DESCRIPTOR_LENGTH = 6
IDENTITY_LENGTH = 6

class HearingSystem:
    """
    The AI's hearing system with biological auditory processing.
    Hears sounds and words, not structured sentences.
    Like a baby hearing the world around them.
    
    Biological processing:
    - Cochlea: Decomposes sound into frequencies (tonotopic)
    - Brainstem: Processes timing, location
    - Auditory Cortex: Recognizes patterns
    - Wernicke's Area: Language understanding
    """
    
    def __init__(self, data_dir="data/senses/hearing"):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
        # Hearing state
        self.hearing_sensitivity = 0.3  # 0=deaf, 1=perfect hearing
        self.volume_threshold = 0.2  # Minimum volume to notice

        # The basilar-membrane model is all that is left of the old
        # biological stack: `_band_powers` decomposes through it and
        # `_describe_stream` measures against it.
        #
        # IO-6 / DATA-7 (settled 2026-10-29): everything keyed by a word and
        # everything that kept a raw cochlear pattern is gone.  A person can
        # hear that a sound is new without keeping the signal, and memory
        # holds no natural language at all (DATA-7 reading A).  What remains
        # below is the perceptual state - the category ledger and the `what`
        # of one act of hearing - and nothing else.
        self.cochlea_filters = self._init_cochlea()

        # OPEN-22: the category ledger, running the very rule vision runs
        # (core/categories.py).  A key is a content-free index - OPEN-21 C -
        # so nothing in this file can name a sound.
        self.auditory_ledger = {}
        self._next_category = 0
        self.last_induction = []
        self.what = []
        # The undo record of the act of hearing currently being inducted;
        # see `undo_last`.  Same rule as vision: a sound the gate throws
        # away must not leave a category behind (PIPE-4, IO-6).
        self._last_journal = None

        # OPEN-22 D4: attention in hearing, the same three rules vision
        # runs.  Focus belongs to this act of hearing and to no record: it is
        # never written to disk and never read by induction (R3), and what it
        # moves is the bar a stream has to clear to be heard at all.
        self.focus_level = 0.0        # 0 spread over everything, 1 held
        self._attention_band = None   # the band attention was last on
        self._attention_at = None
        self._switch_until = 0.0      # attention-switch cooldown (OPEN-30)

        # OPEN-24: the key.  Chroma is integrated over the same four seconds
        # the valence axis uses (measured on film dialogue), because a key is
        # a property of a passage and not of a one-second act.  Kept only in
        # memory: a key is not part of an episode (DATA-5).
        self._chroma = [0.0] * 12
        self._chroma_ts = None
        self.mode_value = 0.5         # 1 major, 0 minor, 0.5 unknown
        self.mode_confidence = 0.0
        self.tonic = None

        self._load_state()
    
    def _load_state(self):
        """Load hearing state; a corrupt file is quarantined, not ignored."""
        state_file = os.path.join(self.data_dir, "hearing_state.json")
        state = statefile.load(state_file)
        if not isinstance(state, dict):
            return
        try:
            # IO-6 / DATA-7 (2026-10-29): the word-keyed ledgers
            # that used to be read back here - known_sounds,
            # words_recognized, auditory_memory, sound_frequencies -
            # are neither read nor written now.  A file written
            # before that date still carries them; the next save
            # drops them.
            self.hearing_sensitivity = state.get("hearing_sensitivity", 0.3)
            # OPEN-22: without these, every restart would re-open
            # every category and the ledger would grow forever.
            self.auditory_ledger = state.get("auditory_ledger", self.auditory_ledger)
            self._next_category = int(state.get("next_category", 0))
            # D7 revision (2026-10-30): the ledger used to be built
            # from four numbers and is now built from six.  An old
            # simulation can never be matched again - `induct`
            # skips a length mismatch - so keeping it would leave
            # categories the ear can no longer meet.  Dropped here,
            # out loud, the same way format-1 pattern rows were.
            stale = [k for k, entry in self.auditory_ledger.items()
                     if len(entry.get("simulation") or [])
                     != DESCRIPTOR_LENGTH]
            for key in stale:
                del self.auditory_ledger[key]
            if stale:
                print("[hearing] dropping %d categor%s whose "
                      "simulation is not the %d-number identity "
                      "vector" % (len(stale),
                                  "y" if len(stale) == 1 else "ies",
                                  DESCRIPTOR_LENGTH))
        except Exception as exc:            # half-migrated state is not fatal
            sys.stderr.write("[hearing] state ignored: %r\n" % (exc,))
    
    def _save_state(self):
        """Save hearing state, atomically."""
        state_file = os.path.join(self.data_dir, "hearing_state.json")
        state = {
            "hearing_sensitivity": self.hearing_sensitivity,
            # IO-6 / DATA-7: only the perceptual state is written.  The
            # perceptual state here is the category ledger - simulations with
            # content-free keys (OPEN-21 C) - and not one signal value and
            # not one word.
            "auditory_ledger": self.auditory_ledger,
            "next_category": self._next_category,
            "last_updated": datetime.now().isoformat()
        }
        statefile.save(state_file, state, indent=2)
    
    def _init_cochlea(self):
        """
        Initialize cochlea-like frequency decomposition
        Like the basilar membrane in the inner ear
        Different regions respond to different frequencies
        """
        # 24 frequency bands (like critical bands in human hearing)
        # From 50Hz to 8000Hz logarithmically spaced
        min_freq = 50
        max_freq = 8000
        num_bands = 24
        
        filters = []
        for i in range(num_bands):
            # Center frequency (logarithmic spacing)
            center_freq = min_freq * (max_freq / min_freq) ** (i / (num_bands - 1))
            # Bandwidth (ERB-like)
            bandwidth = center_freq * 0.1 + 50
            
            filters.append({
                "center": center_freq,
                "bandwidth": bandwidth,
                "activation": 0.0
            })
        
        return filters

    def _band_masks(self, freqs, nyquist):
        """
        One boolean mask per cochlear band, partitioning `freqs`.

        Edges sit at the geometric midpoint between neighbouring centres,
        which is where two log-spaced bands meet.  Used to lift one stream
        back out of the mixture for its own formant measurement; the masks
        together cover 0..Nyquist, so no energy is invented and none lost.
        """
        centres = [item["center"] for item in self.cochlea_filters]
        edges = [0.0]
        for low, high in zip(centres[:-1], centres[1:]):
            edges.append(math.sqrt(low * high))
        edges.append(float(nyquist))
        return [(freqs >= low) & (freqs < high)
                for low, high in zip(edges[:-1], edges[1:])]
    
    def tonality(self):
        """(mode_value, confidence, tonic): 1 major, 0 minor, 0.5 unknown."""
        return self.mode_value, self.mode_confidence, self.tonic

    def get_stats(self):
        """Get hearing statistics"""
        return {
            "hearing_sensitivity": self.hearing_sensitivity,
            # IO-6 / DATA-7: hearing counts categories it has met, not words
            # it has recognised - nothing here could name a sound even if it
            # wanted to.
            "sound_categories": len(self.auditory_ledger),
            "streams_this_act": len(self.what),
            "focus_level": self.focus_level,
            # OPEN-24: the key, as a number and a name.  The name is a note
            # letter, not a word of ours - it is the label the twelve pitch
            # classes already carry in music notation, and it never reaches
            # memory (this is a stat, not a record).
            "mode": ("major" if self.mode_value >= 0.5
                     else "minor") if self.mode_confidence > 0.0 else None,
            "mode_confidence": round(self.mode_confidence, 3),
            "key": tonality.name(self.tonic),
        }
    
    def forget_pass(self, max_auditory=1000):
        """
        Sleep-time pruning, called by MemoryPipeline.sleep().

        IO-6 / DATA-7 (2026-10-29) took most of this method away with the
        ledgers it used to prune: there are no words left to delete and no
        raw buffer left to cap, because hearing stopped keeping either.  A
        person keeps no word list, and keeps no cochlear pattern of a sound
        either - the signal is spent in the hearing of it.

        What is left to prune is the one thing hearing does keep.
        """
        dropped = {"auditory_ledger": 0}

        # OPEN-22: the category ledger gains a row for every sound shape it
        # has never met, and no other hook prunes it, so without this it
        # grows without end.  Evicted by how often a category was met rather
        # than by strength - a category carries no strength of its own
        # (DATA-5), only the times it was matched.
        before = len(self.auditory_ledger)
        if before > max_auditory:
            ranked = sorted(
                self.auditory_ledger.items(),
                key=lambda kv: kv[1].get("times_seen", 0),
                reverse=True,
            )
            keep = dict(ranked[:max_auditory])
            dropped["auditory_ledger"] = before - len(keep)
            self.auditory_ledger = keep

        if any(dropped.values()):
            self._save_state()
        return dropped

    # OPEN-22: one act of hearing, from PCM to a `what`
    # ------------------------------------------------------------------

    def _update_attention(self, band, now):
        """
        Whether attention has stayed where it was - D4's half of the rule.

        Held while the loudest band is the same band it was, released when
        it moves.  An exact exponential over real time, so the value means
        the same thing however often the microphone is polled.

        R3 applies to hearing as it does to sight: this never reaches disk
        and induction never reads it.  Focus is a property of this act of
        hearing, and the moment it is written down it starts describing
        records it did not shape.
        """
        previous, last = self._attention_band, self._attention_at
        holding = (previous is not None and last is not None
                   and band is not None and band == previous)
        # A new stream costs a fraction of the hold; the cooldown stops a
        # flickering band from charging every act (OPEN-30).
        switched = previous is not None and band is not None and not holding
        stamp = now.timestamp()
        if switched and stamp >= self._switch_until:
            self.focus_level *= (1.0 - P.ATTENTION_SWITCH_COST)
            self._switch_until = stamp + P.ATTENTION_SWITCH_RECOVERY_S
        dt = 0.0 if last is None else max(0.0, (now - last).total_seconds())
        tau = FOCUS_HOLD_TAU_S if holding else FOCUS_RELEASE_TAU_S
        alpha = 1.0 - math.exp(-dt / max(tau, 1e-9))
        target = 1.0 if holding else 0.0
        self.focus_level = max(0.0, min(
            1.0, self.focus_level + alpha * (target - self.focus_level)))
        self._attention_band = band
        self._attention_at = now

    def hear_samples(self, samples, sample_rate=44100, now=None):
        """
        One act of hearing: split the mixture into streams, then describe.

        D2 fixes the order (Sussman 2017 L37 - segregate first, describe
        after), so a stream is hearing's region and `_describe_stream`
        gives it the eleven numbers.  The shape it returns matches what
        seeing hands to memory, which is the point: the one gate downstream
        must not have to know which sense arrived.

        D8 again - `what` is a flat list of eleven floats per stream, in the
        order each stream carries the mixture.  Order is priority, the same
        rule vision orders `what` by (OPEN-21 A).
        """
        import numpy as np

        if samples is None or len(samples) < FRAME_SAMPLES:
            self._last_journal = None
            return None

        bands = self._band_powers(samples, sample_rate)
        if bands is None:
            self._last_journal = None
            return None

        total = float(bands.sum())
        if total <= 0.0:
            self.what = []
            self.last_induction = []
            self._last_journal = None
            self._update_attention(None, datetime.now())
            return {"what": [], "streams": 0, "loudness": 0.0}

        # Attention first, exactly as vision does it: where it is has to be
        # settled before anything is let in.  The loudest band is a surround
        # difference with no category in it, so this much stays
        # pre-attentive (IO-7).  `now` is a parameter for the same reason
        # vision's is: focus is a rate over real time, and anything that has
        # to be tested has to be able to drive the clock.
        if now is None:
            now = datetime.now()
        peak_band = int(bands.mean(axis=0).argmax())
        self._update_attention(peak_band, now)

        # The one thing focus moves is how much of the mixture a stream has
        # to carry to be heard at all - D4, and the citation is Sussman 2017
        # L40: listeners doing an active task got two streams apart at a
        # *smaller frequency separation* than the same listeners did
        # passively.  Attention widens what gets in; nothing else in this
        # pipeline moves, and nothing about a record already written does
        # either (R3).
        bar = STREAM_MIN_SHARE * (
            1.0 - FOCUS_THRESHOLD_RELAXATION * self.focus_level)

        described = []
        # Formants belong to a sound, and D1/D2 say a stream *is* the sound.
        # Measuring them once over the mixture would hand every stream the
        # same F1/F2 - two simultaneous sounds would then look alike in the
        # two dimensions that were added to tell vowels apart, which is how
        # 440 Hz and 3000 Hz came back as one category.  So each stream is
        # filtered back out of the act (the same 24-band partition the
        # cochlea just made, so the masks add up to the original) and
        # measured on its own.
        spectrum = np.fft.rfft(np.asarray(samples, dtype=np.float64))
        freqs = np.fft.rfftfreq(len(samples), 1.0 / float(sample_rate))
        band_masks = self._band_masks(freqs, float(sample_rate) / 2.0)
        for stream in self._segregate(bands, bar):
            carried = float(bands[:, list(stream)].sum())
            mask = band_masks[0].copy()
            for index in stream:
                mask |= band_masks[index]
            part = np.fft.irfft(spectrum * mask, len(samples))
            formant_pair = formant_tools.normalised(part, sample_rate)
            descriptor = self._describe_stream(bands, stream, sample_rate,
                                               formant_pair, part)
            if descriptor is not None:
                described.append((carried, descriptor))

        described.sort(key=lambda item: -item[0])
        what = [descriptor for _carried, descriptor in described]

        keys = []
        next_key = self._next_category
        journal = categories.begin()
        for descriptor in what:
            # OPEN-24 refinement (2026-10-31): identity is the first six
            # numbers - spectral shape, level, attack and the two formants.
            # The five added for affect (flux, onset rate, harmonicity, F0,
            # voiced) are prosody, not "what this sound is": a rising
            # intonation is the same vowel, and a rate of change is not a
            # kind of object.  Measured on four minutes of film dialogue:
            # all eleven made 108 categories, the first six make 43.  The
            # other five still reach the record and the body; they just do
            # not name the category.
            key, next_key = categories.induct(
                descriptor[:IDENTITY_LENGTH], self.auditory_ledger, next_key,
                tau=HEARING_TAU, first_seen=datetime.now().isoformat(),
                journal=journal)
            keys.append(key)
        self._next_category = next_key
        self._last_journal = journal

        self.what = what
        self.last_induction = keys
        # OPEN-24: where the chroma goes.  A key is a property of the
        # passage, so it is integrated over the same four seconds as valence
        # and it is *not* part of any descriptor - a global number repeated
        # in every stream would make streams look alike, which is the mistake
        # that once merged two simultaneous tones.
        vector = tonality.chroma(samples, sample_rate)
        if vector is not None:
            if self._chroma_ts is None:
                self._chroma = list(vector)
            else:
                step = 1.0 - math.exp(
                    -max(0.0, (now - self._chroma_ts).total_seconds())
                    / P.TONALITY_TAU_S)
                self._chroma = list(
                    np.asarray(self._chroma)
                    + step * (vector - np.asarray(self._chroma)))
            self._chroma_ts = now
            (self.mode_value, self.mode_confidence,
             self.tonic) = tonality.analyse(self._chroma)
        # No growth here either.  `hearing_sensitivity` is a self-perception
        # reading (IO-6), not a threshold this ear has measured; +0.001 per
        # act was an observation counter, not adaptation (review,
        # 2026-11-01).  It stays at its initial value until a real hearing
        # measurement exists.
        self._save_state()

        frames = max(len(bands), 1)
        return {
            "what": what,
            "streams": len(what),
            # The same correction `_describe_stream` needed for `level`: an
            # average across frames, or a longer snippet reads as a louder
            # one playing the very same sound.
            "loudness": float(np.sqrt(total / frames) / FRAME_SAMPLES
                              / 32768.0),
        }

    def undo_last(self):
        """
        Take back the induction of the act of hearing that just happened.

        Called only when the memory gate discarded it, and for the same
        reason vision has an `undo_last`: a bot that is asleep must not grow
        its category ledger from sound it refuses to remember (PIPE-4, IO-6).
        """
        journal = self._last_journal
        self._last_journal = None
        if not journal:
            return False
        restored = categories.undo(journal, self.auditory_ledger)
        if restored is not None:
            self._next_category = restored
        self._save_state()
        return True

    def _band_powers(self, samples, sample_rate):
        """
        Power in each cochlear band, one row per frame: (frames, bands).

        The bands are the basilar-membrane model this class always had
        (`_init_cochlea` - 24 logarithmic bands, 50 Hz to 8 kHz).  Nothing
        about the decomposition changed; what is new is that its output now
        goes somewhere.
        """
        import numpy as np
        length = int(len(samples))
        if length < FRAME_SAMPLES:
            return None

        window = np.hanning(FRAME_SAMPLES)
        freqs = np.fft.rfftfreq(FRAME_SAMPLES, 1.0 / float(sample_rate))
        # The filters as declared (centre * 0.1 + 50) leave a gap between
        # neighbours - measured, not guessed: a 3000 Hz tone sat in one and
        # only its window leakage was recorded, which is how a whistle could
        # have become silence.  The basilar membrane has no holes in it, so
        # the spectrum is cut at the geometric midpoint between consecutive
        # centres instead and every bin belongs to exactly one band.
        centres = [band["center"] for band in self.cochlea_filters]
        edges = [0.0]
        for left, right in zip(centres, centres[1:]):
            edges.append(math.sqrt(left * right))
        edges.append(float(freqs[-1]) + 1.0)
        spans = [(freqs >= low) & (freqs < high)
                 for low, high in zip(edges, edges[1:])]

        rows = []
        for start in range(0, length - FRAME_SAMPLES + 1, HOP_SAMPLES):
            frame = np.asarray(samples[start:start + FRAME_SAMPLES],
                               dtype=float) * window
            spectrum = np.abs(np.fft.rfft(frame)) ** 2
            rows.append([float(spectrum[span].sum()) for span in spans])

        return np.asarray(rows, dtype=float) if rows else None

    @staticmethod
    def _segregate(bands, min_share):
        """
        Which bands belong to which stream.

        Two cues, in the order the literature puts them:

        * **frequency distance** (Calcus 2024 L9 - "the larger the frequency
          distance between A and B, the more likely participants are to
          experience stream segregation"): a run of neighbouring active
          bands is a stream, and a stretch carrying nothing splits it.
        * **temporal coherence** (Shamma et al. 2011; Teki et al. 2013;
          Polver et al. 2026 - newborns segregate on it): bands whose
          envelopes rise and fall together are one sound even when they are
          not neighbours.  Harmonic stacks are the common case - a voice's
          fundamental and its partials sit far apart in frequency but move
          together.

        A band that barely modulates contributes no coherence, so it is left
        to the frequency rule: that is the 2026-10-28 failure kept in mind -
        on steady tones the correlation was answered by where the analysis
        window landed, not by the scene.
        """
        import numpy as np

        mean_power = bands.mean(axis=0)
        total = float(mean_power.sum())
        if total <= 0.0:
            return []

        active = [index for index, value in enumerate(mean_power)
                  if value / total >= min_share]

        groups = []
        for index in active:
            if groups and index == groups[-1][-1] + 1:
                groups[-1].append(index)
            else:
                groups.append([index])

        # Envelopes, z-scored, and only where there is something to modulate.
        envelopes = {}
        for index in active:
            envelope = bands[:, index].astype(float)
            mean = float(envelope.mean())
            if mean <= 0.0:
                continue
            centred = envelope - mean
            scale = float(centred.std())
            if scale < MIN_MODULATION * mean:
                continue
            envelopes[index] = centred / scale

        # Merge groups whose bands move together.  Repeat until a pass makes
        # no change, because merging A-B and B-C must also join A-C.
        merged = True
        while merged and len(groups) > 1:
            merged = False
            for left in range(len(groups)):
                if merged:
                    break
                for right in range(left + 1, len(groups)):
                    pairs = [float(np.corrcoef(envelopes[a], envelopes[b])[0, 1])
                             for a in groups[left] if a in envelopes
                             for b in groups[right] if b in envelopes]
                    if pairs and float(np.mean(pairs)) >= COHERENCE_MIN:
                        groups[left] = sorted(groups[left] + groups[right])
                        del groups[right]
                        merged = True
                        break

        return [tuple(group) for group in groups]

    def _describe_stream(self, bands, stream, sample_rate, formant_pair, part):
        """
        The eleven numbers (D7 revised, OPEN-24), and the paper behind each.

        spectral centroid - Burns 2019 L38, "the best individual descriptor"
            of both naming accuracy and complexity
        spectral flatness - Burns 2019 L21 lists it among the measures, and
            it stands in for HNR: the two are that paper's documented
            correlate (L36, r = -0.822; restated L79), while HNR needs a
            fundamental we do not estimate
        level - Burns 2019 L21's power in discrete frequency ranges,
            log-squashed against s16 full scale so a shout and a whisper are
            nearer than their raw amplitudes are
        attack - where the envelope peaks inside the window; Ettlinger 2013
            L140 has attack rise-time among the features that track timbre
        F1, F2 - where the spectral resonances sit, from `core/formants.py`.
            Burns 2019 is a study of the *timbre of non-linguistic sounds*,
            and a centroid is a weighted average: it collapses F1 and F2 into
            one number, so two vowels whose formants differ can land on the
            same descriptor.  Peterson & Barney 1952 (JASA 24:175-184) found
            F1 and F2 alone place a vowel, and that is the thing this hearing
            has to do.  Measured on this stream's own share of the act,
            because the formants belong to one sound and not to the mixture.

        Every one of them is bounded to about 0..1 so that no single
        dimension can swamp the mean absolute difference the induction rule
        measures similarity with.
        """
        import numpy as np
        column = bands[:, list(stream)]
        power = column.sum(axis=0)
        if float(power.sum()) <= 0.0:
            return None

        centres = np.array([self.cochlea_filters[i]["center"]
                            for i in stream])
        centroid = float((centres * power).sum() / power.sum())
        # Log position across the cochlear range, not hertz over the sample
        # rate.  The ear's own map is logarithmic - _init_cochlea spaces the
        # bands that way - and dividing by the sample rate would squeeze the
        # whole audible range into the bottom fifth of this one component,
        # where 440 Hz and 3000 Hz differ by 0.058 and the induction rule
        # could not tell a hum from a whistle.
        low = self.cochlea_filters[0]["center"]
        high = min(self.cochlea_filters[-1]["center"], sample_rate / 2.0)
        pitch = math.log(max(centroid, low) / low) / math.log(high / low)
        centroid = max(0.0, min(1.0, pitch))

        # Over the bands this stream occupies.  A stream of a single band
        # comes out at 1.0 for arithmetic reasons - one value is trivially
        # its own geometric and arithmetic mean - so this carries
        # information only where a stream spans several bands, which is
        # exactly when the scene is broadband.  Said rather than hidden: it
        # separates a hiss from a tone and never separates two tones.
        floor = float(power.max()) * 1e-9 + 1e-300
        flatness = float(np.exp(np.mean(np.log(power + floor)))
                         / (float(np.mean(power)) + floor))
        # Clamped: the ratio can land a few ULPs above 1.0 when the sum
        # rounds under the numerator, and a descriptor documented as bounded
        # has to actually be bounded - the induction rule reads it either
        # way, but nothing downstream expects 1.0000000000000024.
        flatness = max(0.0, min(1.0, flatness))

        envelope = column.sum(axis=1)
        # First rise past nine tenths of the peak, not the peak itself.  On
        # an envelope with no onset in it the argmax is whichever frame won
        # by quantisation, and that number moved between two identical
        # plays of the same sound - measured, then replaced.
        peak = float(envelope.max())
        if peak <= 0.0:
            attack = 0.0
        else:
            above = np.nonzero(envelope >= 0.9 * peak)[0]
            attack = float(above[0]) / float(max(len(envelope) - 1, 1))

        # Parseval against s16 full scale: 32768 is a fact about the input
        # format, and the log squash only maps 0..1 onto 0..1 - neither is a
        # psychological quantity, so neither carries a # ASSUMPTION.  The
        # power has to be an average across frames first: summing every
        # frame pushed every loud sound to exactly 1.0, which made a shout
        # and a whisper come out as the same number.
        per_frame = float(column.sum()) / float(max(len(column), 1))
        rms = math.sqrt(2.0 * per_frame) / FRAME_SAMPLES / 32768.0
        rms = max(0.0, min(1.0, rms))
        level = math.log10(1.0 + 9.0 * rms)

        # OPEN-24: sound is not only words.  Four more numbers, and the
        # paper behind each:
        #
        # flux and onset rate - Gu, Shao, Li & Fan 2026 (Sci Rep,
        #     PMC12859068) trained on 1,802 music excerpts and found
        #     *rhythmic regularity* and *spectral flux* the strong predictors
        #     of arousal (CCC 0.73), while valence answered to harmonic
        #     complexity and mode.  So the fast half of an emotion is visible
        #     in how quickly the spectrum changes and how often onsets come.
        # harmonicity and F0 - Tang, Corballis & Hallum 2026 (Psychophysiology,
        #     PMC12907613) found intensity, pitch, F1 and F2 explain the
        #     emotional modulation of early ERPs for *non-linguistic*
        #     vocalisations.  Pitch is measured here rather than assumed from
        #     F1, because a scream and a vowel can share a formant.
        # voiced - F1/F2 exist only where a vocal tract does.  Music has no
        #     second resonance, and the real Bilibili clip showed what that
        #     costs: 19 of 1,093 windows had no measurable F2 and each opened
        #     a category of its own.  A flag says which kind of sound this is
        #     instead of letting a missing number pretend to be one.
        frames = column.shape[0]
        if frames > 1:
            share = column / np.maximum(column.sum(axis=1, keepdims=True),
                                        1e-12)
            flux = float(np.abs(np.diff(share, axis=0)).sum(axis=1).mean())
        else:
            flux = 0.0
        flux = max(0.0, min(1.0, flux))

        # Onsets: rises in the envelope, counted per second of the act.
        # # ASSUMPTION: a rise counts at 1.25x, and 10 onsets/s is treated
        #             as the top of the scale - a fast drum roll, not a
        #             measured psychological ceiling.
        rises = 0
        if len(envelope) > 1:
            previous = envelope[:-1]
            rising = (envelope[1:] > ONSET_RISE * previous) & \
                     (envelope[1:] > 0.1 * peak)
            rises = int(rising.sum())
        seconds = max(len(envelope) * HOP_SAMPLES / float(sample_rate), 1e-3)
        onset_rate = min(1.0, (rises / seconds) / ONSET_RATE_TOP)

        harmonicity, f0 = 0.0, 0.0
        if part is not None and len(part) > 0:
            data = np.asarray(part, dtype=np.float64)
            data = data - data.mean()
            if np.any(data):
                size = 1 << int(np.ceil(np.log2(len(data) * 2)))
                spectrum = np.fft.rfft(data, size)
                correlation = np.fft.irfft(
                    spectrum * np.conj(spectrum))[:len(data)]
                if correlation[0] > 0:
                    correlation = correlation / correlation[0]
                    lowest = int(sample_rate / PITCH_HIGH_HZ)
                    highest = int(sample_rate / PITCH_LOW_HZ)
                    highest = min(highest, len(correlation) - 1)
                    if highest > lowest:
                        window = correlation[lowest:highest + 1]
                        lag = int(np.argmax(window)) + lowest
                        harmonicity = float(max(0.0, min(1.0,
                                                        correlation[lag])))
                        if harmonicity >= VOICED_MIN:
                            hz = sample_rate / float(lag)
                            f0 = math.log(hz / PITCH_LOW_HZ) / math.log(
                                PITCH_HIGH_HZ / PITCH_LOW_HZ)
                            f0 = max(0.0, min(1.0, f0))
        voiced = 1.0 if harmonicity >= VOICED_MIN else 0.0

        return [centroid, flatness, level, attack,
                float(formant_pair[0]), float(formant_pair[1]),
                flux, onset_rate, harmonicity, f0, voiced]
