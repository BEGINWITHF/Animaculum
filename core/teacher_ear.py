"""
Offline prototype: a teacher-side ear calibrated by its own known words.

The live learner never reads this module.  It is an offline helper for the
M1b v2 trigger investigation: a teacher that only uses its own spoken/observed
word labels plus room PCM can align its acoustic prototypes to a learner's
drifted forms without reading any learner-internal scene label.

Default behavior is fixed: prototypes start from the room's fixed teacher
word formants, and only explicit ``observe_aligned`` calls update them.  No
production path imports or enables this class.
"""
from __future__ import annotations

import numpy as np

from core.habitat import WORD_FORMANTS, _vowel
from core.words import profile, similarity, units_in


def _pcm_vowel(f1, f2, ms=300, rate=16000):
    vowel = np.clip(_vowel(float(f1), float(f2), ms, rate=rate), -1.0, 1.0)
    return (vowel * 32767.0).astype("<i2")


class PromptAlignedTeacherEar:
    """Teacher-side prototype ear updated only by prompt-aligned PCM."""

    def __init__(self, word_forms=None, lr=0.5, sample_rate=16000):
        self.word_forms = dict(word_forms or WORD_FORMANTS)
        self.words = list(self.word_forms)
        self.lr = float(lr)
        self.sample_rate = int(sample_rate)
        self.exposures = {word: 0 for word in self.words}
        self.prototypes = {
            word: self._fixed_profile(formants)
            for word, formants in self.word_forms.items()
        }

    def _fixed_profile(self, formants):
        f1, f2 = formants
        return profile(_pcm_vowel(f1, f2, 300, rate=self.sample_rate),
                       self.sample_rate)

    @staticmethod
    def _unit_profile(samples, rate):
        data = np.asarray(samples)
        if data.size == 0:
            return None
        if data.dtype != np.int16:
            data = np.clip(data, -1.0, 1.0)
            data = (data * 32767.0).astype("<i2")
        cuts = units_in(data, rate)
        for start, end in cuts:
            vector = profile(data[start:end], rate)
            if vector is not None:
                return vector
        return profile(data, rate)

    def recognize(self, samples, rate=None):
        """Return {'word', 'similarity', 'margin'} for one uttered unit."""
        rate = int(rate or self.sample_rate)
        vector = self._unit_profile(samples, rate)
        if vector is None:
            return None
        scores = []
        for word in self.words:
            proto = self.prototypes.get(word)
            if proto is None:
                continue
            scores.append((float(similarity(vector, proto)), word))
        if not scores:
            return None
        scores.sort(reverse=True)
        best_sim, best_word = scores[0]
        runner_up = scores[1][0] if len(scores) > 1 else 0.0
        return {"word": best_word,
                "similarity": round(best_sim, 4),
                "margin": round(best_sim - runner_up, 4)}

    def observe_aligned(self, word, samples, rate=None):
        """Update one prototype from PCM whose word the teacher already knows."""
        word = str(word)
        if word not in self.prototypes:
            return False
        proto = self.prototypes.get(word)
        if proto is None:
            return False
        rate = int(rate or self.sample_rate)
        vector = self._unit_profile(samples, rate)
        if vector is None:
            return False
        lr = max(0.0, min(1.0, self.lr))
        self.prototypes[word] = (1.0 - lr) * proto + lr * vector
        self.exposures[word] = self.exposures.get(word, 0) + 1
        return True

    def stats(self):
        return {"words": len(self.words),
                "exposures": dict(self.exposures)}


def prompt_word_for_action(action, observation):
    """Return the teacher word a prompt/point turn refers to, else None.

    Only the teacher's own action and observation are consulted (on screen +
    word), never learner memory or internal scene labels.
    """
    if not isinstance(action, dict) or not isinstance(observation, dict):
        return None
    name = str(action.get("action") or "").strip().lower()
    why = str(action.get("why") or "").strip().lower()
    if name == "ask":
        pass
    elif name == "point" and why == "waiting for the learner's word":
        pass
    else:
        return None
    target = action.get("target")
    if target not in ("tv", "phone"):
        return None
    screen = observation.get(target) or {}
    if not screen.get("on"):
        return None
    word = str(screen.get("word") or "").strip()
    return word or None


class PromptAlignedTurnCalibrator:
    """Offline wiring helper: align ask/point turns to teacher ear updates.

    ``note_teacher_action`` records the word of an ask or waiting-point turn;
    the next ``observe_learner_sound`` call updates the ear for that word and
    clears the pending prompt so one prompt cannot label multiple chunks.
    Callers must pass the learner's response PCM (not room loops or teacher
    audio).  Not called by any live path.
    """

    def __init__(self, ear=None):
        self.ear = ear if ear is not None else PromptAlignedTeacherEar()
        self.pending_word = None

    def note_teacher_action(self, action, observation):
        self.pending_word = prompt_word_for_action(action, observation)
        return self.pending_word

    def observe_learner_sound(self, samples, rate=None):
        word = self.pending_word
        if word is None:
            return None
        self.pending_word = None
        if self.ear.observe_aligned(word, samples, rate):
            return word
        return None

    def stats(self):
        return {"pending_word": self.pending_word,
                "ear": self.ear.stats()}


class QuietListenTrigger:
    """Offline trigger state machine for quiet listen windows.

    Only accepts chunks while ``bot_vocalizing`` is true, above ``min_rms``,
    and recognised over the similarity/margin thresholds.  Two distinct words
    inside ``window_s`` fire one trigger and start ``cooldown_s``.  Not wired
    into any live path; callers must supply the quiet-window action
    separately.
    """

    def __init__(self, ear=None, similarity=0.95, margin=0.01,
                 min_rms=0.01, window_s=3.0, cooldown_s=6.0):
        self.ear = ear if ear is not None else PromptAlignedTeacherEar()
        self.similarity = float(similarity)
        self.margin = float(margin)
        self.min_rms = float(min_rms)
        self.window_s = float(window_s)
        self.cooldown_s = float(cooldown_s)
        self.words = []
        self.last_at = None
        self.cooldown_until = None
        self.triggers = 0

    @staticmethod
    def _rms(samples):
        data = np.asarray(samples)
        if data.size == 0:
            return 0.0
        if data.dtype != np.int16:
            data = (np.clip(data, -1.0, 1.0) * 32767.0).astype("<i2")
        values = data.astype(np.float64) / 32768.0
        return float(np.sqrt(np.mean(values * values)))

    def reset(self):
        self.words = []
        self.last_at = None

    def observe_chunk(self, samples, now, bot_vocalizing, rate=None):
        now = float(now)
        if not bot_vocalizing:
            self.reset()
            return None
        if self.cooldown_until is not None and now < self.cooldown_until:
            return None
        if self.last_at is not None and now - self.last_at > self.window_s:
            self.reset()
        if self._rms(samples) < self.min_rms:
            return None
        result = self.ear.recognize(samples, rate)
        if (result is None
                or float(result.get("similarity", 0.0)) < self.similarity
                or float(result.get("margin", 0.0)) < self.margin):
            return None
        word = str(result.get("word") or "")
        if not word:
            return None
        if not self.words or self.words[-1] != word:
            if word not in self.words:
                self.words.append(word)
        self.last_at = now
        if len(self.words) >= 2:
            fired = list(self.words)
            self.reset()
            self.cooldown_until = now + self.cooldown_s
            self.triggers += 1
            return fired
        return None

    def stats(self):
        return {"buffered": list(self.words),
                "triggers": self.triggers,
                "cooldown_until": self.cooldown_until}
