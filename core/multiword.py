"""Experimental M1b helper: one-chunk passive multi-word teacher sequence.

Default-off prototype.  The earlier multi-word deployment failed partly
because teacher sequences spanned 0.5 s chunks and were hard to align with
the pending unit sequence.  This helper only builds a short contiguous
sequence that fits one 0.5 s microphone chunk and is gated behind the
default-off ``MULTIWORD_CONFIRM`` env switch; it does not modify live
answering, expectations, or word memory.
"""
from __future__ import annotations

import os

import numpy as np

from core.habitat import _vowel

MULTIWORD_CONFIRM_ENV = "MULTIWORD_CONFIRM"
SINGLE_CHUNK_MAX_S = 0.5
DEFAULT_MS_EACH = 180.0
DEFAULT_GAP_MS = 60.0
# A compact sequence's syllables are shorter than SELF_TAIL_MAX_S, so they
# can look like a residual own-voice tail if the teacher repeats while the
# learner's recent-self window is still alive.  Wait past that window
# (core.words.SELF_TAIL_WINDOW_S = 2.5 s) before placing the repeat.
REPEAT_SELF_GUARD_S = 2.6


def m1b_enabled(env=None):
    """Return True only when the explicit default-off M1b switch is set."""
    source = os.environ if env is None else env
    value = str(source.get(MULTIWORD_CONFIRM_ENV, "") or "").strip().lower()
    return value in ("1", "true", "yes", "on")


def single_chunk_sequence_pcm(pairs, ms_each=DEFAULT_MS_EACH,
                              gap_ms=DEFAULT_GAP_MS, rate=16000):
    """Build a short source-filter sequence that fits one 0.5 s chunk.

    ``pairs`` is a sequence of ``(f1, f2)`` numeric targets (no labels).
    Raises ValueError when the sequence cannot fit the single-chunk limit.
    """
    items = [(float(f1), float(f2)) for f1, f2 in (pairs or [])]
    if not items:
        return np.zeros(0, dtype="<i2")
    total_ms = (len(items) * float(ms_each)
                + max(0, len(items) - 1) * float(gap_ms))
    if total_ms > SINGLE_CHUNK_MAX_S * 1000.0:
        raise ValueError(
            "multiword sequence %.1f ms exceeds one %.2f s chunk"
            % (total_ms, SINGLE_CHUNK_MAX_S))
    gap = np.zeros(max(0, int(round(float(rate) * float(gap_ms) / 1000.0))),
                   dtype=np.int16)
    pieces = []
    for index, (f1, f2) in enumerate(items):
        if index:
            pieces.append(gap)
        vowel = _vowel(f1, f2, float(ms_each), rate=rate)
        pieces.append((np.clip(vowel, -1.0, 1.0) * 32767.0).astype("<i2"))
    out = np.concatenate(pieces)
    limit = int(round(float(rate) * SINGLE_CHUNK_MAX_S))
    return out[:limit].astype("<i2")


def teacher_sequence_if_enabled(pairs, enabled=None, ms_each=DEFAULT_MS_EACH,
                                gap_ms=DEFAULT_GAP_MS, rate=16000):
    """Return sequence PCM only when M1b is explicitly enabled, else None."""
    flag = m1b_enabled() if enabled is None else bool(enabled)
    if not flag:
        return None
    return single_chunk_sequence_pcm(
        pairs, ms_each=ms_each, gap_ms=gap_ms, rate=rate)


def quiet_listen_action(seconds=0.5, enabled=None):
    """Build a default-off teacher action that briefly mutes room loops.

    Used by the offline quiet-listening-window design: the room keeps its
    screens on but suppresses their audio until ``time + seconds`` so a
    teacher-side ear can listen to learner PCM without loop interference.
    Returns None while the switch is off; never called by live paths.
    """
    flag = m1b_enabled() if enabled is None else bool(enabled)
    if not flag:
        return None
    duration = max(0.5, float(seconds))
    return {"action": "quiet_listen", "seconds": duration,
            "why": "listening quietly to the learner"}


def component_repeat_action(items, enabled=None):
    """Build a default-off component-wise teacher repeat action.

    Each item is one teacher word; the room says each word in its own 0.5 s
    ear window so a live two-syllable word form is matched by its component
    single-syllable repetition instead of squeezing four syllables into one
    chunk.  Returns None while the switch is off.
    """
    flag = m1b_enabled() if enabled is None else bool(enabled)
    if not flag:
        return None
    clean = []
    for item in items or []:
        if not isinstance(item, dict):
            raise ValueError("component item must be a dict")
        text = str(item.get("text") or "").strip()
        if not text:
            raise ValueError("component item needs a teacher text")
        clean.append({"target": str(item.get("target") or "tv"),
                      "text": text})
    if not (2 <= len(clean) <= 3):
        raise ValueError("component repeat needs two or three components")
    return {
        "action": "repeat_components",
        "items": clean,
        "why": "repeating each word in turn",
    }


def compact_repeat_action(items, enabled=None, ms_each=DEFAULT_MS_EACH,
                          gap_ms=DEFAULT_GAP_MS):
    """Build a default-off teacher action that repeats a short phrase.

    ``items`` is a sequence of ``{"target": "tv", "text": "ball"}`` dicts
    describing the teacher's own words in order.  Returns None while the
    switch is off; with the switch on it validates that the whole sequence
    fits one 0.5 s microphone chunk and returns a ``repeat_sequence`` action
    for the room to place as one acoustic event.  No learner-facing text is
    introduced: the room still speaks PCM and the learner hears only sound.
    """
    flag = m1b_enabled() if enabled is None else bool(enabled)
    if not flag:
        return None
    clean = []
    for item in items or []:
        if not isinstance(item, dict):
            raise ValueError("sequence item must be a dict")
        text = str(item.get("text") or "").strip()
        if not text:
            raise ValueError("sequence item needs a teacher text")
        clean.append({"target": str(item.get("target") or "tv"),
                      "text": text})
    if len(clean) < 2:
        raise ValueError("a multi-word sequence needs at least two items")
    total_ms = (len(clean) * float(ms_each)
                + (len(clean) - 1) * float(gap_ms))
    if total_ms > SINGLE_CHUNK_MAX_S * 1000.0:
        raise ValueError(
            "multiword sequence %.1f ms exceeds one %.2f s chunk"
            % (total_ms, SINGLE_CHUNK_MAX_S))
    return {
        "action": "repeat_sequence",
        "items": clean,
        "ms_each": float(ms_each),
        "gap_ms": float(gap_ms),
        "why": "repeating the learner's phrase",
    }
