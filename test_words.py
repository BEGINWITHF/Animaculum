"""
CAP-11, stage one: cutting speech into units, and counting what they arrive
with.

What is being tested is the two mechanisms, not a vocabulary:

    the envelope finds syllable-sized bursts without knowing any words
    the same sound twice is one unit; a different sound is another
    a unit that keeps arriving with one scene ranks above one that does not
    a unit that arrives with everything ranks nowhere

Run:
    python -m pytest test_words.py -v
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.words import Words, units_in, profile, cosine

RATE = 16000


def word(hz, ms=150, rate=RATE):
    t = np.arange(int(rate * ms / 1000)) / float(rate)
    return (np.sin(2 * np.pi * hz * t) * 12000).astype(np.int16)


def silence(ms=120, rate=RATE):
    return np.zeros(int(rate * ms / 1000), dtype=np.int16)


def utterance(*parts):
    return np.concatenate(parts)


def test_the_envelope_finds_the_bursts():
    audio = utterance(word(440), silence(), word(440), silence(), word(440))
    assert len(units_in(audio, RATE)) == 3


def test_silence_has_no_units():
    assert units_in(silence(500), RATE) == []


def test_the_same_sound_is_one_unit_and_a_different_one_is_two():
    words = Words()
    words.observe(word(440), RATE, "cup")
    words.observe(word(440), RATE, "cup")
    assert len(words.templates) == 1

    words.observe(word(1500), RATE, "cup")
    assert len(words.templates) == 2


def test_profiles_of_the_same_word_are_close():
    a = profile(word(440))
    b = profile(word(440))
    assert cosine(a, b) > 0.99


def test_a_word_learns_which_scene_it_belongs_to():
    """
    The infant result: many ambiguous moments, then the pairing that keeps
    co-occurring wins (Yu & Smith 2007).
    """
    words = Words()
    for _ in range(6):
        words.observe(word(440), RATE, "scene-A")
        words.observe(word(1500), RATE, "scene-B")

    first = words.guess("scene-A")
    assert first, "nothing learned"
    assert first[0][1] == 0          # the 440 Hz unit
    assert words.guess("scene-B")[0][1] == 1


def test_a_sound_that_happens_everywhere_explains_nothing():
    words = Words()
    for _ in range(6):
        words.observe(word(440), RATE, "scene-A")
        words.observe(word(440), RATE, "scene-B")

    # the same unit in both scenes: its lift should be about one, not large
    for scene in ("scene-A", "scene-B"):
        ranked = words.guess(scene)
        assert not ranked or ranked[0][0] < 1.5


def test_stats_report_what_it_heard():
    words = Words()
    words.observe(word(440), RATE, "cup")
    stats = words.stats()
    assert stats["units"] == 1
    assert stats["associations"] >= 1
    assert stats["auditions"] == 1
