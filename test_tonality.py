"""
Mode and key from audio - OPEN-24, with Krumhansl & Kessler 1982.

The profiles are measured listener judgements, so the test is not "does the
correlation code run" but "does a C major triad come back as C major".
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import tonality

RATE = 16000


def chord(freqs, seconds=1.0, rate=RATE):
    t = np.arange(int(rate * seconds)) / float(rate)
    out = np.zeros(len(t))
    for hz in freqs:
        out += np.sin(2.0 * np.pi * hz * t)
    return (out / np.abs(out).max() * 12000).astype("<i2")


C4, E4, G4 = 261.63, 329.63, 392.00
A3, C5, E5 = 220.00, 523.25, 659.26


def test_a_major_triad_is_major_on_its_tonic():
    mode, confidence, tonic = tonality.analyse(
        tonality.chroma(chord((C4, E4, G4)), RATE))

    assert mode == 1.0
    assert tonality.name(tonic) == "C"
    assert confidence > 0.5


def test_a_minor_triad_is_minor_on_its_tonic():
    mode, confidence, tonic = tonality.analyse(
        tonality.chroma(chord((A3, C5, E5)), RATE))

    assert mode == 0.0
    assert tonality.name(tonic) == "A"
    assert confidence > 0.5


def test_one_tone_has_no_key():
    """A single pitch fits every key equally, and the confidence says so."""
    mode, confidence, tonic = tonality.analyse(
        tonality.chroma(chord((C4,)), RATE))

    assert confidence == pytest.approx(0.0, abs=1e-6)
    assert mode == 0.5
    assert tonic is None


def test_silence_is_not_a_key_either():
    mode, confidence, tonic = tonality.analyse(
        tonality.chroma(np.zeros(16000, dtype="<i2"), RATE))

    assert (mode, confidence, tonic) == (0.5, 0.0, None)
