"""
Five emotions from the ear's own numbers - OPEN-24.

The directions are sourced (Juslin & Laukka 2003 via Del Valle 2026;
Kamiloğlu et al. 2020; Li et al. 2026; Færøvik & Specht 2026); the arithmetic
is ours, so these tests pin the arithmetic.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import emotion


def descriptor(pitch=0.5, energy=0.5, speed=0.5, harmonicity=0.5,
               bright=0.5, spread=0.5):
    """A descriptor with only the cues these tests care about set."""
    out = [0.0] * 11
    out[0] = bright
    out[1] = spread
    out[2] = energy
    out[7] = speed
    out[8] = harmonicity
    out[9] = pitch
    out[10] = 1.0 if harmonicity > 0.5 else 0.0
    return out


def test_high_loud_fast_and_major_is_joy():
    result = emotion.assess(
        descriptor(pitch=0.8, energy=0.8, speed=0.8, harmonicity=0.9),
        valence=0.8, arousal=0.8, tonality=(1.0, 1.0, 0))

    assert result["label"] == "joy"


def test_high_loud_fast_and_rough_is_anger():
    result = emotion.assess(
        descriptor(pitch=0.8, energy=0.8, speed=0.8, harmonicity=0.2),
        valence=0.05, arousal=0.8, tonality=(1.0, 1.0, 0))

    assert result["label"] == "anger"


def test_high_rough_bright_and_aroused_is_fear():
    result = emotion.assess(
        descriptor(pitch=0.8, energy=0.5, speed=0.5, harmonicity=0.2,
                   bright=0.9),
        valence=0.1, arousal=0.9, tonality=(0.0, 0.6, 9))

    assert result["label"] == "fear"


def test_low_quiet_slow_and_minor_is_sadness():
    result = emotion.assess(
        descriptor(pitch=0.1, energy=0.1, speed=0.1, harmonicity=0.8),
        valence=0.1, arousal=0.1, tonality=(0.0, 1.0, 9))

    assert result["label"] == "sadness"


def test_low_quiet_slow_and_major_is_tenderness():
    result = emotion.assess(
        descriptor(pitch=0.1, energy=0.1, speed=0.1, harmonicity=0.9),
        valence=0.9, arousal=0.1, tonality=(1.0, 1.0, 0))

    assert result["label"] == "tenderness"


def test_nothing_distinctive_is_neutral():
    """Every cue mid-range: no label clears the floor."""
    result = emotion.assess(
        descriptor(), valence=0.5, arousal=0.5, tonality=(0.5, 0.0, None))

    assert result["label"] == "neutral"
    assert result["score"] < emotion.LABEL_FLOOR


def test_confidence_is_the_lead_over_the_runner_up_not_the_winner_score():
    """
    Measured on four minutes of film (2026-10-31): the winner scores about
    0.60 and leads by 0.05, so a "confidence" equal to the score would claim
    0.60 on a near-tie.  The lead is the honest number.
    """
    result = emotion.assess(
        descriptor(pitch=0.8, energy=0.8, speed=0.8, harmonicity=0.9),
        valence=0.8, arousal=0.8, tonality=(1.0, 1.0, 0))

    scores = sorted(result["scores"].values(), reverse=True)
    assert result["confidence"] == round(scores[0] - scores[1], 3)
    assert result["confidence"] < result["score"]


def test_a_close_call_has_a_near_zero_confidence():
    # Everything mid: the top two are within a hair of each other, and the
    # read-out must say so rather than dress the winner up as a decision.
    result = emotion.assess(
        descriptor(pitch=0.5, energy=0.5, speed=0.5, harmonicity=0.5),
        valence=0.5, arousal=0.5, tonality=(0.5, 0.0, None))

    assert result["confidence"] <= 0.05


def test_low_loud_consonant_wide_with_few_onsets_is_surprise():
    """
    Li et al. 2026: surprise = longer duration, lower F0 mean, higher HNR
    and RMS, wider spectral spread.  Duration is proxied by few onsets and
    spread by flatness (an act is one second, so neither is measured
    directly).
    """
    result = emotion.assess(
        descriptor(pitch=0.15, energy=0.8, speed=0.1, harmonicity=0.9,
                   bright=0.3, spread=0.9),
        valence=0.5, arousal=0.6, tonality=None)

    assert result["label"] == "surprise"


def test_scores_are_kept_and_bounded():
    result = emotion.assess(
        descriptor(pitch=0.8, energy=0.8, speed=0.8, harmonicity=0.9),
        valence=0.8, arousal=0.8, tonality=(1.0, 1.0, 0))

    assert set(result["scores"]) == set(emotion.EMOTIONS)
    for value in result["scores"].values():
        assert 0.0 <= value <= 1.0
