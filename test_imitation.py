"""
Tests for the imitation loop (core/imitation.py + the motor half of Words).

The mechanism under test is deliberately small:

    external target -> motor command -> self-hearing -> offset correction

No text, no phoneme alphabet, no pretrained voice.
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import formants                       # noqa: E402
from core.habitat import _vowel, SAMPLE_RATE    # noqa: E402
from core.imitation import ImitationLoop        # noqa: E402
from core.words import Words                    # noqa: E402


def _unit_with(words, f1=700, f2=1200):
    samples = (_vowel(f1, f2, 250) * 32767).astype(np.int16)
    heard = words.observe(samples, SAMPLE_RATE, "tv")
    assert heard
    return heard[0]


def _vector_at(template, f1, f2):
    vector = list(template)
    vector[8] = formants.erb_fraction(f1)
    vector[9] = formants.erb_fraction(f2)
    return np.array(vector, dtype=np.float64)


def test_the_mouth_adds_its_motor_offset_to_the_target():
    words = Words()
    unit = _unit_with(words)
    before = words.render(unit)

    words.motor[unit] = [100.0, -200.0]
    after = words.render(unit)

    assert after["f1"] == round(before["f1"] + 100.0)
    assert after["f2"] == round(before["f2"] - 200.0)


def test_a_self_hearing_moves_the_offset_toward_the_external_target():
    words = Words()
    unit = _unit_with(words)
    target_f1, target_f2 = words.target_formants(unit)
    heard_f1, heard_f2 = target_f1 - 100.0, target_f2 - 200.0
    words.expect_imitation(unit, target_f1, target_f2)
    words.expect_self(heard_f1, heard_f2)

    words._self_heard(_vector_at(words.templates[unit], heard_f1, heard_f2),
                      100.0)

    assert words.imitation_attempts == 1
    assert words.last_imitation["error"] > 0
    assert words.motor[unit][0] > 0
    assert words.motor[unit][1] > 0
    assert words.imitation_target(100.0) is None


def test_an_attempt_within_tolerance_counts_as_success():
    words = Words()
    unit = _unit_with(words)
    target_f1, target_f2 = words.target_formants(unit)
    words.expect_imitation(unit, target_f1, target_f2)
    words.expect_self(target_f1, target_f2)

    words._self_heard(_vector_at(words.templates[unit], target_f1, target_f2),
                      100.0)

    assert words.imitation_successes == 1
    assert words.motor.get(unit, [0.0, 0.0]) == [0.0, 0.0]


def test_the_loop_starts_one_attempt_and_respects_its_limit():
    from core.voice import Voice

    words = Words()
    unit = _unit_with(words)
    loop = ImitationLoop(max_attempts=1, gap_s=0.0)
    voice = Voice()

    calls = loop.consider(words, voice, [unit], now=100.0)

    assert calls
    assert calls[0]["cmd"] == "say"
    assert loop.started == 1
    assert loop.attempts[unit] == 1
    # A target is in flight, so no second attempt in the same cycle.
    assert loop.consider(words, voice, [unit], now=100.0) == []
    # The one allowed attempt is used up.
    assert loop.consider(words, voice, [unit], now=200.0) == []


def test_the_loop_marks_a_close_attempt_and_stops_practising():
    from core.voice import Voice

    words = Words()
    unit = _unit_with(words)
    target_f1, target_f2 = words.target_formants(unit)
    loop = ImitationLoop(max_attempts=3, gap_s=0.0)
    loop.consider(words, Voice(), [unit], now=100.0)
    words.expect_self(target_f1, target_f2)
    words._self_heard(_vector_at(words.templates[unit], target_f1, target_f2),
                      100.0)

    assert loop.consider(words, Voice(), [unit], now=200.0) == []
    assert loop.succeeded == 1
    assert unit in loop.done
