"""Tests for the embodied articulatory voice loop (core/voice_articulation.py)."""

import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import formants, voice_identity as V
from core import voice_articulation as A
from core.words import Words, profile


def test_p0_body_map_and_identity_are_fixed_across_vowels():
    body = A.ArticulatoryBody("warm", tract_scale=1.0)
    f1, f2 = body.motor_to_formants([0.7, 0.8, 0.2, 0.0])
    # Same body parameters map deterministically to the same acoustic body.
    assert body.motor_to_formants([0.7, 0.8, 0.2, 0.0]) == (f1, f2)
    # Different bodies have different voice identity but keep the same map
    # structure and valid output.
    larger = A.ArticulatoryBody("warm", tract_scale=0.9)
    g1, g2 = larger.motor_to_formants([0.7, 0.8, 0.2, 0.0])
    assert g1 < f1 and g2 < f2
    assert body.render_motor([0.7, 0.8, 0.2, 0.0], ms=80, burst=False).size == 1280


def test_p1_inverse_map_renders_benchmark_vowels_inside_self_hearing():
    body = A.ArticulatoryBody("warm")
    failures = []
    for label, f1, f2 in V.SELF_HEARING_VOWELS:
        plan = body.motor_plan(f1, f2)
        pcm = body.render_plan(plan, ms=250)
        est = formants.estimate(pcm, A.SAMPLE_RATE, count=2)
        assert len(est) >= 2, label
        err = abs(est[0][0] - f1) / f1 + abs(est[1][0] - f2) / f2
        if err >= 0.30:
            failures.append((label, round(err, 3)))
    assert failures == []


def test_p2_forward_model_predicts_heard_formants_and_adapts():
    body = A.ArticulatoryBody("warm")
    forward = A.ForwardModel(body)
    pcm = body.render_motor(body.inverse(700, 1200), ms=250)
    heard = A.heard_formants(pcm)
    plan = body.motor_plan(700, 1200)
    before = forward.predict(plan["motor"])
    assert heard is not None
    forward.observe(plan["motor"], heard[0], heard[1], rate=1.0)
    after = forward.predict(plan["motor"])
    before_err = abs(heard[0] - before[0]) / max(heard[0], 1) + \
        abs(heard[1] - before[1]) / max(heard[1], 1)
    after_err = abs(heard[0] - after[0]) / max(heard[0], 1) + \
        abs(heard[1] - after[1]) / max(heard[1], 1)
    assert after_err <= before_err + 1e-9


def test_p2_self_hearing_and_words_self_gate_match_own_voice():
    body = A.ArticulatoryBody("young")
    loop = A.ArticulatoryVoiceLoop(body)
    plan = loop.speak(300, 2200, ms=250)
    plan = loop.arm_words_self(Words(), plan, now=100.0)
    pcm = plan["pcm"]
    words = Words()
    loop.arm_words_self(words, plan, now=100.0)
    vec = profile(pcm, A.SAMPLE_RATE)
    assert vec is not None
    assert words.is_self(vec, now=101.0) is True
    # A different voice/body should not be mistaken for this target.
    other = A.ArticulatoryBody("warm", tract_scale=1.12)
    other_pcm = other.render_motor(other.inverse(730, 1090), ms=250)
    other_vec = profile(other_pcm, A.SAMPLE_RATE)
    assert other_vec is not None
    assert words.is_self(other_vec, now=101.0) is False


def test_p2_auditory_feedback_adapts_a_perturbed_motor_bias():
    body = A.ArticulatoryBody("warm", inverse_bias=[0.05, -0.05, 0.0])
    loop = A.ArticulatoryVoiceLoop(body, motor_rate=0.7)
    first = loop.speak(300, 2200, ms=250)
    assert first["heard_error"] is not None
    assert first["heard_error"] > 0.12
    for _ in range(3):
        last = loop.speak(300, 2200, ms=250)
    assert last["heard_error"] < first["heard_error"]
    assert last["heard_error"] < 0.30


def test_p3_body_state_modulates_phonation_not_identity():
    body = A.ArticulatoryBody("warm")
    motor = body.inverse(500, 1500)
    calm = body.render_motor(motor, ms=250,
                             body_state={"arousal": 0.2, "fatigue": 0.1})
    excited = body.render_motor(motor, ms=250,
                                body_state={"arousal": 0.9, "fatigue": 0.0})
    tired = body.render_motor(motor, ms=250,
                              body_state={"arousal": 0.4, "fatigue": 0.9})
    assert not np.array_equal(calm, excited)
    assert not np.array_equal(calm, tired)
    # Identity-bearing formants stay in the same vowel region; modulated
    # voice still self-hears as the same target.
    for pcm in (calm, excited, tired):
        heard = A.heard_formants(pcm)
        assert heard is not None
        err = abs(heard[0] - 500) / 500 + abs(heard[1] - 1500) / 1500
        assert err < 0.45


def test_p4_coarticulation_and_calls_use_the_same_body():
    body = A.ArticulatoryBody("clear")
    a = body.inverse(700, 1200)
    b = body.inverse(300, 2200)
    plain = body.render_motor(b, ms=200)
    glide = body.render_motor(b, ms=200, from_motor=a, transition_ms=60)
    assert plain.size == glide.size
    assert not np.array_equal(plain, glide)
    call = body.render_call([(500, 90), (0, 40), (600, 90)])
    assert call.size > 0
    assert np.isfinite(call).all()


def test_p5_deterministic_bounded_pcm_and_no_text_memory():
    body = A.ArticulatoryBody("bright")
    a = body.render_motor(body.inverse(600, 1500), ms=120, seed=7)
    b = body.render_motor(body.inverse(600, 1500), ms=120, seed=7)
    assert np.array_equal(a, b)
    assert np.isfinite(a).all()
    assert float(np.max(np.abs(a))) <= 1.0
    # Motor plan is numeric only; it carries no words or external labels.
    plan = body.motor_plan(600, 1500)
    assert all(isinstance(v, (int, float)) for v in plan["motor"])
    assert "word" not in str(plan).lower()
    start = time.time()
    body.render_plan(plan, ms=200)
    assert time.time() - start < 2.0


def test_p4_existing_voice_commands_render_through_the_body():
    body = A.ArticulatoryBody("young")
    # Use one canonical voice command (say + tone gap), as Habitat receives it.
    command = {
        "cmd": "say", "call": "name", "ms": 250,
        "f1": 700.0, "f2": 1200.0, "onset": "stop",
    }
    pcm = body.render_command(command)
    assert pcm.size == int(A.SAMPLE_RATE * 0.25) + int(A.SAMPLE_RATE * 0.02)
    assert np.isfinite(pcm).all()
    # Non-verbal call commands use the same body identity.
    tone = {"cmd": "tone", "call": "startle",
            "notes": [[700, 90], [0, 40], [780, 90]]}
    call_pcm = body.render_command(tone)
    assert call_pcm.size > 0 and np.isfinite(call_pcm).all()
    # A sequence with coarticulation stays finite and non-empty.
    seq = body.render_sequence([(700, 1200, 150), (300, 2200, 150),
                                (270, 2290, 150)], burst=False, gap_ms=0.0)
    assert seq.size == int(A.SAMPLE_RATE * 0.45)
    assert np.isfinite(seq).all()


def test_p1_default_identity_is_robust_across_broader_vowel_grid():
    """Before handing to the bot: test the default body over a grid, not
    only the nine benchmark vowels."""
    body = A.ArticulatoryBody()
    failures = []
    count = 0
    for f1 in (270, 350, 450, 550, 650, 730):
        for f2 in (870, 1090, 1300, 1500, 1840, 2200, 2290):
            count += 1
            pcm = body.render_motor(body.inverse(f1, f2), ms=220,
                                    burst=False)
            est = formants.estimate(pcm, A.SAMPLE_RATE, count=2)
            err = (9.0 if len(est) < 2 else
                   abs(est[0][0] - f1) / f1 + abs(est[1][0] - f2) / f2)
            if err >= 0.30:
                failures.append((f1, f2, round(err, 3)))
    assert count == 42
    assert failures == []


def test_p4_utterance_has_unvoiced_consonant_and_voiced_segments():
    body = A.ArticulatoryBody("young")
    segments = [
        {"kind": "closure", "ms": 25},
        {"kind": "burst", "ms": 15, "f1": 700, "f2": 1200,
         "amplitude": 0.3},
        {"kind": "aspirate", "ms": 25, "f1": 700, "f2": 1200,
         "amplitude": 0.15},
        {"kind": "vowel", "f1": 700, "f2": 1200, "ms": 140},
        {"kind": "fricative", "ms": 45, "low": 3000, "high": 6500,
         "amplitude": 0.2},
        {"kind": "vowel", "f1": 300, "f2": 2200, "ms": 140},
    ]
    pcm = body.render_utterance(segments)
    expected = int(A.SAMPLE_RATE * (25 + 15 + 25 + 140 + 45 + 140) / 1000)
    assert abs(pcm.size - expected) <= 2
    assert np.isfinite(pcm).all() and float(np.max(np.abs(pcm))) <= 1.0
    # closure is genuinely silent; fricative is unvoiced noise; deterministic.
    closure = int(A.SAMPLE_RATE * 0.025)
    assert float(np.max(np.abs(pcm[:closure]))) == 0.0
    fric_start = int(A.SAMPLE_RATE * (25 + 15 + 25 + 140) / 1000)
    fric_end = fric_start + int(A.SAMPLE_RATE * 0.045)
    fric = pcm[fric_start:fric_end].astype(np.float64)
    assert float(np.sqrt(np.mean(fric * fric))) > 0.005
    # high-frequency share in fricative exceeds the vowel's
    def hf_share(x):
        sp = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
        fr = np.fft.rfftfreq(len(x), 1.0 / A.SAMPLE_RATE)
        return float(sp[fr >= 2500].sum() / (sp.sum() + 1e-12))
    assert hf_share(fric) > 0.5
    assert np.array_equal(pcm, body.render_utterance(segments))
