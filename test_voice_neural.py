"""Pure tests for the optional neural-formant renderer adapter."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import voice_neural as N


def test_utterance_to_features_is_numeric_smooth_and_has_pauses():
    segments = [
        {"kind": "closure", "ms": 60},
        {"kind": "burst", "ms": 16, "f1": 700, "f2": 1200},
        {"kind": "aspirate", "ms": 28, "f1": 700, "f2": 1200},
        {"kind": "vowel", "f1": 700, "f2": 1200, "ms": 150},
        {"kind": "fricative", "ms": 50, "low": 2500, "high": 6500},
    ]
    frames = N.utterance_to_feature_frames(segments)
    assert frames.ndim == 2 and frames.shape[1] == 8
    assert frames.shape[0] >= 10
    assert np.isfinite(frames).all()
    assert (frames[:, 7] == 1).any() and (frames[:, 7] == 0).any()
    # The F0 contour is one smooth phrase curve, not a per-syllable zigzag.
    voiced = frames[:, 7] == 1
    assert np.max(np.abs(np.diff(frames[:, 0]))) < 1.5
    assert 190.0 <= float(frames[voiced, 1].max()) <= 720.0
    # Continuous voiced carrier through burst/aspirate: no deep energy drop
    # that creates 4-5 Hz tremolo.
    after_pause = frames[frames[:, 7] == 1]
    assert float(after_pause[:, 6].min()) > 0.0


def test_consonant_noise_events_are_deterministic_and_band_limited():
    segments = [
        {"kind": "burst", "ms": 12, "f1": 700, "f2": 1200},
        {"kind": "aspirate", "ms": 30, "f1": 300, "f2": 2200},
        {"kind": "fricative", "ms": 50, "low": 3000, "high": 6500},
    ]
    events = N.consonant_noise_events(segments)
    assert [event["kind"] for event in events] == [
        "burst", "aspirate", "fricative"]
    assert events[0]["start_ms"] == 0.0
    assert abs(events[1]["start_ms"] - 12.0) < 1e-6
    assert abs(events[2]["start_ms"] - 42.0) < 1e-6
    ev = events[0]
    noise = N.synthesize_consonant_noise(
        ms=ev["ms"], low_hz=ev["low_hz"], high_hz=ev["high_hz"],
        amplitude=ev["amplitude"], seed=ev["seed"], decay=ev["decay"],
        attack_ms=ev["attack_ms"])
    again = N.synthesize_consonant_noise(
        ms=ev["ms"], low_hz=ev["low_hz"], high_hz=ev["high_hz"],
        amplitude=ev["amplitude"], seed=ev["seed"], decay=ev["decay"],
        attack_ms=ev["attack_ms"])
    assert noise.size == int(round(44100 * 0.012))
    assert np.array_equal(noise, again)
    assert np.isfinite(noise).all()
    assert float(np.max(np.abs(noise))) <= ev["amplitude"] + 1e-6
    spectrum = np.abs(np.fft.rfft(noise * np.hanning(noise.size))) ** 2
    freqs = np.fft.rfftfreq(noise.size, 1.0 / 44100)
    assert float(spectrum[freqs >= 2000.0].sum()
                 / (spectrum.sum() + 1e-12)) > 0.5


def test_hifiglot_backend_if_available():
    repo = os.environ.get("HIFIGLOT_REPO", "/tmp/opencode/HiFi-Glot")
    ckpt = os.environ.get("HIFIGLOT_CHECKPOINT",
                          "/tmp/opencode/hifiglot_model/model.safetensors")
    if not (os.path.isdir(repo) and os.path.exists(ckpt)):
        import pytest
        pytest.skip("HiFi-Glot optional backend not present")
    try:
        voice = N.HiFiGlotVoice(repo, ckpt)
    except Exception as exc:                  # noqa: BLE001
        import pytest
        pytest.skip("HiFi-Glot deps unavailable: %s" % exc)
    frames = N.utterance_to_feature_frames([
        {"kind": "vowel", "f1": 700, "f2": 1200, "ms": 80}])
    pcm = voice.render_features(frames)
    assert pcm.size > 0 and np.isfinite(pcm).all()
    assert float(np.max(np.abs(pcm))) <= 0.81
    # The calibrated neural ear reads the same body's benchmark vowels back
    # inside the self-hearing tolerance (max ~0.14 in current model).
    from core import voice_identity as V
    for _label, f1, f2 in V.SELF_HEARING_VOWELS:
        vowel = voice.render_vowel(f1, f2, ms=260.0)
        est = N.neural_formants(vowel, N.ARTIC_SR)
        assert len(est) >= 2
        err = (abs(est[0][0] - f1) / f1
               + abs(est[1][0] - f2) / f2)
        assert err < 0.30, (_label, est, err)
    plan = [
        {"kind": "burst", "ms": 12, "f1": 700, "f2": 1200},
        {"kind": "aspirate", "ms": 30, "f1": 700, "f2": 1200},
        {"kind": "vowel", "f1": 700, "f2": 1200, "ms": 180},
        {"kind": "burst", "ms": 12, "f1": 300, "f2": 2200},
        {"kind": "aspirate", "ms": 30, "f1": 300, "f2": 2200},
        {"kind": "vowel", "f1": 300, "f2": 2200, "ms": 180},
    ]
    rendered = voice.render_utterance(plan)
    assert rendered.size > 0 and np.isfinite(rendered).all()
    assert float(np.max(np.abs(rendered))) <= 0.81
    # Continuous active envelope (no chopped gaps).
    hop = int(44100 * 0.01)
    rms = np.array([np.sqrt(np.mean(rendered[i:i + hop] ** 2))
                    for i in range(0, rendered.size - hop, hop)])
    assert float(np.mean(rms[10:-10] > 0.002)) > 0.95


def test_smooth_feature_frames_keeps_shape_and_voicing():
    frames = N.utterance_to_feature_frames([
        {"kind": "vowel", "f1": 700, "f2": 1200, "ms": 60},
        {"kind": "aspirate", "ms": 20, "f1": 700, "f2": 1200},
        {"kind": "vowel", "f1": 300, "f2": 2200, "ms": 60},
    ])
    smoothed = N.smooth_feature_frames(frames, width=5)
    assert smoothed.shape == frames.shape
    assert np.isfinite(smoothed).all()
    assert np.array_equal(smoothed[:, 7], frames[:, 7])
    assert not np.array_equal(smoothed, frames)


def test_neural_formants_handles_missing_or_short_audio_deterministically():
    assert N.neural_formants(None) == []
    assert N.neural_formants(np.zeros(10, dtype=np.float32)) == []
    # Deterministic list contract on a longer synthetic buffer.
    rate = 44100
    t = np.arange(rate // 4) / float(rate)
    tone = (0.5 * np.sin(2 * np.pi * 180.0 * t)
            + 0.3 * np.sin(2 * np.pi * 720.0 * t)
            + 0.2 * np.sin(2 * np.pi * 1440.0 * t)).astype(np.float32)
    first = N.neural_formants(tone, rate)
    second = N.neural_formants(tone, rate)
    assert first == second
    for hz, bandwidth in first:
        assert 90.0 <= hz <= 3600.0
        assert 0.0 <= bandwidth < 1000.0


def test_burg_lpc_finds_a_known_pure_tone_pole():
    rate = 8000.0
    t = np.arange(1600) / rate
    tone = np.sin(2.0 * np.pi * 1000.0 * t)
    coefficients = N._burg_lpc(tone, 8)
    assert coefficients is not None
    frequencies = []
    for root in np.roots(coefficients):
        if np.imag(root) <= 0:
            continue
        hz = abs(np.angle(root)) * rate / (2.0 * np.pi)
        bandwidth = -np.log(max(abs(root), 1e-9)) * rate / np.pi
        if bandwidth < 200.0:
            frequencies.append(hz)
    assert any(950.0 <= hz <= 1050.0 for hz in frequencies)
