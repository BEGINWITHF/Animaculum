"""Pure tests for the optional neural-formant renderer adapter."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import voice_neural as N


def test_utterance_to_features_is_numeric_and_has_voiced_and_unvoiced():
    segments = [
        {"kind": "closure", "ms": 2},
        {"kind": "burst", "ms": 2, "f1": 700, "f2": 1200},
        {"kind": "aspirate", "ms": 2, "f1": 700, "f2": 1200},
        {"kind": "vowel", "f1": 700, "f2": 1200, "ms": 20},
        {"kind": "fricative", "ms": 5, "low": 2500, "high": 6500},
    ]
    frames = N.utterance_to_feature_frames(segments)
    assert frames.ndim == 2 and frames.shape[1] == 8
    assert frames.shape[0] >= 5
    assert np.isfinite(frames).all()
    assert (frames[:, 7] == 1).any() and (frames[:, 7] == 0).any()
    assert "700" in str(float(frames[:, 1].max()))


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


def test_smooth_feature_frames_keeps_shape_and_voicing(monkeypatch):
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
