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


class _StubVoice:
    """Deterministic pure-numpy stand-in for HiFiGlotVoice (closed-loop test)."""

    def __init__(self, offset=(60.0, 120.0)):
        self.offset = offset
        self.calls = []

    def render_vowel(self, f1, f2, ms=260.0, identity="young"):
        self.calls.append((float(f1), float(f2)))
        return np.array([float(f1) + self.offset[0],
                         float(f2) + self.offset[1]], dtype=np.float32)


def _stub_ear(samples, rate=44100):
    return [(float(samples[0]), 50.0), (float(samples[1]), 50.0)]


def test_neural_forward_model_tracks_observed_bias():
    model = N.NeuralForwardModel(rate=0.5)
    assert model.predict(700.0, 1200.0) == (700.0, 1200.0)
    for _ in range(8):
        model.observe(700.0, 1200.0, 760.0, 1260.0)
    p1, p2 = model.predict(700.0, 1200.0)
    assert abs(p1 - 760.0) < 5.0
    assert abs(p2 - 1260.0) < 5.0


def test_neural_voice_loop_adapts_to_a_deterministic_body():
    voice = _StubVoice(offset=(60.0, 120.0))
    loop = N.NeuralVoiceLoop(voice, ear=_stub_ear)
    first = loop.speak(700.0, 1200.0)
    assert first["heard_error"] > 0.05
    for _ in range(10):
        last = loop.speak(700.0, 1200.0)
    assert last["heard_error"] < 0.01
    assert last["heard_error"] < first["heard_error"]
    assert last["forward_error"] < 0.01
    # Corrective control stays bounded inside the physical vowel range.
    assert 100.0 <= last["control_f1"] <= 1200.0
    assert 200.0 <= last["control_f2"] <= 3600.0


def test_neural_loop_clamps_out_of_range_targets_and_bias():
    voice = _StubVoice(offset=(0.0, 0.0))
    loop = N.NeuralVoiceLoop(voice, ear=_stub_ear)
    plan = loop.plan(5000.0, 50.0)
    assert plan["target_f1"] == N.NEURAL_F1_RANGE[1]
    assert plan["target_f2"] == N.NEURAL_F2_RANGE[0]
    for _ in range(20):
        loop.inverse_bias = [9999.0, -9999.0]
        plan = loop.plan(700.0, 1200.0)
        assert 100.0 <= plan["control_f1"] <= 1200.0
        assert 200.0 <= plan["control_f2"] <= 3600.0


def test_hifiglot_closed_loop_adaptation_if_available():
    """Optional: the real neural body converges under forward-model control."""
    try:
        from core import voice_identity as V
        voice = N.HiFiGlotVoice()
    except Exception:                         # noqa: BLE001 - optional backend
        return
    for label, f1, f2 in V.SELF_HEARING_VOWELS[:3]:
        loop = N.NeuralVoiceLoop(voice)
        first = loop.speak(f1, f2, ms=260.0)
        last = first
        for _ in range(5):
            last = loop.speak(f1, f2, ms=260.0)
        assert first.get("heard_error") is not None, label
        assert last["heard_error"] < 0.30, (label, last["heard_error"])
        assert last["heard_error"] < first["heard_error"], (label, last)


class _CliffVoice:
    """Stub with a root-flip cliff like the real neural body near close vowels."""

    def __init__(self):
        self.calls = []

    def render_vowel(self, f1, f2, ms=260.0, identity="young"):
        self.calls.append((float(f1), float(f2)))
        if float(f2) < 1180.0:
            return np.array([float(f1) + 700.0, 2600.0],
                            dtype=np.float32)
        return np.array([float(f1) + 50.0, float(f2) + 100.0],
                        dtype=np.float32)


def test_neural_voice_loop_trust_region_rolls_back_from_a_cliff():
    voice = _CliffVoice()
    loop = N.NeuralVoiceLoop(voice, ear=_stub_ear)
    first = loop.speak(700.0, 1200.0)
    for _ in range(14):
        last = loop.speak(700.0, 1200.0)
    assert last["heard_error"] < first["heard_error"]
    assert last["heard_error"] < 0.25
    assert loop.search_state[(700.0, 1200.0)]["scale"] < 1.0
    # Once the trust region is exhausted the loop holds its best control
    # instead of alternating across the cliff on later turns.
    held = loop.speak(700.0, 1200.0)
    assert abs(held["heard_error"] - last["heard_error"]) < 1e-9


def test_inference_stubs_are_temporary_and_well_formed():
    import types
    sentinel = types.ModuleType("parselmouth")
    sys.modules["parselmouth"] = sentinel
    try:
        with N._inference_stubs():
            stub = sys.modules["parselmouth"]
            assert stub is not sentinel
            assert stub.__spec__ is not None
            assert sys.modules["matplotlib"].use("Agg") is None
            assert sys.modules["nnAudio"].features is not None
            assert sys.modules["matplotlib.pylab"] is not None
        assert sys.modules["parselmouth"] is sentinel
        assert "diffsptk" not in sys.modules
        assert "matplotlib" not in sys.modules
        assert "nnAudio" not in sys.modules
    finally:
        sys.modules.pop("parselmouth", None)


def test_hifiglot_lightweight_mode_if_available():
    """Optional: a fresh process imports HiFi-Glot with unused-stub fallbacks."""
    try:
        import torch  # noqa: F401
        import safetensors  # noqa: F401
    except Exception:                         # noqa: BLE001 - optional backend
        return
    import subprocess
    root = os.path.dirname(os.path.abspath(__file__))
    code = (
        "import sys; sys.path.insert(0, %r);"
        "from core import voice_neural as N;"
        "v=N.HiFiGlotVoice(lightweight=True);"
        "pcm=v.render_vowel(700,1200,260.0);"
        "e=N.neural_formants(pcm);"
        "assert v.lightweight is True;"
        "assert len(pcm) > 0 and len(e) >= 2;"
        "print(len(pcm), round(e[0][0], 1), round(e[1][0], 1))"
    ) % root
    result = subprocess.run([sys.executable, "-c", code],
                            capture_output=True, text=True, timeout=180)
    assert result.returncode == 0, result.stderr[-500:]
    parts = result.stdout.strip().split()
    assert int(parts[0]) == 11264
    assert abs(float(parts[1]) - 733.3) < 10.0
    assert abs(float(parts[2]) - 1180.4) < 10.0


def test_lightweight_flag_and_env_parsing():
    previous = os.environ.pop("HIFIGLOT_LIGHTWEIGHT", None)
    try:
        assert N._lightweight_requested(None) is False
        os.environ["HIFIGLOT_LIGHTWEIGHT"] = "1"
        assert N._lightweight_requested(None) is True
        os.environ["HIFIGLOT_LIGHTWEIGHT"] = "off"
        assert N._lightweight_requested(None) is False
        assert N._lightweight_requested(True) is True
        assert N._lightweight_requested(False) is False
    finally:
        os.environ.pop("HIFIGLOT_LIGHTWEIGHT", None)
        if previous is not None:
            os.environ["HIFIGLOT_LIGHTWEIGHT"] = previous


def test_neural_profile_has_words_layout_and_rejects_silence():
    assert N.neural_profile(np.zeros(1024, dtype=np.float32)) is None
    assert N.neural_profile(np.zeros(10)) is None
    rate = 44100
    t = np.arange(rate // 4) / float(rate)
    tone = (0.5 * np.sin(2 * np.pi * 180.0 * t)
            + 0.3 * np.sin(2 * np.pi * 720.0 * t)
            + 0.2 * np.sin(2 * np.pi * 1440.0 * t)).astype(np.float32)
    first = N.neural_profile(tone, rate)
    second = N.neural_profile(tone, rate)
    assert first is not None and second is not None
    assert first.shape == (10,)
    assert np.all(np.isfinite(first))
    assert abs(float(np.sum(first[:8])) - 1.0) < 1e-6
    assert np.allclose(first, second)


def test_neural_ear_supports_calibrated_envelope():
    for _label, f1, f2 in [
            ("ball", 700.0, 1200.0), ("outside", 300.0, 2200.0),
            ("a", 730.0, 1090.0), ("i", 270.0, 2290.0),
            ("u", 300.0, 870.0), ("e", 530.0, 1840.0),
            ("o", 500.0, 900.0), ("ae", 400.0, 2000.0),
            ("mid", 600.0, 1500.0)]:
        assert N.neural_ear_supports(f1, f2) is True
    assert N.neural_ear_supports(1050.6, 1196.2) is False
    assert N.neural_ear_supports(130.0, 560.0) is False
    assert N.neural_ear_supports(1100.0, 2500.0) is False
    assert N.neural_ear_supports(400.0, 500.0) is False
    assert N.neural_ear_supports(None, 1000.0) is False


class _FakeSelectorVoice:
    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def render_utterance(self, segments, **kwargs):
        self.calls.append(segments)
        if self.fail:
            raise RuntimeError("renderer failed")
        return np.ones(16, dtype=np.float32)


def test_neural_backend_selector_defaults_off_and_validates_envelope():
    voice = _FakeSelectorVoice()
    calls = []

    def source(segments):
        calls.append(segments)
        return np.zeros(8, dtype=np.float32)

    good = [{"kind": "vowel", "f1": 700.0, "f2": 1200.0, "ms": 250.0}]
    # Default disabled: even good targets stay source-filter.
    disabled = N.NeuralBackendSelector(voice, enabled=False)
    assert disabled.mode_for(good) == "source_filter"
    assert disabled.self_ear_for(good) == "default"
    pcm, backend = disabled.render(good, source)
    assert backend == "source_filter" and pcm.size == 8
    # Opt-in: supported utterance uses neural; out-of-envelope / mixed / call
    # utterances fall back whole-utterance to source-filter.
    selector = N.NeuralBackendSelector(voice, enabled=True)
    assert selector.mode_for(good) == "neural"
    assert selector.self_ear_for(good) == "neural"
    pcm, backend = selector.render(good, source)
    assert backend == "neural" and np.all(pcm == 1.0)
    drifted = [{"kind": "vowel", "f1": 1050.6, "f2": 1196.2, "ms": 250.0}]
    moon = [{"kind": "vowel", "f1": 130.0, "f2": 560.0, "ms": 250.0}]
    wave = [{"kind": "vowel", "f1": 1100.0, "f2": 2500.0, "ms": 250.0}]
    mixed = [{"kind": "vowel", "f1": 700.0, "f2": 1200.0, "ms": 120.0},
             {"kind": "pause", "ms": 80.0},
             {"kind": "vowel", "f1": 1050.6, "f2": 1196.2, "ms": 120.0}]
    call = [{"kind": "call", "notes": [[500.0, 120.0]]}]
    only_pause = [{"kind": "pause", "ms": 200.0}]
    for segments in (drifted, moon, wave, mixed, call, only_pause):
        assert selector.mode_for(segments) == "source_filter"
        assert selector.self_ear_for(segments) == "default"
        pcm, backend = selector.render(segments, source)
        assert backend == "source_filter" and pcm.size == 8
    # A missing vowel target target fails closed to source-filter.
    missing = [{"kind": "vowel", "ms": 250.0}]
    assert selector.mode_for(missing) == "source_filter"
    # Enabler with no voice is also source-filter.
    assert N.NeuralBackendSelector(None, enabled=True).mode_for(good) \
        == "source_filter"


def test_neural_backend_selector_falls_back_when_renderer_raises():
    failing = _FakeSelectorVoice(fail=True)
    selector = N.NeuralBackendSelector(failing, enabled=True)
    good = [{"kind": "vowel", "f1": 700.0, "f2": 1200.0, "ms": 250.0}]
    pcm, backend = selector.render(good, lambda segments: np.zeros(4))
    assert backend == "source_filter"
    assert pcm.size == 4
    assert len(failing.calls) == 1


class _ZeroNeuralVoice:
    def __init__(self):
        self.frames = []

    def render_features(self, frames):
        self.frames.append(np.asarray(frames, copy=True))
        hop = 512
        return np.zeros(int(len(frames)) * hop, dtype=np.float32)


def test_render_utterance_default_has_no_consonant_noise_overlay():
    voice = _ZeroNeuralVoice()
    plan = [
        {"kind": "burst", "ms": 12, "f1": 700.0, "f2": 1200.0},
        {"kind": "aspirate", "ms": 30, "f1": 700.0, "f2": 1200.0},
        {"kind": "vowel", "f1": 700.0, "f2": 1200.0, "ms": 80.0},
    ]
    clean = N.HiFiGlotVoice.render_utterance(voice, plan)
    assert clean.size > 0 and np.all(clean == 0.0)
    frames = voice.frames[-1]
    active = frames[:, 7] > 0.0
    assert active.any()
    assert np.allclose(frames[active, 4], N.DEFAULT_TILT)
    assert np.allclose(frames[active, 5], N.DEFAULT_CENTROID)
    noisy = N.HiFiGlotVoice.render_utterance(
        voice, plan, with_consonants=True)
    assert noisy.size == clean.size
    assert np.any(noisy != 0.0)
    assert float(np.max(np.abs(noisy))) <= 0.81
    noisy_frames = voice.frames[-1]
    noisy_active = noisy_frames[:, 7] > 0.0
    # Explicit consonant overlay keeps the consonant-shaped control changes.
    assert float(np.ptp(noisy_frames[noisy_active, 5])) > 100.0


def test_default_pitch_contour_keeps_only_a_gentle_decline():
    frames = N.utterance_to_feature_frames([
        {"kind": "vowel", "f1": 700.0, "f2": 1200.0, "ms": 1000.0}])
    voiced = frames[:, 7] > 0.0
    f0 = frames[voiced, 0]
    # A steep declination (historically 8%) made the neural carrier swell /
    # dip like unstable breath; keep the contour within a few percent.
    assert float(f0.max() / f0.min()) < 1.06
    assert abs(float(f0[-1]) - float(f0[0])) / float(f0[0]) < 0.03


def test_trailing_pause_gets_a_smooth_release_ramp():
    voice = _ZeroNeuralVoice()
    plan = [
        {"kind": "vowel", "f1": 700.0, "f2": 1200.0, "ms": 200.0},
        {"kind": "pause", "ms": 140.0},
    ]
    N.HiFiGlotVoice.render_utterance(voice, plan)
    frames = voice.frames[-1]
    energies = frames[:, 6]
    last_loud = int(np.where(energies > 7.0)[0][-1])
    release = frames[last_loud:]
    values = release[:, 6]
    # Trailing silence includes intermediate release frames instead of one
    # abrupt energy drop into the pause.
    assert np.sum((values > -39.0) & (values < 7.99)) >= 4
    assert float(values[-1]) <= -39.0
    assert float(release[-1, 7]) == 0.0
    differences = np.abs(np.diff(values))
    assert float(np.max(differences)) < 12.0


def test_leading_pause_gets_a_smooth_attack_ramp():
    voice = _ZeroNeuralVoice()
    plan = [
        {"kind": "pause", "ms": 300.0},
        {"kind": "vowel", "f1": 700.0, "f2": 1200.0, "ms": 200.0},
        {"kind": "pause", "ms": 300.0},
    ]
    N.HiFiGlotVoice.render_utterance(voice, plan)
    frames = voice.frames[-1]
    energies = frames[:, 6]
    first_loud = int(np.where(energies > 7.0)[0][0])
    attack = frames[:first_loud]
    values = attack[:, 6]
    assert np.sum((values > -39.0) & (values < 7.99)) >= 4
    assert float(values[0]) <= -39.0
    differences = np.abs(np.diff(values))
    assert float(np.max(differences)) < 12.0
    assert np.allclose(attack[-6:, 4], N.DEFAULT_TILT)
    assert np.allclose(attack[-6:, 5], frames[first_loud, 5])
