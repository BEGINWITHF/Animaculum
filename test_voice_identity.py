"""
Tests for the Voice Lab identity layer (core/voice_identity.py).

The engine is deterministic, local, and checked by the bot's own formant
measurement.  These tests pin the candidate numbers from the research note
so a later refactor cannot quietly change what the wearer hears.
"""

import json
import os
import sys
import wave

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import voice_identity as V                 # noqa: E402


def test_schema_lists_presets_ranges_and_vowels():
    meta = V.schema()

    assert meta["sample_rate"] == V.SAMPLE_RATE
    assert meta["self_hearing_limit"] == 0.30
    assert {"baseline", "warm", "clear", "bright", "young",
            "high-unsafe"} <= set(meta["presets"])
    assert meta["ranges"]["f0"]["min"] < meta["ranges"]["f0"]["max"]
    assert any(row["label"] == "ball" for row in meta["vowels"])


def test_normalise_clamps_values_and_roundtrips_json():
    dirty = {
        "name": "custom",
        "mode": "glottal",
        "f0": 9999,
        "oq": -1,
        "sq": 99,
        "breath": -0.5,
        "upper": [1, 99999, 4000],
        "upper_bw": [1, 9000, 250],
        "bw1": 1,
        "bw2": 1,
        "seed": -5,
        "ignore_me": True,
    }
    clean = V.normalise_preset(dirty)

    assert clean["f0"] == V.RANGES["f0"][1]
    assert clean["oq"] == V.RANGES["oq"][0]
    assert clean["sq"] == V.RANGES["sq"][1]
    assert clean["breath"] == V.RANGES["breath"][0]
    assert clean["upper"][1] == V.RANGES["upper_f4"][1]
    assert clean["upper_bw"][1] == V.RANGES["upper_bw4"][1]
    assert clean["bw1"] == V.RANGES["bw1"][0]
    assert clean["bw2"] == V.RANGES["bw2"][0]
    assert clean["seed"] >= 1
    assert "ignore_me" not in clean
    assert json.loads(json.dumps(clean)) == clean


def test_baseline_is_the_default_and_uses_impulse_mode():
    assert V.normalise_preset()["mode"] == "impulse"
    assert V.normalise_preset("no-such-preset")["mode"] == "impulse"
    assert V.PRESETS["warm"]["mode"] == "glottal"


def test_render_vowel_is_deterministic_and_bounded():
    first = V.render_vowel(V.WARM, 700, 1200, 250, burst=False)
    second = V.render_vowel(V.WARM, 700, 1200, 250, burst=False)

    assert first.dtype.name == "float32"
    assert first.size == int(V.SAMPLE_RATE * 0.25)
    assert (first == second).all()
    assert float(abs(first).max()) <= 0.56
    assert float(first.std()) > 0.001

    bright = V.render_vowel(V.BRIGHT, 700, 1200, 250, burst=False)
    assert not (first == bright).all()


def test_a_burst_adds_a_release_lead():
    plain = V.render_vowel(V.CLEAR, 700, 1200, 250, burst=False)
    burst = V.render_vowel(V.CLEAR, 700, 1200, 250, burst=True)

    assert burst.size == plain.size + int(V.SAMPLE_RATE * 0.020)
    assert float(abs(burst[:100]).max()) > 0.0


def test_self_hearing_numbers_match_the_candidates():
    baseline = V.self_hearing_report("baseline")
    warm = V.self_hearing_report("warm")
    clear = V.self_hearing_report("clear")
    bright = V.self_hearing_report("bright")
    young = V.self_hearing_report("young")
    unsafe = V.self_hearing_report("high-unsafe")

    assert baseline["ok"] and baseline["max_error"] < 0.30
    assert warm["ok"] and warm["max_error"] < 0.25
    assert clear["ok"] and clear["max_error"] < 0.25
    assert bright["ok"] and bright["max_error"] < 0.30
    assert young["ok"] and young["max_error"] < 0.20
    assert not unsafe["ok"] and unsafe["failures"] >= 1
    assert unsafe["max_error"] > 0.45


def test_young_voice_is_robust_across_seeds_and_durations():
    for seed in (V.DEFAULT_SEED, 20261222, 7):
        preset = dict(V.YOUNG)
        preset["seed"] = seed
        for ms in (200, 250):
            report = V.self_hearing_report(preset, ms=ms)
            assert report["ok"] and report["max_error"] < 0.25


def test_analyze_vowel_reports_target_heard_and_error():
    row = V.analyze_vowel("warm", 700.0, 1200.0, ms=250)

    assert row["target"] == [700.0, 1200.0]
    assert len(row["heard"]) == 2
    assert row["error"] < 0.30
    assert row["ok"] is True
    assert row["f0"] > 100.0


def test_render_notes_handles_silence_and_glottal_voice():
    notes = [(0, 50), (700, 90), (0, 45), (780, 90)]
    sine = V.render_notes("baseline", notes)
    voiced = V.render_notes("warm", notes)

    assert sine.size == voiced.size
    assert sine.size > int(V.SAMPLE_RATE * 0.2)
    assert float(abs(sine).max()) > 0.1
    assert float(abs(voiced).max()) > 0.1
    assert not (sine == voiced).all()


def test_wav_bytes_is_mono_16_bit_pcm():
    data = V.wav_bytes(V.render_vowel(V.WARM, 700, 1200, 120), 16000)
    import io

    with wave.open(io.BytesIO(data), "rb") as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        assert handle.getframerate() == 16000
        assert handle.getnframes() > 1000
    assert data[:4] == b"RIFF"


def test_save_and_load_preset_roundtrip(tmp_path):
    path = str(tmp_path / "voice-identity.json")
    saved = V.save_preset(V.CLEAR, path)

    assert os.path.exists(path)
    loaded = V.load_saved(path)
    assert loaded == saved
    assert V.load_saved(str(tmp_path / "missing.json"))["mode"] == "impulse"


def test_panel_request_preview_analyze_and_save(monkeypatch):
    seen = {}

    def fake_save(preset, path=None):
        seen["saved"] = V.normalise_preset(preset)
        return seen["saved"]

    monkeypatch.setattr(V, "save_preset", fake_save)
    state = V.panel_request("state", {})
    assert state["ok"] and "schema" in state and "current" in state

    preview = V.panel_request("preview", {
        "action": "preview", "kind": "vowel",
        "preset": {"name": "warm", "mode": "glottal", "f0": 145.0},
        "f1": 700, "f2": 1200, "ms": 120, "burst": True,
    })
    assert preview["ok"] and preview["wav_base64"]
    assert preview["rate"] == V.SAMPLE_RATE

    analysis = V.panel_request("analyze", {"preset": "bright"})
    assert analysis["ok"]
    assert analysis["report"]["ok"] is True

    saved = V.panel_request("save", {"preset": "clear"})
    assert saved["ok"] and seen["saved"]["name"] == "clear"
    assert V.panel_request("wat", {})["ok"] is False


def test_render_demo_contains_words_vowels_and_calls():
    warm = V.render_demo("warm")
    baseline = V.render_demo("baseline")
    assert warm.dtype.name == "float32"
    assert warm.size > V.SAMPLE_RATE * 3
    assert baseline.size == warm.size
    assert float(abs(warm).max()) > 0.3
    assert not (warm == baseline).all()
    preview = V.panel_request("preview", {
        "action": "preview", "kind": "demo", "preset": "clear"})
    assert preview["ok"] and preview["wav_base64"]
    assert preview["samples"] > V.SAMPLE_RATE * 3
