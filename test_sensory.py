"""
Sensory system - demo script and smoke test.

IMPORTANT: the demo below used to run at module level, which meant every
pytest collection pass opened the real camera, wrote capture_*.jpg and
overwrote the real brain state in data/senses/ - while contributing zero
tests. It is now behind a __main__ guard; pytest only sees the test.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

try:
    import numpy as np
except ImportError:
    np = None

needs_numpy = pytest.mark.skipif(np is None, reason="numpy is not installed")

from core.sensory import SensorySystem
from core.pure_learning import PureLearningSystem
from core.seeing import SeeingSystem


def _tone(frequency, rate=44100, seconds=0.5):
    """A s16 signal. Hearing takes samples; it never took a word."""
    t = np.arange(int(rate * seconds)) / float(rate)
    wave = np.sin(2.0 * np.pi * frequency * t) * 20000.0
    return np.clip(wave, -32768, 32767).astype(np.int16)


def run_demo():
    """Manual demo - uses the real camera and the real data/ directory.

    Run it with:  python test_sensory.py
    """
    print("=== Testing Sensory System ===")
    print()

    # Initialize
    senses = SensorySystem()
    brain = PureLearningSystem()

    # Hearing: samples in, categories out.  IO-6 / DATA-7 - there is no
    # string anywhere along this path, and nothing that leaves it could
    # name a sound.
    print("1. HEARING:")
    heard = senses.hear_samples(_tone(440.0), 44100)
    print("   streams:", (heard or {}).get("streams", 0))
    print("   categories:", len(senses.hearing.auditory_ledger))
    print()

    # Camera
    print("2. CAMERA:")
    if senses.seeing.camera_available:
        result = senses.see_camera()
        if "error" in result:
            print("   Error:", result["error"])
        else:
            print("   I see through camera")
            if result.get("analysis"):
                analysis = result["analysis"]
                if analysis.get("what"):
                    print("   Regions described:", len(analysis["what"]))
    else:
        print("   Camera not available (need OpenCV)")
    print()

    # Stats
    print("3. STATS:")
    stats = senses.get_stats()
    print("   Awareness:", stats["awareness_level"])
    print("   Sensory Load:", stats["sensory_load"])
    print("   Fatigue:", stats["fatigue_level"])
    print("   Hearing:", stats["hearing"]["sound_categories"], "sound categories")
    print("   Camera:", "available" if stats["seeing"]["camera_available"] else "not available")
    print()

    # Learning - note what is NOT here: no vocabulary, because DATA-7 read A
    # says memory holds no natural language and a person keeps no word list
    print("4. LEARNING:")
    brain.learn_pattern([0, 3, 3])
    print("   patterns learned:", len(brain.patterns))
    print("   (no text output)")
    print()

    print("=== Test Complete ===")


@needs_numpy
def test_sensory_smoke(tmp_path, monkeypatch):
    """Hearing and brain wiring, with hardware and real data/ neutralised."""
    monkeypatch.setattr(SeeingSystem, "_check_camera", lambda self: None)

    senses = SensorySystem(str(tmp_path / "senses"))
    brain = PureLearningSystem(str(tmp_path / "brain"))

    # IO-6 / DATA-7: sound arrives as samples and leaves as categories.
    low = senses.hear_samples(_tone(440.0), 44100)
    high = senses.hear_samples(_tone(1200.0), 44100)

    stats = senses.get_stats()
    assert low["streams"] >= 1
    assert high["streams"] >= 1
    assert stats["hearing"]["sound_categories"] >= 1
    assert 0.0 <= stats["awareness_level"] <= 1.0
    assert stats["sensory_load"] > 0.0
    assert stats["seeing"]["camera_available"] is False

    # The ear keeps no word and exposes no method that takes one.  This is
    # the same guard the brain gets below, for the same reason.
    for attribute in ("words_recognized", "known_sounds", "auditory_memory",
                      "sound_frequencies", "sounds_heard", "patterns_detected",
                      "hear_sound", "hear_sentence"):
        assert not hasattr(senses.hearing, attribute)
    assert not hasattr(senses, "hear_sound")

    # DATA-7 read A: a person keeps no word list, so neither does this.
    # Nothing may exist that is keyed by a word.
    assert not hasattr(brain, "word_to_index")
    assert not hasattr(brain, "index_to_word")
    assert not hasattr(brain, "word_frequency")
    assert not hasattr(brain, "vocabulary_size")
    assert not hasattr(brain, "concepts")
    assert not hasattr(brain, "meaning_network")
    assert not hasattr(brain, "prediction_network")

    # what is left still works: sequential pattern learning
    brain.learn_pattern([0, 1, 2])
    assert brain.get_stats()["patterns_learned"] == 2


def test_sensory_state_is_written_on_a_cadence_not_a_frame(tmp_path, monkeypatch):
    """
    It used to write `sensory_state.json` on every act of hearing and every
    frame - 86,400 writes a day with the whole vocabulary inside each one
    (measured 2026-10-31).  Now it writes at most once per interval, and a
    forced save is still immediate.
    """
    monkeypatch.setattr(SeeingSystem, "_check_camera", lambda self: None)
    senses = SensorySystem(str(tmp_path / "senses"), save_interval=3600.0)

    state = tmp_path / "senses" / "sensory_state.json"
    senses.hear_samples(_tone(440.0), 44100)     # first write is due
    assert state.exists()
    first = state.stat().st_mtime_ns

    senses.hear_samples(_tone(1200.0), 44100)    # inside the interval: no write
    assert state.stat().st_mtime_ns == first

    senses._save_state(force=True)               # shutdown/sleep path
    assert state.stat().st_mtime_ns >= first


def test_a_corrupt_sensory_state_is_quarantined_not_swallowed(tmp_path, monkeypatch):
    monkeypatch.setattr(SeeingSystem, "_check_camera", lambda self: None)
    root = tmp_path / "senses"
    root.mkdir()
    (root / "sensory_state.json").write_text('{"awareness_level": 0.9,', encoding="utf-8")

    senses = SensorySystem(str(root))
    assert 0.0 <= senses.awareness_level <= 1.0        # defaults, not a crash
    kept = list(root.glob("sensory_state.json.corrupt-*"))
    assert len(kept) == 1                              # the evidence survives


def test_a_vision_descriptor_is_bounded_in_every_dimension(tmp_path, monkeypatch):
    """
    The induction rule is a mean absolute difference, so a dimension that can
    reach 5 decides the similarity almost alone.  `texture` could: it was the
    standard deviation of the Laplacian divided by 64, not clamped.  Every
    dimension is now 0..1 - the invariant the module's docstring promises
    (normalisation: Heeger 1992; Carandini & Heeger 2012).
    """
    monkeypatch.setattr(SeeingSystem, "_check_camera", lambda self: None)
    rng = np.random.default_rng(7)
    frame = rng.integers(0, 256, size=(160, 160, 3), dtype=np.uint8)

    seeing = SeeingSystem(str(tmp_path / "seeing"))
    result = seeing.see_frame(frame)
    what = (result or {}).get("analysis", {}).get("what") or []
    assert what, "a noisy frame should still propose regions"
    for descriptor in what:
        assert all(0.0 <= value <= 1.0 for value in descriptor)


def test_a_format_one_vision_ledger_is_dropped_with_a_reason(tmp_path, monkeypatch):
    """A format-1 simulation was built with an unbounded texture dimension."""
    monkeypatch.setattr(SeeingSystem, "_check_camera", lambda self: None)
    root = tmp_path / "seeing"
    root.mkdir()
    (root / "seeing_state.json").write_text(json.dumps({
        "known_objects": {"0": {"simulation": [0.5] * 19, "times_seen": 3}},
        "next_category": 1,
    }), encoding="utf-8")

    seeing = SeeingSystem(str(root))
    assert seeing.known_objects == {}
    assert seeing._next_category == 1          # keys are not reused
    seeing._save_state()
    saved = json.loads((root / "seeing_state.json").read_text(encoding="utf-8"))
    assert saved["format"] == 2


def test_sensory_load_stays_a_ratio(tmp_path, monkeypatch):
    """
    Found by running the bot for real.  `sensory_load` is documented as
    0..1 and the two numbers beside it are clamped, but this one was not:
    ten minutes of a live camera took it past 77, which is a counter
    rather than a state, and only a night's sleep would have brought it
    back.
    """
    monkeypatch.setattr(SeeingSystem, "_check_camera", lambda self: None)
    senses = SensorySystem(str(tmp_path))

    for _ in range(40):
        senses.hear_samples(_tone(440.0), 44100)

    assert senses.sensory_load == pytest.approx(1.0)
    assert senses.awareness_level <= 1.0
    assert 0.0 <= senses.fatigue_level <= 1.0


if __name__ == "__main__":
    run_demo()
