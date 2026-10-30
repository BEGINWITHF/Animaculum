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


def test_render_gives_partials_that_sum_to_one():
    words = Words()
    words.observe(word(440), RATE, "cup")

    partials = words.render(0)

    assert partials and len(partials) == 8
    assert sum(p[1] for p in partials) == pytest.approx(1.0, abs=0.01)
    assert all(100 <= p[0] <= 7000 for p in partials)


def test_nothing_is_said_before_anything_is_learned():
    from core.voice import Voice
    words = Words()
    assert Voice().name(words, "cup", 100.0) is None


def test_it_says_the_sound_that_kept_arriving_with_this():
    """
    Stage two of route A: not a word of ours - the template it heard, given
    back by a mouth made of sines.  IO-6 constrains storage, not output.
    """
    from core.voice import Voice
    words = Words()
    for _ in range(6):
        words.observe(word(440), RATE, "cup")
        words.observe(word(1800), RATE, "table")   # a different scene

    call = Voice().name(words, "cup", 100.0)

    assert call is not None
    assert call["cmd"] == "say"
    assert call["call"] == "name"
    assert len(call["partials"]) == 8


def test_a_spoken_name_looks_like_a_call():
    """
    Same shape, because main prints and queues any command the same way.
    A missing key here crashed the host mid-session on 2026-10-30.
    """
    words = Words()
    for _ in range(6):
        words.observe(word(440), RATE, "cup")
        words.observe(word(1800), RATE, "table")

    from core.voice import Voice
    call = Voice().name(words, "cup", 100.0)

    assert call is not None
    assert "why" in call and call["why"]
    assert "call" in call


def test_a_sound_the_gate_rejected_teaches_no_words(tmp_path):
    """
    PIPE-4, one layer up: a sleeping bot must not grow a vocabulary.  Word
    observation used to run before the gate, so nights quietly taught it.
    """
    from core.host_ingest import HostIngest
    from core.memory_pipeline import MemoryPipeline
    from core.sensory import SensorySystem

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"))
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)
    pipeline.asleep = True

    pcm, rate = _pcm(440, amp=8000)
    ingest("sound", pcm, {"device": "mic", "sample_rate": rate})

    assert senses.words.seen == 0
    assert not senses.words.templates


def test_a_sound_that_was_memorised_teaches_a_word(tmp_path):
    from core.host_ingest import HostIngest
    from core.memory_pipeline import MemoryPipeline
    from core.sensory import SensorySystem

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"))
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)

    pcm, rate = _pcm(440)
    answer = ingest("sound", pcm, {"device": "mic", "sample_rate": rate})

    assert answer["recorded"] is True
    assert senses.words.seen == 1


def _pcm(hz, ms=400, rate=16000, amp=16000):
    t = np.arange(int(rate * ms / 1000)) / float(rate)
    return ((np.sin(2 * np.pi * hz * t) * amp).astype("<i2").tobytes()), rate


def test_the_vocabulary_survives_a_restart():
    """A vocabulary that vanishes on every deploy is not a vocabulary."""
    words = Words()
    for _ in range(6):
        words.observe(word(440), RATE, "cup")
        words.observe(word(1800), RATE, "table")

    import json as _json
    blob = _json.loads(_json.dumps(words.state()))
    restored = Words()
    restored.load(blob)

    assert len(restored.templates) == len(words.templates)
    assert restored.scenes == words.scenes
    assert restored.guess("cup") == words.guess("cup")
    assert restored.seen == words.seen


def test_stats_report_what_it_heard():
    words = Words()
    words.observe(word(440), RATE, "cup")
    stats = words.stats()
    assert stats["units"] == 1
    assert stats["associations"] >= 1
    assert stats["auditions"] == 1
