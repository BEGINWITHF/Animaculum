"""Tests for the default-off M1b single-chunk multi-word prototype."""
import os
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import multiword
from core.habitat import _vowel
from core.host_ingest import HostIngest
from core.memory_pipeline import MemoryPipeline
from core.sensory import SensorySystem
from core.voice import Voice


def _pcm(f1, f2, ms=300, rate=16000):
    vowel = _vowel(f1, f2, ms, rate=rate)
    return (np.clip(vowel, -1.0, 1.0) * 32767.0).astype("<i2")


def _fresh_room(tmp_path):
    senses = SensorySystem(str(tmp_path / "senses"))
    pipeline = MemoryPipeline(data_dir=str(tmp_path / "memory"),
                              policy={"min_salience": -10.0})
    ingest = HostIngest(senses, pipeline, threading.RLock())
    words = senses.words
    words.observe(_pcm(700, 1200, 300), 16000, "tv")
    words.observe(_pcm(300, 2200, 300), 16000, "phone")
    words.bind_phrase("tv", [0], count=2)
    words.bind_phrase("phone", [1], count=2)
    return words, ingest


def test_m1b_is_default_off_and_sequence_is_gated():
    assert multiword.m1b_enabled({}) is False
    assert multiword.m1b_enabled({"MULTIWORD_CONFIRM": "0"}) is False
    assert multiword.m1b_enabled({"MULTIWORD_CONFIRM": "1"}) is True
    assert multiword.m1b_enabled({"MULTIWORD_CONFIRM": "off"}) is False
    pairs = [(700, 1200), (300, 2200)]
    assert multiword.teacher_sequence_if_enabled(pairs) is None
    pcm = multiword.teacher_sequence_if_enabled(pairs, enabled=True)
    assert pcm is not None and pcm.dtype == np.int16
    assert len(pcm) <= int(16000 * 0.5)
    assert len(pcm) >= int(16000 * 0.35)


def test_single_chunk_limit_is_enforced():
    # 180*3 + 60*2 = 660 ms > 500 ms: refuse to build a sequence that would
    # span two microphone chunks.
    try:
        multiword.single_chunk_sequence_pcm(
            [(700, 1200), (300, 2200), (500, 1500)])
    except ValueError:
        pass
    else:
        raise AssertionError("expected single-chunk limit refusal")
    assert multiword.single_chunk_sequence_pcm([]).size == 0


def test_single_chunk_two_word_sequence_confirms_both_components(tmp_path):
    words, ingest = _fresh_room(tmp_path)
    seq = multiword.single_chunk_sequence_pcm(
        [(700, 1200), (300, 2200)])
    assert seq.dtype == np.int16 and len(seq) <= 8000
    heard = words.recognize(seq, 16000)
    assert [int(unit) for unit, _similarity in heard] == [0, 1]
    words.expect_sequence_understanding(["tv", "phone"], [0, 1], [1],
                                        now=time.time())
    answer = ingest("sound", seq.tobytes(),
                    {"device": "room", "sample_rate": 16000,
                     "channels": 1}) or {}
    assert answer.get("heard_units") == [0, 1]
    assert words.social_confirmed == 1
    assert words.social_mismatches == 0
    assert words._expected_understanding is None


def test_single_component_repeat_confirms_only_its_component(tmp_path):
    words, ingest = _fresh_room(tmp_path)
    words.expect_sequence_understanding(["tv", "phone"], [0, 1], [1],
                                        now=time.time())
    ball = _pcm(700, 1200, 220)
    buf = np.zeros(8000, dtype=np.int16)
    buf[:len(ball)] = ball[:8000]
    answer = ingest("sound", buf.tobytes(),
                    {"device": "room", "sample_rate": 16000,
                     "channels": 1}) or {}
    assert answer.get("heard_units") == [0]
    assert words.social_confirmed == 1
    assert words.social_mismatches == 0
    assert words._expected_understanding is None


def _items():
    return [{"target": "tv", "text": "ball"},
            {"target": "phone", "text": "outside"}]


def test_m1b_compact_repeat_action_is_gated_and_fits_one_chunk():
    assert multiword.compact_repeat_action(_items(), enabled=False) is None
    action = multiword.compact_repeat_action(_items(), enabled=True)
    assert action["action"] == "repeat_sequence"
    assert action["items"] == _items()
    total_ms = (len(action["items"]) * action["ms_each"]
                + (len(action["items"]) - 1) * action["gap_ms"])
    assert total_ms <= 500.0
    try:
        multiword.compact_repeat_action(
            _items() + [{"target": "tv", "text": "cup"}], enabled=True)
    except ValueError:
        pass
    else:
        raise AssertionError("expected single-chunk refusal for 3 items")


def test_m1b_teacher_action_places_compact_sequence_in_one_chunk(
        tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIWORD_CONFIRM", "1")
    from core.habitat import HabitatEye
    words, ingest = _fresh_room(tmp_path)
    eye = HabitatEye()
    eye.habitat.tv_on = True
    eye.habitat.phone_on = True
    words.expect_pair_understanding("tv", "phone", [0, 1], 1,
                                    now=time.time())
    action = multiword.compact_repeat_action(_items(), enabled=True)
    eye.habitat.teacher_action(action)
    pcm = eye.hear(0.5)
    answer = ingest("sound", pcm.tobytes(),
                    {"device": "room", "sample_rate": 16000,
                     "channels": 1}) or {}
    assert answer.get("heard_units") == [0, 1]
    assert words.social_confirmed == 1
    assert words.social_mismatches == 0
    assert words._expected_understanding is None


def test_m1b_repeat_sequence_action_is_inert_when_switch_off(
        tmp_path, monkeypatch):
    monkeypatch.delenv("MULTIWORD_CONFIRM", raising=False)
    from core.habitat import HabitatEye
    words, ingest = _fresh_room(tmp_path)
    eye = HabitatEye()
    eye.habitat.tv_on = False
    eye.habitat.phone_on = False
    eye.habitat.caregiver_auto = False
    words.expect_pair_understanding("tv", "phone", [0, 1], 1,
                                    now=time.time())
    action = multiword.compact_repeat_action(_items(), enabled=True)
    eye.habitat.teacher_action(action)
    pcm = eye.hear(0.5)
    answer = ingest("sound", pcm.tobytes(),
                    {"device": "room", "sample_rate": 16000,
                     "channels": 1}) or {}
    assert answer.get("heard_units", []) == []
    assert words.social_confirmed == 0
    assert words.social_mismatches == 0
    assert words._expected_understanding is not None


def test_m1b_teacher_sequence_waits_for_bot_voice_and_stays_one_chunk(
        tmp_path, monkeypatch):
    monkeypatch.setenv("MULTIWORD_CONFIRM", "1")
    from core.habitat import HabitatEye
    words, ingest = _fresh_room(tmp_path)
    eye = HabitatEye()
    eye.habitat.tv_on = False
    eye.habitat.phone_on = False
    eye.habitat.caregiver_auto = False
    eye.habitat._bot_voice_until = 0.7
    words.expect_pair_understanding("tv", "phone", [0, 1], 1,
                                    now=time.time())
    action = multiword.compact_repeat_action(_items(), enabled=True)
    eye.habitat.teacher_action(action)
    chunks = []
    for _ in range(10):
        pcm = eye.hear(0.5)
        answer = ingest("sound", pcm.tobytes(),
                        {"device": "room", "sample_rate": 16000,
                         "channels": 1}) or {}
        chunks.append(answer.get("heard_units") or [])
        if words.social_confirmed:
            break
    assert chunks[0] == []
    assert chunks.count([0, 1]) == 1
    # 0.7 s bot speech + 2.6 s recent-self guard aligns into chunk 7.
    assert chunks.index([0, 1]) >= 7
    assert words.social_confirmed == 1
    assert words._expected_understanding is None


def test_m1b_keeps_word_boundary_transition_only_when_enabled(
        tmp_path, monkeypatch):
    from core import parameters as P
    words, _ingest = _fresh_room(tmp_path)
    monkeypatch.delenv("MULTIWORD_CONFIRM", raising=False)
    off = Voice().speak_pair(words, "tv", "phone", time.time())
    off_says = [c for c in off if c.get("cmd") == "say"]
    assert off_says[1].get("transition_ms") == P.VOICE_TRANSITION_MS
    monkeypatch.setenv("MULTIWORD_CONFIRM", "1")
    on = Voice().speak_pair(words, "tv", "phone", time.time())
    on_says = [c for c in on if c.get("cmd") == "say"]
    assert on_says[0].get("transition_ms") is None
    assert on_says[1].get("transition_ms") is None


def test_m1b_own_pair_then_teacher_repeat_confirms(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import core.host_ingest as host_mod
    import core.words as words_mod
    from core import voice_backend
    from core.body import Body
    from core.habitat import HabitatEye
    words, ingest = _fresh_room(tmp_path)
    monkeypatch.setenv("MULTIWORD_CONFIRM", "1")
    eye = HabitatEye()
    eye.habitat.tv_on = False
    eye.habitat.phone_on = False
    eye.habitat.caregiver_auto = False
    clock = [1000.0]
    fake = SimpleNamespace(time=lambda: clock[0])
    monkeypatch.setattr(words_mod, "time", fake)
    monkeypatch.setattr(host_mod, "time", fake)
    now = clock[0]
    calls = Voice().speak_pair(words, "tv", "phone", now, Body())
    voice_backend.arm_self_for_commands(words, calls, selector=None,
                                        now=now, window=5.0)
    eye.speak(calls)
    own = []
    for _ in range(2):
        answer = ingest("sound", eye.hear(0.5).tobytes(),
                        {"device": "room", "sample_rate": 16000,
                         "channels": 1}) or {}
        own.append(answer.get("heard_units") or [])
        clock[0] += 0.5
    assert own == [[0], [1]]
    assert words._expected == []
    words.expect_pair_understanding("tv", "phone", [0, 1], 1, now=clock[0])
    action = multiword.compact_repeat_action(_items(), enabled=True)
    eye.habitat.teacher_action(action)
    chunks = []
    for _ in range(12):
        answer = ingest("sound", eye.hear(0.5).tobytes(),
                        {"device": "room", "sample_rate": 16000,
                         "channels": 1}) or {}
        chunks.append({"self": answer.get("self"),
                       "units": answer.get("heard_units") or []})
        clock[0] += 0.5
        if words.social_confirmed:
            break
    assert sum(1 for row in chunks if row["units"] == [0, 1]) == 1
    assert words.social_confirmed == 1
    assert words.social_mismatches == 0
    assert words._expected_understanding is None


def _fresh_room_long(tmp_path):
    senses = SensorySystem(str(tmp_path / "senses"))
    pipeline = MemoryPipeline(data_dir=str(tmp_path / "memory"),
                              policy={"min_salience": -10.0})
    ingest = HostIngest(senses, pipeline, threading.RLock())
    words = senses.words
    words.observe(_pcm(700, 1200, 300), 16000, "tv")
    words.observe(_pcm(300, 2200, 300), 16000, "phone")
    words.bind_phrase("tv", [0, 0], count=2)
    words.bind_phrase("phone", [1, 1], count=2)
    return words, ingest


def test_m1b_component_repeat_action_is_gated():
    assert multiword.component_repeat_action(_items(),
                                             enabled=False) is None
    action = multiword.component_repeat_action(_items(), enabled=True)
    assert action["action"] == "repeat_components"
    assert action["items"] == _items()
    try:
        multiword.component_repeat_action(_items()[:1], enabled=True)
    except ValueError:
        pass
    else:
        raise AssertionError("expected refusal for a single component")


def test_m1b_component_repeat_confirms_reduplicated_pair_over_two_chunks(
        tmp_path, monkeypatch):
    from core.habitat import HabitatEye
    words, ingest = _fresh_room_long(tmp_path)
    monkeypatch.setenv("MULTIWORD_CONFIRM", "1")
    composed = words.compose("tv", "phone")
    assert composed["units"] == [0, 0, 1, 1]
    assert composed["boundary"] == 2
    words.expect_pair_understanding("tv", "phone", composed["units"],
                                    composed["boundary"], now=time.time())
    pending = words._expected_understanding
    assert pending.get("component_confirm") is True
    assert pending.get("confirmed_components") == []
    eye = HabitatEye()
    eye.habitat.tv_on = False
    eye.habitat.phone_on = False
    eye.habitat.caregiver_auto = False
    action = multiword.component_repeat_action(_items(), enabled=True)
    eye.habitat.teacher_action(action)
    first = ingest("sound", eye.hear(0.5).tobytes(),
                   {"device": "room", "sample_rate": 16000,
                    "channels": 1}) or {}
    assert first.get("heard_units") == [0]
    # A partial component confirms only its own bind and stays pending;
    # the phrase-level social confirmation counts once on completion.
    assert words.social_confirmed == 0
    assert words.social_mismatches == 0
    assert words._expected_understanding is not None
    assert words._expected_understanding.get("confirmed_components") == [0]
    # Repeating the first component again must not confirm the second.
    assert words.acknowledge_hearing("tv", now=time.time(),
                                     units=[0]) is False
    assert words.social_confirmed == 0
    assert words._expected_understanding is not None
    second = ingest("sound", eye.hear(0.5).tobytes(),
                    {"device": "room", "sample_rate": 16000,
                     "channels": 1}) or {}
    assert second.get("heard_units") == [1]
    assert words.social_confirmed == 1
    assert words.social_mismatches == 0
    assert words._expected_understanding is None


def test_m1b_component_repeat_action_inert_when_switch_off(
        tmp_path, monkeypatch):
    from core.habitat import HabitatEye
    monkeypatch.delenv("MULTIWORD_CONFIRM", raising=False)
    words, ingest = _fresh_room_long(tmp_path)
    words.expect_pair_understanding("tv", "phone", [0, 0, 1, 1], 2,
                                    now=time.time())
    assert "component_confirm" not in words._expected_understanding
    eye = HabitatEye()
    eye.habitat.tv_on = False
    eye.habitat.phone_on = False
    eye.habitat.caregiver_auto = False
    eye.habitat.teacher_action(
        multiword.component_repeat_action(_items(), enabled=True))
    answer = ingest("sound", eye.hear(0.5).tobytes(),
                    {"device": "room", "sample_rate": 16000,
                     "channels": 1}) or {}
    assert answer.get("heard_units", []) == []
    assert words.social_confirmed == 0
    assert words._expected_understanding is not None



def test_m1b_component_repeat_same_form_confirms_both_in_order(
        tmp_path, monkeypatch):
    from core.habitat import HabitatEye
    monkeypatch.setenv("MULTIWORD_CONFIRM", "1")
    words, ingest = _fresh_room(tmp_path)
    words.phrases.clear()
    words.bind_phrase("tv", [0, 0], count=2)
    words.bind_phrase("phone", [0, 0], count=2)
    words.expect_pair_understanding("tv", "phone", [0, 0, 0, 0], 2,
                                    now=time.time())
    eye = HabitatEye()
    eye.habitat.tv_on = False
    eye.habitat.phone_on = False
    eye.habitat.caregiver_auto = False
    action = multiword.component_repeat_action(
        [{"target": "tv", "text": "ball"},
         {"target": "phone", "text": "ball"}], enabled=True)
    eye.habitat.teacher_action(action)
    first = ingest("sound", eye.hear(0.5).tobytes(),
                   {"device": "room", "sample_rate": 16000,
                    "channels": 1}) or {}
    assert first.get("heard_units") == [0]
    assert words._expected_understanding is not None
    assert words._expected_understanding.get("confirmed_components") == [0]
    assert words.social_confirmed == 0
    second = ingest("sound", eye.hear(0.5).tobytes(),
                    {"device": "room", "sample_rate": 16000,
                     "channels": 1}) or {}
    assert second.get("heard_units") == [0]
    assert words.social_confirmed == 1
    assert words.social_mismatches == 0
    assert words._expected_understanding is None


def test_m1b_component_repeat_unrelated_word_keeps_pending(
        tmp_path, monkeypatch):
    from core.habitat import HabitatEye
    monkeypatch.setenv("MULTIWORD_CONFIRM", "1")
    senses = SensorySystem(str(tmp_path / "senses"))
    pipeline = MemoryPipeline(data_dir=str(tmp_path / "memory"),
                              policy={"min_salience": -10.0})
    ingest = HostIngest(senses, pipeline, threading.RLock())
    words = senses.words
    words.observe(_pcm(700, 1200, 300), 16000, "tv")
    words.observe(_pcm(300, 2200, 300), 16000, "phone")
    words.observe(_pcm(130, 560, 300), 16000, "moon")
    words.bind_phrase("tv", [0, 0], count=2)
    words.bind_phrase("phone", [1, 1], count=2)
    words.expect_pair_understanding("tv", "phone", [0, 0, 1, 1], 2,
                                    now=time.time())
    eye = HabitatEye()
    eye.habitat.tv_on = False
    eye.habitat.phone_on = False
    eye.habitat.caregiver_auto = False
    action = multiword.component_repeat_action(
        [{"target": "tv", "text": "moon"},
         {"target": "phone", "text": "moon"}], enabled=True)
    eye.habitat.teacher_action(action)
    answer = ingest("sound", eye.hear(0.5).tobytes(),
                    {"device": "room", "sample_rate": 16000,
                     "channels": 1}) or {}
    assert answer.get("heard_units") == [2]
    assert words.social_confirmed == 0
    assert words.social_mismatches == 0
    assert words._expected_understanding is not None
    assert words._expected_understanding.get("confirmed_components") == []



def test_m1b_component_repeat_reverse_order_confirms_pair(
        tmp_path, monkeypatch):
    from core.habitat import HabitatEye
    monkeypatch.setenv("MULTIWORD_CONFIRM", "1")
    words, ingest = _fresh_room_long(tmp_path)
    words.expect_pair_understanding("tv", "phone", [0, 0, 1, 1], 2,
                                    now=time.time())
    eye = HabitatEye()
    eye.habitat.tv_on = False
    eye.habitat.phone_on = False
    eye.habitat.caregiver_auto = False
    action = multiword.component_repeat_action(
        [{"target": "phone", "text": "outside"},
         {"target": "tv", "text": "ball"}], enabled=True)
    eye.habitat.teacher_action(action)
    first = ingest("sound", eye.hear(0.5).tobytes(),
                   {"device": "room", "sample_rate": 16000,
                    "channels": 1}) or {}
    assert first.get("heard_units") == [1]
    assert words._expected_understanding.get("confirmed_components") == [1]
    second = ingest("sound", eye.hear(0.5).tobytes(),
                    {"device": "room", "sample_rate": 16000,
                     "channels": 1}) or {}
    assert second.get("heard_units") == [0]
    assert words.social_confirmed == 1
    assert words.social_mismatches == 0
    assert words._expected_understanding is None


def test_m1b_component_repeat_confirms_triple_over_three_chunks(
        tmp_path, monkeypatch):
    from core.habitat import HabitatEye
    monkeypatch.setenv("MULTIWORD_CONFIRM", "1")
    senses = SensorySystem(str(tmp_path / "senses"))
    pipeline = MemoryPipeline(data_dir=str(tmp_path / "memory"),
                              policy={"min_salience": -10.0})
    ingest = HostIngest(senses, pipeline, threading.RLock())
    words = senses.words
    words.observe(_pcm(700, 1200, 300), 16000, "tv")
    words.observe(_pcm(300, 2200, 300), 16000, "phone")
    words.observe(_pcm(1100, 2500, 300), 16000, "tv2")
    words.bind_phrase("tv", [0, 0], count=2)
    words.bind_phrase("phone", [1, 1], count=2)
    words.bind_phrase("tv2", [2, 2], count=2)
    words.expect_sequence_understanding(
        ["tv", "phone", "tv2"], [0, 0, 1, 1, 2, 2], [2, 4],
        now=time.time())
    eye = HabitatEye()
    eye.habitat.tv_on = False
    eye.habitat.phone_on = False
    eye.habitat.caregiver_auto = False
    action = multiword.component_repeat_action(
        [{"target": "tv", "text": "ball"},
         {"target": "phone", "text": "outside"},
         {"target": "tv", "text": "wave"}], enabled=True)
    eye.habitat.teacher_action(action)
    seen = []
    for index in range(3):
        answer = ingest("sound", eye.hear(0.5).tobytes(),
                        {"device": "room", "sample_rate": 16000,
                         "channels": 1}) or {}
        seen.append(answer.get("heard_units"))
        if index < 2:
            assert words.social_confirmed == 0
            assert words._expected_understanding is not None
            assert len(words._expected_understanding.get(
                "confirmed_components") or []) == index + 1
    assert seen == [[0], [1], [2]]
    assert words.social_confirmed == 1
    assert words.social_mismatches == 0
    assert words._expected_understanding is None


def test_m1b_quiet_listen_action_is_gated_and_bounded():
    assert multiword.quiet_listen_action(enabled=False) is None
    action = multiword.quiet_listen_action(seconds=0.1, enabled=True)
    assert action["action"] == "quiet_listen"
    assert action["seconds"] == 0.5
    action2 = multiword.quiet_listen_action(seconds=1.2, enabled=True)
    assert action2["seconds"] == 1.2


def test_m1b_quiet_listen_action_silences_room_only_when_enabled(
        monkeypatch):
    from core.habitat import Habitat, _vowel
    monkeypatch.delenv("MULTIWORD_CONFIRM", raising=False)
    hab = Habitat()
    hab.tv_on = True
    hab.phone_on = True
    hab.speak([{"cmd": "say", "f1": 700, "f2": 1200, "ms": 100}])
    action = multiword.quiet_listen_action(seconds=1.0, enabled=True)
    hab.teacher_action(action)
    assert getattr(hab, "_quiet_until", 0.0) == 0.0
    monkeypatch.setenv("MULTIWORD_CONFIRM", "1")
    hab.teacher_action(action)
    assert hab._quiet_until >= hab.time + 1.0
    assert hab.audio(0.5).dtype.name == "int16"
