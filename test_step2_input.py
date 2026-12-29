"""
The input half of STEP-2: perception reaching learning (OPEN-10).

OPEN-10 found that the main loop only slept - `learn_pattern` had no caller
anywhere in real running, so nothing grew. What to feed it was parked there
until perception was rebuilt; it was rebuilt on 2026-10-02/03, and this is
the wiring.

Two rulings are nailed down here.

An observation is learned from only when it was memorised. The pipeline's
salience gate already decides what is worth writing down, so a frame too
dull to remember is too dull to learn from: `learn_from` takes whatever
`MemoryPipeline.record` returned and does nothing at all with None. There
is no second threshold anywhere in the learning path.

What is learned is `last_induction`, never `what`. `what` is the flat list
of descriptors - that is content - while an induction key is a content-free
index into the ledger (OPEN-21 C, Quest L10: an index holds no specific
information and is agnostic to its contents). So a learned pattern reads
"this thing, then that thing" with a name for neither, which is the whole
of what DATA-7 asked for.

The sequence itself - the order - is the priority order an open-attention
frame was listed in (OPEN-21 A). Human statistical learning runs on
adjacent items and their transitional probabilities (Saffran, Aslin &
Newport 1996; Fiser & Aslin 2002; Turk-Browne, Jungé & Scholl 2005), and
`learn_pattern` learns adjacent pairs, so the shape matches.
"""

import os
import sys
from datetime import datetime

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import numpy as np
except ImportError:
    np = None

try:
    import cv2
except ImportError:
    cv2 = None

needs_cv2 = pytest.mark.skipif(cv2 is None, reason="opencv is not installed")
needs_numpy = pytest.mark.skipif(np is None, reason="numpy is not installed")

from core.host_ingest import HostIngest
from core.memory_pipeline import MemoryPipeline
from core.pure_learning import PureLearningSystem
from core.sensory import SensorySystem


def test_a_millisecond_capture_time_is_read_as_milliseconds():
    """
    The Android client sent epoch milliseconds while the host read seconds,
    so every phone frame looked like a clock from the future and was clamped
    to "now" - the offline backlog feature was switched off without a word
    (found 2026-10-31).  Both units are accepted now, and the client sends
    seconds.
    """
    from core.host_ingest import _capture_time

    now = datetime.now().timestamp()
    claimed = now - 3600
    from_seconds = _capture_time({"captured_at": claimed})
    from_millis = _capture_time({"captured_at": claimed * 1000.0})
    assert abs(from_seconds - claimed) < 2
    assert abs(from_millis - claimed) < 2
    # a clock claiming the future is still taken as now, not trusted
    assert _capture_time({"captured_at": (now + 3600) * 1000.0}) > now - 1


def _brain(tmp_path):
    return PureLearningSystem(str(tmp_path / "pure"))


def _entry():
    """Something that stands in for a record the pipeline accepted."""
    return {"key": "k", "kind": "seeing", "payload": {}, "salience": 0.9}


# ---------------------------------------------------------------------------
# The gate: memorised means learned from, dropped means nothing at all
# ---------------------------------------------------------------------------

def test_a_memorised_observation_is_learned_from(tmp_path):
    brain = _brain(tmp_path)

    brain.learn_from(_entry(), ["3", "7", "1"])

    # The sense is part of the stored key since 2026-10-29: "3" from the eye
    # and "3" from the ear are different things, and the table could not say
    # which was which.
    assert [(p["from"], p["to"]) for p in brain.patterns] == [
        ("seeing:3", "seeing:7"), ("seeing:7", "seeing:1")
    ]


def test_a_dropped_observation_teaches_nothing(tmp_path):
    """The pipeline says None; that is the whole of the decision."""
    brain = _brain(tmp_path)

    brain.learn_from(None, ["3", "7", "1"])

    assert brain.patterns == []


# ---------------------------------------------------------------------------
# The sequence: adjacent pairs, made of keys
# ---------------------------------------------------------------------------

def test_only_adjacent_pairs_are_learned(tmp_path):
    brain = _brain(tmp_path)

    brain.learn_from(_entry(), ["a", "b", "c", "d"])

    # Keys carry the sense since 2026-10-29; the adjacency rule is unchanged.
    assert [(p["from"], p["to"]) for p in brain.patterns] == [
        ("seeing:a", "seeing:b"), ("seeing:b", "seeing:c"),
        ("seeing:c", "seeing:d")]


def test_the_items_are_ledger_keys_and_never_descriptors(tmp_path):
    """
    A key is a content-free index - a short decimal string, nothing in it.

    This is the guard against the mistake OPEN-21 C exists to prevent:
    putting content, or a name for content, into what the bot remembers.
    """
    brain = _brain(tmp_path)
    keys = ["0", "3", "12"]

    brain.learn_from(_entry(), keys)

    for pattern in brain.patterns:
        for side in ("from", "to"):
            item = pattern[side]
            assert isinstance(item, str)
            # A sense prefix, then the index: the prefix says which ledger
            # (2026-10-29), the number is still content-free.  Nothing here
            # names the thing that was seen or heard.
            assert item.startswith("seeing:")
            assert item.split(":", 1)[1].isdigit()
            assert item.split(":", 1)[1] in keys


def test_meeting_a_pair_again_rehearses_instead_of_duplicating(tmp_path):
    """A repeat is a rehearsal - it moves the clock, it does not add a row."""
    brain = _brain(tmp_path)

    brain.learn_from(_entry(), ["3", "7"])
    before = brain.patterns[0]["learned_at"]
    brain.learn_from(_entry(), ["3", "7"])

    assert len(brain.patterns) == 1
    assert brain.patterns[0]["learned_at"] >= before


# ---------------------------------------------------------------------------
# Both eyes share one rule
# ---------------------------------------------------------------------------

def _frame():
    """Something with an object in it, so induction has a region to file."""
    frame = np.zeros((96, 96, 3), dtype=np.uint8)
    frame[20:70, 20:70] = (0, 255, 0)
    return frame


@needs_numpy
def test_a_wrong_clock_is_counted_not_stored(tmp_path):
    """
    The host has to pick a time when a device's clock is wrong, but a memory
    should not carry the device's claim and the correction beside it: a person
    remembers when something happened, not what a device said it was
    (Friedman 1993; DATA-5).  The correction is a count for the operator.
    """
    import time

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)

    tone = (np.sin(2 * np.pi * 440 * np.arange(3200) / 16000.0) * 8000)
    now = time.time()
    ingest("sound", tone.astype("<i2").tobytes(),
           {"sample_rate": 16000, "captured_at": now + 86400})

    assert ingest.clock_adjustments == 1
    entry = pipeline.consciousness[0] if pipeline.consciousness else pipeline.recent[0]
    assert entry["when_first"] <= time.time() + 1
    assert "captured_at_raw" not in entry


@needs_cv2
def test_a_device_frame_reaches_the_learner_the_same_way_a_local_one_does(tmp_path):
    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    senses = SensorySystem(str(tmp_path / "senses"))
    learned = []

    ingest = HostIngest(
        senses, pipeline,
        learn=lambda entry, keys, surprise=None: learned.append(
            (entry is not None, list(keys))),
    )

    ok, buffer = cv2.imencode(".jpg", _frame())
    assert ok
    ingest("vision", buffer.tobytes(), {"device": "cam"})

    assert learned, "a frame the pipeline memorised must reach the learner"
    recorded, keys = learned[0]
    assert recorded is True
    assert keys == senses.seeing.last_induction


@needs_cv2
def test_jpeg_dimensions_are_read_before_decoding():
    """The 12 MP ceiling used to be applied after imdecode - after the memory
    was already spent (2026-10-31)."""
    from core.host_ingest import _jpeg_frame_size

    frame = np.zeros((37, 53, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", frame)
    assert ok
    assert _jpeg_frame_size(buffer.tobytes()) == (53, 37)
    assert _jpeg_frame_size(b"not a jpeg") is None


@needs_cv2
@needs_numpy
def test_a_jpeg_header_claiming_too_many_pixels_is_refused(tmp_path):
    from core.host_ingest import MAX_FRAME_PIXELS
    from core.uplink import UplinkError

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)

    side = int((MAX_FRAME_PIXELS) ** 0.5) + 100
    body = (b"\xff\xd8"
            + b"\xff\xc0" + (17).to_bytes(2, "big") + b"\x08"
            + side.to_bytes(2, "big") + side.to_bytes(2, "big")
            + b"\x03" + b"\x01\x11\x00" * 3
            + b"\xff\xd9")
    with pytest.raises(UplinkError) as caught:
        ingest("vision", body, {"device": "cam"})
    assert caught.value.status == 413


@needs_numpy
def test_my_own_voice_is_not_an_observation(tmp_path):
    """
    A person recognises their own voice and does not file it as something the
    world said.  Until 2026-10-31 only the word learner made that distinction;
    the sound still reached the auditory ledger and memory.
    """
    import time

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)

    before = len(senses.hearing.auditory_ledger)
    senses.words.is_self = lambda vector, now=None: True
    tone = (np.sin(2 * np.pi * 440 * np.arange(3200) / 16000.0) * 8000)
    answer = ingest("sound", tone.astype("<i2").tobytes(),
                    {"sample_rate": 16000})

    assert answer.get("self") is True
    assert answer.get("recorded") is False
    assert pipeline.total_recorded == 0
    assert len(senses.hearing.auditory_ledger) == before


@needs_cv2
def test_a_host_ingest_with_no_learner_left_in_place_still_works(tmp_path):
    """`learn` defaults to None, so the server does not have to have one."""
    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)

    ok, buffer = cv2.imencode(".jpg", _frame())
    assert ok
    answer = ingest("vision", buffer.tobytes(), {"device": "cam"})

    assert answer["channel"] == "vision"
    assert answer["recorded"] is True


@needs_cv2
def test_a_frame_that_decodes_too_large_is_refused(tmp_path):
    """
    The body limit is 8 MB of JPEG; a JPEG compresses roughly 10:1, so one
    can decode into hundreds of megabytes of pixels before any of the seeing
    code runs (found 2026-10-31).
    """
    from core.host_ingest import MAX_FRAME_PIXELS
    from core.uplink import UplinkError

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)

    # just over the cap, and cheap to encode because it is flat
    side = int((MAX_FRAME_PIXELS / 3) ** 0.5) + 8
    frame = np.zeros((side, side * 3, 3), dtype=np.uint8)
    ok, buffer = cv2.imencode(".jpg", frame)
    assert ok
    with pytest.raises(UplinkError) as caught:
        ingest("vision", buffer.tobytes(), {"device": "cam"})
    assert caught.value.status == 413


def test_stereo_audio_is_mixed_down_and_a_wrong_rate_is_refused(tmp_path):
    """
    `X-Channels` was parsed and never read, so a stereo client was analysed as
    mono (every frequency doubled); and a missing or odd sample rate was taken
    as 44.1 kHz (found 2026-10-31).
    """
    from core.uplink import UplinkError

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)

    frames = np.zeros((200, 2), dtype="<i2")
    frames[:, 0] = 4000
    frames[:, 1] = -4000
    # opposite channels cancel: the host hears silence, which is the proof
    # that it mixed them instead of reading 400 interleaved samples as mono
    answer = ingest("sound", frames.tobytes(),
                    {"sample_rate": 44100, "channels": 2})
    assert answer.get("silence") is True

    tone = np.full(400, 3000, dtype="<i2")
    with pytest.raises(UplinkError) as caught:
        ingest("sound", tone.tobytes(), {"sample_rate": 11000})
    assert caught.value.status == 400

    with pytest.raises(UplinkError) as caught:
        ingest("sound", tone.tobytes(), {"sample_rate": 16000, "channels": 3})
    assert caught.value.status == 400


@needs_numpy
def test_real_own_voice_is_self_and_frees_the_teacher_repeat_to_confirm(tmp_path):
    """
    The host self gate must use the syllable profile's F1/F2, consume the
    armed self target once, and leave the pending word for the caregiver's
    contingent repeat.  Previously the gate passed an 11-value hearing stream
    descriptor to Words.is_self, which expected a 10-value profile vector:
    the own voice was filed as external, self-confirmed the pending word, and
    the self target was never consumed on the host path.
    """
    import time

    from core.habitat import _vowel

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)
    words = senses.words

    def pcm(f1, f2, ms=300):
        samples = _vowel(f1, f2, ms)
        return (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")

    def buffer(samples):
        out = np.zeros(8000, dtype=np.int16)
        take = min(len(out), len(samples))
        out[:take] = samples[:take]
        return out.tobytes()

    ball = pcm(700.0, 1200.0, 300)
    words.observe(ball, 16000, "cup")
    assert len(words.templates) == 1
    unit = 0
    words.scenes["cup"] += 10
    words.units[unit] += 10
    words.pairs[(unit, "cup")] += 10
    words.bind_phrase("cup", [unit], count=2)
    part = words.render(unit)
    now = time.time()
    words.expect_self(part["f1"], part["f2"], now=now, window=5.0)
    words.expect_understanding("cup", [unit], now=now)
    template_before = words.templates[unit].copy()

    own = pcm(part["f1"], part["f2"], 250)
    answer = ingest("sound", buffer(own), {"sample_rate": 16000})
    assert answer.get("self") is True
    assert answer.get("recorded") is False
    assert pipeline.total_recorded == 0
    assert words.social_confirmed == 0
    assert words.social_mismatches == 0
    assert words.expected_self() is None
    assert np.array_equal(words.templates[unit], template_before)
    # Diagnostics report real formants, not harmonicity/F0.
    assert 500.0 < float(answer["heard_f1"]) < 900.0
    assert 900.0 < float(answer["heard_f2"]) < 1500.0

    # The caregiver now says the same word: it is external, confirms the
    # pending word, and does not undo it as a correction.
    answer2 = ingest("sound", buffer(ball), {"sample_rate": 16000})
    assert not answer2.get("self")
    assert words.social_confirmed == 1
    assert words.social_mismatches == 0
    assert words._expected_understanding is None


@needs_numpy
def test_own_voice_through_host_ingest_still_moves_the_imitation_offset(tmp_path):
    import time

    from core.habitat import _vowel

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)
    words = senses.words
    ball = (np.clip(_vowel(700.0, 1200.0, 300), -1.0, 1.0)
            * 32767).astype("<i2")
    words.observe(ball, 16000, "tv")
    unit = 0
    target_f1, target_f2 = words.target_formants(unit)
    heard_f1, heard_f2 = target_f1 - 100.0, target_f2 - 200.0
    now = time.time()
    words.expect_imitation(unit, target_f1, target_f2, now=now, window=6.0)
    words.expect_self(heard_f1, heard_f2, now=now, window=5.0)
    own = (np.clip(_vowel(heard_f1, heard_f2, 250), -1.0, 1.0)
           * 32767).astype("<i2")
    buf = np.zeros(8000, dtype=np.int16)
    buf[:min(len(buf), len(own))] = own[:len(buf)]
    answer = ingest("sound", buf.tobytes(), {"sample_rate": 16000})
    assert answer.get("self") is True
    assert words.imitation_attempts == 1
    assert words.last_imitation is not None
    assert abs(words.motor.get(unit, [0.0, 0.0])[0]) > 0.0


@needs_numpy
def test_two_syllable_own_voice_tail_is_self_and_teacher_repeat_confirms(tmp_path):
    import time

    from core.habitat import _vowel

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)
    words = senses.words

    def pcm(f1, f2, ms=300):
        samples = _vowel(f1, f2, ms)
        return (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")

    ball = pcm(700.0, 1200.0, 300)
    words.observe(ball, 16000, "cup")
    unit = 0
    words.scenes["cup"] += 10
    words.units[unit] += 10
    words.pairs[(unit, "cup")] += 10
    words.bind_phrase("cup", [unit, unit], count=2)
    part = words.render(unit)
    own = np.concatenate([
        pcm(part["f1"], part["f2"], 250),
        np.zeros(int(16000 * 0.09), dtype=np.int16),
        pcm(part["f1"], part["f2"], 250),
        np.zeros(int(16000 * 0.25), dtype=np.int16),
    ])
    now = time.time()
    words.expect_self(part["f1"], part["f2"], now=now, window=5.0)
    words.expect_self(part["f1"], part["f2"], now=now, window=5.0)
    words.expect_understanding("cup", [unit, unit], now=now)
    c1 = own[:8000]
    c2 = np.pad(own[8000:16000], (0, 8000))
    a1 = ingest("sound", c1.tobytes(), {"sample_rate": 16000})
    a2 = ingest("sound", c2.tobytes(), {"sample_rate": 16000})
    assert a1.get("self") is True and a2.get("self") is True
    assert pipeline.total_recorded == 0
    assert words.social_confirmed == 0
    assert words.social_mismatches == 0
    assert words._expected == []
    assert words._expected_understanding is not None

    buf = np.zeros(8000, dtype=np.int16)
    buf[:min(len(buf), len(ball))] = ball[:len(buf)]
    a3 = ingest("sound", buf.tobytes(), {"sample_rate": 16000})
    assert not a3.get("self")
    assert words.social_confirmed == 1
    assert words.social_mismatches == 0


@needs_numpy
def test_neural_ear_self_target_is_self_without_polluting_templates(tmp_path):
    import time

    from core.habitat import _vowel

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)
    words = senses.words

    def pcm(f1, f2, ms=300):
        samples = _vowel(f1, f2, ms)
        return (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")

    def buffer(samples):
        out = np.zeros(8000, dtype=np.int16)
        take = min(len(out), len(samples))
        out[:take] = samples[:take]
        return out.tobytes()

    ball = pcm(700.0, 1200.0, 300)
    words.observe(ball, 16000, "cup")
    assert len(words.templates) == 1
    unit = 0
    words.scenes["cup"] += 10
    words.units[unit] += 10
    words.pairs[(unit, "cup")] += 10
    words.bind_phrase("cup", [unit], count=2)
    part = words.render(unit)
    template_before = [np.array(t, copy=True) for t in words.templates]
    words.neural_profile = lambda samples, rate: np.array(
        words.templates[unit], copy=True)
    now = time.time()
    words.expect_self(part["f1"], part["f2"], now=now, window=5.0,
                      ear="neural")
    words.expect_understanding("cup", [unit], now=now)
    own = pcm(part["f1"], part["f2"], 250)
    answer = ingest("sound", buffer(own), {"sample_rate": 16000})
    assert answer.get("self") is True
    assert answer.get("recorded") is False
    assert pipeline.total_recorded == 0
    assert words.social_confirmed == 0
    assert words.social_mismatches == 0
    assert words.expected_self() is None
    assert len(words.templates) == len(template_before)
    for before, after in zip(template_before, words.templates):
        assert np.array_equal(after, before)

    # The caregiver's default-ear repeat is external and confirms the word.
    answer2 = ingest("sound", buffer(ball), {"sample_rate": 16000})
    assert not answer2.get("self")
    assert words.social_confirmed == 1
    assert words.social_mismatches == 0
    assert words._expected_understanding is None
