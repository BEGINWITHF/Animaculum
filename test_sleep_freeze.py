"""
Sleep freezes learning, and a pause in the ledger can be put back.

What this is about (found 2026-10-29 by reading the state of the running
bot, not by reading the code):

    PIPE-4 says a sleeping bot keeps sensing but does not memorise.
    IO-6 says a category - simulation, what, times_seen - *is* a memory.
    Perception ran before the gate, so the category ledger was written and
    saved by the time the gate said no.  One night grew five new categories
    in five minutes (10:14:10, 10:14:29, 10:14:46, 10:14:47, 10:17:12) while
    every one of those frames was counted as `dropped_asleep`.

The gate cannot simply move in front of perception: a startle needs the
salience, and the salience is read off the induction.  So the induction is
journalled and, when the observation is dropped, undone.

Run:
    python -m pytest test_sleep_freeze.py -v
"""

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import numpy as np
except ImportError:                     # pragma: no cover
    np = None

try:
    import cv2
except ImportError:                     # pragma: no cover
    cv2 = None

needs_cv2 = pytest.mark.skipif(cv2 is None, reason="opencv is not installed")
needs_numpy = pytest.mark.skipif(np is None, reason="numpy is not installed")

from core import categories                  # noqa: E402
from core.host_ingest import HostIngest      # noqa: E402
from core.memory_pipeline import MemoryPipeline      # noqa: E402
from core.pure_learning import PureLearningSystem    # noqa: E402
from core.sensory import SensorySystem       # noqa: E402


# ---------------------------------------------------------------------------
# The journal itself
# ---------------------------------------------------------------------------

def test_undo_removes_a_category_that_was_created():
    ledger = {}
    journal = categories.begin()

    key, _ = categories.induct([0.1, 0.2], ledger, 0, journal=journal)
    assert key in ledger

    assert categories.undo(journal, ledger) == 0
    assert ledger == {}


def test_undo_restores_a_category_that_was_joined():
    ledger = {}
    categories.induct([0.1, 0.2], ledger, 0)
    before = json.loads(json.dumps(ledger))

    journal = categories.begin()
    categories.induct([0.1, 0.2], ledger, 1, journal=journal)
    assert ledger["0"]["times_seen"] == 2

    categories.undo(journal, ledger)
    assert ledger == before


def test_two_frames_can_be_undone_independently():
    """One journal per observation, so undoing one never eats another."""
    ledger = {}
    first = categories.begin()
    categories.induct([0.9, 0.9], ledger, 0, journal=first)

    second = categories.begin()
    categories.induct([0.1, 0.1], ledger, 1, journal=second)
    assert len(ledger) == 2

    categories.undo(second, ledger)
    assert len(ledger) == 1
    assert "0" in ledger


# ---------------------------------------------------------------------------
# The rule, through the real ingest path
# ---------------------------------------------------------------------------

def _frame():
    """Something with an object in it, so induction has a region to file."""
    frame = np.zeros((160, 160, 3), dtype=np.uint8)
    frame[40:110, 40:110] = (0, 255, 0)
    return frame


@needs_cv2
def test_a_frame_thrown_away_in_sleep_leaves_no_category(tmp_path):
    """The whole point: no memory, no category."""
    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"))
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)
    pipeline.asleep = True

    ok, buffer = cv2.imencode(".jpg", _frame())
    assert ok
    answer = ingest("vision", buffer.tobytes(), {"device": "cam"})

    assert answer["recorded"] is False
    assert senses.seeing.known_objects == {}
    assert senses.seeing.last_induction == [] or senses.seeing.known_objects == {}
    assert pipeline.stats()["total_dropped_asleep"] == 1


@needs_cv2
def test_the_next_frame_is_judged_against_an_untouched_ledger(tmp_path):
    """
    A dropped frame must not make the next one look familiar.

    This is the damage the leak did quietly: every thrown-away frame still
    moved `times_seen`, so by morning the ledger said things had been met
    hundreds of times when the bot had never remembered them once.
    """
    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"))
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)
    seen = []

    original = senses.seeing._induct

    def spy(descriptor):
        key = original(descriptor)
        seen.append(key)
        return key

    senses.seeing._induct = spy
    pipeline.asleep = True

    ok, buffer = cv2.imencode(".jpg", _frame())
    assert ok
    ingest("vision", buffer.tobytes(), {"device": "cam"})
    first_keys = list(seen)

    ingest("vision", buffer.tobytes(), {"device": "cam"})
    second_keys = list(seen)[len(first_keys):]

    # The second frame met nothing, because the first left nothing behind:
    # its key was issued fresh rather than joining a row from the dropped
    # frame.
    assert first_keys == second_keys


@needs_cv2
def test_a_startling_frame_keeps_what_it_learned(tmp_path, monkeypatch):
    """
    The gate is not the only thing asleep does.  A severe enough observation
    wakes the bot (OPEN-18b) *and* is recorded - and then the induction must
    stand, or the very frame that woke it would leave no trace of itself.
    """
    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"))
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)
    pipeline.asleep = True

    # A frame cannot easily be made to clear 0.8 with the real salience
    # function (it needs several brand-new regions at once), so this test
    # asserts the wiring: whatever the salience says, a recorded observation
    # keeps its induction.
    monkeypatch.setattr("core.host_ingest.visual_salience",
                        lambda *a, **k: 0.95)

    ok, buffer = cv2.imencode(".jpg", _frame())
    assert ok
    answer = ingest("vision", buffer.tobytes(), {"device": "cam"})

    assert answer["recorded"] is True
    assert pipeline.stats()["startle_count"] == 1
    assert pipeline.asleep is False
    assert senses.seeing.known_objects != {}


@needs_numpy
def test_a_sound_thrown_away_in_sleep_leaves_no_category(tmp_path):
    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"))
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)
    pipeline.asleep = True

    rate = 44100
    t = np.arange(rate, dtype=np.float64) / rate
    samples = (np.sin(2 * np.pi * 440 * t) * 12000).astype("<i2")

    answer = ingest("sound", samples.tobytes(),
                    {"device": "mic", "sample_rate": rate, "channels": 1})

    assert answer["recorded"] is False
    assert senses.hearing.auditory_ledger == {}


# ---------------------------------------------------------------------------
# Learning keys carry the sense
# ---------------------------------------------------------------------------

def test_the_eye_and_the_ear_do_not_share_a_key(tmp_path):
    brain = PureLearningSystem(str(tmp_path / "pure"))

    brain.learn_from({"kind": "seeing"}, ["0", "1"])
    brain.learn_from({"kind": "hearing"}, ["0", "1"])

    pairs = {(p["from"], p["to"]) for p in brain.patterns}
    assert pairs == {("seeing:0", "seeing:1"), ("hearing:0", "hearing:1")}


def test_an_older_table_is_dropped_because_it_can_not_be_read(tmp_path):
    """
    Rows written before 2026-10-29 say "0 -> 1" without saying which sense.
    There is no honest migration: the information is not in the file.
    """
    data = str(tmp_path / "pure")
    os.makedirs(data, exist_ok=True)
    with open(os.path.join(data, "learning_state.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"patterns": [{"from": "0", "to": "1",
                                 "learned_at": "2026-10-29T10:00:00"}],
                   "last_updated": "2026-10-29T10:00:00"}, fh)

    brain = PureLearningSystem(data)
    assert brain.patterns == []


def test_the_table_is_written_with_its_format(tmp_path):
    brain = PureLearningSystem(str(tmp_path / "pure"))
    brain.learn_from({"kind": "seeing"}, ["0", "1"])

    with open(os.path.join(str(tmp_path / "pure"), "learning_state.json"),
              encoding="utf-8") as fh:
        state = json.load(fh)
    assert state["format"] == 2


# ---------------------------------------------------------------------------
# The ledger no longer waits for sleep to be written
# ---------------------------------------------------------------------------

def test_the_ledger_can_be_saved_without_a_sleep_pass(tmp_path):
    """
    `_save` used to be reachable only from `sleep()`.  A kill between passes
    lost everything since the last one - up to 90 minutes - and the restart
    script never said so (2026-10-29).
    """
    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    pipeline.record("seeing", {"what": [[1.0, 0.0]]}, salience=0.9)

    path = os.path.join(str(tmp_path / "mem"), "pipeline_state.json")
    assert not os.path.exists(path)

    pipeline.save()

    assert os.path.exists(path)
    with open(path, encoding="utf-8") as fh:
        state = json.load(fh)
    assert state["total_recorded"] == 1
