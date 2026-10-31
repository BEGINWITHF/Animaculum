"""
A day, simulated - the closest thing to the day wiki/Status says is next.

DATA-1 says a demo is followed by a day spent with the bot, and that needs
a camera, a microphone and a person in the room, none of which a test run
has.  So this is the honest stand-in: one day's worth of seeing and hearing
pushed through the whole path at once - perception, the gate, the event
model, learning, sleep, forgetting - and then the promises the content
clauses make, checked against what actually landed on disk.

What it is really guarding:

  DATA-5  a saved field must be something a person could have
  DATA-7  no natural language may reach memory
  IO-6    a signal is spent in the perceiving of it, not kept
  OPEN-15 the layers stay inside their budgets, or sleep never prunes

A soak test cannot prove the bot is interesting.  It can prove that a day
of running does not quietly start storing words, or grow without end.
"""

import json
import os
import sys
import time
from pathlib import Path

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

needs_vision = pytest.mark.skipif(
    np is None or cv2 is None, reason="needs numpy and opencv")

from core.memory_pipeline import MemoryPipeline, audio_salience, visual_salience
from core.pure_learning import PureLearningSystem
from core.sensory import SensorySystem


# Field names that must not appear anywhere the bot writes *content* down.
# Every one was removed by a clause, not by taste.
#
# The line being drawn is one and the same in all three cases: a **content
# record** - an episode, or a category the bot has met - carries what was
# there and how often it was met, and nothing the system computes about its
# own bookkeeping.  A **system state file** carries the body's own condition
# and the working scores used to choose what to rehearse, because those are
# the system being awake, not a memory of the world.
#
#   DATA-5   memory_strength: a score about the record, not about the world
#   IO-6     the word-keyed ledgers and their cochlear patterns
#   DATA-7   the word lists themselves
FORBIDDEN_FIELDS = {
    # DATA-7 reading A - a person keeps no word list
    "word_to_index", "index_to_word", "word_frequency", "vocabulary_size",
    "concepts", "meaning_network", "prediction_network",
    # IO-6 / DATA-7 - the word-keyed hearing ledgers and the text path
    "words_recognized", "known_sounds", "auditory_memory",
    "sound_frequencies", "sensory_history",
    # DATA-5 - engineering parameters removed from content records
    "memory_strength", "objects_recognized",
}

# What episodes.py rules out of the long-term record by name, and what the
# pipeline must therefore never hand it: times_seen, memory_strength,
# salience.  In the working layers salience is allowed - it is how the
# system picks what to replay, and that is selection, not content - but an
# episode is the content.
FORBIDDEN_IN_AN_EPISODE = {"times_seen", "memory_strength", "salience",
                           "hits"}


def _frame(cycle):
    """A frame with something in it, moving a little each cycle."""
    frame = np.full((120, 160, 3), 40, dtype=np.uint8)
    x = 8 + (cycle * 7) % 96
    cv2.rectangle(frame, (x, 34), (x + 44, 86), (0, 220, 0), -1)
    if cycle % 5 == 0:
        # Something that is only sometimes there, so the event model has a
        # reason to cut early sometimes and not others.
        cv2.circle(frame, (136, 22), 14, (0, 0, 230), -1)
    return frame


def _sound(cycle, rate=44100, seconds=0.35):
    t = np.arange(int(rate * seconds)) / float(rate)
    frequency = 300.0 + (cycle % 6) * 260.0
    wave = np.sin(2.0 * np.pi * frequency * t) * 18000.0
    return np.clip(wave, -32768, 32767).astype(np.int16)


def _every_saved_file(root):
    for path in Path(root).rglob("*.json"):
        with open(path, encoding="utf-8") as handle:
            yield path, json.load(handle)


def _walk_keys(node, found):
    if isinstance(node, dict):
        for key, value in node.items():
            found.add(key)
            _walk_keys(value, found)
    elif isinstance(node, list):
        for item in node:
            _walk_keys(item, found)


def _leaves_are_numbers(node, where="payload"):
    """IO-6 / DATA-7: the content memory holds is numbers, and nothing else.

    Keys are walked through rather than checked: a key is schema, which is
    how the system talks about itself, and `FORBIDDEN_FIELDS` above is what
    governs those.  What `what` holds may not have a word in it - that is
    DATA-7 reading A at the level of the payload rather than the field.
    """
    if isinstance(node, bool) or node is None:
        return
    if isinstance(node, (int, float)):
        return
    if isinstance(node, dict):
        for key, value in node.items():
            _leaves_are_numbers(value, f"{where}.{key}")
        return
    if isinstance(node, list):
        for item in node:
            _leaves_are_numbers(item, where)
        return
    raise AssertionError(
        f"{where} holds a {type(node).__name__} where a number belongs: {node!r}")


@needs_vision
def test_a_simulated_day_stays_inside_every_clause(tmp_path):
    senses = SensorySystem(str(tmp_path / "senses"))
    brain = PureLearningSystem(str(tmp_path / "brain"))
    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})

    # The same registration main.py does - without importing main.py, which
    # builds the real brain at module level and would write into data/.
    pipeline.register("hearing", forget=senses.hearing.forget_pass)
    pipeline.register("seeing", forget=senses.seeing.forget_pass)
    pipeline.register("learning", forget=brain.forget_pass)
    pipeline.register("sensory", forget=senses.forget_pass)

    # A real clock, not a synthetic one.  The pipeline seeds `state_since`
    # from the wall clock, so mixing the two makes every duration in the
    # sleep report negative; and promotion needs an entry a day old
    # (PROMOTE_MIN_AGE_S = 86400), which a clock starting at 1000 can never
    # honestly reach.
    start = time.time()
    cycles = 200

    for cycle in range(cycles):
        now = start + cycle * 60.0          # one observation a minute

        observation = senses.see_frame(_frame(cycle), source="soak")
        entry = pipeline.record(
            "seeing",
            {"what": observation["analysis"].get("what") or []},
            salience=visual_salience(senses.seeing.last_induction,
                                     senses.seeing.known_objects),
            now=now,
        )
        brain.learn_from(entry, senses.seeing.last_induction)

        samples = _sound(cycle)
        heard = senses.hearing.hear_samples(samples)
        entry = pipeline.record(
            "hearing",
            {"what": (heard or {}).get("what") or []},
            salience=audio_salience(
                float(np.abs(samples).mean()) / 32768.0),
            now=now,
        )
        brain.learn_from(entry, senses.hearing.last_induction)

    # Two nights.  The first is the earliest an entry can become old enough
    # for promotion (PROMOTE_MIN_AGE_S is a day); the second is when the
    # curve has had a full day to act on the cache.  Sleeping once tests
    # neither.
    first_night = pipeline.sleep(now=start + 30 * 3600, reason="day one")
    assert first_night["since_last_pass_s"] > 0
    after_first = len(pipeline.recent)

    pipeline.sleep(now=start + 54 * 3600, reason="day two")
    after_second = len(pipeline.recent)

    # --- OPEN-15: every store is inside its budget -------------------------
    assert len(senses.seeing.things_seen) <= 600
    assert len(senses.seeing.known_objects) <= 500
    assert len(senses.hearing.auditory_ledger) <= 400
    assert len(brain.patterns) <= 2000
    assert len(pipeline.consciousness) <= 6

    # Measured, not assumed: `recent` is soft-capped on purpose (OPEN-15 D
    # - no hard eviction, the load joins the decay) and the floor takes
    # ~112 days to reach with no load at all (`accessibility` in
    # parameter-values section 3), so two nights will prune nothing.  What
    # empties the cache on a night is promotion: entries replayed while
    # asleep and a day old are handed to long term instead.  Half the
    # observations here were - and only half, because the rest had stopped
    # being novel and were never replayed.
    assert after_first < cycles * 2, (
        "sleep handed nothing to long term - the cache only ever grows")
    assert after_second <= after_first

    # --- and three layers really are three ---------------------------------
    assert pipeline.episodes.count() > 0, (
        "nothing ever reached long term: replay and PROMOTE_MIN_AGE_S "
        "between them handed over nothing, so the third layer is a fiction")

    # --- and the day was not empty, which would make every claim above moot
    assert brain.patterns, "a day with nothing learned in it tests nothing"
    assert senses.seeing.known_objects, "seeing met nothing all day"
    assert senses.hearing.auditory_ledger, "hearing met nothing all day"
    assert pipeline.segments, "no event was ever delimited"

    # --- IO-6 / DATA-7 / DATA-5, checked against the bytes on disk ---
    keys_seen = set()
    for path, state in _every_saved_file(tmp_path):
        _walk_keys(state, keys_seen)

    banned = FORBIDDEN_FIELDS & keys_seen
    assert not banned, f"fields a clause removed are on disk again: {banned}"

    # And the content itself: every leaf of what the mind carries is a
    # number.  A word in here would be DATA-7 failing at the level of the
    # payload rather than the schema.
    for entry in list(pipeline.consciousness) + list(pipeline.recent):
        _leaves_are_numbers(entry.get("payload"))

    # And the one place episodes.py already drew this line: an episode is
    # content, so it may not be handed the system's own bookkeeping.
    for episode in pipeline.episodes.episodes:
        banned = FORBIDDEN_IN_AN_EPISODE & set(episode)
        assert not banned, f"an episode carries {banned}"
