"""
The first output: prosody, and the one route that carries it back.

Design clause CAP-9 (2026-10-30).  What is being tested:

    a voice exists, and it is driven by the body, not by a script
    it does not repeat itself into a smoke alarm
    a command that nobody collects expires instead of arriving late

Run:
    python -m pytest test_voice.py -v
"""

import json
import os
import sys
import time
import urllib.error
import urllib.request

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import parameters as P
from core.body import Body
from core.memory_pipeline import MemoryPipeline
from core.uplink import COMMANDS_PATH, ObservationServer
from core.voice import CALLS, Voice

TOKEN = "a-token-nobody-could-guess"


def pipeline_in(tmp_path):
    """A pipeline with no history - the local data/ has startles in it."""
    return MemoryPipeline(data_dir=str(tmp_path / "mem"))


def calm():
    body = Body(now=0.0)
    body.engaged(0.0)              # not bored
    return body


def tired(seconds=900.0):
    body = Body(now=0.0)
    t = 0.0
    while t < seconds:
        t += 1.0
        body.work(t, amount=2.0)
    body.engaged(t)                # isolate fatigue from boredom
    return body, t


def test_a_calm_bot_says_nothing(tmp_path):
    voice = Voice()
    assert voice.consider(pipeline_in(tmp_path), calm(), 0.0) is None


def test_a_startle_makes_it_cry_out(tmp_path):
    pipeline = pipeline_in(tmp_path)
    voice = Voice()
    voice.consider(pipeline, calm(), 0.0)      # first cycle sets the baseline

    pipeline.startle_count = 1
    call = voice.consider(pipeline, calm(), 100.0)

    assert call is not None
    assert call["cmd"] == "tone"
    assert call["call"] == "startle"
    assert call["notes"]


def test_it_does_not_repeat_the_same_call_immediately(tmp_path):
    """A creature that says the same thing every second is a smoke alarm."""
    pipeline = pipeline_in(tmp_path)
    voice = Voice()
    voice.consider(pipeline, calm(), 0.0)

    pipeline.startle_count = 1
    assert voice.consider(pipeline, calm(), 100.0) is not None

    pipeline.startle_count = 2
    assert voice.consider(pipeline, calm(), 101.0) is None


def test_fatigue_has_its_own_call(tmp_path):
    pipeline = pipeline_in(tmp_path)
    body, now = tired()
    assert body.fatigue(now) >= P.VOICE_FATIGUE_AT

    call = Voice().consider(pipeline, body, now)

    assert call is not None
    assert call["call"] == "tired"
    # Lower than the startle: tired is a sigh, not a gasp.
    assert max(n[0] for n in call["notes"]) < min(
        n[0] for n in CALLS["startle"]["notes"] if n[0] > 0)


def test_boredom_has_its_own_call(tmp_path):
    pipeline = pipeline_in(tmp_path)
    body = Body(now=0.0)
    now = 10 * P.BOREDOM_RISE_S
    assert body.boredom(now) >= P.VOICE_BOREDOM_AT

    call = Voice().consider(pipeline, body, now)

    assert call is not None
    assert call["call"] == "bored"


def test_a_sleeping_bot_does_not_chat(tmp_path):
    """It may cry out from a startle, but boredom and fatigue are waking states."""
    pipeline = pipeline_in(tmp_path)
    pipeline.asleep = True
    body = Body(now=0.0)
    now = 10 * P.BOREDOM_RISE_S
    assert body.boredom(now) >= P.VOICE_BOREDOM_AT

    assert Voice().consider(pipeline, body, now) is None


def test_every_call_is_logged_with_the_state_that_caused_it(tmp_path):
    """The panel shows the voice without a phone: the log is the receipt."""
    pipeline = pipeline_in(tmp_path)
    body, now = tired()
    voice = Voice()

    voice.consider(pipeline, body, now)

    assert len(voice.log) == 1
    entry = voice.log[0]
    assert entry["call"] == "tired"
    assert entry["fatigue"] >= P.VOICE_FATIGUE_AT
    assert entry["notes"]
    assert entry["asleep"] is False


def test_the_log_is_bounded(tmp_path):
    pipeline = pipeline_in(tmp_path)
    voice = Voice()
    for i in range(40):
        voice._record("bored", 1000.0 + i, Body(now=0.0), pipeline)
    assert len(voice.log) == 20


class RankedWords:
    """Just enough of Words for the phrase rule: a ranking and a render."""

    def __init__(self, rows):
        self.rows = rows

    def guess(self, scene, top=3):
        return self.rows[:top]

    def render(self, unit):
        return {"f1": 300 + 100 * unit, "f2": 900 + 200 * unit,
                "f3": 2500, "bands": []}


def units_of(calls):
    return [c.get("unit") for c in calls if c["cmd"] == "say"]


def test_a_dominant_sound_is_reduplicated():
    """The first canonical shape: the same syllable twice (MacNeilage 2000)."""
    words = RankedWords([(6.0, 0, 10), (1.0, 1, 5)])
    calls = Voice().name(words, "cup", 100.0)
    assert units_of(calls) == [0, 0]
    assert [c["cmd"] for c in calls] == ["say", "tone", "say", "tone"]


def test_two_close_sounds_make_a_variegated_phrase():
    """Two distinct units is de Boer's contrast condition for an inventory."""
    words = RankedWords([(3.0, 0, 10), (2.8, 1, 5)])
    calls = Voice().name(words, "cup", 100.0)
    assert units_of(calls) == [0, 1]


def test_three_close_sounds_make_a_three_syllable_phrase():
    """Smith et al. 1989 / Mitchell & Kent 1990: variegated babble runs longer."""
    words = RankedWords([(3.0, 0, 10), (2.8, 1, 5), (2.7, 2, 4)])
    calls = Voice().name(words, "cup", 100.0)
    assert units_of(calls) == [0, 1, 2]


def test_a_weak_third_sound_does_not_lengthen_the_phrase():
    words = RankedWords([(3.0, 0, 10), (2.8, 1, 5), (1.0, 2, 4)])
    calls = Voice().name(words, "cup", 100.0)
    assert units_of(calls) == [0, 1]


def test_every_syllable_opens_with_a_stop_burst():
    """A canonical syllable is CV: the burst's place comes from the vowel."""
    words = RankedWords([(6.0, 0, 10), (1.0, 1, 5)])
    calls = Voice().name(words, "cup", 100.0)
    says = [c for c in calls if c["cmd"] == "say"]
    assert says and all(c["onset"] == "stop" for c in says)
    assert says[0]["burst_hz"] == 900          # the unit's own F2, in range


def test_the_burst_frequency_stays_inside_the_spectrum():
    from core.voice import stop_burst_hz
    assert stop_burst_hz(900) == 900
    assert stop_burst_hz(100) == 500
    assert stop_burst_hz(9000) == 4000
    assert stop_burst_hz(None) == 1500


class BoundWords(RankedWords):
    """A ranking plus the scene -> form binding Voice.name keeps."""

    def __init__(self, rows):
        super().__init__(rows)
        self.bound = {}
        self.binds = []

    def phrase_for(self, scene, minimum=1):
        return self.bound.get(scene)

    def bind_phrase(self, scene, units, count=1):
        self.binds.append((scene, list(units)))
        self.bound[scene] = list(units)


def test_reusing_a_bound_form_counts_it_again():
    """
    2026-11-02: the first version counted only the first use, so a form that
    was reused every time never reached two and 'word forms' stayed at zero
    through a whole feeding session.
    """
    words = BoundWords([(6.0, 0, 10), (1.0, 1, 5)])
    voice = Voice()
    voice.name(words, "cup", 100.0)
    voice.name(words, "cup", 1000.0)

    assert words.binds == [("cup", [0, 0]), ("cup", [0, 0])]


def test_a_name_needs_something_in_front_of_it():
    """The last scene stays in memory; naming it forever is a stuck record."""
    words = RankedWords([(6.0, 0, 10), (1.0, 1, 5)])
    voice = Voice()

    assert voice.name(words, "cup", 1000.0, scene_at=980.0) == []
    assert voice.name(words, "cup", 1000.0, scene_at=995.0)


def test_a_suppressed_name_does_not_count_as_a_use():
    """Counting before the repeat check inflated a form to 64 uses."""
    words = BoundWords([(6.0, 0, 10), (1.0, 1, 5)])
    voice = Voice()
    assert voice.name(words, "cup", 100.0)
    assert voice.name(words, "cup", 101.0) == []
    assert len(words.binds) == 1


def test_a_weak_association_says_nothing():
    assert Voice().name(RankedWords([(1.2, 0, 4)]), "cup", 100.0) == []


def test_naming_remembers_the_phrase_for_social_confirmation():
    """M5: a spoken name is left open for a short contingent reply."""
    words = BoundWords([(6.0, 0, 10), (1.0, 1, 5)])
    seen = []
    words.expect_understanding = lambda scene, units, now: seen.append(
        (scene, list(units), now))

    assert Voice().name(words, "cup", 100.0)
    assert seen == [("cup", [0, 0], 100.0)]


def test_the_same_phrase_is_not_repeated_immediately():
    words = RankedWords([(6.0, 0, 10), (1.0, 1, 5)])
    voice = Voice()
    assert voice.name(words, "cup", 100.0)
    assert voice.name(words, "cup", 101.0) == []


class PairWords:
    def compose(self, first, second):
        if (first, second) == ("red", "cup"):
            return {"units": [0, 1, 2], "boundary": 1}
        return None

    def render(self, unit):
        return {"f1": 300 + 100 * unit, "f2": 900 + 200 * unit}


def test_two_forms_can_be_said_together():
    """The production half of OPEN-56: a longer gap at the word boundary."""
    calls = Voice().speak_pair(PairWords(), "red", "cup", 100.0)

    assert [call["cmd"] for call in calls] == [
        "say", "tone", "say", "tone", "say", "tone"]
    assert calls[1]["notes"] == [[0, 250]]     # between words
    assert calls[3]["notes"] == [[0, 90]]      # between syllables
    assert [call["unit"] for call in calls if call["cmd"] == "say"] == [0, 1, 2]
    assert calls[0]["call"] == "pair"


def test_saying_a_pair_leaves_it_open_for_confirmation():
    words = PairWords()
    seen = []
    words.expect_pair_understanding = (
        lambda first, second, units, boundary, now: seen.append(
            (first, second, list(units), boundary, now)))

    assert Voice().speak_pair(words, "red", "cup", 100.0)
    assert seen == [("red", "cup", [0, 1, 2], 1, 100.0)]


def test_a_pair_without_two_forms_says_nothing():
    assert Voice().speak_pair(PairWords(), "red", "plate", 100.0) == []


def test_every_call_has_notes_and_a_reason():
    for name, call in CALLS.items():
        assert call["notes"], name
        assert call["why"], name
        for hz, ms in call["notes"]:
            assert 0 <= hz <= 4000
            assert 0 < ms <= 2000


# ---------------------------------------------------------------------------
# The route back
# ---------------------------------------------------------------------------

@pytest.fixture
def server():
    up = ObservationServer(lambda *a: None, bind="127.0.0.1", port=0,
                           token=TOKEN, ttl_s=0.5)
    host, port = up.start()
    try:
        yield up, "http://127.0.0.1:%d%s" % (port, COMMANDS_PATH)
    finally:
        up.stop()


def get(url, token=TOKEN):
    request = urllib.request.Request(url, method="GET")
    if token:
        request.add_header("Authorization", "Bearer %s" % token)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_a_command_reaches_the_device_once(server):
    up, url = server
    up.queue_command({"cmd": "tone", "call": "startle", "notes": [[700, 90]]})

    code, body = get(url)

    assert code == 200
    assert len(body["commands"]) == 1
    assert body["commands"][0]["call"] == "startle"
    assert "queued_at" not in body["commands"][0]

    code, body = get(url)
    assert body["commands"] == []


def test_the_route_needs_the_uplink_token(server):
    up, url = server
    up.queue_command({"cmd": "tone", "call": "bored", "notes": [[190, 140]]})

    code, _ = get(url, token=None)
    assert code == 401
    assert up.pending == 1        # still there for the real device


def test_an_uncollected_command_expires(server):
    up, url = server
    up.queue_command({"cmd": "tone", "call": "tired", "notes": [[240, 320]]})
    time.sleep(0.6)

    code, body = get(url)

    assert code == 200
    assert body["commands"] == []


def test_the_queue_is_bounded(server):
    up, _ = server
    for i in range(100):
        up.queue_command({"cmd": "tone", "call": "bored", "notes": [[190, 140]]})
    assert up.pending <= 32


def test_a_later_syllable_glides_from_the_previous_one():
    """Coarticulation: the vowel body starts at the last syllable's formants."""
    words = RankedWords([(3.0, 0, 10), (2.8, 1, 5)])
    says = [c for c in Voice().name(words, "cup", 100.0)
            if c["cmd"] == "say"]
    assert "from_f1" not in says[0] and "from_f2" not in says[0]
    assert "transition_ms" not in says[0]
    assert says[1]["from_f1"] == says[0]["f1"]
    assert says[1]["from_f2"] == says[0]["f2"]
    assert says[1]["transition_ms"] == P.VOICE_TRANSITION_MS


def test_a_said_pair_keeps_the_transition_across_words():
    calls = Voice().speak_pair(PairWords(), "red", "cup", 100.0)
    says = [c for c in calls if c["cmd"] == "say"]
    assert "from_f1" not in says[0]
    assert says[1]["from_f1"] == says[0]["f1"]
    assert says[2]["from_f1"] == says[1]["f1"]
    assert says[2]["from_f2"] == says[1]["f2"]
    assert says[2]["transition_ms"] == P.VOICE_TRANSITION_MS


class TripleWords:
    def compose_sequence(self, scenes):
        if list(scenes) == ["red", "cup", "plate"]:
            return {"units": [0, 1, 2, 3], "boundaries": [1, 3]}
        return None

    def render(self, unit):
        return {"f1": 300 + 100 * unit, "f2": 900 + 200 * unit}


def test_three_forms_can_be_said_with_two_word_boundaries():
    words = TripleWords()
    seen = []
    words.expect_sequence_understanding = (
        lambda scenes, units, boundaries, now: seen.append(
            (list(scenes), list(units), list(boundaries), now)))

    calls = Voice().speak_triple(words, "red", "cup", "plate", 100.0)

    says = [c for c in calls if c["cmd"] == "say"]
    tones = [c for c in calls if c["cmd"] == "tone"]
    assert [c["unit"] for c in says] == [0, 1, 2, 3]
    assert all(c["call"] == "triple" for c in says)
    assert [c["notes"] for c in tones] == [
        [[0, 250]], [[0, 90]], [[0, 250]], [[0, 250]]]
    assert calls[0]["scene"] == "red|cup|plate"
    assert seen == [(["red", "cup", "plate"], [0, 1, 2, 3], [1, 3], 100.0)]


def test_a_triple_without_three_forms_says_nothing():
    assert Voice().speak_triple(
        TripleWords(), "red", "cup", "missing", 100.0) == []


def test_a_prompted_name_can_repeat_inside_the_social_gap():
    words = BoundWords([(6.0, 0, 10), (1.0, 1, 5)])
    voice = Voice()
    assert voice.name(words, "cup", 100.0)
    assert voice.name(words, "cup", 101.0) == []
    prompted = voice.name(words, "cup", 106.0, prompted=True)
    assert prompted
    assert units_of(prompted) == [0, 0]
