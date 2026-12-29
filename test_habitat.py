"""
Tests for the first habitat (core/habitat.py).

The boundary these protect:

    the brain gets a frame and a PCM buffer, nothing else.

There is deliberately no test that reads `tv_on` from the eye, because that
would be the thing the eye must not have.  The tests drive the world engine
directly when they need to press a button, and drive `HabitatEye` only
through `see`/`hear`/`act`.
"""

import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import formants                       # noqa: E402
from core.habitat import Habitat, HabitatEye, SAMPLE_RATE   # noqa: E402


def _near_tv_button(habitat):
    habitat.agent["x"] = 2.45
    habitat.agent["y"] = 1.55
    habitat.agent["heading"] = -math.pi / 2.0


def _near_phone_button(habitat):
    habitat.agent["x"] = 3.55
    habitat.agent["y"] = 1.55
    habitat.agent["heading"] = -math.pi / 2.0


def test_the_room_renders_a_first_person_frame():
    habitat = Habitat()

    frame = habitat.render()

    assert frame.shape == (240, 320, 3)
    assert frame.dtype == np.uint8
    assert frame.std() > 0.0


def test_a_press_changes_the_next_frame_and_the_world_engine_owns_the_flag():
    """
    The button is physical: the world toggles a flag, but what the eye gets
    is a different frame.  `press` may return an id for the world/tests; the
    eye must not pass that id on.
    """
    habitat = Habitat()
    _near_tv_button(habitat)
    before = habitat.render().copy()

    pressed = habitat.press()

    assert pressed == 0
    assert habitat.tv_on is True
    assert not np.array_equal(before, habitat.render())

    eye = HabitatEye()
    eye.chooser.choose = lambda *args, **kwargs: "reach"
    eye.chooser.used = lambda action: None
    result = eye.act({})

    assert result == "reach"
    assert not hasattr(eye, "touched")


def test_the_phone_button_is_a_second_thing_to_learn():
    habitat = Habitat()
    _near_phone_button(habitat)

    assert habitat.press() == 1
    assert habitat.phone_on is True
    assert habitat.tv_on is False


def test_the_eye_has_no_blocked_or_touched_field():
    eye = HabitatEye()

    for name in ("blocked", "touched", "collision", "haptic"):
        assert not hasattr(eye, name)


def test_habitat_reach_counts_only_found_buttons_as_success():
    eye = HabitatEye()
    eye.chooser.choose = lambda *args, **kwargs: "reach"
    eye.chooser.used = lambda action: None
    eye.act({})
    assert eye.reach_attempts == 1
    assert eye.reach_successes == 0

    _near_tv_button(eye.habitat)
    eye.act({})
    assert eye.reach_attempts == 2
    assert eye.reach_successes == 1
    assert eye.habitat.tv_on is True


def test_a_movement_is_learned_from_the_frame_not_a_flag():
    """A blocked move is not reported; the next frame simply does not move."""
    eye = HabitatEye()
    eye.habitat.agent.update({"x": 0.36, "y": 2.0, "heading": math.pi})
    eye.chooser.choose = lambda *args, **kwargs: "move"
    eye.chooser.used = lambda action: None

    result = eye.act({})

    assert result == "move"
    assert eye.habitat.agent["x"] >= 0.35


def test_the_virtual_microphone_hears_the_television():
    habitat = Habitat()
    habitat.tv_on = True

    audio = habitat.audio(1.0)

    assert audio.dtype == np.int16
    assert audio.size == SAMPLE_RATE
    assert float(np.abs(audio).mean()) > 100.0
    loud = int(np.argmax(np.abs(audio)))
    start = max(0, loud - 1200)
    segment = audio[start:start + 5000].astype(np.float64)
    found = formants.estimate(segment, SAMPLE_RATE, count=2)
    assert len(found) >= 1


def test_the_phone_and_the_caregiver_are_in_the_same_air():
    on = Habitat()
    on.phone_on = True
    off = Habitat()

    louder = on.audio(0.5)
    quieter = off.audio(0.5)

    assert float(np.abs(louder).mean()) > float(np.abs(quieter).mean())


def test_the_bot_can_hear_its_own_voice_through_the_room():
    habitat = Habitat()

    habitat.speak([{"cmd": "say", "f1": 700, "f2": 1200,
                    "ms": 250, "onset": "stop"}])
    audio = habitat.audio(0.5)

    assert float(np.abs(audio).mean()) > 100.0


def test_a_real_screen_can_replace_the_generated_program():
    """The Bilibili/local-player seam: pixels and PCM, no title or URL."""
    habitat = Habitat()
    habitat.tv_on = True
    feed = np.zeros((90, 160, 3), dtype=np.uint8)
    feed[:] = (12, 200, 12)
    habitat.feed_tv(feed, audio=np.zeros(SAMPLE_RATE, dtype=np.float32))
    frame = habitat.render()

    assert frame.shape == (240, 320, 3)
    # The green screen is actually in the television region, not a label.
    assert int(frame[:, :, 1].max()) >= 150


def test_the_room_can_teach_two_different_words():
    """TV and phone are two referents, so the vocabulary can contrast."""
    from core.words import Words

    words = Words()
    television = Habitat()
    television.tv_on = True
    phone = Habitat()
    phone.phone_on = True

    words.observe(television.audio(1.5), SAMPLE_RATE, "tv")
    words.observe(phone.audio(3.2), SAMPLE_RATE, "phone")

    assert len(words.templates) == 2
    assert (0, "tv") in words.pairs
    assert (1, "phone") in words.pairs


def test_the_room_can_recognise_the_bot_s_own_voice():
    """The mouth and the ear are in the same room; self is formant match."""
    from core.words import Words, profile, units_in

    habitat = Habitat()
    words = Words()
    words.expect_self(700, 1200)
    habitat.speak([{"cmd": "say", "f1": 700, "f2": 1200,
                    "ms": 250, "onset": "stop"}])
    audio = habitat.audio(0.5)

    heard_self = False
    for start, end in units_in(audio, SAMPLE_RATE):
        vector = profile(audio[start:end], SAMPLE_RATE)
        if vector is not None and words.is_self(vector):
            heard_self = True
    assert heard_self


def test_the_room_state_survives_a_round_trip(tmp_path):
    from core import statefile

    habitat = Habitat()
    _near_tv_button(habitat)
    habitat.press()
    habitat.phone_on = True
    habitat.agent["heading"] = 1.234
    path = str(tmp_path / "world_state.json")
    statefile.save(path, habitat.state())

    restored = Habitat(state=statefile.load(path))

    assert restored.tv_on is True
    assert restored.phone_on is True
    assert abs(restored.agent["heading"] - 1.234) < 1e-3
    assert restored.state()["buttons"] == habitat.state()["buttons"]


def test_the_room_feeds_the_same_host_ingest_as_a_device(tmp_path):
    """
    The virtual microphone must not be a second pipeline.  A half-second
    buffer goes through HostIngest exactly like a phone's, so silence, the
    gate, the word learner and the self-voice check all still apply.
    """
    import main as host
    from core.host_ingest import HostIngest
    from core.memory_pipeline import MemoryPipeline
    from core.sensory import SensorySystem

    class QuietBrain:
        def learn_from(self, *args, **kwargs):
            return None

    host.senses = SensorySystem(str(tmp_path / "senses"))
    host.pipeline = MemoryPipeline(
        data_dir=str(tmp_path / "memory"), policy={"min_salience": 0.0})
    host.brain = QuietBrain()
    eye = HabitatEye()
    eye.habitat.tv_on = True
    ingest = HostIngest(host.senses, host.pipeline, host.INGEST_LOCK,
                        learn=host.brain.learn_from)

    host.sense_once(eye, type("NoMic", (), {"available": False})())
    pcm = eye.hear(0.5)
    answer = ingest("sound", pcm.tobytes(),
                    {"device": "room", "sample_rate": SAMPLE_RATE,
                     "channels": 1})

    assert answer["channel"] == "sound"
    assert (host.pipeline.total_recorded + host.pipeline.total_dropped) >= 1
    assert host.senses.hearing.what
    assert isinstance(answer.get("heard_units"), list)


def test_the_eye_can_see_hear_and_act():
    eye = HabitatEye()

    frame = eye.see()
    audio = eye.hear(0.5)
    action = eye.act({"attention": {"center": (160, 120),
                                    "strength": 0.4}})

    assert frame.shape == (240, 320, 3)
    assert audio.size == SAMPLE_RATE // 2
    assert action in {"turn", "move", "reach", "saccade"}
    assert eye.steps == 1


def test_a_short_run_saves_the_memory_pipeline(tmp_path, monkeypatch, capsys):
    """M6 reads persisted counters; a run that saves only the senses loses them."""
    import glob
    import json

    import run_habitat

    data = str(tmp_path / "hab")
    monkeypatch.setattr(sys, "argv", [
        "run_habitat.py", "--steps", "2", "--fresh", "--data", data,
        "--quiet"])
    run_habitat.main()
    capsys.readouterr()

    runs = glob.glob(os.path.join(data, "run-*"))
    assert len(runs) == 1
    with open(os.path.join(runs[0], "memory", "pipeline_state.json"),
              encoding="utf-8") as handle:
        state = json.load(handle)
    assert state["total_recorded"] + state["total_dropped"] >= 2


def test_glide_resonator_matches_plain_without_transition():
    from core import formants
    pulses = np.zeros(2000, dtype=np.float64)
    pulses[::37] = 1.0
    fixed = formants.resonator(pulses, SAMPLE_RATE, 500, 90.0)
    assert np.allclose(formants.glide_resonator(
        pulses, SAMPLE_RATE, 300, 500, 90.0, 0), fixed)
    assert np.allclose(formants.glide_resonator(
        pulses, SAMPLE_RATE, 500, 500, 90.0, 400), fixed)
    moved = formants.glide_resonator(
        pulses, SAMPLE_RATE, 300, 500, 90.0, 400)
    assert not np.allclose(fixed, moved)


def test_a_vowel_glides_from_the_previous_formants():
    from core.habitat import _vowel
    plain = _vowel(300, 800, 250, rate=SAMPLE_RATE, burst=False)
    same = _vowel(300, 800, 250, rate=SAMPLE_RATE, burst=False,
                  transition_ms=0.0)
    glided = _vowel(300, 800, 250, rate=SAMPLE_RATE, burst=False,
                    from_f1=700, from_f2=1400, transition_ms=40.0)
    assert glided.shape == plain.shape
    assert np.array_equal(plain, same)
    assert not np.array_equal(plain, glided)
    count = int(SAMPLE_RATE * 0.040)
    early = float(np.mean(np.abs(plain[:count] - glided[:count])))
    tail = float(np.mean(np.abs(plain[-count // 2:]
                               - glided[-count // 2:])))
    assert early > tail * 5


def test_the_room_passes_the_transition_to_the_mouth():
    from core.habitat import _vowel
    plain = _vowel(300, 800, 250, burst=True) * 0.9
    glided = _vowel(300, 800, 250, burst=True,
                    from_f1=700, from_f2=1400, transition_ms=40.0) * 0.9
    habitat = Habitat()
    habitat.speak([{"cmd": "say", "f1": 300, "f2": 800, "ms": 250,
                    "onset": "stop", "from_f1": 700, "from_f2": 1400,
                    "transition_ms": 40}])
    spoken = habitat._events[-1][1]
    assert spoken.shape == glided.shape
    assert np.allclose(spoken, glided)
    assert not np.allclose(spoken, plain)


def test_habitat_move_into_a_wall_fails_strict_success():
    eye = HabitatEye()
    eye.chooser.choose = lambda *args, **kwargs: "move"
    eye.chooser.used = lambda action: None
    eye.habitat.agent.update({"x": 0.35, "y": 3.0,
                              "heading": math.pi})
    eye.act({})
    assert eye.move_attempts == 1
    assert eye.move_successes == 0
    eye.habitat.agent["heading"] = 0.0
    eye.act({})
    assert eye.move_attempts == 2
    assert eye.move_successes == 1


def test_each_screen_cycles_its_scenes_and_words():
    from core.habitat import PROGRAM_PERIOD_S

    habitat = Habitat()
    habitat.tv_on = True
    habitat.phone_on = True
    habitat.time = 10.0
    first_view = habitat.render().copy()
    first_audio = habitat.audio(0.5).copy()
    first = habitat.teacher_observation()
    assert first["tv"]["word"] == "ball"
    assert first["phone"]["word"] == "outside"

    habitat.time = PROGRAM_PERIOD_S + 10.0
    second = habitat.teacher_observation()
    assert second["tv"]["word"] == "cup"
    assert second["phone"]["word"] == "wave"
    assert not np.array_equal(first_view, habitat.render())
    assert not np.array_equal(first_audio, habitat.audio(0.5))

    habitat.time = 2 * PROGRAM_PERIOD_S + 10.0
    third = habitat.teacher_observation()
    assert third["tv"]["word"] == "wave"
    assert third["phone"]["word"] == "moon"

    habitat.time = 3 * PROGRAM_PERIOD_S + 10.0
    fourth = habitat.teacher_observation()
    assert fourth["tv"]["word"] == "moon"
    assert fourth["phone"]["word"] == "outside"

    habitat.time = 4 * PROGRAM_PERIOD_S + 10.0
    again = habitat.teacher_observation()
    assert again["tv"]["word"] == "ball"
    assert again["phone"]["word"] == "wave"


def test_scene_program_words_never_enter_world_state():
    """DATA-7: the teacher's words stay outside the bot's world/brain data."""
    import json

    from core.habitat import PROGRAM_PERIOD_S

    habitat = Habitat()
    habitat.tv_on = True
    habitat.phone_on = True
    habitat.time = PROGRAM_PERIOD_S + 10.0
    state = json.dumps(habitat.state())
    for word in ("ball", "cup", "outside", "wave", "moon"):
        assert word not in state


def test_each_scene_program_lands_in_a_distinct_visual_category(tmp_path):
    from core.habitat import PROGRAM_PERIOD_S
    from core.seeing import SeeingSystem

    for kind in ("tv", "phone"):
        seeing = SeeingSystem(str(tmp_path / kind))
        habitat = Habitat()
        if kind == "tv":
            habitat.tv_on = True
        else:
            habitat.phone_on = True
            habitat.agent.update({"x": 4.3, "y": 2.9, "heading": -0.86})
        keys = []
        sequence = ((0, 1, 2, 3, 0, 1, 2, 3) if kind == "tv"
                    else (0, 1, 2, 0, 1, 2))
        for index in sequence:
            habitat.time = index * PROGRAM_PERIOD_S + 10.0
            seeing.see_frame(habitat.render(), source="world")
            keys.append(seeing.last_attended)
        for index in sequence:
            first = sequence.index(index)
            again = len(sequence) - 1 - sequence[::-1].index(index)
            assert keys[first] == keys[again]
        assert len(set(keys[:4] if kind == "tv" else keys[:3])) == (
            4 if kind == "tv" else 3)


def test_the_teacher_waits_for_the_learner_to_finish_speaking():
    from core.teacher_voice import CvVoice

    habitat = Habitat()
    habitat.tv_on = True
    habitat.speak([{"cmd": "say", "f1": 700, "f2": 1200,
                    "ms": 250, "onset": "stop"}])
    bot_until = habitat._bot_voice_until
    assert bot_until >= 0.25
    habitat.teacher_action({"action": "say", "target": "tv"}, CvVoice())
    teacher_at = habitat._events[-1][0]
    assert teacher_at >= bot_until
    # The delayed word starts just inside a 0.5 s heard window, so the whole
    # word fits in one chunk.
    assert abs((teacher_at - 0.02) % 0.5) < 1e-9
    assert (teacher_at % 0.5) + 0.32 <= 0.5
    # With no learner speech the caregiver still starts promptly.
    quiet = Habitat()
    quiet.tv_on = True
    quiet.teacher_action({"action": "say", "target": "tv"}, CvVoice())
    assert abs(quiet._events[-1][0] - 0.15) < 1e-9


def test_asking_silences_screen_loops_until_the_teacher_answers():
    from core.teacher_voice import CvVoice

    habitat = Habitat()
    habitat.tv_on = True
    before = float(np.abs(habitat.audio(0.5)).mean())

    habitat.teacher_action({"action": "ask", "target": "tv"})
    quiet = float(np.abs(habitat.audio(0.5)).mean())
    assert quiet < before * 0.25

    # Waiting points keep the screen silent.
    habitat.teacher_action({"action": "point", "target": "tv",
                            "why": "waiting for the learner's word"})
    quiet2 = float(np.abs(habitat.audio(0.5)).mean())
    assert quiet2 < before * 0.25

    # A contingent repeat ends the silent wait and puts speech back in air.
    habitat.teacher_action({"action": "repeat", "target": "tv",
                            "text": "ball"}, CvVoice())
    after = float(np.abs(habitat.audio(0.5)).mean())
    assert after > quiet * 2.0


def test_pointing_arm_produces_a_transient_social_cue(tmp_path):
    import json
    from core.seeing import SeeingSystem

    habitat = Habitat()
    habitat.tv_on = True
    seeing = SeeingSystem(str(tmp_path / "seeing"))
    seeing.see_frame(habitat.render(), source="world")
    quiet_cue = seeing.social_cue
    habitat.teacher_action({"action": "point", "target": "tv"})
    habitat.tick()
    seeing.see_frame(habitat.render(), source="world")
    assert quiet_cue < 1.0
    assert seeing.social_cue >= 1.0
    # It is transient, not part of persisted seeing state/memory.
    assert "social_cue" not in json.dumps(seeing.known_objects)


def test_pointing_cue_keeps_the_pre_cue_scene_as_referent():
    """The arm points at the scene; it is not the thing being named."""
    from core.seeing import cue_stable_scene

    assert cue_stable_scene("screen_scene", False, "old_scene") == "screen_scene"
    assert cue_stable_scene("arm_scene", True, "screen_scene") == "screen_scene"
    # If no pre-cue scene existed yet, do not discard the only referent.
    assert cue_stable_scene("arm_scene", True, "") == "arm_scene"


def test_delayed_repeat_keeps_screen_loops_quiet_until_it_has_played():
    from core.teacher_voice import CvVoice

    loud = Habitat()
    loud.tv_on = True
    loud_level = float(np.abs(loud.audio(0.5)).mean())

    quiet = Habitat()
    quiet.tv_on = True
    # Pretend the learner is still speaking until t=1.0 s.
    quiet._bot_voice_until = 1.0
    quiet.teacher_action({"action": "repeat", "target": "tv",
                          "text": "ball"}, CvVoice())
    start = quiet._events[-1][0]
    assert start >= 1.0
    assert quiet._quiet_until >= start + 0.3
    # Before the delayed word is due, the television loop stays out of the
    # microphone so it cannot overlap the contingent repeat.
    quiet.time = 0.5
    early = float(np.abs(quiet.audio(0.4)).mean())
    assert early < loud_level * 0.25
    # After the repeat has finished the room loops come back.
    quiet.time = quiet._quiet_until + 0.01
    after = float(np.abs(quiet.audio(0.5)).mean())
    assert after > early * 1.5
