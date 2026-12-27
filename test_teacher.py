"""
Tests for the teacher agent: a second body in the room, not a text channel.

The teacher may use a language model, but the learner still only receives
pixels and PCM.  These tests keep that interface honest.
"""

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.habitat import Habitat                      # noqa: E402
from core.teacher import (                             # noqa: E402
    DeepSeekTeacher,
    ScriptedTeacher,
    TeacherLoop,
)
from core.teacher_voice import CvVoice                 # noqa: E402


def _observation(habitat):
    return habitat.teacher_observation()


def test_the_scripted_teacher_waits_for_attention_then_says_one_word():
    habitat = Habitat()
    habitat.tv_on = True
    habitat.agent.update({"x": 3.0, "y": 2.0, "heading": -1.5708})
    teacher = ScriptedTeacher(say_gap=3.0)

    first = teacher.act(_observation(habitat), now=10.0)
    second = teacher.act(_observation(habitat), now=10.5)

    assert first["action"] == "say"
    assert first["target"] == "tv"
    assert second["action"] == "wait"


def test_the_scripted_teacher_repeats_after_the_learner_vocalises():
    habitat = Habitat()
    habitat.tv_on = True
    habitat.agent.update({"x": 3.0, "y": 2.0, "heading": -1.5708})
    habitat.teacher_action({"action": "look", "target": "tv"})
    habitat._bot_voice_at = habitat.time
    teacher = ScriptedTeacher()

    action = teacher.act(_observation(habitat), now=20.0)

    assert action["action"] == "repeat"
    assert action["target"] == "tv"


class _Response:
    def __init__(self, content, status=200):
        self.status_code = status
        self._content = content

    def json(self):
        return {"choices": [{"message": {"content": self._content}}]}


def test_the_deepseek_teacher_parses_one_json_action():
    calls = []

    def post(endpoint, payload, timeout):
        calls.append((endpoint, payload, timeout))
        return _Response('{"action":"say","target":"tv","text":"ball"}')

    teacher = DeepSeekTeacher(api_key="test-key", post=post)
    action = teacher.act({"time": 0.0, "bot": {"looking_at": "tv"},
                          "tv": {"on": True}, "phone": {"on": False}})

    assert action == {"action": "say", "target": "tv", "text": "ball"}
    assert calls and calls[0][1]["model"] == "deepseek-chat"
    assert teacher.calls == 1
    assert teacher.failures == 0


def test_a_bad_model_answer_falls_back_to_the_scripted_teacher():
    def post(endpoint, payload, timeout):
        return _Response("this is not json")

    teacher = DeepSeekTeacher(api_key="test-key", post=post)
    action = teacher.act({"time": 0.0, "bot": {"looking_at": "tv"},
                          "tv": {"on": True}, "phone": {"on": False}})

    assert action["action"] in {"say", "repeat", "wait", "look", "point"}
    assert teacher.failures == 1
    assert teacher.last_error


def test_a_missing_key_uses_the_scripted_teacher():
    teacher = DeepSeekTeacher(api_key="")
    action = teacher.act({"time": 0.0, "bot": {"looking_at": "tv"},
                          "tv": {"on": True}, "phone": {"on": False}})

    assert action["action"] == "say"
    assert teacher.last_error == "no DeepSeek API key"


def test_the_teacher_action_puts_speech_in_the_same_room():
    habitat = Habitat()
    habitat.tv_on = True
    voice = CvVoice()

    habitat.teacher_action({"action": "say", "target": "tv"}, voice)
    events = len(habitat._events)
    audio = habitat.audio(0.5)

    assert habitat.caregiver_auto is False
    assert events >= 1
    assert float(np.abs(audio).mean()) > 100.0


def test_the_teacher_observation_is_structured_only_for_the_teacher():
    habitat = Habitat()
    habitat.agent.update({"x": 3.0, "y": 2.0, "heading": -1.5708})
    observation = habitat.teacher_observation()

    assert observation["bot"]["looking_at"] == "tv"
    assert observation["tv"]["word"] == "ball"
    # The eye still has no teacher dict, only a frame.
    from core.habitat import HabitatEye
    eye = HabitatEye()
    assert not hasattr(eye, "teacher_observation_dict")
    assert eye.see().shape == (240, 320, 3)


def test_the_teacher_loop_runs_at_a_turn_rate_not_a_frame_rate():
    class Counter:
        def __init__(self):
            self.calls = 0

        def act(self, observation, now=None):
            self.calls += 1
            return {"action": "wait"}

    teacher = Counter()
    loop = TeacherLoop(teacher, period_s=3.0)

    assert loop.consider({}, now=0.0) == {"action": "wait"}
    assert loop.consider({}, now=1.0) is None
    assert loop.consider({}, now=3.1) == {"action": "wait"}
    assert teacher.calls == 2


def test_the_cv_voice_makes_an_audible_word():
    voice = CvVoice()
    samples = voice.speak("ball", target="tv")

    assert samples.dtype == np.float32
    assert samples.size > 0
    assert float(np.abs(samples).max()) > 0.1


def test_a_multiword_model_reply_is_shortened_to_one_word():
    def post(endpoint, payload, timeout):
        return _Response('{"action":"say","target":"tv","text":"red ball please"}')

    teacher = DeepSeekTeacher(api_key="test-key", post=post)
    action = teacher.act({"time": 0.0,
                          "bot": {"looking_at": "tv", "vocalizing": False},
                          "tv": {"on": True}, "phone": {"on": False}})

    assert action["action"] == "say"
    assert action["text"] == "red"
    assert teacher.failures == 0


def test_speech_at_an_unattended_or_off_screen_target_is_refused():
    def post(endpoint, payload, timeout):
        return _Response('{"action":"say","target":"tv","text":"ball"}')

    teacher = DeepSeekTeacher(api_key="test-key", post=post)
    observation = {"time": 0.0,
                   "bot": {"looking_at": "tv", "vocalizing": False},
                   "tv": {"on": False}, "phone": {"on": True}}
    action = teacher.act(observation)

    assert action.get("target") != "tv" or action.get("action") == "wait"
    assert action["action"] in {"wait", "look", "say", "repeat"}
    assert teacher.failures == 1
    assert "guard" in teacher.last_error


def test_repeating_without_a_vocalisation_is_refused():
    def post(endpoint, payload, timeout):
        return _Response('{"action":"repeat","target":"tv","text":"ball"}')

    teacher = DeepSeekTeacher(api_key="test-key", post=post)
    observation = {"time": 0.0,
                   "bot": {"looking_at": "tv", "vocalizing": False},
                   "tv": {"on": True}, "phone": {"on": False}}
    action = teacher.act(observation)

    assert action["action"] != "repeat"
    assert teacher.failures == 1
    assert "guard" in teacher.last_error


def test_pointing_at_an_unattended_off_screen_target_is_refused():
    from core.teacher import enforce_teaching_action

    bad, reason = enforce_teaching_action(
        {"action": "point", "target": "phone"},
        {"bot": {"looking_at": "phone"},
         "tv": {"on": True}, "phone": {"on": False}})
    assert bad["target"] == "phone" and reason is not None

    ok, reason = enforce_teaching_action(
        {"action": "look", "target": "phone"},
        {"bot": {"looking_at": "tv"},
         "tv": {"on": True}, "phone": {"on": False}})
    assert ok["action"] == "look" and reason is None


def test_the_teacher_s_gaze_is_visible_in_the_frame():
    habitat = Habitat()
    habitat.agent.update({"x": 3.0, "y": 4.0, "heading": -1.1})
    habitat.teacher["gaze"] = None
    before = habitat.render().copy()

    habitat.teacher_action({"action": "look", "target": "phone"})
    after = habitat.render()

    assert not np.array_equal(before, after)
    assert int(np.count_nonzero(np.any(before != after, axis=2))) > 0


def test_the_teacher_s_pointing_arm_is_visible_in_the_frame():
    habitat = Habitat()
    habitat.agent.update({"x": 3.0, "y": 4.0, "heading": -1.1})
    before = habitat.render().copy()

    habitat.teacher_action({"action": "point", "target": "tv"})
    pointed = habitat.render()

    assert not np.array_equal(before, pointed)
    assert int(np.count_nonzero(np.any(before != pointed, axis=2))) > 20

    habitat.teacher_action({"action": "point", "target": "phone"})
    assert not np.array_equal(pointed, habitat.render())


def test_the_learner_s_gaze_follows_the_pointing_hand():
    """The point is only pixels; the eye still turns toward it (OPEN-60)."""
    from core.habitat import HabitatEye

    def ready():
        eye = HabitatEye()
        eye.habitat.agent.update({"x": 3.0, "y": 4.0, "heading": -1.1})
        eye.frame = eye.habitat.render(fovea_center=eye._gaze_point())
        return eye

    plain = ready()
    pointed = ready()
    pointed.habitat.teacher_action({"action": "point", "target": "phone"})
    pointed.frame = pointed.habitat.render(
        fovea_center=pointed._gaze_point())
    plain_before = plain.habitat.agent["heading"]
    pointed_before = pointed.habitat.agent["heading"]

    plain_action = plain.act({})
    action = pointed.act({})

    assert plain_action == "turn"
    assert plain.habitat.agent["heading"] < plain_before
    if action == "saccade":
        assert pointed.gaze[0] > 0.0
    else:
        assert action == "turn"
        assert pointed.habitat.agent["heading"] > pointed_before


def test_pointing_left_turns_toward_the_television():
    from core.habitat import HabitatEye

    eye = HabitatEye()
    eye.habitat.agent.update({"x": 3.0, "y": 4.0, "heading": -1.1})
    eye.habitat.teacher_action({"action": "point", "target": "tv"})
    eye.frame = eye.habitat.render(fovea_center=eye._gaze_point())
    before = eye.habitat.agent["heading"]

    action = eye.act({})

    assert action == "turn"
    assert eye.habitat.agent["heading"] < before


def test_pointing_ends_when_the_teacher_looks_elsewhere():
    habitat = Habitat()
    habitat.agent.update({"x": 3.0, "y": 4.0, "heading": -1.1})
    habitat.teacher_action({"action": "point", "target": "tv"})
    pointed = habitat.render().copy()
    assert habitat.teacher["point"] == "tv"

    habitat.teacher_action({"action": "look", "target": "phone"})
    after = habitat.render()

    assert habitat.teacher["point"] is None
    assert habitat.teacher["gaze"] == "phone"
    assert not np.array_equal(pointed, after)


def test_saying_another_word_clears_a_stale_point():
    habitat = Habitat()
    habitat.teacher_action({"action": "point", "target": "tv"})
    assert habitat.teacher["point"] == "tv"

    habitat.teacher_action({"action": "say", "target": "phone",
                            "text": "outside"})
    assert habitat.teacher["point"] is None

    habitat.teacher_action({"action": "point", "target": "tv"})
    habitat.teacher_action({"action": "say", "target": "tv",
                            "text": "ball"})
    # Naming the same thing while pointing keeps the arm.
    assert habitat.teacher["point"] == "tv"

    habitat.teacher_action({"action": "wait"})
    assert habitat.teacher["point"] == "tv"


def test_a_point_fades_unless_the_teacher_refreshes_it():
    from core import parameters as P

    habitat = Habitat()
    habitat.teacher_action({"action": "point", "target": "tv"})
    assert habitat.teacher["point"] == "tv"

    habitat.time += P.TEACHER_POINT_HOLD_S - 0.1
    habitat.tick()
    assert habitat.teacher["point"] == "tv"

    habitat.time += 4.0
    habitat.teacher_action({"action": "point", "target": "tv"})
    habitat.time += 3.0
    habitat.tick()
    assert habitat.teacher["point"] == "tv"   # refreshed point is still alive

    habitat.time += P.TEACHER_POINT_HOLD_S
    habitat.tick()
    assert habitat.teacher["point"] is None


def test_the_teacher_observation_reports_joint_attention():
    habitat = Habitat()
    habitat.tv_on = True
    habitat.agent.update({"x": 3.0, "y": 2.0, "heading": -1.5708})
    habitat.teacher_action({"action": "point", "target": "tv"})

    observation = habitat.teacher_observation()
    assert observation["bot"]["looking_at"] == "tv"
    assert observation["joint_attention"] == "tv"

    habitat.teacher_action({"action": "point", "target": "phone"})
    assert habitat.teacher_observation()["joint_attention"] is None

    from core.teacher import _prompt
    assert "joint_attention" in _prompt(observation)
    habitat.teacher_action({"action": "point", "target": "tv"})
    habitat._bot_voice_at = habitat.time
    action = ScriptedTeacher(repeat_gap=0.0).act(
        habitat.teacher_observation(), now=20.0)
    assert action["action"] == "repeat"
    assert action["target"] == "tv"


def test_deepseek_failure_pauses_network_retries_with_scripted_fallback():
    from core import parameters as P
    calls = []

    def post(endpoint, payload, timeout):
        calls.append(payload)
        if len(calls) == 1:
            raise OSError("network down")
        return _Response('{"action":"wait"}')

    teacher = DeepSeekTeacher(api_key="test-key", post=post)
    observation = {"time": 100.0, "bot": {"looking_at": "tv"},
                   "tv": {"on": True}, "phone": {"on": False}}
    teacher.act(observation)
    assert teacher.failures == 1
    assert len(calls) == 1

    # Inside the backoff window the network is not called again.
    teacher.act({**observation, "time": 105.0})
    assert teacher.cooldown_skips == 1
    assert len(calls) == 1
    assert teacher.failures == 1

    # After the backoff window the next turn tries the model again.
    later = 100.0 + P.TEACHER_FAILURE_BACKOFF_S + 1.0
    action = teacher.act({**observation, "time": later})
    assert len(calls) == 2
    assert action == {"action": "wait"}
    assert teacher.failures == 1


def test_joint_attention_episodes_count_distinct_stretches():
    habitat = Habitat()
    habitat.tv_on = True
    habitat.agent.update({"x": 3.0, "y": 2.0, "heading": -1.5708})
    habitat.teacher_action({"action": "point", "target": "tv"})
    assert habitat.teacher_observation()["joint_attention"] == "tv"
    assert habitat.joint_attention_episodes == 1
    # Re-observing the same shared target is the same episode.
    assert habitat.teacher_observation()["joint_attention"] == "tv"
    assert habitat.joint_attention_episodes == 1
    # Looking at a different target ends it; pointing back starts a new one.
    habitat.teacher_action({"action": "point", "target": "phone"})
    assert habitat.teacher_observation()["joint_attention"] is None
    habitat.teacher_action({"action": "point", "target": "tv"})
    assert habitat.teacher_observation()["joint_attention"] == "tv"
    assert habitat.joint_attention_episodes == 2


def test_an_unsegmented_long_text_is_refused_and_short_one_passes():
    from core.teacher import enforce_teaching_action

    observation = {"bot": {"looking_at": "tv", "vocalizing": False},
                   "tv": {"on": True}, "phone": {"on": False}}
    long_action, reason = enforce_teaching_action(
        {"action": "say", "target": "tv", "text": "这是一个皮球"}, observation)
    assert reason and "unsegmented" in reason
    assert long_action["text"] == "这是一个皮球"

    short_action, reason = enforce_teaching_action(
        {"action": "say", "target": "tv", "text": "皮球"}, observation)
    assert reason is None
    assert short_action["text"] == "皮球"

    spaced_action, reason = enforce_teaching_action(
        {"action": "say", "target": "tv", "text": "red ball"}, observation)
    assert reason is None
    assert spaced_action["text"] == "red"


def test_local_teacher_uses_ollama_chat_json():
    from core.teacher import LocalTeacher
    calls = []

    class LocalResponse:
        status_code = 200

        def json(self):
            return {"message": {"role": "assistant",
                                "content": '{"action":"say",'
                                           '"target":"tv","text":"ball"}'}}

    def post(endpoint, payload, timeout):
        calls.append((endpoint, payload, timeout))
        return LocalResponse()

    teacher = LocalTeacher(post=post)
    action = teacher.act({"time": 0.0,
                          "bot": {"looking_at": "tv", "vocalizing": False},
                          "tv": {"on": True}, "phone": {"on": False}})

    assert action == {"action": "say", "target": "tv", "text": "ball"}
    assert teacher.calls == 1
    assert teacher.failures == 0
    endpoint, payload, _timeout = calls[0]
    assert endpoint.endswith("/api/chat")
    assert payload["model"] == "bonsai-27b"
    assert payload["stream"] is False
    assert payload["format"] == "json"
    assert payload["think"] is False
    assert teacher.stats()["backend"] == "local"


def test_build_teacher_defaults_to_the_local_bonsai_model(tmp_path):
    from core.teacher import LocalTeacher, build_teacher
    path = tmp_path / "teacher.json"
    path.write_text(json.dumps({
        "provider": "local", "model": "bonsai-27b",
        "endpoint": "http://100.116.52.73:11435",
        "timeout_s": 45, "think": False,
    }), encoding="utf-8")

    teacher = build_teacher(str(path))

    assert isinstance(teacher, LocalTeacher)
    assert teacher.model == "bonsai-27b"
    assert teacher.endpoint == "http://100.116.52.73:11435/api/chat"
    assert teacher.timeout == 45.0


def test_local_teacher_guard_miss_does_not_pause_the_next_turn():
    from core.teacher import LocalTeacher
    calls = []

    class LocalResponse:
        status_code = 200

        def __init__(self, content):
            self._content = content

        def json(self):
            return {"message": {"role": "assistant",
                                "content": self._content}}

    def post(endpoint, payload, timeout):
        calls.append(payload)
        # First reply names tv while the tv is off (guard rejects it).
        if len(calls) == 1:
            return LocalResponse('{"action":"say","target":"tv","text":"ball"}')
        return LocalResponse('{"action":"wait"}')

    teacher = LocalTeacher(post=post)
    observation = {"time": 0.0,
                   "bot": {"looking_at": "tv", "vocalizing": False},
                   "tv": {"on": False}, "phone": {"on": False}}
    first = teacher.act(observation)
    assert teacher.failures == 1
    assert first["action"] in {"wait", "look", "say", "repeat"}

    second = teacher.act({**observation, "time": 1.0})
    assert len(calls) == 2
    assert teacher.cooldown_skips == 0
    assert second == {"action": "wait"}


def test_a_recent_vocalisation_is_still_visible_on_the_next_teacher_turn():
    from core import parameters as P

    habitat = Habitat()
    habitat.agent.update({"x": 3.0, "y": 2.0, "heading": -1.5708})
    habitat._bot_voice_at = habitat.time
    habitat.time += 3.0
    assert habitat.teacher_observation()["bot"]["vocalizing"] is True
    habitat.time += P.TEACHER_VOCAL_RECENT_S
    assert habitat.teacher_observation()["bot"]["vocalizing"] is False


def test_the_teacher_sees_and_speaks_the_current_screen_scene():
    from core.habitat import PROGRAM_PERIOD_S

    habitat = Habitat()
    habitat.tv_on = True
    habitat.agent.update({"x": 3.0, "y": 2.0, "heading": -1.5708})
    habitat.time = PROGRAM_PERIOD_S + 10.0
    observation = habitat.teacher_observation()
    assert observation["tv"]["word"] == "cup"
    assert observation["phone"]["word"] == "wave"

    habitat.teacher_action({"action": "say", "target": "tv"}, CvVoice())
    assert habitat.teacher["last_said"] == "cup"


def test_the_teacher_guard_refuses_a_word_from_a_previous_scene():
    from core.teacher import enforce_teaching_action

    observation = {
        "bot": {"looking_at": "tv", "vocalizing": False},
        "tv": {"on": True, "word": "cup"},
        "phone": {"on": False, "word": "wave"},
    }
    bad, reason = enforce_teaching_action(
        {"action": "say", "target": "tv", "text": "ball"}, observation)
    assert bad["text"] == "ball"
    assert reason is not None and "word" in reason
    good, reason = enforce_teaching_action(
        {"action": "say", "target": "tv", "text": "cup"}, observation)
    assert reason is None and good["text"] == "cup"


def test_the_prompt_uses_the_words_of_the_current_scenes():
    from core.teacher import _prompt

    prompt = _prompt({
        "bot": {"looking_at": "tv"},
        "tv": {"on": True, "word": "cup"},
        "phone": {"on": True, "word": "wave"},
    })
    assert "'cup'" in prompt
    assert "'wave'" in prompt
    assert "'ball'" not in prompt


def test_the_cv_voice_speaks_every_room_word_distinctly():
    voice = CvVoice()
    samples = {word: voice.speak(word)
               for word in ("ball", "outside", "cup", "wave")}
    assert all(value.size > 0 for value in samples.values())
    assert len({value.tobytes() for value in samples.values()}) == 4


def test_a_stale_look_no_longer_counts_as_looking_at_the_screen():
    from core import parameters as P

    habitat = Habitat()
    habitat.tv_on = True
    habitat.time = 10.0
    habitat._last_look["tv"] = 10.0 - P.TEACHER_LOOK_RECENT_S - 0.1
    habitat.agent.update({"x": 3.0, "y": 2.0, "heading": 2.8})
    observation = habitat.teacher_observation()
    assert observation["bot"]["looking_at"] is None

    habitat._last_look["tv"] = habitat.time - 0.1
    observation = habitat.teacher_observation()
    assert observation["bot"]["looking_at"] == "tv"


def test_cv_voice_speaks_a_word_sequence_with_audible_boundaries():
    from core.words import units_in

    voice = CvVoice()
    one = voice.speak("cup")
    sequence = voice.speak_sequence(["cup", "ball"])
    assert sequence.size > one.size * 1.5
    segs = units_in(sequence, 16000)
    assert len(segs) == 2
    # Two 320 ms words plus the 250 ms gap.
    assert sequence.size >= 16000 * 0.8


def test_a_model_cannot_smuggle_a_word_sequence():
    from core.teacher import _parse_action

    parsed = _parse_action(
        '{"action":"say","target":"tv","text":"ball",'
        '"words":["ball","cup"]}')
    assert "words" not in parsed
    assert parsed["text"] == "ball"


def test_the_teacher_hears_the_learners_spoken_word_sequence_from_pcm():
    from core.habitat import WORD_FORMANTS

    habitat = Habitat()
    ball = WORD_FORMANTS["ball"]
    outside = WORD_FORMANTS["outside"]
    habitat.speak([
        {"cmd": "say", "f1": ball[0], "f2": ball[1]},
        {"cmd": "tone", "call": "gap", "notes": [[0, 90]]},
        {"cmd": "say", "f1": outside[0], "f2": outside[1]},
    ])
    observation = habitat.teacher_observation()
    assert observation["bot"]["words"] == ["ball", "outside"]
    # Teacher-side hearing stays transient, never in world state.
    assert "ball" not in json.dumps(habitat.state())
    assert "outside" not in json.dumps(habitat.state())
    # Stale vocalisation words are no longer reported.
    from core import parameters as P
    habitat.time += P.TEACHER_VOCAL_RECENT_S + 0.1
    assert habitat.teacher_observation()["bot"]["words"] == []
