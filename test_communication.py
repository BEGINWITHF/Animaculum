"""Tests for the first dialogue-turn layer (core/communication.py)."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.communication import CommunicationTracker, DialoguePolicy
from core.habitat import Habitat
from core.teacher import TeacherLoop


def _obs(looking="tv", vocalizing=False, tv_on=True, phone_on=False,
         tv_word="ball", phone_word="outside", time=0.0):
    return {
        "time": time,
        "bot": {"looking_at": looking, "vocalizing": vocalizing},
        "tv": {"on": tv_on, "word": tv_word},
        "phone": {"on": phone_on, "word": phone_word},
    }


class _Teacher:
    def __init__(self):
        self.calls = 0
        self.failures = 0

    def act(self, observation, now=None):
        self.calls += 1
        target = (observation.get("bot") or {}).get("looking_at")
        if target in ("tv", "phone"):
            return {"action": "say", "target": target,
                    "text": (observation.get(target) or {}).get("word")}
        return {"action": "wait"}


def test_an_ask_waits_then_accepts_a_learner_answer():
    inner = _Teacher()
    policy = DialoguePolicy(inner, ask_every=5, min_exposures=3,
                            timeout_s=15.0, cooldown_s=20.0)
    # First exposures teach the current word (turns 1..4 = four says).
    for i in range(4):
        action = policy.act(_obs(time=float(i) * 3.0), now=float(i) * 3.0)
        assert action["action"] == "say"
    assert inner.calls == 4

    # Turn 5 asks instead of calling the model again.
    ask = policy.act(_obs(time=12.0), now=12.0)
    assert ask["action"] == "ask"
    assert ask["target"] == "tv"
    assert inner.calls == 4

    # Silence turns keep the point up and do not call the model either.
    wait = policy.act(_obs(time=15.0), now=15.0)
    assert wait["action"] == "point"
    assert wait["why"] == "waiting for the learner's word"
    assert inner.calls == 4

    # A vocalisation while looking at the target is confirmed.
    answer = policy.act(_obs(time=18.0, vocalizing=True), now=18.0)
    assert answer["action"] == "repeat"
    assert answer["target"] == "tv"
    assert answer["why"] == "confirming the learner's answer"
    stats = policy.stats()
    assert stats["asks"] == 1
    assert stats["responses"] == 1
    assert stats["timeouts"] == 0
    assert stats["response_rate"] == 1.0


def test_an_unanswered_ask_times_out_into_a_teaching_turn():
    inner = _Teacher()
    policy = DialoguePolicy(inner, ask_every=1, min_exposures=1,
                            timeout_s=5.0, cooldown_s=0.0)
    first = policy.act(_obs(time=0.0), now=0.0)
    assert first["action"] == "say"
    ask = policy.act(_obs(time=3.0), now=3.0)
    assert ask["action"] == "ask"
    missed = policy.act(_obs(time=9.0), now=9.0)
    assert missed["action"] == "say"
    assert missed["why"] == "teaching after no answer"
    stats = policy.stats()
    assert stats["asks"] == 1
    assert stats["timeouts"] == 1
    assert stats["responses"] == 0


def test_asking_never_happens_while_the_screen_is_off_or_word_changes():
    inner = _Teacher()
    policy = DialoguePolicy(inner, ask_every=2, min_exposures=1,
                            timeout_s=10.0, cooldown_s=0.0)
    action = policy.act(_obs(time=0.0), now=0.0)
    assert action["action"] == "say"
    off = policy.act(_obs(tv_on=False, time=3.0), now=3.0)
    assert off["action"] != "ask"          # off screen is never asked
    assert policy.stats()["asks"] == 0
    ask = policy.act(_obs(time=6.0), now=6.0)
    assert ask["action"] == "ask"
    # A scene change cancels the question; no answer is counted.
    cancelled = policy.act(_obs(tv_word="cup", time=9.0), now=9.0)
    assert cancelled["action"] == "say"
    assert policy.stats()["cancelled"] == 1


def test_teacher_loop_uses_the_ask_policy():
    inner = _Teacher()
    loop = TeacherLoop(inner, period_s=3.0)
    actions = [loop.consider(_obs(time=float(i) * 3.0),
                             now=float(i) * 3.0) for i in range(5)]
    assert [a["action"] for a in actions[:4]] == ["say"] * 4
    assert actions[4]["action"] == "ask"
    assert loop.dialogue_stats()["asks"] == 1
    assert inner.calls == 4


def test_teacher_loop_can_disable_dialogue_for_legacy_callers():
    inner = _Teacher()
    loop = TeacherLoop(inner, period_s=3.0, dialogue=False)
    for i in range(6):
        action = loop.consider(_obs(time=float(i) * 3.0), now=float(i) * 3.0)
        assert action["action"] == "say"
    assert inner.calls == 6


def test_habitat_ask_is_just_a_pointing_gesture_with_no_speech():
    habitat = Habitat()
    habitat.agent.update({"x": 3.0, "y": 2.0, "heading": -1.5708})
    habitat.tv_on = True
    before = habitat.render().copy()
    habitat.teacher_action({"action": "ask", "target": "tv"})
    after = habitat.render()
    assert habitat.teacher["point"] == "tv"
    assert habitat.teacher["last_said"] is None
    assert not (before == after).all()


def test_communication_tracker_counts_ask_response_and_confirmation():
    class Words:
        social_confirmed = 10
        social_mismatches = 0

    tracker = CommunicationTracker()
    words = Words()
    tracker.observe({"action": "ask", "target": "tv"}, {}, words)
    tracker.observe({"action": "repeat", "target": "tv", "text": "ball",
                     "why": "confirming the learner's answer"}, {}, words)
    words.social_confirmed = 11
    state = tracker.observe(None, {}, words)
    assert state["asks"] == 1
    assert state["responses"] == 1
    assert state["confirmed"] == 1
    assert state["response_rate"] == 1.0
    assert state["confirmation_rate"] == 1.0

    # A mismatch is recorded as a correction, not a confirmation.
    tracker.observe({"action": "ask", "target": "tv"}, {}, words)
    words.social_mismatches = 2
    tracker.observe({"action": "say", "target": "tv", "text": "ball",
                     "why": "teaching after no answer"}, {}, words)
    state = tracker.state()
    assert state["asks"] == 2
    assert state["timeouts"] == 1
    assert state["corrections"] == 2
    assert state["confirmed"] == 1


def test_tracker_state_serialises_and_evaluation_reads_it(tmp_path):
    from core.evaluation import evaluate, format_report

    path = tmp_path / "communication_state.json"
    tracker = CommunicationTracker()
    tracker.asks = 4
    tracker.responses = 3
    tracker.confirmed = 2
    tracker.timeouts = 1
    tracker.turns = 100
    tracker.save(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["asks"] == 4 and data["response_rate"] == 0.75

    metrics = evaluate(str(tmp_path))
    comm = metrics["communication"]
    assert comm["asks"] == 4
    assert comm["confirmed"] == 2
    assert comm["confirmation_rate"] == 0.5
    assert "COMMUNICATION" in format_report(metrics, str(tmp_path))


def test_tracker_records_answer_kinds_from_voice_commands():
    class Words:
        social_confirmed = 0
        social_mismatches = 0

    tracker = CommunicationTracker()
    tracker.note_voice([{"cmd": "say", "call": "pair"}])
    tracker.observe({"action": "ask", "target": "tv"}, {}, Words())
    tracker.observe({"action": "repeat", "target": "tv", "text": "ball",
                     "why": "confirming the learner's answer"}, {}, Words())
    tracker.note_voice([{"cmd": "say", "call": "name"}])
    tracker.observe({"action": "ask", "target": "tv"}, {}, Words())
    tracker.observe({"action": "repeat", "target": "tv", "text": "ball",
                     "why": "confirming the learner's answer"}, {}, Words())
    state = tracker.state()
    assert state["answer_kinds"]["pair"] == 1
    assert state["answer_kinds"]["name"] == 1
    assert state["response_kinds"]["pair"] == 1
    assert state["response_kinds"]["name"] == 1
    assert state["single_answer_rate"] == 0.5


def test_imitate_commands_are_classified_as_imitation():
    tracker = CommunicationTracker()
    tracker.note_voice([{"cmd": "say", "call": "imitate",
                         "unit": 3}])
    assert tracker.state()["answer_kinds"]["imitation"] == 1
    assert tracker.state()["answer_kinds"]["other"] == 0


def test_tracker_judges_answer_against_the_asked_scene():
    class Words:
        social_confirmed = 0
        social_mismatches = 0

    tracker = CommunicationTracker()
    words = Words()
    tracker.observe({"action": "ask", "target": "tv"}, {}, words,
                    current_scene="5")
    tracker.note_voice([{"cmd": "say", "call": "name", "scene": "5"}])
    tracker.observe({"action": "repeat", "target": "tv", "text": "ball",
                     "why": "confirming the learner's answer"}, {}, words)
    assert tracker.state()["answer_matches"] == 1
    assert tracker.state()["answer_accuracy"] == 1.0

    tracker.observe({"action": "ask", "target": "tv"}, {}, words,
                    current_scene="5")
    tracker.note_voice([{"cmd": "say", "call": "pair", "scene": "5|8"}])
    tracker.observe({"action": "repeat", "target": "tv", "text": "ball",
                     "why": "confirming the learner's answer"}, {}, words)
    assert tracker.state()["answer_partials"] == 1

    tracker.observe({"action": "ask", "target": "tv"}, {}, words,
                    current_scene="5")
    tracker.note_voice([{"cmd": "say", "call": "pair", "scene": "4|8"}])
    tracker.observe({"action": "repeat", "target": "tv", "text": "ball",
                     "why": "confirming the learner's answer"}, {}, words)
    assert tracker.state()["answer_mismatches"] == 1
    assert tracker.state()["answer_accuracy"] == 0.3333


def test_evaluation_reports_answer_accuracy(tmp_path):
    from core.evaluation import evaluate

    state = {
        "turns": 5, "asks": 1, "responses": 1, "confirmed": 1,
        "timeouts": 0, "corrections": 0, "response_rate": 1.0,
        "confirmation_rate": 1.0, "single_answer_rate": 1.0,
        "answer_matches": 1, "answer_partials": 0,
        "answer_mismatches": 0, "answer_accuracy": 1.0,
    }
    (tmp_path / "communication_state.json").write_text(
        json.dumps(state), encoding="utf-8")
    metrics = evaluate(str(tmp_path))
    assert metrics["communication"]["answer_accuracy"] == 1.0
    assert metrics["communication"]["answer_matches"] == 1


def test_confirmation_is_credited_after_the_teacher_speech_arrives():
    class Words:
        social_confirmed = 0
        social_mismatches = 0

    tracker = CommunicationTracker()
    words = Words()
    tracker.observe({"action": "ask", "target": "tv"}, {}, words)
    tracker.observe({"action": "repeat", "target": "tv", "text": "ball",
                     "why": "confirming the learner's answer"}, {}, words)
    # The teacher waits for the learner's own utterance to end; the heard
    # repetition can arrive several loop turns after the repeat action.
    for _ in range(7):
        tracker.observe(None, {}, words)
    words.social_confirmed = 1
    state = tracker.observe(None, {}, words)
    assert state["confirmed"] == 1
    assert state["confirmation_rate"] == 1.0


def test_dialogue_policy_echoes_a_full_learned_answer_sequence():
    inner = _Teacher()
    policy = DialoguePolicy(inner, ask_every=1, min_exposures=1,
                            timeout_s=20.0, cooldown_s=0.0)
    policy.act(_obs(time=0.0), now=0.0)
    ask = policy.act(_obs(time=3.0), now=3.0)
    assert ask["action"] == "ask"
    obs = _obs(time=6.0, vocalizing=True)
    obs["bot"]["words"] = ["ball", "outside", "outside"]
    reply = policy.act(obs, now=6.0)
    assert reply["action"] == "repeat"
    assert reply["text"] == "ball"
    assert reply["words"] == ["ball", "outside", "outside"]
    assert policy.stats()["sequence_echoes"] == 1

    # A wrong answer still gets the asked word only (no echo of its words).
    policy2 = DialoguePolicy(inner, ask_every=1, min_exposures=1,
                             timeout_s=20.0, cooldown_s=0.0)
    policy2.act(_obs(time=0.0), now=0.0)
    policy2.act(_obs(time=3.0), now=3.0)
    obs2 = _obs(time=6.0, vocalizing=True)
    obs2["bot"]["words"] = ["outside", "outside"]
    reply2 = policy2.act(obs2, now=6.0)
    assert reply2["action"] == "repeat"
    assert "words" not in reply2
    assert policy2.stats()["sequence_echoes"] == 0


def test_a_sequence_echo_counts_in_the_operator_ledger():
    class Words:
        social_confirmed = 0
        social_mismatches = 0

    tracker = CommunicationTracker()
    tracker.observe({"action": "ask", "target": "tv"}, {}, Words())
    tracker.note_voice([{"cmd": "say", "call": "pair",
                         "scene": "5|8"}])
    state = tracker.observe(
        {"action": "repeat", "target": "tv", "text": "ball",
         "words": ["ball", "outside"], "why": "confirming the learner's answer"},
        {}, Words())
    assert state["sequence_echoes"] == 1
