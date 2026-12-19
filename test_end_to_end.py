"""
One short room session through every layer at once.

The unit suites each protect one mechanism; this one guards the seams: room
frame and PCM -> the same gate -> memory and learning -> body -> words ->
voice in the room -> imitation feedback -> saved state -> read-only
evaluation -> reload.  It caught two real integration failures on
2026-12-20: a saved motor offset (three numbers) wiped the vocabulary on
reload, and the operator status payload became a method in world mode.
"""

import os
import sys
import threading
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

numpy = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from core import statefile                       # noqa: E402
from core.body import Body                       # noqa: E402
from core.evaluation import evaluate             # noqa: E402
from core.habitat import HabitatEye              # noqa: E402
from core.host_ingest import HostIngest          # noqa: E402
from core.imitation import ImitationLoop         # noqa: E402
from core.memory_pipeline import (               # noqa: E402
    MemoryPipeline, visual_salience,
)
from core.pure_learning import PureLearningSystem  # noqa: E402
from core.sensory import SensorySystem            # noqa: E402
from core.seeing import scene_key                # noqa: E402
from core.teacher import ScriptedTeacher, TeacherLoop  # noqa: E402
from core.teacher_voice import CvVoice            # noqa: E402
from core.voice import Voice                      # noqa: E402
from core.words import Words                      # noqa: E402


def test_one_room_session_traverses_the_whole_stack_and_reloads(tmp_path):
    root = str(tmp_path / "run")
    eye = HabitatEye()
    eye.habitat.tv_on = True
    senses = SensorySystem(os.path.join(root, "senses"))
    pipeline = MemoryPipeline(
        data_dir=os.path.join(root, "memory"),
        policy={"min_salience": 0.15})
    brain = PureLearningSystem(os.path.join(root, "pure"))
    body = Body()
    pipeline.body = body
    eye.body = body
    pipeline.register("seeing", forget=senses.seeing.forget_pass)
    pipeline.register("hearing", forget=senses.hearing.forget_pass)
    pipeline.register("learning", forget=brain.forget_pass)
    pipeline.register("sensory", forget=senses.forget_pass)
    pipeline.register("words", forget=senses.words.forget_pass)
    ingest = HostIngest(senses, pipeline, threading.RLock(),
                        learn=brain.learn_from)
    voice = Voice()
    imitation = ImitationLoop()
    teacher_loop = TeacherLoop(ScriptedTeacher(say_gap=1.0), period_s=1.0)
    teacher_voice = CvVoice()
    all_calls = []

    for _step in range(40):
        result = senses.see_frame(eye.see(), source="world")
        analysis = result.get("analysis") or {}
        what = analysis.get("what") or []
        entry = pipeline.record(
            "seeing", {"what": what},
            salience=visual_salience(senses.seeing.last_induction,
                                     senses.seeing.known_objects))
        if entry is None:
            senses.seeing.undo_last()
        else:
            brain.learn_from(entry, senses.seeing.last_induction)

        action = teacher_loop.consider(
            eye.habitat.teacher_observation(), eye.habitat.time)
        if action:
            eye.habitat.teacher_action(action, teacher_voice)

        answer = ingest(
            "sound", eye.hear(0.5).tobytes(),
            {"device": "room", "sample_rate": eye.rate, "channels": 1}) or {}
        eye.act(analysis)

        calls = []
        if answer and not answer.get("self"):
            calls = imitation.consider(
                senses.words, voice, answer.get("heard_units") or [],
                time.time(), body)
        if not calls and not pipeline.asleep:
            scene = scene_key(senses.seeing)
            calls = voice.name(
                senses.words, scene, time.time(), body,
                scene_at=getattr(senses.seeing, "last_induction_at", 0.0))
        if calls:
            all_calls.extend(calls)
            for command in calls:
                if command.get("cmd") == "say" and command.get("f1"):
                    senses.words.expect_self(
                        command["f1"], command["f2"], time.time(), window=5.0)
            eye.speak(calls)

    assert pipeline.total_recorded > 0
    assert senses.words.templates
    assert voice.spoken_count > 0
    assert imitation.stats()["started"] >= 1
    assert any(c.get("cmd") == "say" for c in all_calls)

    # Save and read back the way a restart and the evaluator do.
    pipeline.save()
    senses._save_state(force=True)
    brain._save_state()
    statefile.save(os.path.join(root, "body_state.json"), body.state())
    statefile.save(os.path.join(root, "world_state.json"), eye.state())

    reloaded = Words()
    reloaded.load(senses.words.state())
    assert len(reloaded.templates) == len(senses.words.templates)
    assert reloaded.phrases == senses.words.phrases
    assert reloaded.motor == senses.words.motor

    metrics = evaluate(root)
    assert metrics["words"]["units"] == len(senses.words.templates)
    assert metrics["words"]["associations"] == len(senses.words.pairs)
    assert metrics["memory"]["recorded"] == pipeline.total_recorded
    assert metrics["seeing"]["categories"] > 0
    assert metrics["hearing"]["categories"] > 0
