"""
The host's seeing half, with the world in place of the camera.

This exists because a four-space indentation mistake put the whole perception
block under `else: result = None`: the world took no steps and the real camera
path recorded nothing, while the host looked healthy.  The test calls the
same `sense_once` the main loop calls.

Run:
    python -m pytest test_world_host.py -v
"""

import os
import sys
import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import main as host                                    # noqa: E402
from core.memory_pipeline import MemoryPipeline        # noqa: E402
from core.sensory import SensorySystem                 # noqa: E402
from core.world import World, WorldEye                 # noqa: E402


class QuietBrain:
    """No learning needed: this test is about the seeing block."""

    def learn_from(self, *args, **kwargs):
        return None

    def forget_pass(self, *args, **kwargs):
        return 0


def test_sense_once_sees_the_world_and_acts(tmp_path):
    host.senses = SensorySystem(str(tmp_path / "senses"))
    host.pipeline = MemoryPipeline(
        data_dir=str(tmp_path / "memory"), policy={"min_salience": 0.0})
    host.brain = QuietBrain()

    eye = WorldEye()
    no_mic = types.SimpleNamespace(available=False)
    before = len(host.senses.seeing.things_seen)

    host.sense_once(eye, no_mic)

    assert eye.steps == 1
    assert len(host.senses.seeing.things_seen) > before
    assert (host.pipeline.total_recorded
            + host.pipeline.total_dropped) >= 1


def test_sense_once_keeps_the_camera_path_alive(tmp_path):
    """The same block must run when the frame comes from a camera."""
    host.senses = SensorySystem(str(tmp_path / "senses"))
    host.pipeline = MemoryPipeline(
        data_dir=str(tmp_path / "memory"), policy={"min_salience": 0.0})
    host.brain = QuietBrain()

    class FakeCamera:
        available = True

    camera = FakeCamera()
    # `sense_once` calls `senses.see_camera()` for a camera, so point the
    # sensory system at a frame instead of opening hardware.
    host.senses.see_camera = lambda: host.senses.see_frame(
        World().render(), source="camera")

    no_mic = types.SimpleNamespace(available=False)
    before = len(host.senses.seeing.things_seen)

    host.sense_once(camera, no_mic)

    assert len(host.senses.seeing.things_seen) > before


def test_operator_status_works_with_a_world_teacher(tmp_path):
    """
    2026-12-20: `/api/status` returned 500 ('method' object is not iterable)
    whenever the world had a teacher, because the teacher read-out reused
    the local name `stats` that held the pipeline's stats dict.  The live
    evaluation and the operator panel both broke in world mode.
    """
    import main as host
    from core.habitat import HabitatEye
    from core.pure_learning import PureLearningSystem
    from core.teacher import ScriptedTeacher

    host.senses = SensorySystem(str(tmp_path / "senses"))
    host.pipeline = MemoryPipeline(
        data_dir=str(tmp_path / "memory"), policy={"min_salience": 0.0})
    host.brain = PureLearningSystem(data_dir=str(tmp_path / "pure"))
    op = host.Operator(host.senses, host.pipeline, host.brain)
    op.world = HabitatEye()
    op.teacher = ScriptedTeacher()

    payload = op.status()

    assert payload["world"]["teacher"]["backend"] == "scripted"
    assert payload["world"]["steps"] == 0
    assert payload["schema_version"] == 3


def test_operator_history_summary_reads_the_trend_file(tmp_path):
    from core.evaluation import append_history
    from core.pure_learning import PureLearningSystem

    path = str(tmp_path / "evaluation_history.jsonl")
    append_history({"memory": {"recorded": 2}}, path, now=1000.0)
    append_history({"memory": {"recorded": 5}}, path, now=2000.0)
    host.senses = SensorySystem(str(tmp_path / "senses"))
    host.pipeline = MemoryPipeline(
        data_dir=str(tmp_path / "memory"), policy={"min_salience": 0.0})
    host.brain = PureLearningSystem(data_dir=str(tmp_path / "pure"))
    op = host.Operator(host.senses, host.pipeline, host.brain)
    op.history_path = path

    payload = op.status()

    assert payload["history"]["snapshots"] == 2
    recorded = [item for item in payload["history"]["metrics"]
                if item["metric"] == "memory.recorded"][0]
    assert recorded["first"] == 2.0
    assert recorded["last"] == 5.0
    assert recorded["delta"] == 3.0
    assert recorded["series"] == [2.0, 5.0]
