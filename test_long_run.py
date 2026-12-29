"""A short multi-day virtual soak: sleep nightly, save, and record trends."""

import os
import sys
import time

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

from core.evaluation import (
    append_history, evaluate, load_history, summarize_history,
)
from core.memory_pipeline import MemoryPipeline, visual_salience
from core.pure_learning import PureLearningSystem
from core.sensory import SensorySystem


def _frame(step):
    frame = np.full((96, 120, 3), 30, dtype=np.uint8)
    x = 8 + (step * 9) % 80
    cv2.rectangle(frame, (x, 25), (x + 28, 65), (0, 190, 0), -1)
    return frame


@needs_vision
def test_three_virtual_days_keep_episodes_and_write_history(tmp_path):
    root = str(tmp_path / "run")
    senses = SensorySystem(os.path.join(root, "senses"))
    brain = PureLearningSystem(os.path.join(root, "pure"))
    pipeline = MemoryPipeline(data_dir=os.path.join(root, "memory"),
                              policy={"min_salience": 0.0})
    pipeline.register("seeing", forget=senses.seeing.forget_pass)
    pipeline.register("hearing", forget=senses.hearing.forget_pass)
    pipeline.register("learning", forget=brain.forget_pass)
    pipeline.register("sensory", forget=senses.forget_pass)

    history = os.path.join(root, "evaluation_history.jsonl")
    start = time.time()
    recorded_after = []
    for day in range(3):
        for step in range(10):
            now = start + day * 86400.0 + step * 1800.0
            observed = senses.see_frame(_frame(day * 10 + step),
                                        source="soak")
            what = observed["analysis"].get("what") or []
            entry = pipeline.record(
                "seeing", {"what": what},
                salience=0.9,
                now=now)
            if entry is None:
                senses.seeing.undo_last()
            brain.learn_from(entry, senses.seeing.last_induction)

        night = start + day * 86400.0 + 6 * 3600.0
        pipeline.sleep(now=night, reason="night %d" % day)
        pipeline.save()
        senses._save_state(force=True)
        brain._save_state()
        metrics = evaluate(root)
        append_history(metrics, history, now=night)
        recorded_after.append(metrics["memory"]["recorded"])

    rows = load_history(history)
    assert len(rows) == 3
    assert pipeline.episodes.count() > 0
    trend = {item["metric"]: item for item in summarize_history(rows)}
    assert trend["memory.recorded"]["last"] >= trend["memory.recorded"]["first"]
    assert recorded_after[-1] > 0
    assert os.path.exists(os.path.join(root, "memory",
                                       "pipeline_state.json"))
    assert os.path.exists(os.path.join(root, "memory", "episodes.json"))
