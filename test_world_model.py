"""The learned world model: only its own stream, shadow mode, no external weights."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

from core.world_model import OnlineWorldModel


def test_it_starts_at_zero_and_learns_a_linear_stream():
    model = OnlineWorldModel(2, horizons=(1.0,), learning_rate=0.08)
    value = [0.0, 0.0]
    for step in range(120):
        value = [0.5 * value[0] + 0.1, 0.5 * value[1] + 0.1]
        model.observe(value, value, float(step), hand_errors={1.0: 1.0})

    stats = model.stats()["model"]["1.0"]
    assert stats["samples"] >= 20
    assert stats["learned"] is not None
    assert stats["learned"] < 0.2
    assert stats["better"] is True


def test_it_cannot_learn_before_there_is_a_past_sample():
    model = OnlineWorldModel(3, horizons=(1.0,))
    first = model.observe([0.1, 0.2, 0.3], [0.1, 0.2, 0.3], 0.0)
    assert first == {}


def test_its_state_round_trips_without_external_weights():
    model = OnlineWorldModel(2, horizons=(1.0,))
    model.observe([0.1, 0.2], [0.1, 0.2], 0.0)
    model.observe([0.2, 0.3], [0.2, 0.3], 1.0)

    again = OnlineWorldModel(2, horizons=(1.0,))
    assert again.load_state(model.state()) is True
    assert again.weights[1.0]["w"].shape == (2, 5)


def test_the_pipeline_keeps_a_shadow_model_per_sense(tmp_path):
    from core.memory_pipeline import MemoryPipeline

    p = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                       policy={"min_salience": 0.0})
    for step in range(4):
        p.record("hearing", {"what": [[0.2] * 11]}, salience=0.9,
                 now=float(step))

    assert "hearing" in p.world_models
    stats = p.stats()["world_model"]["hearing"]
    assert stats["dim"] == 11
    assert "1.0" in stats["model"] or "0.25" in stats["model"]
