"""The forward model: predict the next view, learn from the difference."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.forward import FEATURE_DIM, ForwardModel, frame_feature   # noqa: E402


def test_a_frame_becomes_a_bounded_fixed_feature():
    frame = np.zeros((48, 64, 3), dtype=np.uint8)
    frame[:] = (20, 40, 200)

    feature = frame_feature(frame)

    assert feature.shape == (FEATURE_DIM,)
    assert np.all(feature >= 0.0) and np.all(feature <= 1.0)


def test_a_coloured_middle_shows_up_in_the_feature():
    empty = np.zeros((48, 64, 3), dtype=np.uint8)
    empty[:] = (20, 20, 20)
    filled = empty.copy()
    filled[:, 26:38] = (90, 200, 255)

    assert frame_feature(empty)[-1] < 0.1
    assert frame_feature(filled)[-1] > 0.5


def test_it_starts_at_zero():
    model = ForwardModel(dim=4)
    assert np.allclose(model.predict([0.5] * 4, "move"), 0.0)
    assert model.mean_error() is None


def test_it_learns_a_linear_transition():
    """y = 0.5 x + 0.2, one action: the error must fall toward zero."""
    model = ForwardModel(dim=4, rate=0.05)
    rng = np.random.default_rng(7)
    first = last = None
    for _ in range(1200):
        x = rng.random(4)
        y = 0.5 * x + 0.2
        error = model.observe(x, "move", y)
        if first is None:
            first = error
        last = error

    assert last < first * 0.05
    assert last < 1e-3
    assert model.mean_error("move") < 1e-3


def test_actions_are_kept_apart():
    model = ForwardModel(dim=3, rate=0.1)
    model.observe([1.0, 0.0, 0.0], "turn", [0.0, 1.0, 0.0])
    assert model.mean_error("turn") is not None
    assert model.mean_error("move") is None


def test_the_error_history_is_bounded():
    model = ForwardModel(dim=2, rate=0.01, history=10)
    for _ in range(40):
        model.observe([0.2, 0.3], "reach", [0.2, 0.3])
    assert len(model.errors["reach"]) == 10
