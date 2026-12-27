"""Tests for the offline scene candidate precheck helpers."""

import numpy as np

from core.scene_precheck import (SCREEN_VISIBLE, candidate_frame,
                                 precheck_audio, precheck_visual,
                                 visual_descriptors)


def test_candidate_frame_renders_each_screen_without_writing_state():
    image = np.zeros((160, 90, 3), dtype=np.uint8)
    image[:] = (0, 200, 0)
    tv = candidate_frame("tv", image)
    phone = candidate_frame("phone", image)
    assert tv.shape == (240, 320, 3)
    assert phone.shape == (240, 320, 3)
    assert SCREEN_VISIBLE["tv"](0) and not SCREEN_VISIBLE["tv"](1)
    assert SCREEN_VISIBLE["phone"](1) and not SCREEN_VISIBLE["phone"](0)


def test_visual_precheck_scores_against_every_visible_room():
    image = np.zeros((160, 90, 3), dtype=np.uint8)
    image[:] = (200, 200, 0)
    descriptors = visual_descriptors("tv", image)
    assert descriptors
    states = {
        0: {"seeing": {"known_objects": {}}},
        1: {"seeing": {"known_objects": {}}},
    }
    result = precheck_visual("tv", descriptors, states)
    assert result["visible_rooms"] == 1
    assert result["pass"] is True


def test_audio_precheck_accepts_empty_room_states():
    result = precheck_audio(130.0, 560.0, {}, min_rooms=1)
    assert result["total_rooms"] == 0
    assert result["pass"] is False
