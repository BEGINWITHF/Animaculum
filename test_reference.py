"""
Object-level reference (OPEN-57): a word is about the thing attention is on.

Before this, word learning and naming keyed a scene by every category in the
frame.  The proposal already picks one attended region; these tests pin down
that its ledger key - not the whole-frame set - is the referent.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import cv2
except ImportError:                     # pragma: no cover - bare interpreter
    cv2 = None

needs_cv2 = pytest.mark.skipif(cv2 is None, reason="opencv is not installed")

from core.seeing import SeeingSystem, scene_key


def _two_things_frame(textured_left=False):
    """
    Two saturated objects far apart, on a flat grey background.

    The right-hand blue block carries the saliency peak by default; a white
    checker on the red left block moves the peak there without changing the
    two regions.  Both produce two proposed regions and two ledger keys.
    """
    frame = np.full((240, 320, 3), 90, dtype=np.uint8)
    frame[80:160, 40:120] = (0, 0, 200)       # BGR red block on the left
    frame[80:160, 200:280] = (255, 0, 0)     # BGR blue block on the right
    if textured_left:
        frame[80:160:10, 40:120:10] = (255, 255, 255)
    return frame


@needs_cv2
def test_attention_selects_one_referent_out_of_two_things(tmp_path):
    seeing = SeeingSystem(str(tmp_path))
    seeing.see_frame(_two_things_frame())

    assert len(set(seeing.last_induction)) >= 2
    assert seeing.last_attended in seeing.last_induction
    assert scene_key(seeing) == seeing.last_attended
    whole_frame = "|".join(sorted(set(seeing.last_induction)))
    assert scene_key(seeing) != whole_frame


@needs_cv2
def test_moving_attention_moves_the_referent(tmp_path):
    seeing = SeeingSystem(str(tmp_path))

    seeing.see_frame(_two_things_frame())
    first = scene_key(seeing)
    assert len(set(seeing.last_induction)) >= 2

    seeing.see_frame(_two_things_frame(textured_left=True))
    second = scene_key(seeing)
    assert len(set(seeing.last_induction)) >= 2
    assert second != first


def test_the_whole_frame_is_only_a_fallback():
    class Legacy:
        last_induction = ["3", "1", "3"]

    class Attended:
        last_attended = "7"
        last_induction = ["1", "3"]

    class Empty:
        last_induction = []

    assert scene_key(Legacy()) == "1|3"
    assert scene_key(Attended()) == "7"
    assert scene_key(Empty()) == ""


@needs_cv2
def test_a_rejected_frame_leaves_no_referent_behind(tmp_path):
    seeing = SeeingSystem(str(tmp_path))
    seeing.see_frame(_two_things_frame())
    assert seeing.last_attended is not None

    assert seeing.undo_last() is True
    assert seeing.last_attended is None
    assert seeing.last_induction == []
    assert scene_key(seeing) == ""


@needs_cv2
def test_a_word_heard_while_looking_at_one_thing_binds_to_that_thing(tmp_path):
    """The host path uses the attended category, not the whole frame."""
    from core.host_ingest import HostIngest
    from core.memory_pipeline import MemoryPipeline
    from core.sensory import SensorySystem

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)

    ok, buffer = cv2.imencode(".jpg", _two_things_frame())
    assert ok
    ingest("vision", buffer.tobytes(), {"device": "cam"})

    attended = senses.seeing.last_attended
    assert attended is not None
    assert len(set(senses.seeing.last_induction)) >= 2

    rate = 16000
    t = np.arange(int(rate * 0.4)) / float(rate)
    samples = (np.sin(2 * np.pi * 440 * t) * 16000).astype("<i2")
    ingest("sound", samples.tobytes(),
           {"device": "mic", "sample_rate": rate})

    assert senses.words.seen >= 1
    assert (0, attended) in senses.words.pairs
    assert all("|" not in scene for (_unit, scene) in senses.words.pairs)
