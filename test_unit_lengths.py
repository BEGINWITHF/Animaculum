"""
Tests for the run-length measurement (unit_lengths.py).

Why test a script that changes nothing: it is the only evidence behind the
open question in `Diary/PINNED-PLAN.md` #9 - whether `MAX_UNIT_MS = 400`
throws away long syllables or continuous sound.  A measurement tool that
silently miscounts would settle that question wrongly, and the numbers it
prints are quoted in the diary.

What is pinned here is the *shape* of the measurement, not the distribution:
three bursts in a second are three runs, and a run's length is its frames
times the frame size, not a guess.

Run:
    python -m pytest test_unit_lengths.py -v
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import unit_lengths
from core import words

RATE = 16000


def bursts(spans, seconds=1.0):
    """A chunk that is silent except for the given (start, end) second spans."""
    audio = np.zeros(int(RATE * seconds), dtype=np.int16)
    for start, end in spans:
        audio[int(start * RATE):int(end * RATE)] = 12000
    return audio


def test_three_bursts_are_three_runs():
    audio = bursts([(0.10, 0.20), (0.40, 0.55), (0.75, 0.95)])
    runs = unit_lengths.runs_in_chunk(audio, RATE)
    assert len(runs) == 3


def test_run_length_is_frames_times_frame_size():
    # 100 ms of sound, frame 20 ms -> five frames, and the run is measured in
    # milliseconds of audio, not in frame count.
    audio = bursts([(0.40, 0.50)])
    runs = unit_lengths.runs_in_chunk(audio, RATE)
    assert len(runs) == 1
    assert abs(runs[0] - 100.0) <= 20.0


def test_continuous_sound_is_one_run_spanning_the_chunk():
    # This is the case the diary is about: speech or music whose energy never
    # dips, which the 400 ms cap throws away whole.
    audio = np.full(RATE, 12000, dtype=np.int16)
    runs = unit_lengths.runs_in_chunk(audio, RATE)
    assert len(runs) == 1
    assert runs[0] >= 900.0


def test_silence_produces_nothing():
    audio = np.zeros(RATE, dtype=np.int16)
    assert unit_lengths.runs_in_chunk(audio, RATE) == []


def test_chunk_shorter_than_two_frames_produces_nothing():
    audio = np.full(words.FRAME_MS, 12000, dtype=np.int16)   # one frame only
    assert unit_lengths.runs_in_chunk(audio, RATE) == []
