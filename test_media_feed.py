"""
Tests for local video feeding the room screens (core/media_feed.py).

Only pixels and PCM enter the room; the path and container metadata stay in
the environment.  Pacing is by room time, so a short test clip is enough.
"""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import cv2
except ImportError:                     # pragma: no cover - bare interpreter
    cv2 = None

needs_cv2 = pytest.mark.skipif(cv2 is None, reason="opencv is not installed")

from core.habitat import Habitat, SAMPLE_RATE
from core.media_feed import VideoFeed, attach_video, read_audio


def _make_clip(tmp_path, seconds=2.0, fps=5.0, size=(64, 48)):
    path = str(tmp_path / "clip.avi")
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"),
                             fps, size)
    if not writer.isOpened():
        pytest.skip("this OpenCV build cannot write an AVI clip")
    frames = int(round(seconds * fps))
    for index in range(frames):
        color = (20 + 20 * index, 100, 220 - 20 * index)
        frame = np.full((size[1], size[0], 3), color, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path, frames


@needs_cv2
def test_video_feed_reads_frames_by_room_time_and_loops(tmp_path):
    path, frames = _make_clip(tmp_path)
    feed = VideoFeed(path, loop=True)
    try:
        assert feed.fps == pytest.approx(5.0, rel=0.2)
        assert feed.frame_count == frames
        first = feed.frame_at(0.0)
        later = feed.frame_at(0.4)
        assert first is not None and later is not None
        assert not np.array_equal(first, later)
        looped = feed.frame_at(2.0)          # exactly one clip later
        assert int(np.abs(looped.astype(int) - first.astype(int)).mean()) < 15
    finally:
        feed.close()


@needs_cv2
def test_attaching_a_clip_sets_the_screen_and_its_audio(tmp_path):
    path, _frames = _make_clip(tmp_path)
    habitat = Habitat()
    tone = (np.sin(2 * np.pi * 440 * np.arange(SAMPLE_RATE) / SAMPLE_RATE)
            * 0.5).astype(np.float32)
    before = habitat.render().copy()

    feed = attach_video(habitat, path, target="tv", audio=tone)
    try:
        assert habitat.tv_on is True
        assert habitat.phone_on is False
        assert habitat._tv_feed_audio is not None
        feed.apply(habitat, "tv", now=0.4)
        after = habitat.render()
        assert not np.array_equal(before, after)
        # The path is environment state and never enters the room's state.
        assert "clip.avi" not in str(habitat.state())
        assert "media" not in habitat.state()
        # The room microphone hears the clip through the same air.
        audio = habitat.audio(0.5)
        assert audio.dtype == np.int16 and audio.size == SAMPLE_RATE // 2
        assert float(np.abs(audio).mean()) > 20.0
    finally:
        feed.close()


@needs_cv2
def test_attaching_to_the_phone_uses_the_phone_seam(tmp_path):
    path, _frames = _make_clip(tmp_path)
    habitat = Habitat()
    feed = attach_video(habitat, path, target="phone", audio=None,
                        use_audio=False)
    try:
        assert habitat.phone_on is True
        assert habitat.tv_on is False
        assert habitat._phone_feed_frame is not None
        assert habitat._tv_feed_frame is None
    finally:
        feed.close()


def test_read_audio_decodes_raw_pcm_without_ffmpeg_or_metadata(monkeypatch):
    import core.media_feed as media

    raw = np.array([0, 16384, -16384, 32767], dtype="<i2").tobytes()

    def fake_run(command, **kwargs):
        assert "clip.avi" in command
        assert "-vn" in command and "-ac" in command
        return SimpleNamespace(returncode=0, stdout=raw)

    monkeypatch.setattr(media.subprocess, "run", fake_run)
    data = read_audio("clip.avi", rate=16000, ffmpeg="/usr/bin/ffmpeg")

    assert data.dtype == np.float32
    assert data.shape == (4,)
    assert float(data[1]) == pytest.approx(0.5, abs=1e-3)

    monkeypatch.setattr(media, "_find_ffmpeg", lambda: None)
    assert read_audio("clip.avi", ffmpeg=None) is None
