"""
A local video file feeding the room's screens and speakers.

This is the seam `Habitat.feed_tv` / `feed_phone` were left for (2026-11-02).
What crosses into the room is only what a real player would produce: RGB
frames and mono PCM.  The path, container metadata, titles and subtitles stay
in the environment and never reach `SensorySystem` or memory (IO-5/IO-6).

The frame pacing follows the room's own clock (`Habitat.time`), not the wall
clock, so `run_habitat.py --steps` remains deterministic and a day of room
time is not compressed into seconds.  Audio comes from the clip's own track
when ffmpeg is available; without it the screen still works and the room
keeps its generated programme audio.

# ASSUMPTION (engineering): frame timing falls back to 5 fps when the
# container does not report a frame rate, and audio is normalized only if
# its peak exceeds 1.0.  Neither is a perceptual parameter.
"""

import shutil
import subprocess

from core.habitat import SAMPLE_RATE

DEFAULT_FPS = 5.0


def _find_ffmpeg():
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in (
            r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
            r"C:\ffmpeg\bin\ffmpeg.exe"):
        try:
            import os
            if os.path.exists(candidate):
                return candidate
        except OSError:
            pass
    return None


def read_audio(path, rate=SAMPLE_RATE, ffmpeg=None):
    """
    Decode the clip's own sound track to mono float32 at `rate`, or None.

    ffmpeg is used only as a decoder, exactly as `watch_video.py` uses it:
    no transcription, no metadata, no sample leaves this function as
    anything except a waveform.
    """
    decoder = ffmpeg or _find_ffmpeg()
    if not decoder:
        return None
    try:
        result = subprocess.run(
            [decoder, "-v", "error", "-i", str(path), "-vn",
             "-ac", "1", "-ar", str(int(rate)),
             "-f", "s16le", "-"],
            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            timeout=120, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    raw = result.stdout or b""
    if result.returncode != 0 or len(raw) < 2:
        return None
    raw = raw[:len(raw) - (len(raw) % 2)]
    import numpy as np
    data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak > 1.0:
        data /= peak
    return data


class VideoFeed:
    """
    Read frames from a local clip at a room-time instant.

    Only the current frame and the previous frame index are kept; frames are
    read sequentially and the clip loops by default.  `audio`, when set, is
    the clip's sound track as a mono float loop for the room's speaker.
    """

    def __init__(self, path, loop=True, audio=None, rate=SAMPLE_RATE):
        import cv2

        self.path = str(path)
        self.loop = bool(loop)
        self.rate = int(rate)
        self.audio = audio
        self.capture = cv2.VideoCapture(self.path)
        if not self.capture.isOpened():
            raise ValueError("cannot open video: %s" % self.path)
        fps = float(self.capture.get(cv2.CAP_PROP_FPS) or 0.0)
        self.fps = fps if fps > 0.0 else DEFAULT_FPS
        count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.frame_count = count if count > 0 else 0
        self._current = -1
        self._frame = None
        self.closed = False

    @property
    def duration_s(self):
        return (self.frame_count / self.fps
                if self.frame_count > 0 and self.fps > 0 else 0.0)

    def frame_at(self, seconds):
        """Frame at room time `seconds`; the last good frame on EOF."""
        import cv2

        if self.closed:
            return None
        index = max(0, int(float(seconds) * self.fps))
        if self.frame_count > 0 and self.loop:
            index %= self.frame_count
        if self._frame is not None and index == self._current:
            return self._frame

        if index < self._current or (self._current >= 0
                                     and index - self._current > 5):
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
            self._current = index - 1

        while self._current < index:
            ok, frame = self.capture.read()
            if not ok:
                if self.loop and self.frame_count > 0:
                    self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self._current = -1
                    ok, frame = self.capture.read()
                    if not ok:
                        break
                    # Loop count could land beyond the end again only if
                    # `frame_count` was wrong; the next guard stops it.
                    index = min(index, self.frame_count - 1)
                else:
                    break
            self._current += 1
            self._frame = frame
        return self._frame

    def apply(self, habitat, target="tv", now=None, with_audio=True):
        """Push the frame at room time `now` into a habitat feed."""
        moment = habitat.time if now is None else float(now)
        frame = self.frame_at(moment)
        audio = self.audio if with_audio else None
        if frame is None:
            return False
        if str(target).lower() == "phone":
            habitat.feed_phone(frame=frame, audio=audio)
        else:
            habitat.feed_tv(frame=frame, audio=audio)
        return True

    def close(self):
        if not self.closed:
            self.closed = True
            try:
                self.capture.release()
            except Exception:               # noqa: BLE001 - release is best effort
                pass


def attach_video(habitat, path, target="tv", loop=True, audio=None,
                 use_audio=True):
    """Open `path` as the TV or phone feed and push its first frame."""
    if audio is None and use_audio:
        audio = read_audio(path, rate=SAMPLE_RATE)
    feed = VideoFeed(path, loop=loop, audio=audio)
    # Operator setup: asking for a clip means that screen is showing it.
    if str(target).lower() == "phone":
        habitat.phone_on = True
    else:
        habitat.tv_on = True
    feed.apply(habitat, target=target, now=habitat.time)
    return feed
