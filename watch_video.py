"""
TEMPORARY TOOL - 2026-10-29.  Not part of the bot.

Why this exists
---------------
The bot has one eye: a phone, one frame every ten seconds, about 5,760 frames
on a good day.  The author asked whether it could watch video first, because
that is the only large source of frames available.  This script is the
experiment that decides whether that helps.  It is not a feature, it is not
in the pipeline, and it can be deleted without touching anything else.

What it does
------------
Decodes a video file and posts its frames to the *running host*, one at a
time, at real time, through the same uplink a phone uses (CAP-5, CAP-7: the
device ships raw bytes and the host perceives).  Nothing is analysed here.
The frame is resized and re-encoded to JPEG - that is what a phone already
sends - and the pixels are not kept anywhere.

Why real time, and not as fast as possible
------------------------------------------
The bot's memory runs on wall clock: events cut at 30 s (WINDOW_S), sleep
pressure integrates over hours, a startle lasts ten minutes.  Feeding a
video faster than it was filmed would compress a day into an hour and every
one of those clocks would be measuring a fiction.  So the frames go out at
the video's own pace, and a five-minute clip takes five minutes.

Why it may not tell us what we want
-----------------------------------
The vision ledger holds at most 500 categories.  At five frames a second,
five minutes is 1,500 frames - enough to fill and start replacing.  If a
clip only ever *replaces* categories rather than adding them, the answer is
"it is full", not "it is learning".

    python watch_video.py clip.mp4                 feed a clip
    python watch_video.py clip.mp4 --dry-run       inspect it, send nothing
    python watch_video.py clip.mp4 --seconds 60    first minute only
    python watch_video.py clip.mp4 --start 30      begin 30 s in

The host must be awake.  While it sleeps, every frame is discarded and
counted as `dropped_asleep` (PIPE-4) - a whole clip can vanish that way.
Check `state` on the operator panel first, and press Wake if needed.
"""

import argparse
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(ROOT, "configs", "uplink.json")
PATH = "/v1/observations"
AUDIO_RATE = 16000


def find_ffmpeg():
    """The decoder used for the sound track; None when there is none."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    for candidate in (
            r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
            os.path.expandvars(
                r"%LOCALAPPDATA%\Microsoft\WinGet\Packages"
                r"\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe"
                r"\ffmpeg-8.1.2-full_build\bin\ffmpeg.exe")):
        if os.path.exists(candidate):
            return candidate
    return None



def load_config(path=CONFIG):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def post(host, port, token, device, jpeg, captured_at_ms):
    request = urllib.request.Request(
        "http://%s:%d%s" % (host, port, PATH),
        data=jpeg,
        method="POST",
        headers={
            "Authorization": "Bearer %s" % token,
            "Content-Type": "image/jpeg",
            "X-Device-Id": device,
            "X-Captured-At": str(captured_at_ms),
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError):
        return False


def post_audio(host, port, token, device, pcm, rate, captured_at_ms):
    request = urllib.request.Request(
        "http://%s:%d%s" % (host, port, PATH),
        data=pcm,
        method="POST",
        headers={
            "Authorization": "Bearer %s" % token,
            "Content-Type": "audio/pcm",
            "X-Device-Id": device,
            "X-Sample-Rate": str(rate),
            "X-Channels": "1",
            "X-Captured-At": str(captured_at_ms),
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=20) as response:
            return response.status == 200
    except (urllib.error.URLError, OSError):
        return False


def stream_audio(ffmpeg, path, start, seconds):
    """
    Yield 1-second s16le mono chunks from the clip's sound track.

    ffmpeg is used rather than a Python decoder because the point is to take
    the audio exactly as the file carries it.  Nothing is transcribed: what
    leaves here is PCM, and the host is the only thing that hears it (CAP-7).
    """
    command = [ffmpeg, "-v", "error", "-nostdin"]
    if start > 0:
        command += ["-ss", str(start)]
    command += ["-i", path, "-vn", "-ac", "1", "-ar", str(AUDIO_RATE),
                "-f", "s16le", "-"]
    process = subprocess.Popen(command, stdout=subprocess.PIPE,
                               stderr=subprocess.DEVNULL)
    chunk_bytes = AUDIO_RATE * 2
    try:
        while True:
            chunk = process.stdout.read(chunk_bytes)
            if not chunk:
                break
            yield chunk
    finally:
        try:
            process.kill()
        except OSError:
            pass


def run_audio(ffmpeg, args, host, port, token, wall_start, stats, deadline):
    """
    Send the sound track alongside the frames, at the same starting instant.

    A phone sends one second of audio for every three seconds of video; a
    file can give every second, and that is nearer to hearing the person
    rather than sampling them.  The pacing is the clip's own, for the same
    reason the frames are: the bot's clocks are wall clocks.
    """
    started = time.monotonic()
    index = 0
    try:
        for chunk in stream_audio(ffmpeg, args.path, args.start,
                                  args.seconds):
            if deadline is not None and time.monotonic() >= deadline:
                break
            captured_at = int((wall_start + index) * 1000)
            ok = post_audio(host, port, token, args.device + "-ear",
                            chunk, AUDIO_RATE, captured_at)
            with stats["lock"]:
                if ok:
                    stats["audio_sent"] += 1
                    stats["audio_bytes"] += len(chunk)
                else:
                    stats["audio_failed"] += 1
            index += 1
            delay = started + index - time.monotonic()
            if delay > 0:
                time.sleep(delay)
    except Exception as exc:                      # noqa: BLE001 - a bad clip
        with stats["lock"]:
            stats["audio_error"] = str(exc)


def main():
    parser = argparse.ArgumentParser(
        description="Feed a video file to the running host, in real time. "
                    "TEMPORARY experiment tool (2026-10-29).")
    parser.add_argument("path", help="the video file")
    parser.add_argument("--host", help="default: `host` in configs/uplink.json")
    parser.add_argument("--port", type=int, help="default: the same file")
    parser.add_argument("--token", help="default: the same file")
    parser.add_argument("--device", default="video-eye",
                        help="X-Device-Id stamped on every frame")
    parser.add_argument("--fps", type=float, default=5.0,
                        help="frames per second to send (default 5)")
    parser.add_argument("--workers", type=int, default=4,
                        help="concurrent uploads (default 4); one at a time "
                             "tops out near 1 fps on a slow link")
    parser.add_argument("--scale", type=float, default=0.5,
                        help="resize factor before encoding (default 0.5)")
    parser.add_argument("--quality", type=int, default=85,
                        help="JPEG quality (default 85)")
    parser.add_argument("--seconds", type=float, default=0.0,
                        help="stop after this long (0 = whole clip)")
    parser.add_argument("--start", type=float, default=0.0,
                        help="skip this many seconds of the clip")
    parser.add_argument("--dry-run", action="store_true",
                        help="report what the file is and send nothing")
    parser.add_argument("--no-audio", action="store_true",
                        help="send frames only; the sound track is dropped")
    args = parser.parse_args()

    import cv2

    cfg = {}
    try:
        cfg = load_config()
    except (OSError, ValueError) as exc:
        if not args.dry_run:
            print("cannot read configs/uplink.json: %s" % exc)
            return 2

    host = args.host or cfg.get("host")
    port = args.port or int(cfg.get("port", 8765))
    token = args.token or cfg.get("token", "")

    if not os.path.exists(args.path):
        print("no such file: %s" % args.path)
        return 2

    cap = cv2.VideoCapture(args.path)
    if not cap.isOpened():
        print("cannot open the video: %s" % args.path)
        return 2

    source_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    duration = frames / source_fps if source_fps else 0.0

    print("clip      %s" % args.path)
    print("size      %dx%d, %.1f fps, %d frames, %.1f s"
          % (width, height, source_fps, frames, duration))
    print("sending   %s:%s  at %.1f fps, scale %.2f"
          % (host, port, args.fps, args.scale))
    print("device    %s" % args.device)

    ffmpeg = None if args.no_audio else find_ffmpeg()
    if not args.no_audio and ffmpeg is None:
        print("sound     no ffmpeg found - frames only")
    elif ffmpeg:
        print("sound     the clip's own track, %d Hz mono, one second at a time"
              % AUDIO_RATE)

    if args.dry_run:
        print("dry run: nothing was sent")
        cap.release()
        return 0

    if not host or not token:
        print("host and token must be known; pass --host / --token")
        return 2

    if args.start > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000.0)

    interval = 1.0 / max(args.fps, 0.1)
    started = time.monotonic()
    wall_start = time.time()
    deadline = started + args.seconds if args.seconds > 0 else None
    next_at = started
    # A source at 30 fps sent at 4 fps must skip frames, not stretch the clip
    # into slow motion.  Keeping every frame and pacing them at 4 fps made a
    # 71 s clip take four minutes and put the audio ahead of the picture.
    frame_step = 1
    if source_fps and source_fps > args.fps:
        frame_step = max(1, int(round(source_fps / max(args.fps, 0.1))))

    # One POST takes as long as the round trip does.  The link to this host
    # is 400 ms away, so a strictly sequential sender tops out near 1 fps
    # however politely it is paced - measured 2026-10-29: 5 fps requested,
    # 1.1 fps achieved.  A few workers keep the eye's pace instead of the
    # link's, while the queue's bound is what stops the backlog from growing
    # without limit.
    workers = max(1, int(args.workers))
    send_queue = queue.Queue(maxsize=workers * 2)
    stats = {"sent": 0, "failed": 0, "bytes": 0,
             "audio_sent": 0, "audio_failed": 0, "audio_bytes": 0,
             "audio_error": None, "lock": threading.Lock()}
    lock = stats["lock"]
    lagged = False

    def worker():
        while True:
            item = send_queue.get()
            if item is None:
                send_queue.task_done()
                return
            jpeg, captured_at = item
            ok = post(host, port, token, args.device, jpeg, captured_at)
            with lock:
                if ok:
                    stats["sent"] += 1
                    stats["bytes"] += len(jpeg)
                else:
                    stats["failed"] += 1
                done = stats["sent"] + stats["failed"]
                if done % 25 == 0:
                    print("  %d frames, %.1f MB, %d failed"
                          % (done, stats["bytes"] / 1e6, stats["failed"]))
            send_queue.task_done()

    threads = [threading.Thread(target=worker, daemon=True)
               for _ in range(workers)]
    for thread in threads:
        thread.start()

    audio_thread = None
    if ffmpeg is not None:
        audio_thread = threading.Thread(
            target=run_audio,
            args=(ffmpeg, args, host, port, token, wall_start, stats,
                  deadline),
            daemon=True)
        audio_thread.start()

    try:
        frame_index = 0
        while True:
            if deadline is not None and time.monotonic() >= deadline:
                break
            ok, frame = cap.read()
            if not ok:
                break
            frame_index += 1
            if frame_step > 1 and (frame_index % frame_step) != 0:
                continue

            if args.scale != 1.0:
                frame = cv2.resize(
                    frame, None, fx=args.scale, fy=args.scale,
                    interpolation=cv2.INTER_AREA)

            encoded, buffer = cv2.imencode(
                ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), args.quality])
            if encoded:
                # Stamped by the clip's own timeline, not by when the POST
                # happened to leave: a replay that falls behind is a backlog,
                # and CAP-1 already says a backlog keeps the time it was
                # seen at.
                if source_fps:
                    clip_time = args.start + frame_index / source_fps
                else:
                    clip_time = frame_index / max(args.fps, 0.1)
                captured_at = int((wall_start + clip_time) * 1000)
                if send_queue.full() and not lagged:
                    print("  (link slower than the clip - queue is full, "
                          "falling behind in real time)")
                    lagged = True
                send_queue.put((buffer.tobytes(), captured_at))

            if source_fps:
                next_at = started + args.start + frame_index / source_fps
            else:
                next_at += interval
            delay = next_at - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_at = time.monotonic()
    except KeyboardInterrupt:
        print()
        print("interrupted")
    finally:
        cap.release()
        for _ in threads:
            send_queue.put(None)
        for thread in threads:
            thread.join()

    elapsed = time.monotonic() - started
    sent = stats["sent"]
    if audio_thread is not None:
        # The sound track can run past the last frame (a clip's audio is often
        # a little longer), so wait for it rather than reporting zero before
        # it has sent anything.
        audio_thread.join(timeout=10)
    print("sent %d frames (%.1f MB), %d failed, in %.1f s"
          % (sent, stats["bytes"] / 1e6, stats["failed"], elapsed))
    if elapsed > 0:
        print("rate %.1f frames/s" % (sent / elapsed))
    if audio_thread is not None:
        print("sent %d s of sound (%.1f MB), %d failed"
              % (stats["audio_sent"], stats["audio_bytes"] / 1e6,
                 stats["audio_failed"]))
        if stats["audio_error"]:
            print("sound stopped: %s" % stats["audio_error"])
    print()
    print("Now look at the ledger: `python memory_report.py` on the host, or "
          "the operator panel.  Categories added means it learned from the "
          "clip; categories merely replaced means the 500-row ledger was "
          "already full.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
