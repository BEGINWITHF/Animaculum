"""
Keep the bot fed for a while: wake it, feed a clip, repeat.

The bot sleeps when its sleep pressure crosses the threshold, and a sleeping
bot throws every frame away (PIPE-4).  So a long feed is really a loop of
"wake, feed for eight minutes, wake again" - the arousal window is ten
minutes, so one wake per feed is enough.

    python feed_session.py --hours 2 --panel-token <token>

Clips are rotated so the same scene does not habituate into silence.
"""

import argparse
import os
import subprocess
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
CLIPS = [
    os.path.join(os.environ.get("TEMP", "."), "opencode", "clean", "zoo.avi"),
    os.path.join(os.environ.get("TEMP", "."), "opencode", "clean", "minecraft.avi"),
    os.path.join(os.environ.get("TEMP", "."), "opencode", "clean", "train2.avi"),
    os.path.join(os.environ.get("TEMP", "."), "opencode", "clean", "train.avi"),
]


def wake(host, port, token):
    request = urllib.request.Request(
        "http://%s:%d/api/wake" % (host, port), data=b"", method="POST",
        headers={"Authorization": "Bearer " + token})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            return response.status == 200
    except Exception:                       # noqa: BLE001
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--host", default="100.116.52.73")
    parser.add_argument("--panel-port", type=int, default=8766)
    parser.add_argument("--panel-token", required=True)
    parser.add_argument("--hours", type=float, default=2.0)
    parser.add_argument("--minutes-per-clip", type=float, default=8.0)
    args = parser.parse_args()

    deadline = time.time() + args.hours * 3600
    index = 0
    while time.time() < deadline:
        clip = CLIPS[index % len(CLIPS)]
        index += 1
        if not os.path.exists(clip):
            print("missing clip:", clip)
            return 2

        woke = wake(args.host, args.panel_port, args.panel_token)
        print("%s wake=%s clip=%s"
              % (time.strftime("%H:%M:%S"), woke, os.path.basename(clip)))
        sys.stdout.flush()

        subprocess.run(
            [sys.executable, os.path.join(ROOT, "watch_video.py"), clip,
             "--host", args.host,
             "--seconds", str(int(args.minutes_per_clip * 60)),
             "--scale", "1.0", "--workers", "6", "--fps", "4"],
            cwd=ROOT)

    print("session done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
