"""
Feed the screen - a game, a video player, anything - to the running host.

This is the bridge the author asked about: "后续可以将它接到游戏里获得更多数据".
It is a device like the phone (CAP-7: it ships raw frames and perceives
nothing), so it needs no change to the host and no new protocol.

    python capture_screen.py                       whole primary screen, 2 fps
    python capture_screen.py --region 0,0,960,540  a corner of it
    python capture_screen.py --fps 1 --seconds 600 ten minutes at one frame a second

Why so slow by default: the bot's memory pipeline runs on wall clock (a 30 s
event window, a 4.2 h sleep decay), and the uplink has to carry every frame.
Two frames a second is already twenty times the phone's rate.

The host must be awake and its uplink reachable.  Nothing is stored on this
side: a frame is grabbed, JPEG-encoded, posted, and dropped.
"""

import argparse
import json
import os
import sys
import time
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(ROOT, "configs", "uplink.json")
PATH = "/v1/observations"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--host", default="100.116.52.73")
    parser.add_argument("--fps", type=float, default=2.0)
    parser.add_argument("--seconds", type=float, default=0.0)
    parser.add_argument("--region", default="",
                        help="x,y,w,h - default is the whole primary screen")
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--quality", type=int, default=80)
    parser.add_argument("--device", default="screen-eye")
    args = parser.parse_args()

    import cv2
    import numpy as np
    from PIL import ImageGrab

    with open(CONFIG, encoding="utf-8") as fh:
        cfg = json.load(fh)
    token, port = cfg["token"], int(cfg["port"])

    box = None
    if args.region:
        parts = [int(x) for x in args.region.split(",")]
        if len(parts) != 4:
            print("--region wants x,y,w,h")
            return 2
        x, y, w, h = parts
        box = (x, y, x + w, y + h)

    interval = 1.0 / max(args.fps, 0.1)
    deadline = time.monotonic() + args.seconds if args.seconds else None
    sent = failed = 0
    next_at = time.monotonic()

    print("capturing %s at %.1f fps -> %s:%d"
          % (box or "the whole screen", args.fps, args.host, port))

    while True:
        if deadline is not None and time.monotonic() >= deadline:
            break
        try:
            image = ImageGrab.grab(bbox=box) if box else ImageGrab.grab()
        except Exception as exc:                 # noqa: BLE001
            print("cannot grab the screen:", exc)
            return 2

        frame = np.array(image)[:, :, ::-1]      # RGB -> BGR for cv2
        if args.scale != 1.0:
            frame = cv2.resize(frame, None, fx=args.scale, fy=args.scale,
                               interpolation=cv2.INTER_AREA)
        ok, buffer = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), args.quality])
        if not ok:
            continue

        request = urllib.request.Request(
            "http://%s:%d%s" % (args.host, port, PATH),
            data=buffer.tobytes(), method="POST",
            headers={"Authorization": "Bearer " + token,
                     "Content-Type": "image/jpeg",
                     "X-Device-Id": args.device,
                     "X-Captured-At": str(int(time.time() * 1000))})
        try:
            with urllib.request.urlopen(request, timeout=15) as response:
                if response.status == 200:
                    sent += 1
                else:
                    failed += 1
        except Exception:                        # noqa: BLE001
            failed += 1

        if (sent + failed) % 20 == 0:
            print("  %d frames, %d failed" % (sent + failed, failed))
            sys.stdout.flush()

        next_at += interval
        delay = next_at - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        else:
            next_at = time.monotonic()

    print("sent %d, failed %d" % (sent, failed))
    return 0


if __name__ == "__main__":
    sys.exit(main())
