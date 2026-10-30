"""
The real cross-situational test: every scene is ambiguous, only the counts
resolve it.

Design (Yu & Smith 2007): each trial shows one object and plays *two* words -
the one that belongs to it, and a distractor that belongs to nothing.  Within
a trial there is no way to tell which word refers to the thing; across
trials the distractor keeps arriving everywhere and its lift stays near one,
while the true word only ever arrives with its own object and climbs.

    python teach_words.py --trials 12            teach, then report
    python teach_words.py --trials 0 --probe     only show the objects

Afterwards, read `/api/status` -> `words.scenes`: it is the answer sheet.
"""

import argparse
import json
import os
import sys
import time
import urllib.request
import wave

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(ROOT, "configs", "uplink.json")
PATH = "/v1/observations"
CLEAN = os.path.join(os.environ.get("TEMP", "."), "opencode", "clean")

# Three objects, three words, one of which is a distractor used everywhere.
OBJECTS = {
    "A": {"shape": "square", "colour": (40, 200, 60)},
    "B": {"shape": "circle", "colour": (220, 60, 40)},
    "C": {"shape": "triangle", "colour": (60, 90, 230)},
}
WORDS = {"A": "baba_loud.wav", "B": "kiki_loud.wav",
         "C": "loo_loud.wav"}
# Heard in every trial, and tied to nothing: the ambiguity that makes a
# single trial uninformative and the counts over trials decisive.
DISTRACTOR = "dah_loud.wav"


def frame_for(name):
    spec = OBJECTS[name]
    frame = np.full((240, 320, 3), 30, np.uint8)
    centre = (160, 120)
    if spec["shape"] == "square":
        cv2.rectangle(frame, (115, 75), (205, 165), spec["colour"], -1)
    elif spec["shape"] == "circle":
        cv2.circle(frame, centre, 45, spec["colour"], -1)
    else:
        points = np.array([[160, 70], [105, 170], [215, 170]], np.int32)
        cv2.fillPoly(frame, [points], spec["colour"])
    return frame


def read_wav(path):
    with wave.open(path, "rb") as handle:
        return handle.readframes(handle.getnframes()), handle.getframerate()


def post(host, port, token, body, content_type, headers=None):
    request = urllib.request.Request(
        "http://%s:%d%s" % (host, port, PATH), data=body, method="POST",
        headers=dict({"Authorization": "Bearer " + token,
                      "Content-Type": content_type,
                      "X-Device-Id": "teacher",
                      "X-Captured-At": str(int(time.time() * 1000))},
                     **(headers or {})))
    with urllib.request.urlopen(request, timeout=25) as response:
        return response.status == 200


def show(host, port, token, name, frames=3):
    ok, buffer = cv2.imencode(".jpg", frame_for(name))
    if not ok:
        return
    for _ in range(frames):
        post(host, port, token, buffer.tobytes(), "image/jpeg")
        time.sleep(0.10)


def play(host, port, token, wav):
    pcm, rate = read_wav(os.path.join(CLEAN, wav))
    post(host, port, token, pcm, "audio/pcm",
         {"X-Sample-Rate": str(rate), "X-Channels": "1"})


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--host", default="100.116.52.73")
    parser.add_argument("--trials", type=int, default=12,
                        help="trials per object (each plays 2 words)")
    parser.add_argument("--probe", action="store_true",
                        help="only show the objects, no sound")
    args = parser.parse_args()

    with open(CONFIG, encoding="utf-8") as fh:
        cfg = json.load(fh)
    token, port = cfg["token"], int(cfg["port"])

    if args.probe:
        print("probing - no sound, only the objects")
        for name in OBJECTS:
            show(args.host, port, token, name, frames=4)
            time.sleep(0.6)
        print("done")
        return 0

    total = args.trials * len(OBJECTS)
    print("teaching %d trials: each object once per round, "
          "its own word plus a distractor" % total)

    index = 0
    for _ in range(args.trials):
        for name in OBJECTS:
            index += 1
            show(args.host, port, token, name)
            play(args.host, port, token, WORDS[name])          # the real word
            time.sleep(0.15)
            play(args.host, port, token, DISTRACTOR)           # distractor
            time.sleep(0.25)
            if index % 9 == 0:
                print("  %d/%d" % (index, total))
                sys.stdout.flush()

    print("done - read /api/status -> words.scenes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
