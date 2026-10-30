"""
Teach it two sounds, and see whether it says the right one back.

This is the route-A experiment (CAP-11): no text anywhere.  Each trial shows
one object and plays one spoken syllable, and across trials the sound and the
object co-occur - the way an infant's do.  Then the question is whether the
bot, seeing object A, reproduces the sound that came with A.

    python teach_words.py --trials 12 --host 100.116.52.73

The two sounds must already exist as 16 kHz mono WAVs (see the PowerShell
that writes them: System.Speech with an explicit SpeechAudioFormatInfo).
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

# Two visually distinct objects, and the two sounds they will be paired with.
OBJECTS = {
    "A": {"shape": "square", "colour": (40, 200, 60), "size": 90},
    "B": {"shape": "circle", "colour": (220, 60, 40), "size": 90},
}


def frame_for(name):
    spec = OBJECTS[name]
    frame = np.full((240, 320, 3), 30, np.uint8)
    centre = (160, 120)
    if spec["shape"] == "square":
        half = spec["size"] // 2
        cv2.rectangle(frame, (centre[0] - half, centre[1] - half),
                      (centre[0] + half, centre[1] + half), spec["colour"], -1)
    else:
        cv2.circle(frame, centre, spec["size"] // 2, spec["colour"], -1)
    return frame


def read_wav(path):
    with wave.open(path, "rb") as handle:
        assert handle.getnchannels() == 1, "mono only"
        assert handle.getsampwidth() == 2, "16-bit only"
        rate = handle.getframerate()
        return handle.readframes(handle.getnframes()), rate


def post(host, port, token, body, content_type, headers):
    request = urllib.request.Request(
        "http://%s:%d%s" % (host, port, PATH), data=body, method="POST",
        headers=dict({"Authorization": "Bearer " + token,
                      "Content-Type": content_type,
                      "X-Device-Id": "teacher",
                      "X-Captured-At": str(int(time.time() * 1000))}, **headers))
    with urllib.request.urlopen(request, timeout=20) as response:
        return response.status == 200


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--host", default="100.116.52.73")
    parser.add_argument("--trials", type=int, default=12,
                        help="pairs per object (each trial = frames + sound)")
    parser.add_argument("--baba", default=os.path.join(
        os.environ.get("TEMP", "."), "opencode", "clean", "baba.wav"))
    parser.add_argument("--kiki", default=os.path.join(
        os.environ.get("TEMP", "."), "opencode", "clean", "kiki.wav"))
    args = parser.parse_args()

    with open(CONFIG, encoding="utf-8") as fh:
        cfg = json.load(fh)
    token, port = cfg["token"], int(cfg["port"])

    sounds = {"A": read_wav(args.baba), "B": read_wav(args.kiki)}
    rate = sounds["A"][1]

    order = []
    for _ in range(args.trials):
        order.extend(["A", "B"])

    print("teaching: %d trials (%d per object) at %d Hz"
          % (len(order), args.trials, rate))

    for index, name in enumerate(order):
        ok, buffer = cv2.imencode(".jpg", frame_for(name))
        if not ok:
            continue
        # Three frames first, so the visual category is what is "in mind"
        # when the sound arrives - the referent is what the eye was on.
        for _ in range(3):
            post(args.host, port, token, buffer.tobytes(), "image/jpeg", {})
            time.sleep(0.12)

        pcm, pcm_rate = sounds[name]
        post(args.host, port, token, pcm, "audio/pcm",
             {"X-Sample-Rate": str(pcm_rate), "X-Channels": "1"})
        time.sleep(0.3)

        if index % 6 == 5:
            print("  %d/%d" % (index + 1, len(order)))
            sys.stdout.flush()

    print("done - now look at the panel's voice card, or /api/status words")
    return 0


if __name__ == "__main__":
    sys.exit(main())
