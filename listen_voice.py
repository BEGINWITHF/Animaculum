"""
TEMPORARY: a stand-in for the phone, so the voice can be heard without one.

The bot's mouth is the phone: it plays tones from the commands the host
queues.  When no phone is running, the same commands can be collected here -
same route, same token, same expiry - and played on this machine instead.

    python listen_voice.py             print what it says
    python listen_voice.py --play      also beep it out (Windows)

This is a listener, not part of the bot.  It exists so that a command leaving
the host can be followed all the way to a noise, on one machine.
"""

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request

ROOT = os.path.dirname(os.path.abspath(__file__))
CONFIG = os.path.join(ROOT, "configs", "uplink.json")
PATH = "/v1/commands"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument("--host", default="100.116.52.73")
    parser.add_argument("--duration", type=float, default=600.0)
    parser.add_argument("--play", action="store_true")
    args = parser.parse_args()

    with open(CONFIG, encoding="utf-8") as fh:
        cfg = json.load(fh)
    token, port = cfg["token"], int(cfg["port"])

    try:
        import winsound
    except ImportError:
        winsound = None

    url = "http://%s:%d%s" % (args.host, port, PATH)
    deadline = time.time() + args.duration
    heard = 0

    while time.time() < deadline:
        request = urllib.request.Request(url, method="GET")
        request.add_header("Authorization", "Bearer " + token)
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                payload = json.loads(response.read())
        except (urllib.error.URLError, OSError) as exc:
            print("host unreachable:", exc)
            time.sleep(2)
            continue

        for command in payload.get("commands", []):
            if command.get("cmd") == "say":
                partials = command.get("partials", [])
                if not partials:
                    continue
                heard += 1
                stamp = time.strftime("%H:%M:%S")
                top = max(partials, key=lambda p: p[1])
                print("[%s] name     %d partials, loudest %.0f Hz"
                      % (stamp, len(partials), top[0]))
                sys.stdout.flush()
                if args.play and winsound is not None:
                    winsound.Beep(int(top[0]), int(command.get("ms", 250)))
                continue
            if command.get("cmd") != "tone":
                continue
            heard += 1
            stamp = time.strftime("%H:%M:%S")
            notes = command.get("notes", [])
            shape = " ".join("%dHz/%dms" % (hz, ms) for hz, ms in notes if hz)
            print("[%s] %-8s %s" % (stamp, command.get("call"), shape))
            sys.stdout.flush()
            if args.play and winsound is not None:
                for hz, ms in notes:
                    if hz <= 0:
                        time.sleep(ms / 1000.0)
                    else:
                        winsound.Beep(int(hz), int(ms))

        time.sleep(2)

    print("heard %d call(s)" % heard)
    return 0


if __name__ == "__main__":
    sys.exit(main())
