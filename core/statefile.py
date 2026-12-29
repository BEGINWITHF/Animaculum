"""
The bot's own state files: written atomically, read without silent amnesia.

Every store here - the memory pipeline, the episode store, the senses - keeps
one JSON file next to the others.  Two things were wrong with how they were
written before 2026-10-31:

  * `sensory_state.json` was opened with "w" and written straight into the
    file, so a crash halfway through left half a JSON document; and every
    store's loader answered a parse error with `except: pass`, so "it forgot"
    and "it never learned" looked identical in the log - the vocabulary was
    quietly wiped the first time that happened.

  * nothing distinguished "no file yet" (a first start) from "a file I could
    not read" (a problem worth saying out loud).

So: writes go to a temporary file, are flushed to disk, and are then swapped
in with `os.replace` (atomic on the same volume); a file that cannot be parsed
is moved aside as `<name>.corrupt-<stamp>` and reported on stderr, and the
caller continues with its default.  A missing file is not an error.
"""

import json
import os
import sys
import time

DEFAULT_INDENT = 1


def load(path, default=None):
    """
    The JSON in `path`, or `default` when it is missing or unreadable.

    An unreadable file is quarantined first, so the next save cannot quietly
    overwrite the only copy of whatever it held.
    """
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return default
    except (ValueError, OSError) as exc:
        quarantine(path, exc)
        return default


def save(path, data, indent=DEFAULT_INDENT):
    """Write `data` as JSON, atomically."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=indent)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def quarantine(path, exc):
    """Move an unreadable file aside and say so.  Returns the new name or None."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    bad = "%s.corrupt-%s" % (path, stamp)
    try:
        os.replace(path, bad)
    except OSError:
        bad = None
    sys.stderr.write(
        "[state] %s unreadable (%s: %s) - %s\n"
        % (path, type(exc).__name__, exc,
           ("kept as %s" % bad) if bad else "could not be moved aside"))
    return bad
