"""Optional command-plan backend routing for the neural voice body.

Default behavior is unchanged: callers pass no selector (or a disabled
``NeuralBackendSelector``) and ``Words.expect_self`` arms targets with the
default/source-filter ear.  An opt-in selector chooses the neural ear only
when the whole utterance is inside the calibrated neural envelope; otherwise
the whole utterance falls back to the default ear, matching
``NeuralBackendSelector.render``.
"""
from __future__ import annotations


def command_segments(commands):
    """Convert voice commands (say/tone) into a numeric segment plan."""
    segments = []
    for raw in (commands or []):
        command = dict(raw or {})
        kind = str(command.get("cmd") or "").strip().lower()
        if kind == "say":
            try:
                f1 = float(command.get("f1") or 0.0)
                f2 = float(command.get("f2") or 0.0)
                ms = float(command.get("ms") or 250.0)
            except (TypeError, ValueError):
                continue
            if f1 > 0.0 and f2 > 0.0 and ms > 0.0:
                segments.append({"kind": "vowel", "f1": f1, "f2": f2,
                                 "ms": ms})
        elif kind == "tone":
            notes = []
            for note in command.get("notes") or []:
                try:
                    hz, ms = float(note[0]), float(note[1])
                except (TypeError, ValueError, IndexError):
                    continue
                if ms <= 0.0:
                    continue
                if hz <= 0.0:
                    segments.append({"kind": "pause", "ms": ms})
                else:
                    notes.append([hz, ms])
            if notes:
                segments.append({"kind": "call", "notes": notes})
    return segments


def select_command_ear(commands, selector=None):
    """Return ``"neural"`` or ``"default"`` for one utterance's commands."""
    if selector is None:
        return "default"
    return selector.self_ear_for(command_segments(commands))


def arm_self_for_commands(words, commands, selector=None, now=None,
                         window=5.0):
    """Arm ``Words.expect_self`` for each say command with the utterance ear.

    One utterance (all say syllables in ``commands``) shares one ear mode so
    rendering and self-hearing cannot mix modes mid-phrase.
    """
    ear = select_command_ear(commands, selector)
    armed = 0
    for raw in (commands or []):
        command = dict(raw or {})
        if str(command.get("cmd") or "").strip().lower() != "say":
            continue
        try:
            f1 = float(command.get("f1") or 0.0)
            f2 = float(command.get("f2") or 0.0)
        except (TypeError, ValueError):
            continue
        if f1 <= 0.0 or f2 <= 0.0 or words is None:
            continue
        words.expect_self(f1, f2, now=now, window=window, ear=ear)
        armed += 1
    return {"ear": ear, "armed": armed}
