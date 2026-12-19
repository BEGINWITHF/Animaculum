"""
M6 evaluation: a read-only summary of what a bot's saved state says.

The IO plan's last milestone asks for long-run indicators - naming stability,
comprehension accuracy, imitation success, memory selectivity and prediction
error - without external benchmarks.  This module only reads state files and
computes those ratios; it never writes, touches a camera/microphone, or adds
a field to memory (DATA-4 / DATA-5).  A metric that needs a live session and
was not saved is reported as unavailable instead of guessed.
"""

import json
import os

from core.memory_pipeline import DEFAULT_POLICY


def _load(path, default=None):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (OSError, ValueError):
        return default


def _ratio(top, bottom):
    try:
        top, bottom = float(top), float(bottom)
    except (TypeError, ValueError):
        return None
    return round(top / bottom, 4) if bottom > 0 else None


def _repeated_fraction(ledger):
    values = [entry for entry in (ledger or {}).values()
              if isinstance(entry, dict)]
    if not values:
        return None
    repeated = sum(1 for entry in values
                   if int(entry.get("times_seen", 0)) >= 2)
    return _ratio(repeated, len(values))


def load_states(data_root="data"):
    """Read the state files a host or a world run keeps under one root."""
    root = str(data_root)
    return {
        "pipeline": _load(os.path.join(root, "memory", "pipeline_state.json"),
                          {}),
        "episodes": _load(os.path.join(root, "memory", "episodes.json"),
                          {}),
        "seeing": _load(os.path.join(root, "senses", "seeing",
                                     "seeing_state.json"), {}),
        "hearing": _load(os.path.join(root, "senses", "hearing",
                                      "hearing_state.json"), {}),
        "sensory": _load(os.path.join(root, "senses", "sensory_state.json"),
                         {}),
        "body": _load(os.path.join(root, "body_state.json"), {}),
        "world": _load(os.path.join(root, "world_state.json"), {}),
    }


def _known_form_accuracy(words_state):
    """
    Share of named scenes whose own bound form retrieves that scene first.

    This is a stability/consistency check on held-in forms (the same word
    forms the bot learned), not a test on unseen speech: no new ear or
    external benchmark is imported to make the number look bigger.
    """
    try:
        from core.words import Words
        words = Words()
        words.load(words_state)
        scenes = sorted({scene for (scene, _units) in words.phrases})
        if not scenes:
            return None
        hits = 0
        for scene in scenes:
            form = words.phrase_for(scene, minimum=1)
            if not form:
                continue
            ranked = words.comprehend(form)
            if ranked and ranked[0][1] == scene:
                hits += 1
        return _ratio(hits, len(scenes))
    except Exception:                       # noqa: BLE001 - report, never crash
        return None


def summarize(states, now=None):
    """Compute M6 indicators from the dict `load_states` returns."""
    states = states or {}
    pipeline = states.get("pipeline") or {}
    seeing = states.get("seeing") or {}
    hearing = states.get("hearing") or {}
    sensory = states.get("sensory") or {}
    episodes_data = states.get("episodes") or {}
    world = states.get("world") or {}

    recorded = int(pipeline.get("total_recorded", 0) or 0)
    dropped = int(pipeline.get("total_dropped", 0) or 0)
    asleep = int(pipeline.get("total_dropped_asleep", 0) or 0)
    recent = pipeline.get("recent")
    if recent is None:
        recent = pipeline.get("short_term") or []
    recent_count = len(recent) if isinstance(recent, list) else int(recent or 0)
    recent_cap = int(DEFAULT_POLICY["recent_capacity"])
    episodes = episodes_data.get("episodes") if isinstance(
        episodes_data, dict) else None
    if not isinstance(episodes, list):
        episodes = []

    known = seeing.get("known_objects") or {}
    ledger = hearing.get("auditory_ledger") or {}
    visual_meets = sum(int(entry.get("times_seen", 0) or 0)
                       for entry in known.values() if isinstance(entry, dict))
    audio_meets = sum(int(entry.get("times_seen", 0) or 0)
                      for entry in ledger.values() if isinstance(entry, dict))

    words_state = sensory.get("words") if isinstance(
        sensory.get("words"), dict) else {}
    words_state = words_state or {}
    templates = words_state.get("templates") or []
    pairs = words_state.get("pairs") or []
    phrases = words_state.get("phrases") or []
    phrases = [row for row in phrases
               if isinstance(row, (list, tuple)) and len(row) >= 3]
    named_scenes = {str(row[0]) for row in phrases}
    settled_scenes = {str(row[0]) for row in phrases
                      if int(row[2]) >= 2}
    imitation = words_state.get("imitation") or {}
    attempts = int(imitation.get("attempts", 0) or 0)
    successes = int(imitation.get("successes", 0) or 0)
    order = words_state.get("order") or []

    return {
        "memory": {
            "recorded": recorded,
            "dropped_awake": dropped,
            "dropped_asleep": asleep,
            "selectivity": _ratio(recorded, recorded + dropped + asleep),
            "recent": recent_count,
            "recent_capacity": recent_cap,
            "recent_load": _ratio(recent_count, recent_cap),
            "episodes": len(episodes),
            "sleeps": len(pipeline.get("sleep_reports") or []),
        },
        "seeing": {
            "categories": len(known),
            "meets": visual_meets,
            "repeated_fraction": _repeated_fraction(known),
        },
        "hearing": {
            "categories": len(ledger),
            "meets": audio_meets,
            "repeated_fraction": _repeated_fraction(ledger),
        },
        "words": {
            "units": len(templates),
            "associations": len(pairs),
            "auditions": int(words_state.get("seen", 0) or 0),
            "named_scenes": len(named_scenes),
            "settled_scenes": len(settled_scenes),
            "naming_stability": _ratio(len(settled_scenes),
                                        len(named_scenes)),
            "imitation_attempts": attempts,
            "imitation_successes": successes,
            "imitation_success_rate": _ratio(successes, attempts),
            "social_confirmations": int(
                words_state.get("social_confirmed", 0) or 0),
            "self_heard": int(words_state.get("feedback", 0) or 0),
            "order_links": sum(int(row[2]) for row in order
                               if isinstance(row, (list, tuple))
                               and len(row) >= 3),
            "known_form_accuracy": _known_form_accuracy(words_state)
            if words_state else None,
        },
        "world": {
            "present": bool(world),
            "tv_on": bool(world.get("tv_on")) if world else None,
            "phone_on": bool(world.get("phone_on")) if world else None,
        },
    }


def format_report(metrics, data_root="data"):
    """Plain-text operator view; values that need a live session say so."""
    m = metrics
    lines = ["Animaculum evaluation - %s" % data_root, "=" * 40]

    def val(value):
        return "—" if value is None else (
            "%.3f" % value if isinstance(value, float) else str(value))

    mem = m["memory"]
    lines += [
        "MEMORY",
        "  selectivity        %s (%d kept / %d awake + %d asleep dropped)"
        % (val(mem["selectivity"]), mem["recorded"],
           mem["dropped_awake"], mem["dropped_asleep"]),
        "  recent load        %s (%d / %d)"
        % (val(mem["recent_load"]), mem["recent"], mem["recent_capacity"]),
        "  long-term episodes %d   sleeps %d"
        % (mem["episodes"], mem["sleeps"]),
    ]
    for title, key in (("SEEING", "seeing"), ("HEARING", "hearing")):
        block = m[key]
        lines += [
            title,
            "  categories %d   meets %d   repeated fraction %s"
            % (block["categories"], block["meets"],
               val(block["repeated_fraction"])),
        ]
    w = m["words"]
    lines += [
        "WORDS",
        "  units %d   associations %d   auditions %d"
        % (w["units"], w["associations"], w["auditions"]),
        "  named scenes %d   settled %d   naming stability %s"
        % (w["named_scenes"], w["settled_scenes"],
           val(w["naming_stability"])),
        "  known-form comprehension %s" % val(w["known_form_accuracy"]),
        "  imitation %d/%d (%s)   self-heard %d   order links %d"
        % (w["imitation_successes"], w["imitation_attempts"],
           val(w["imitation_success_rate"]), w["self_heard"],
           w["order_links"]),
        "  social confirmations %d" % w["social_confirmations"],
        "WORLD",
        "  present %s%s"
        % (m["world"]["present"],
           ("" if not m["world"]["present"] else
            "   tv_on %s   phone_on %s"
            % (m["world"]["tv_on"], m["world"]["phone_on"]))),
        "NOTE",
        "  live-only action success / forward-model error are not saved",
        "  in world_state.json and are shown by the operator panel instead.",
    ]
    return "\n".join(lines)


def evaluate(data_root="data"):
    """Load, summarize; no file is created or changed."""
    states = load_states(data_root)
    return summarize(states)
