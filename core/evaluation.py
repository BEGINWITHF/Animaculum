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
        "communication": _load(
            os.path.join(root, "communication_state.json"), {}),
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


def _heldout_form_accuracy(words_state):
    """
    Share of named scenes that still retrieve themselves when their own
    bound form is hidden (generalisation via unit associations, not the
    held-in form lookup `_known_form_accuracy` measures).
    """
    try:
        from core.words import Words
        words = Words()
        words.load(words_state)
        scenes = sorted({scene for (scene, _units) in words.phrases})
        if not scenes:
            return None
        tested = 0
        hits = 0
        for scene in scenes:
            form = words.phrase_for(scene, minimum=1)
            if not form:
                continue
            tested += 1
            saved_phrases = {key: count for key, count in words.phrases.items()
                             if key[0] == scene}
            saved_maps = {key: at for key, at in words.fast_maps.items()
                          if key[0] == scene}
            for key in saved_phrases:
                words.phrases.pop(key, None)
            for key in saved_maps:
                words.fast_maps.pop(key, None)
            try:
                ranked = words.comprehend(form)
            finally:
                words.phrases.update(saved_phrases)
                words.fast_maps.update(saved_maps)
            if ranked and ranked[0][1] == scene:
                hits += 1
        return _ratio(hits, tested)
    except Exception:                       # noqa: BLE001 - report, never crash
        return None


def _sequence_metrics(words_state):
    """Multi-unit forms and productive frames from the saved words state."""
    try:
        from core.words import Words
        words = Words()
        words.load(words_state)
        forms = []
        for (scene, units), count in words.phrases.items():
            if int(count) >= 2:
                forms.append((scene, tuple(int(u) for u in units)))
        return {
            "multi_unit_forms": sum(1 for _scene, units in forms
                                    if len(units) > 1),
            "three_plus_forms": sum(1 for _scene, units in forms
                                    if len(units) >= 3),
            "construction_frames": len(words.construction_frames()),
        }
    except Exception:                       # noqa: BLE001
        return {"multi_unit_forms": None, "three_plus_forms": None,
                "construction_frames": None}


def summarize(states, now=None):
    """Compute M6 indicators from the dict `load_states` returns."""
    states = states or {}
    pipeline = states.get("pipeline") or {}
    seeing = states.get("seeing") or {}
    hearing = states.get("hearing") or {}
    sensory = states.get("sensory") or {}
    episodes_data = states.get("episodes") or {}
    world = states.get("world") or {}
    communication = states.get("communication") or {}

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
    sequence = (_sequence_metrics(words_state)
                if words_state else {"multi_unit_forms": None,
                                     "three_plus_forms": None,
                                     "construction_frames": None})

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
            "corrective_signals": int(
                words_state.get("social_mismatches", 0) or 0),
            "self_heard": int(words_state.get("feedback", 0) or 0),
            "order_links": sum(int(row[2]) for row in order
                               if isinstance(row, (list, tuple))
                               and len(row) >= 3),
            "known_form_accuracy": _known_form_accuracy(words_state)
            if words_state else None,
            "heldout_form_accuracy": _heldout_form_accuracy(words_state)
            if words_state else None,
            **sequence,
        },
        "world": {
            "present": bool(world),
            "tv_on": bool(world.get("tv_on")) if world else None,
            "phone_on": bool(world.get("phone_on")) if world else None,
        },
        "communication": {
            "turns": int(communication.get("turns", 0) or 0),
            "asks": int(communication.get("asks", 0) or 0),
            "responses": int(communication.get("responses", 0) or 0),
            "confirmed": int(communication.get("confirmed", 0) or 0),
            "timeouts": int(communication.get("timeouts", 0) or 0),
            "corrections": int(communication.get("corrections", 0) or 0),
            "response_rate": communication.get("response_rate"),
            "confirmation_rate": communication.get("confirmation_rate"),
            "single_answer_rate": communication.get("single_answer_rate"),
            "answer_kinds": communication.get("answer_kinds") or {},
            "response_kinds": communication.get("response_kinds") or {},
            "answer_matches": int(
                communication.get("answer_matches", 0) or 0),
            "answer_partials": int(
                communication.get("answer_partials", 0) or 0),
            "answer_mismatches": int(
                communication.get("answer_mismatches", 0) or 0),
            "answer_accuracy": communication.get("answer_accuracy"),
            "sequence_echoes": int(
                communication.get("sequence_echoes", 0) or 0),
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
        "  known-form comprehension %s   held-out-form comprehension %s"
        % (val(w["known_form_accuracy"]), val(w["heldout_form_accuracy"])),
        "  imitation %d/%d (%s)   self-heard %d   order links %d"
        % (w["imitation_successes"], w["imitation_attempts"],
           val(w["imitation_success_rate"]), w["self_heard"],
           w["order_links"]),
        "  social confirmations %d   corrective signals %d"
        % (w["social_confirmations"], w["corrective_signals"]),
        "  multi-unit forms %s   three-plus forms %s   construction frames %s"
        % (val(w.get("multi_unit_forms")), val(w.get("three_plus_forms")),
           val(w.get("construction_frames"))),
        "WORLD",
        "  present %s%s"
        % (m["world"]["present"],
           ("" if not m["world"]["present"] else
            "   tv_on %s   phone_on %s"
            % (m["world"]["tv_on"], m["world"]["phone_on"]))),
        "COMMUNICATION",
        "  turns %d   asks %d   responses %d   confirmed %d   timeouts %d"
        % (m["communication"]["turns"], m["communication"]["asks"],
           m["communication"]["responses"], m["communication"]["confirmed"],
           m["communication"]["timeouts"]),
        "  response rate %s   confirmation rate %s   single-answer rate %s"
        "   corrections %d"
        % (val(m["communication"]["response_rate"]),
           val(m["communication"]["confirmation_rate"]),
           val(m["communication"].get("single_answer_rate")),
           m["communication"]["corrections"]),
        "  answer match/partial/mismatch %d/%d/%d   accuracy %s"
        % (m["communication"]["answer_matches"],
           m["communication"]["answer_partials"],
           m["communication"]["answer_mismatches"],
           val(m["communication"]["answer_accuracy"])),
        "  sequence echoes %d"
        % m["communication"].get("sequence_echoes", 0),
        "NOTE",
        "  live-only action success / forward-model error are not saved",
        "  in world_state.json and are shown by the operator panel instead.",
    ]
    return "\n".join(lines)


def evaluate(data_root="data"):
    """Load, summarize; no file is created or changed."""
    states = load_states(data_root)
    return summarize(states)


def fetch_status(config_path="configs/control.json", timeout=5.0):
    """
    Read the running host's `/api/status` with the control token.

    This is the live half of M6: action success, forward-model error and
    current prediction errors never enter state files, so they can only be
    read from the operator API.  Nothing is written by this call.
    """
    import urllib.request
    from core.control import load_config

    cfg = load_config(config_path, create=False, quiet=True)
    host = str(cfg.get("bind") or "127.0.0.1")
    if host in ("0.0.0.0", "::", ""):
        host = "127.0.0.1"
    url = "http://%s:%s/api/status" % (host, int(cfg["port"]))
    request = urllib.request.Request(
        url, headers={"Authorization": "Bearer %s" % cfg["token"]})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        code = getattr(response, "status", 200)
        if code != 200:
            raise RuntimeError("status answered HTTP %s" % code)
        raw = response.read()
    return json.loads(raw.decode("utf-8"))


def summarize_live(payload):
    """Turn one `/api/status` payload into the live M6 metric block."""
    payload = payload or {}
    senses = payload.get("senses") or {}
    seeing = senses.get("seeing") or {}
    hearing = senses.get("hearing") or {}
    words = payload.get("words") or {}
    body = payload.get("body") or {}
    world = payload.get("world")
    prediction = payload.get("prediction") or {}
    recorded = int(payload.get("total_recorded", 0) or 0)
    dropped = int(payload.get("total_dropped", 0) or 0)
    asleep = int(payload.get("total_dropped_asleep", 0) or 0)
    recent = payload.get("recent")
    if recent is None:
        recent = 0
    recent_cap = int(payload.get("recent_capacity", 0) or 0)
    imitation = words.get("imitation") or {}
    attempts = int(imitation.get("attempts", 0) or 0)
    successes = int(imitation.get("successes", 0) or 0)
    named = int(words.get("named_scenes", 0) or 0)
    settled = int(words.get("phrases", 0) or 0)
    action = None
    if isinstance(world, dict):
        forward = world.get("forward") or {}
        numeric = [float(value) for value in forward.values()
                   if isinstance(value, (int, float))]
        touched = world.get("touched") or []
        attempts = int(world.get("reach_attempts", 0) or 0)
        successes = int(world.get("reach_successes", 0) or 0)
        move_attempts = int(world.get("move_attempts", 0) or 0)
        move_successes = int(world.get("move_successes", 0) or 0)
        turn_attempts = int(world.get("turn_attempts", 0) or 0)
        turn_successes = int(world.get("turn_successes", 0) or 0)
        action = {
            "steps": int(world.get("steps", 0) or 0),
            "touched": len(touched),
            "reach_attempts": attempts,
            "reach_successes": successes,
            "action_success_rate": _ratio(successes, attempts),
            "move_attempts": move_attempts,
            "move_successes": move_successes,
            "move_success_rate": _ratio(move_successes, move_attempts),
            "turn_attempts": turn_attempts,
            "turn_successes": turn_successes,
            "turn_success_rate": _ratio(turn_successes, turn_attempts),
            "joint_attention_episodes": int(
                world.get("joint_attention_episodes", 0) or 0),
            "forward": forward,
            "mean_forward_error": (
                round(sum(numeric) / len(numeric), 4) if numeric else None),
            "tv_on": world.get("tv_on"),
            "phone_on": world.get("phone_on"),
            "teacher": (world.get("teacher") or {}).get("backend")
            if isinstance(world.get("teacher"), dict) else None,
        }
    return {
        "live": True,
        "state": payload.get("state"),
        "pressure": payload.get("pressure"),
        "memory": {
            "recorded": recorded,
            "dropped_awake": dropped,
            "dropped_asleep": asleep,
            "selectivity": _ratio(recorded, recorded + dropped + asleep),
            "recent": int(recent) if isinstance(recent, (int, float)) else 0,
            "recent_capacity": recent_cap,
            "recent_load": _ratio(recent, recent_cap),
            "episodes": int(payload.get("episodes", 0) or 0),
            "sleeps": int(payload.get("sleep_count", 0) or 0),
        },
        "senses": {
            "visual_categories": seeing.get("unique_objects"),
            "sound_categories": hearing.get("sound_categories"),
            "focus_sight": seeing.get("focus_level"),
            "focus_sound": hearing.get("focus_level"),
        },
        "prediction": {
            "errors": prediction.get("errors") or {},
            "confidence": prediction.get("confidence"),
            "novelty": prediction.get("novelty"),
        },
        "body": {
            "fatigue": body.get("fatigue"),
            "boredom": body.get("boredom"),
            "valence": body.get("valence"),
            "curiosity": body.get("curiosity"),
            "sensory_surprise": body.get("sensory_surprise"),
            "action_surprise": body.get("action_surprise"),
        },
        "words": {
            "units": words.get("units"),
            "associations": words.get("associations"),
            "auditions": words.get("auditions"),
            "named_scenes": named,
            "settled_scenes": settled,
            "naming_stability": _ratio(settled, named),
            "self_heard": words.get("feedback"),
            "social_confirmations": words.get("social_confirmed"),
            "corrective_signals": words.get("social_mismatches"),
            "imitation_attempts": attempts,
            "imitation_successes": successes,
            "imitation_success_rate": _ratio(successes, attempts),
            "imitating_unit": imitation.get("last", {}).get("unit")
            if isinstance(imitation.get("last"), dict) else None,
        },
        "action": action,
    }


def format_live_report(metrics, target="live host"):
    """Plain-text view of `summarize_live`."""
    def val(value):
        return "—" if value is None else (
            "%.3f" % value if isinstance(value, float) else str(value))

    m = metrics
    lines = ["Animaculum live evaluation - %s" % target, "=" * 40,
             "state %s   pressure %s" % (val(m.get("state")),
                                         val(m.get("pressure")))]
    mem = m["memory"]
    lines += [
        "MEMORY",
        "  selectivity %s (%d kept / %d awake + %d asleep dropped)"
        % (val(mem["selectivity"]), mem["recorded"],
           mem["dropped_awake"], mem["dropped_asleep"]),
        "  recent %d/%d   episodes %d   sleeps %d"
        % (mem["recent"], mem["recent_capacity"], mem["episodes"],
           mem["sleeps"]),
        "SENSES",
        "  visual categories %s   sound categories %s"
        % (val(m["senses"]["visual_categories"]),
           val(m["senses"]["sound_categories"])),
    ]
    w = m["words"]
    lines += [
        "WORDS",
        "  units %s   associations %s   named %d   settled %d   stability %s"
        % (val(w["units"]), val(w["associations"]), w["named_scenes"],
           w["settled_scenes"], val(w["naming_stability"])),
        "  imitation %s/%s (%s)   self-heard %s   social confirmations %s"
        "   corrections %s"
        % (val(w["imitation_successes"]), val(w["imitation_attempts"]),
           val(w["imitation_success_rate"]), val(w["self_heard"]),
           val(w["social_confirmations"]), val(w.get("corrective_signals"))),
    ]
    pred = m["prediction"]
    lines += [
        "PREDICTION",
        "  errors %s   confidence %s   novelty %s"
        % (json.dumps(pred["errors"], sort_keys=True),
           val(pred["confidence"]), val(pred["novelty"])),
    ]
    body = m["body"]
    lines += [
        "BODY",
        "  fatigue %s   boredom %s   valence %s   curiosity %s"
        % (val(body["fatigue"]), val(body["boredom"]),
           val(body["valence"]), val(body["curiosity"])),
        "  sensory surprise %s   action surprise %s"
        % (val(body["sensory_surprise"]), val(body["action_surprise"])),
    ]
    action = m.get("action")
    if action:
        lines += [
            "ACTION",
            "  steps %d   touched %d   reach success %s (%d/%d)   "
            "mean forward error %s   teacher %s"
            % (action["steps"], action["touched"],
               val(action.get("action_success_rate")),
               action.get("reach_successes", 0),
               action.get("reach_attempts", 0),
               val(action["mean_forward_error"]), val(action["teacher"])),
            "  move success %s (%d/%d)   turn success %s (%d/%d)   "
            "joint attention %d"
            % (val(action.get("move_success_rate")),
               action.get("move_successes", 0),
               action.get("move_attempts", 0),
               val(action.get("turn_success_rate")),
               action.get("turn_successes", 0),
               action.get("turn_attempts", 0),
               action.get("joint_attention_episodes", 0)),
            "  forward %s" % json.dumps(action["forward"], sort_keys=True),
        ]
    else:
        lines += ["ACTION", "  not in world mode"]
    return "\n".join(lines)


# --- multi-day history -----------------------------------------------------

HISTORY_FIELDS = (
    ("memory.recorded", lambda m: (m.get("memory") or {}).get("recorded")),
    ("memory.episodes", lambda m: (m.get("memory") or {}).get("episodes")),
    ("memory.selectivity", lambda m: (m.get("memory") or {}).get("selectivity")),
    ("seeing.categories", lambda m: (m.get("seeing") or {}).get(
        "categories", (m.get("senses") or {}).get("visual_categories"))),
    ("hearing.categories", lambda m: (m.get("hearing") or {}).get(
        "categories", (m.get("senses") or {}).get("sound_categories"))),
    ("words.units", lambda m: (m.get("words") or {}).get("units")),
    ("words.associations", lambda m: (m.get("words") or {}).get("associations")),
    ("words.named_scenes", lambda m: (m.get("words") or {}).get("named_scenes")),
    ("words.settled_scenes", lambda m: (m.get("words") or {}).get("settled_scenes")),
    ("words.naming_stability", lambda m: (m.get("words") or {}).get(
        "naming_stability")),
    ("words.heldout_form_accuracy", lambda m: (m.get("words") or {}).get(
        "heldout_form_accuracy")),
    ("words.imitation_success_rate", lambda m: (m.get("words") or {}).get(
        "imitation_success_rate")),
    ("words.self_heard", lambda m: (m.get("words") or {}).get("self_heard")),
    ("words.social_confirmations", lambda m: (m.get("words") or {}).get(
        "social_confirmations")),
    ("words.multi_unit_forms", lambda m: (m.get("words") or {}).get(
        "multi_unit_forms")),
    ("words.three_plus_forms", lambda m: (m.get("words") or {}).get(
        "three_plus_forms")),
    ("words.construction_frames", lambda m: (m.get("words") or {}).get(
        "construction_frames")),
    ("action.mean_forward_error", lambda m: (m.get("action") or {}).get(
        "mean_forward_error")),
    ("action.reach_success_rate", lambda m: (m.get("action") or {}).get(
        "action_success_rate")),
    ("action.move_success_rate", lambda m: (m.get("action") or {}).get(
        "move_success_rate")),
    ("action.turn_success_rate", lambda m: (m.get("action") or {}).get(
        "turn_success_rate")),
    ("action.joint_attention_episodes", lambda m: (m.get("action") or {}).get(
        "joint_attention_episodes")),
    ("communication.asks", lambda m: (m.get("communication") or {}).get(
        "asks")),
    ("communication.responses", lambda m: (m.get("communication") or {}).get(
        "responses")),
    ("communication.confirmed", lambda m: (m.get("communication") or {}).get(
        "confirmed")),
    ("communication.response_rate", lambda m: (m.get("communication") or {}).get(
        "response_rate")),
    ("communication.confirmation_rate", lambda m: (
        m.get("communication") or {}).get("confirmation_rate")),
    ("communication.single_answer_rate", lambda m: (
        m.get("communication") or {}).get("single_answer_rate")),
    ("communication.answer_accuracy", lambda m: (
        m.get("communication") or {}).get("answer_accuracy")),
)


def append_history(metrics, path, now=None, mode=None):
    """Append one compact multi-day snapshot to a bounded JSONL history."""
    import time

    path = str(path)
    parent = os.path.dirname(os.path.abspath(path))
    if parent:
        os.makedirs(parent, exist_ok=True)
    row = {
        "at": float(time.time() if now is None else now),
        "mode": mode or ("live" if metrics.get("live") else "offline"),
        "metrics": metrics,
    }
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    from core import parameters as P
    limit = int(getattr(P, "EVALUATION_HISTORY_LIMIT", 0) or 0)
    if limit > 0:
        try:
            with open(path, encoding="utf-8") as handle:
                count = sum(1 for line in handle if line.strip())
        except OSError:
            count = 0
        if count > limit * 2:
            rows = load_history(path)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as handle:
                for kept in rows[-limit:]:
                    handle.write(json.dumps(kept, ensure_ascii=False) + "\n")
            os.replace(tmp, path)
    return row


def load_history(path):
    """Read a JSONL history, quietly skipping malformed/partial lines."""
    rows = []
    try:
        with open(str(path), encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                if (isinstance(row, dict) and "at" in row
                        and isinstance(row.get("metrics"), dict)):
                    rows.append(row)
    except OSError:
        return []
    return rows


def summarize_history(rows):
    """First/last/delta of each comparable metric across snapshots."""
    rows = sorted(rows or [], key=lambda row: float(row.get("at", 0.0)))
    result = []
    for name, getter in HISTORY_FIELDS:
        points = []
        for row in rows:
            value = getter(row.get("metrics") or {})
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                points.append(float(value))
        if not points:
            continue
        first, last = points[0], points[-1]
        result.append({
            "metric": name,
            "first": round(first, 4),
            "last": round(last, 4),
            "delta": round(last - first, 4),
            "points": len(points),
            "series": [round(value, 4) for value in points],
        })
    return result


_SPARK = "▁▂▃▄▅▆▇█"


def _sparkline(values, width=16):
    """Tiny text trend for the last `width` points of a metric."""
    points = [float(value) for value in (values or [])][-int(width):]
    if not points:
        return ""
    low, high = min(points), max(points)
    if high <= low:
        return _SPARK[3] * len(points)
    bars = []
    for value in points:
        index = int(round((value - low) / (high - low) * (len(_SPARK) - 1)))
        bars.append(_SPARK[max(0, min(len(_SPARK) - 1, index))])
    return "".join(bars)


def format_trend(rows, target="history"):
    """Plain-text multi-day trend report."""
    rows = sorted(rows or [], key=lambda row: float(row.get("at", 0.0)))
    if not rows:
        return "no evaluation history in %s" % target
    from datetime import datetime
    start = datetime.fromtimestamp(float(rows[0]["at"])).isoformat(
        timespec="seconds")
    end = datetime.fromtimestamp(float(rows[-1]["at"])).isoformat(
        timespec="seconds")
    lines = ["Animaculum trend - %s" % target, "=" * 40,
             "%d snapshots  %s .. %s" % (len(rows), start, end)]
    modes = sorted({str(row.get("mode") or "?") for row in rows})
    lines.append("modes: %s" % ", ".join(modes))
    for item in summarize_history(rows):
        lines.append(
            "  %-32s %8.4g -> %8.4g  (delta %+.4g, n=%d)  %s"
            % (item["metric"], item["first"], item["last"],
               item["delta"], item["points"],
               _sparkline(item.get("series"))))
    return "\n".join(lines)
