"""
Offline scene-candidate precheck for the virtual classroom.

This module is operator-only: it never runs inside a room, never writes bot
memory, and only reads saved sensing/word states plus candidate pixels/PCM.
It answers two questions from the 2026-12-22 communication plan:

* visual: does a candidate screen image create a new visual category in every
  room whose screen mode can see that screen (max similarity < 0.85)?
* audio: does a candidate vowel form a new sound unit in at least 24 rooms?

The words/formants here are world/teacher-side design inputs only; no label
is written to any bot state.
"""

import glob
import json
import os
import tempfile

import numpy as np

from core import parameters as P
from core.habitat import Habitat, SAMPLE_RATE, _vowel
from core.seeing import SeeingSystem
from core.words import (CATEGORY_SIGMAS, Words, profile, similarity,
                        units_in)


SCREEN_VISIBLE = {
    "tv": lambda room: room % 3 in (0, 2),
    "phone": lambda room: room % 3 in (1, 2),
}

# Canonical camera poses where the learner faces each screen squarely, so
# the region proposal actually sees the screen on every observation.
SCREEN_POSE = {
    "tv": {"x": 3.0, "y": 2.0, "heading": -1.5708},
    "phone": {"x": 4.2, "y": 1.95, "heading": 0.0},
}


def candidate_frame(screen, image):
    """Render one canonical frame with a candidate screen image."""
    import cv2
    habitat = Habitat()
    habitat.agent.update(SCREEN_POSE[screen])
    if screen == "tv":
        habitat.tv_on = True
        habitat.phone_on = False
        habitat._tv_image = lambda: cv2.resize(image, (160, 90))
    elif screen == "phone":
        habitat.tv_on = False
        habitat.phone_on = True
        habitat._phone_image = lambda: cv2.resize(image, (90, 160))
    else:
        raise ValueError("screen must be 'tv' or 'phone'")
    return habitat.render()


def visual_descriptors(screen, image):
    """Descriptors proposed for a candidate screen frame (operator side)."""
    frame = candidate_frame(screen, image)
    with tempfile.TemporaryDirectory(prefix="precheck_see_") as tmp:
        seeing = SeeingSystem(data_dir=tmp)
        analysis = seeing._analyze_frame(frame)
        return list(analysis.get("what") or [])


def load_states(states_dir):
    """Return {room_id: {'seeing': ..., 'words': ...}} from snapshots."""
    states = {}
    for path in sorted(glob.glob(os.path.join(states_dir, "*", "seeing_state.json")),
                       key=lambda item: int(os.path.basename(os.path.dirname(item)))):
        room = int(os.path.basename(os.path.dirname(path)))
        seeing = json.load(open(path, encoding="utf-8"))
        sensory_path = os.path.join(os.path.dirname(path), "sensory_state.json")
        sensory = (json.load(open(sensory_path, encoding="utf-8"))
                   if os.path.exists(sensory_path) else {})
        states[room] = {"seeing": seeing, "words": sensory.get("words")}
    return states


def precheck_visual(screen, descriptors, states, threshold=0.85):
    """Check candidate descriptors against every visible room's ledger."""
    from core.categories import similarity as visual_similarity
    visible = [room for room in states if SCREEN_VISIBLE[screen](room)]
    ok, rows = 0, []
    for room in sorted(visible):
        simulations = [entry.get("simulation") or []
                       for entry in (states[room]["seeing"].get("known_objects") or {}).values()]
        best = 0.0
        for descriptor in descriptors:
            for simulation in simulations:
                if simulation:
                    best = max(best, visual_similarity(descriptor, simulation))
        passed = bool(descriptors) and best < threshold
        ok += int(passed)
        rows.append({"room": room, "max_similarity": round(float(best), 4),
                     "new_category": passed})
    return {"screen": screen, "visible_rooms": len(visible), "ok_rooms": ok,
            "pass": bool(visible) and ok == len(visible), "rooms": rows}


def _new_unit_in_words(words, vector):
    if not words.templates:
        return True, 1.0
    sims = [similarity(vector, template) for template in words.templates]
    best = max(range(len(sims)), key=lambda index: sims[index])
    best_sim = max(sims)
    distance = 1.0 - best_sim
    tolerance = min(CATEGORY_SIGMAS * words.spreads[best] + 0.05, 0.10)
    if len(words.templates) > 1:
        spacing = min(1.0 - similarity(words.templates[best], other)
                      for index, other in enumerate(words.templates)
                      if index != best)
        tolerance = max(tolerance, 0.5 * spacing)
    return distance > tolerance, best_sim


def precheck_audio(f1, f2, states, min_rooms=24, ms=260):
    """Check a candidate vowel forms a new sound unit in enough rooms."""
    audio = _vowel(float(f1), float(f2), ms)
    segments = units_in(audio, SAMPLE_RATE)
    vector = profile(audio[segments[0][0]:segments[0][1]], SAMPLE_RATE) if segments else None
    ok, rows, sims = 0, [], []
    for room in sorted(states):
        words_state = states[room].get("words")
        if not words_state:
            continue
        words = Words()
        words.load(words_state)
        is_new, best_sim = (_new_unit_in_words(words, vector)
                            if vector is not None else (False, 1.0))
        ok += int(is_new)
        sims.append(best_sim)
        rows.append({"room": room, "new_unit": bool(is_new),
                     "max_similarity": round(float(best_sim), 4)})
    return {"f1": float(f1), "f2": float(f2), "ok_rooms": ok,
            "total_rooms": len(rows), "median_max_similarity": round(float(np.median(sims)), 4)
            if sims else None, "pass": ok >= int(min_rooms), "rooms": rows}
