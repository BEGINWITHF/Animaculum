"""
Communication turns: a teacher asks, waits, and the learner answers.

This module is the first dialogue layer on top of the existing word forms.
It deliberately uses only the two channels the project allows (IO-1/IO-4):
the teacher's question is a pointing gesture in the room pixels and silence;
the learner answers with its own voice in room PCM; the teacher's contingent
repeat is again PCM.  No text, label or teacher dictionary enters the
learner's memory (DATA-7).

`DialoguePolicy` wraps any teacher backend and inserts ask turns at a slow,
controlled rate.  `CommunicationTracker` is an operator/evaluation ledger
kept outside the bot's memory: it counts asks, responses, confirmations and
timeouts so communication can be measured instead of inferred from raw
activity counters.
"""

import json
import os

from core import parameters as P


class DialoguePolicy:
    """
    Wrap a teacher action source with occasional ask-and-wait turns.

    The policy only asks when the learner is looking at an on screen, the
    screen has a known current scene, that scene has been presented at least
    `min_exposures` times, and enough turns/cooldown have passed since the
    last question.  During a question it points at the target and stays
    silent; it repeats the current word when the learner vocalises, and
    names it after the timeout as a correction/teaching turn.
    """

    def __init__(self, inner, ask_every=None, min_exposures=None,
                 timeout_s=None, cooldown_s=None):
        self._inner = (inner.act if hasattr(inner, "act") else inner)
        self.ask_every = int(P.DIALOGUE_ASK_EVERY_TURNS
                             if ask_every is None else ask_every)
        self.min_exposures = int(P.DIALOGUE_ASK_MIN_EXPOSURES
                                 if min_exposures is None
                                 else min_exposures)
        self.timeout_s = float(P.DIALOGUE_ASK_TIMEOUT_S
                               if timeout_s is None else timeout_s)
        self.cooldown_s = float(P.DIALOGUE_ASK_COOLDOWN_S
                                if cooldown_s is None else cooldown_s)
        self._turns = 0
        self._exposure = {}
        self._ask = None
        self._last_ask_turn = 0
        self._last_ask_end = -1e9
        self._asks = 0
        self._responses = 0
        self._timeouts = 0
        self._cancelled = 0
        self._sequence_echoes = 0

    def stats(self):
        return {
            "turns": self._turns,
            "asks": self._asks,
            "responses": self._responses,
            "timeouts": self._timeouts,
            "cancelled": self._cancelled,
            "sequence_echoes": self._sequence_echoes,
            "response_rate": (round(self._responses / float(self._asks), 4)
                              if self._asks else None),
        }

    def _word_for(self, observation, target):
        if target not in ("tv", "phone"):
            return None
        screen = (observation or {}).get(target) or {}
        if not screen.get("on"):
            return None
        word = screen.get("word")
        return str(word) if word else None

    def act(self, observation, now=None):
        observation = observation or {}
        now = float(now)
        self._turns += 1
        bot = observation.get("bot") or {}
        looked = bot.get("looking_at")

        if self._ask is not None:
            ask = self._ask
            target = ask["target"]
            word = ask["word"]
            current = self._word_for(observation, target)
            if current is None or current != word:
                self._ask = None
                self._last_ask_end = now
                self._cancelled += 1
            elif bot.get("vocalizing") and looked == target:
                self._ask = None
                self._last_ask_end = now
                self._responses += 1
                reply = {
                    "action": "repeat",
                    "target": target,
                    "text": word,
                    "why": "confirming the learner's answer",
                }
                heard = [str(item).strip().lower()
                         for item in (bot.get("words") or [])
                         if str(item).strip()]
                if len(heard) >= 2 and word.lower() in heard:
                    reply["words"] = heard[:int(P.TEACHER_SEQUENCE_MAX_WORDS)]
                    self._sequence_echoes += 1
                return reply
            elif now >= ask["deadline"]:
                self._ask = None
                self._last_ask_end = now
                self._timeouts += 1
                return {
                    "action": "say",
                    "target": target,
                    "text": word,
                    "why": "teaching after no answer",
                }
            else:
                return {
                    "action": "point",
                    "target": target,
                    "why": "waiting for the learner's word",
                }

        target = looked if looked in ("tv", "phone") else None
        word = self._word_for(observation, target)
        if word:
            key = (target, word.lower())
            if (self._turns - self._last_ask_turn >= self.ask_every
                    and self._exposure.get(key, 0) >= self.min_exposures
                    and now - self._last_ask_end >= self.cooldown_s):
                self._ask = {
                    "target": target,
                    "word": word,
                    "started": now,
                    "deadline": now + self.timeout_s,
                }
                self._last_ask_turn = self._turns
                self._asks += 1
                return {
                    "action": "ask",
                    "target": target,
                    "why": "waiting for the learner to name it",
                }

        action = self._inner(observation, now)
        if isinstance(action, dict) and action.get("action") in (
                "say", "repeat"):
            target = action.get("target")
            if target in ("tv", "phone"):
                word = action.get("text") or (
                    (observation.get(target) or {}).get("word"))
                if word:
                    key = (target, str(word).lower())
                    self._exposure[key] = self._exposure.get(key, 0) + 1
        return action


class CommunicationTracker:
    """
    Operator/evaluation-only turn ledger; never read by the learner.

    Counters are persisted beside the room's evaluation files, not in the
    bot's senses or memory stores.  `responses` counts ask turns on which
    the learner vocalised while attending the target; `confirmed` counts
    the subset followed by the teacher's contingent repeat (the learner's
    own `social_confirmed` increment).
    """

    def __init__(self):
        self.turns = 0
        self.asks = 0
        self.responses = 0
        self.confirmed = 0
        self.timeouts = 0
        self.corrections = 0
        self._prev_confirmed = None
        self._prev_mismatches = None
        self._confirm_grace = 0
        # Turns to keep watching after a contingent repeat: the caregiver
        # waits for the learner's own utterance to finish, so its PCM can
        # arrive several loop steps after the repeat action (2026-12-26).
        self.answer_kinds = {key: 0 for key in (
            "name", "pair", "triple", "imitation", "call", "other")}
        self.response_kinds = {key: 0 for key in self.answer_kinds}
        self._last_voice_kind = None
        self._awaiting_answer = False
        self._asked_scene = None
        self._pending_answer = None
        self.answer_matches = 0
        self.answer_partials = 0
        self.answer_mismatches = 0
        self.sequence_echoes = 0

    def note_voice(self, calls):
        """Operator-side observation of the learner's own spoken command kind."""
        kind = None
        scene = ""
        for command in calls or []:
            if isinstance(command, dict) and command.get("cmd") == "say":
                kind = str(command.get("call") or "other")
                scene = str(command.get("scene") or "")
                break
        if kind is None:
            return
        if kind == "imitate":
            kind = "imitation"
        if kind not in self.answer_kinds:
            kind = "other"
        self.answer_kinds[kind] += 1
        self._last_voice_kind = kind
        if self._awaiting_answer:
            asked = self._asked_scene
            if kind == "name":
                self._pending_answer = (
                    "match" if asked and scene == str(asked) else "mismatch")
            elif kind in ("pair", "triple"):
                parts = [part for part in scene.split("|") if part]
                self._pending_answer = (
                    "partial" if asked and str(asked) in parts
                    else "mismatch")
            else:
                self._pending_answer = "mismatch"

    def observe(self, action, observation, words, now=None,
                current_scene=None):
        self.turns += 1
        name = (action or {}).get("action") if isinstance(action, dict) else None
        if name == "ask":
            self.asks += 1
            self._awaiting_answer = True
            self._asked_scene = (str(current_scene)
                                 if current_scene is not None else None)
            self._pending_answer = None
        elif name == "repeat" and (action or {}).get(
                "why") == "confirming the learner's answer":
            self.responses += 1
            if len((action or {}).get("words") or []) >= 2:
                self.sequence_echoes += 1
            kind = self._last_voice_kind or "other"
            if kind in self.response_kinds:
                self.response_kinds[kind] += 1
            outcome = self._pending_answer or "mismatch"
            if outcome == "match":
                self.answer_matches += 1
            elif outcome == "partial":
                self.answer_partials += 1
            else:
                self.answer_mismatches += 1
            self._awaiting_answer = False
            self._pending_answer = None
            self._confirm_grace = 10
        elif name == "say" and (action or {}).get(
                "why") == "teaching after no answer":
            self.timeouts += 1
            self._awaiting_answer = False
            self._pending_answer = None

        if words is not None:
            confirmed = int(getattr(words, "social_confirmed", 0) or 0)
            mismatches = int(getattr(words, "social_mismatches", 0) or 0)
            if self._prev_confirmed is None:
                self._prev_confirmed = confirmed
                self._prev_mismatches = mismatches
            else:
                if confirmed > self._prev_confirmed:
                    delta = confirmed - self._prev_confirmed
                    if self._confirm_grace > 0:
                        self.confirmed += delta
                        self._confirm_grace = 0
                if mismatches > self._prev_mismatches:
                    self.corrections += mismatches - self._prev_mismatches
                self._prev_confirmed = confirmed
                self._prev_mismatches = mismatches
        if self._confirm_grace > 0:
            self._confirm_grace -= 1
        return self.state()

    def state(self):
        return {
            "turns": self.turns,
            "asks": self.asks,
            "responses": self.responses,
            "confirmed": self.confirmed,
            "timeouts": self.timeouts,
            "corrections": self.corrections,
            "response_rate": (round(self.responses / float(self.asks), 4)
                              if self.asks else None),
            "confirmation_rate": (round(self.confirmed / float(self.asks), 4)
                                  if self.asks else None),
            "single_answer_rate": (
                round(self.response_kinds.get("name", 0) /
                      float(self.responses), 4) if self.responses else None),
            "answer_kinds": dict(self.answer_kinds),
            "response_kinds": dict(self.response_kinds),
            "answer_matches": self.answer_matches,
            "answer_partials": self.answer_partials,
            "answer_mismatches": self.answer_mismatches,
            "answer_accuracy": (
                round(self.answer_matches / float(self.responses), 4)
                if self.responses else None),
            "sequence_echoes": self.sequence_echoes,
        }

    def save(self, path):
        """Write the operator ledger atomically (not a bot memory file)."""
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        tmp = str(path) + ".tmp"
        with open(tmp, "w", encoding="utf-8") as handle:
            json.dump(self.state(), handle, ensure_ascii=False, indent=2,
                      sort_keys=True)
            handle.write("\n")
        os.replace(tmp, str(path))


def load_tracker_state(path):
    """Read a saved tracker state, or an empty one when absent/corrupt."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}
