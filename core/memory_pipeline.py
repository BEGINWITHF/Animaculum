"""
Memory Pipeline - decides WHEN to memorize and WHEN to forget.

Design source: Diary/articles/2026-09-29-design-passage.md
  "another pipeline for controlling the memory system, this can control when to
   memorize and when to forget: this might be a non AI part as even human beings
   can not control when to memorize and what to forget"
  "For sleep ... a perfect opportunity for it to manage and sort all the
   informations. (Of course, keeping the 'vertebral' pipeline running is
   extremely important ...)"

This module is deliberately a **deterministic, non-AI policy**: thresholds,
budgets and a rhythm. No neural network takes part in it.
It does not understand anything - it only allocates attention.

Three layers (decided in OPEN-15, author's answer "就这样做了"):

  consciousness   the focus, CONSCIOUS_CAPACITY entries.  When it overflows
                  the stalest entry *sinks* into `recent` - nothing is
                  deleted here (D: soft capacity, no hard eviction).
  recent          the cache below the focus, soft capacity: crowding it only
                  makes everything in it age faster (parameters.accessibility
                  load term), it never kicks an entry out on its own.
  episodes        long term, core/episodes.py - reached only during sleep and
                  only selectively (OPEN-17).

The rhythm (OPEN-12): there is no schedule anywhere.  Process S (sleep
pressure) rises with tau_w = 18.2 h while awake and falls with tau_s = 4.2 h
while asleep; it crosses a pair of thresholds that Process C (circadian,
24 h, amplitude 0.12) moves up and down.  Crossing upward is falling asleep,
crossing downward is waking - and the two together settle into exactly one
16 h awake / 8 h asleep day (verified against the shipped constants in the
test suite, not asserted by hand).

While asleep the sensing side stays available and low-level reflex/CPG
circuits keep running (PIPE-4), but routine observations are not memorised;
a severe one startles the bot awake instead (OPEN-18).  A full behavioural
response needs the arousal/startle gate; this simplified model does not
stage REM atonia separately (2026-12-28 review; wiki/Architecture.md).

Two invariants kept from the original:
  1. The sensing/behaviour loops are never blocked by sleep. sleep() runs a
     single simplified pass and returns immediately - a sleeping person can
     still react through the arousal gate.  One sleep period runs several
     passes: at onset, once per 90-minute sleep cycle, and at waking
     (OPEN-18a).  The pass approximates SWS-like replay/transfer/forgetting;
     it does not split SWS and REM (Diekelmann & Born 2010; Rasch & Born
     2013).
  2. Forgetting really deletes. Below the threshold the entry is removed,
     instead of being multiplied by 0.9 forever.

Everything numeric lives in core/parameters.py (OPEN-13), so a whole source
can be swapped in one place.
"""

import hashlib
import json
import math
import os
import sys
import time
from datetime import datetime

from core import parameters as P
from core import statefile
from core.episodes import LongTermEpisodes

# ---------------------------------------------------------------------------
# Policy - thin aliases over core/parameters.py, kept so that tests and
# reports can still override single values (OPEN-13: one place to swap a
# source; this dict is that place's view, not a second copy of the numbers).
# ---------------------------------------------------------------------------
DEFAULT_POLICY = {
    # --- when to memorize ---
    "min_salience": 0.25,               # below this: never enters the focus
    "conscious_capacity": P.CONSCIOUS_CAPACITY,   # focus size (Cowan, OPEN-14)
    "recent_capacity": P.RECENT_CAPACITY,         # soft, # ASSUMPTION (65)

    # --- when to sleep: OPEN-12 two-process model, no schedule anywhere ---
    # (the old sleep_after_seconds = 900 / sleep_after_events = 200 are gone:
    #  neither has a human counterpart - parameter-values section 2)
    "sleep_cycle": P.SLEEP_CYCLE_S,       # one sort per sleep cycle (OPEN-18a)
    "startle_salience": P.STARTLE_SALIENCE,  # wakes it: OPEN-18b
    "arousal_s": P.AROUSAL_S,             # how long it stays alertly awake

    # --- what sleep does ---
    "replay_salience": P.REPLAY_SALIENCE,   # salient enough to be replayed
    "forget_threshold": P.FORGET_THRESHOLD, # below this: really deleted
    "promote_min_age": P.PROMOTE_MIN_AGE_S, # Cepeda 2006: >= 1 day before
                                            # sleep may transfer it
    "max_sleep_reports": P.MAX_SLEEP_REPORTS,

    # --- event segmentation (OPEN-16, decided: G) ---
    "window_s": P.WINDOW_S,             # default cut on timeout
    # OPEN-21 point B: an early cut needs a prediction error running above
    # the event's own baseline, not a distance from where the event began.
    "event_model_tau_s": P.EVENT_MODEL_TAU_S,
    "shock_ratio": P.SHOCK_RATIO,
    "shock_floor": P.SHOCK_FLOOR,
}


# ---------------------------------------------------------------------------
# Observation -> salience.
# Design clause CAP-7: devices only report raw observations, the host decides
# what is worth keeping. These two functions are that decision, kept here so
# the policy lives with the rest of the pipeline and can be tested without a
# camera or a microphone.
# ---------------------------------------------------------------------------

def visual_salience(objects, known_objects=None):
    """
    Salience of one visual observation, 0..1.

    `objects` are the ledger keys the observation touched - internal
    indices, never names (OPEN-21 C) - and `known_objects` is the ledger
    itself.  A key sitting at one sighting is something the bot has met
    exactly once, which is the whole of what "new" means here: the gate is
    not comparing content with anything, it is asking how barely known the
    corner of the ledger this landed in still is.

    A frame that touches nothing scores below
    DEFAULT_POLICY["min_salience"] and is therefore never memorised.
    """
    known_objects = known_objects or {}
    objects = objects or []
    fresh = sum(
        1 for name in objects
        if known_objects.get(name, {}).get("times_seen", 0) == 1
    )
    # # ASSUMPTION (engineering, 2026-10-29): these three coefficients have
    # no paper behind them.  0.2 for having seen anything at all, 0.2 for
    # each region that is new, 0.05 for each region in the frame.  With the
    # gate at 0.25 this makes one ordinary region score exactly the bar and
    # pass, which is worth knowing before tuning: the gate is currently
    # nearer "did anything appear" than "is this worth keeping".
    return max(0.0, min(1.0, 0.2 + 0.2 * fresh + 0.05 * len(objects)))


def audio_salience(volume):
    """
    Salience of one audio observation, 0..1.

    Room tone is *heard* - the ear takes every non-silent buffer - but it is
    not remembered: the gain below is what keeps a constant noise floor under
    the gate.  Perception and memory are separate decisions (PIPE-4), which
    is the point of the 2026-10-31 change.
    """
    # # ASSUMPTION (engineering): a gain of 3.0.  Nothing measured it; it
    # makes ordinary speech (volume ~0.05-0.2) clear the 0.25 gate and a
    # quiet room (~0.006) not.
    return max(0.0, min(1.0, float(volume) * 3.0))


def _fingerprint(kind, payload):
    """Stable fingerprint of one observation's content."""
    if isinstance(payload, str):
        body = payload.strip().lower()
    else:
        body = json.dumps(payload, sort_keys=True, default=str, ensure_ascii=False)
    return hashlib.sha1(f"{kind}|{body}".encode("utf-8", "replace")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# OPEN-16 (decided: G) - event segmentation
# ---------------------------------------------------------------------------
# G = "the window gives the default cut, a content shock may cut early".
#
# The old rule was E: the fingerprint of the content *was* the event key, so
# every change of the object list opened a new entry - the bottleneck's
# amplifier (see Diary/articles/2026-09-29-consolidation-bottleneck.md).
#
# Why G and not F (pure window): Gomez et al. (2025) showed duration alone
# predicts everyday event endings at 4-5% accuracy, and Guler et al. (2026)
# showed working memory is reset *by* boundaries rather than generating them
# on a timer - so a pure clock has no principled cut point.  Why not E: Shim
# et al. (2022) showed boundaries appear even for fully predictable changes,
# so "content changed" is not the rule either.  Evidence: Diary/articles/
# 2026-09-29-consolidation-evidence.md sections 4, 4.1, 4.2.
#
# OPEN-21 point B (2026-10-02) changed *how* the exception is measured, not
# that there is one.  The early cut is now a prediction error running above
# the running event model's own baseline - see _payload_vector,
# _prediction_error and _integrate below, and core/parameters.py for
# EVENT_MODEL_TAU_S, SHOCK_RATIO and SHOCK_FLOOR.  What was removed is the
# absolute 0.6 and the comparison against the frame the event started on:
# neither has a counterpart in the way people segment events (Kurby & Zacks
# 2008:162-164), and the frozen first frame was a bug in our model of them
# rather than a cost we had agreed to pay.

def _is_number(value):
    """A real quantity, not a boolean pretending to be one."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# Payload fields the vocabulary era put in, and DATA-7 took out: each was a
# name for a category, and a name for a category is a category name.  New
# payloads carry `what` and nothing else.  Entries written before that date
# still hold these keys, so they are dropped on the way in - otherwise every
# old observation carries a vocabulary dimension it cannot use and a clause
# forbids, for as long as it lives.
LEGACY_PAYLOAD_FIELDS = (
    "concepts", "word_to_index", "index_to_word", "word_frequency",
    "vocabulary_size", "meaning_network", "prediction_network",
)


def _payload_vector(payload):
    """
    The numeric situation of one observation: the input an event model is
    asked to predict.

    Set-valued fields only, and only the numeric ones.  A scalar reading is
    deliberately left out - volume_band is a degree, not a new event, and
    Zacks et al. (2010) coded the situational dimensions as character,
    spatial, goal and object changes rather than as a loudness number.  A
    word is left out too: there is nothing to compare in it, and DATA-7 has
    no natural language in memory anyway.

    A list of regions is pooled into one vector of the same length on every
    frame, because the event model summarises what the situation *is* - it
    does not keep every frame's contents beside it.
    """
    if not isinstance(payload, dict):
        return []

    vector = []
    for key in sorted(payload):
        value = payload[key]
        rows = None
        if isinstance(value, (list, tuple)) and value:
            if all(_is_number(v) for v in value):
                rows = [[float(v) for v in value]]
            elif all(isinstance(v, (list, tuple)) and v
                     and all(_is_number(x) for x in v) for v in value):
                if len({len(v) for v in value}) == 1:
                    rows = [[float(x) for x in v] for v in value]
        if rows:
            vector.extend(
                sum(column) / float(len(rows)) for column in zip(*rows)
            )
    return vector


def _prediction_error(model, situation):
    """
    How far the input sits from the model that was supposed to predict it.

    Graded, and graded per dimension rather than as a distance from a
    remembered starting point: Kurby & Zacks (2008:163) speak of prediction
    errors that *transiently increase relative to their current baseline*,
    and the model half of that comparison keeps moving (L162, *integrating
    information over the recent past*) - it is not the first frame, frozen
    when the event opened and compared against forever.

    Returns 0.0 when the two cannot be laid against each other: no model
    yet, or a situation shaped differently.  Nothing to compare is not a
    shock.
    """
    if not model or not situation or len(model) != len(situation):
        return 0.0
    return sum(abs(a - b) for a, b in zip(model, situation)) / float(len(model))


def _integrate(state, situation, error, now, window, tau):
    """
    Fold one observation into the running event model, and let its error
    into the baseline.

    Kurby & Zacks (2008:162): event models are *maintained in a stable state
    to guide prediction, integrating information over the recent past*.  A
    leaky average is the smallest thing that does both halves of that - it
    catches up with a slow drift instead of holding the event's first frame
    up for comparison, and it refuses to be redefined by one noisy input,
    which is the same source's report that such models are *robust to
    moment-to-moment fluctuations in the perceptual input* (L174).

    The baseline is a leaky average of these very errors taken over the
    length of the event itself, so "their current baseline" means this
    event's own usual amount of being wrong rather than a number picked in
    advance.
    """
    if not situation:
        return
    last = float(state.get("model_at", state.get("started", now)))
    dt = max(now - last, 0.0)
    state["model_at"] = now

    current = state.get("model")
    if not current or len(current) != len(situation):
        # First frame of the event, or a situation of a new shape: the model
        # starts from the input in front of it - Kurby & Zacks 2008:176,
        # *reset based on the current sensory and perceptual information
        # available*, not carried over from the event before it.
        state["model"] = list(situation)
    else:
        alpha = 1.0 - math.exp(-dt / max(tau, 1e-9))
        state["model"] = [old + alpha * (new - old)
                          for old, new in zip(current, situation)]

    if window > 0:
        alpha_baseline = 1.0 - math.exp(-dt / window)
        state["baseline"] = (
            (1.0 - alpha_baseline) * float(state.get("baseline", 0.0))
            + alpha_baseline * float(error)
        )


def _is_representation(value):
    """
    A perceptual representation rather than a set of things.

    `what` is a flat run of numbers or a list of equal-length runs: a graded
    description of a situation, with no members to enumerate.
    """
    if not isinstance(value, (list, tuple)) or not value:
        return False
    if all(_is_number(v) for v in value):
        return True
    return (all(isinstance(v, (list, tuple)) and v
                and all(_is_number(x) for x in v) for v in value)
            and len({len(v) for v in value}) == 1)


def _merge_payload(old, new):
    """
    Fold one observation into the entry it belongs to.

    Lists of things are unioned, because the situation accumulates what was
    there.  A perceptual representation and a scalar keep the first value,
    because the entry stands for how the event started: two frames of one
    event are not two objects sitting side by side, they are two
    measurements of the same situation, and there is nothing to union in
    them.

    # ASSUMPTION: no literature specifies how to merge two observations
                  inside one event.  Union-of-sets was the least lossy rule
                  that did not grow without bound while a payload was a set
                  of tokens; a graded representation is no longer a set, and
                  every frame differs from the last by some fraction of a
                  decimal, so unioning it would append for the whole length
                  of the window.  Keeping the first is what stays bounded.
    """
    if old == new:
        return old
    if not isinstance(old, dict) or not isinstance(new, dict):
        return new
    merged = dict(old)
    for key, value in new.items():
        if key not in merged:
            merged[key] = value
        elif isinstance(merged[key], (list, tuple)) and isinstance(value, (list, tuple)):
            if _is_representation(merged[key]) and _is_representation(value):
                continue                      # see docstring: nothing to union
            combined = list(merged[key])
            for item in value:
                if item not in combined:
                    combined.append(item)
            merged[key] = combined
        # scalars: keep the first one - see docstring
    return merged


class MemoryPipeline:
    """
    Memory pipeline: gate -> focus -> recent -> sleep -> long term / delete.
    """

    def __init__(self, data_dir="data/memory", policy=None):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)

        self.policy = dict(DEFAULT_POLICY)
        if policy:
            self.policy.update(policy)

        # Three layers (OPEN-15 B)
        self.consciousness = []   # focus: [{key, kind, payload, salience, ...}]
        self.recent = []          # soft-capacity cache below the focus
        self.episodes = LongTermEpisodes(
            data_dir,
            budget=P.LONG_TERM_BUDGET,
        )

        # Segmentation state (OPEN-16 G), per kind of observation
        self.segments = {}        # kind -> {key, seq, started, model, baseline, shock_slot}
        self.segment_seq = 0      # monotonic, so keys stay unique across restarts

        # The slow situation around the current moment (OPEN-25).  Not a
        # memory: it is the retrieval cue's context, drifting across events
        # rather than stamped per observation (Howard & Kahana 2002).
        self.context = {}         # kind -> flat descriptor vector
        self.context_ts = {}      # kind -> last update time

        # Multi-scale prediction (OPEN-28): per sense, one model + velocity
        # per horizon, and an error history per horizon.  This is a process
        # state, not a memory field; the event model above is left alone.
        self.predictors = {}      # kind -> {"0.25": {model, velocity, ts}, ...}
        self.prediction_errors = {}  # kind -> {"0.25": [error, ...], ...}
        self.last_prediction = {}    # horizon -> last error
        self.last_confidence = 0.0
        self.last_novelty = 0.0
        # Two numbers from the last gate decision, for surfaces that need to
        # explain it (the panel's microphone).  Not persisted, not memory.
        self.last_gate = {}
        # Learned world models, one per sense and dimension (OPEN-38).  They
        # run in shadow mode: predict, score, learn; they do not steer yet.
        self.world_models = {}
        # Last perceived window per sense, for multisensory binding
        # (OPEN-32): (start, end) in host seconds.  Not a memory.
        self.last_sensory = {}

        # Rhythm state - OPEN-12 two-process model.  Nothing here is a
        # schedule: `asleep` flips when Process S crosses a circadian-modulated
        # threshold, and `pressure` is integrated with the exact exponential.
        self.last_sleep_ts = time.time()   # last consolidation pass
        self.state_since = self.last_sleep_ts   # when the current state began
        self.asleep = False
        self.pressure = P.H_SLEEP          # start as if just woken
        self.pressure_ts = time.time()
        self.aroused_until = 0.0           # OPEN-18b: wake effort after a startle
        self.events_since_sleep = 0
        self.total_recorded = 0
        self.total_dropped = 0
        self.total_dropped_asleep = 0      # OPEN-18b: sensed but not memorised
        self.startle_count = 0             # OPEN-18b: severe events that woke it
        self.operator_wakes = 0            # 2026-10-29: times a person woke it

        # OPEN-23 (2026-10-30): the body, if one is attached.  Optional on
        # purpose - a pipeline with no body behaves exactly as it did before,
        # which is what lets the old tests keep asserting the old policy.
        self.body = None

        # Response decrement (Rankin 2009): content key -> (decayed count,
        # last seen).  Not persisted and not stored on the entry, because
        # this is a property of the *response*, not of the memory (DATA-5).
        self._recent_hits = {}

        # The prediction error of the last observation, for curiosity and for
        # gating learning (Schultz 1997: no error, no update).
        self.last_error = 0.0

        # Registered long term subsystems: name -> {"consolidate", "forget"}
        # (OPEN-17: no `promote` hook any more - the pipeline owns `episodes`.)
        self.stores = {}
        self.sleep_reports = []

        self._load()

    # ------------------------------------------------------------------
    # Register long term stores
    # ------------------------------------------------------------------
    def register(self, name, consolidate=None, forget=None):
        """
        Attach a subsystem. forget() MUST really delete weak memories.

        There is deliberately no `promote` parameter: promotion goes to the
        pipeline's own long term episode store (OPEN-17).
        """
        self.stores[name] = {
            "consolidate": consolidate,
            "forget": forget,
        }

    # ------------------------------------------------------------------
    # When to memorize
    # ------------------------------------------------------------------
    def record(self, kind, payload, salience=0.5, now=None, attention=1.0,
               duration_s=None):
        """
        Try to encode one sensed event.

        Returns the entry holding it (in the focus, or in `recent` if that
        is where it lives), or None when the policy rejected it.

        `attention` is what D4's second half hangs on: it weighs the early
        cut and nothing else (see `_segment`).  It defaults to 1.0, so every
        caller that has no notion of attention - vision included - is
        unchanged.  A salience below the gate still rejects the observation
        before any of this is reached.
        """
        now = time.time() if now is None else now
        salience = max(0.0, min(1.0, float(salience)))
        duration = max(0.0, float(duration_s or 0.0))

        # A sight and a sound that overlap in time get a small salience lift
        # (OPEN-32).  The streams still segment separately; this is a
        # weighting, not a joint episode.  The window is stored even when the
        # gate later rejects the observation, because perception happened
        # whether or not memory kept it.
        if kind in ("seeing", "hearing") and not self.asleep:
            other = "hearing" if kind == "seeing" else "seeing"
            previous = self.last_sensory.get(other)
            if previous:
                start, end = previous
                window = P.MULTISENSORY_BINDING_WINDOW_S
                # Temporal distance between the two windows: zero when they
                # overlap, positive otherwise.
                gap = max(0.0, max(start, now) - min(end, now + duration))
                likelihood = max(0.0, 1.0 - gap / max(window, 1e-9))
                if likelihood > 0.0:
                    prior = max(1e-6, min(1 - 1e-6,
                                        P.MULTISENSORY_COMMON_CAUSE_PRIOR))
                    odds = prior / (1.0 - prior)
                    posterior = (
                        odds * likelihood
                        / max(1e-12, odds * likelihood + (1.0 - likelihood))
                    )
                    salience = min(
                        1.0,
                        salience + P.MULTISENSORY_SALIENCE_BOOST * posterior)
        if kind in ("seeing", "hearing"):
            self.last_sensory[kind] = (now, now + duration)

        # OPEN-18b: while asleep the senses keep running (PIPE-4) but routine
        # observations are not memorised - "常规事情感知不到".  A severe one
        # startles the bot awake instead of being quietly noted down.
        if self.asleep:
            if salience < self.policy["startle_salience"]:
                self.total_dropped_asleep += 1
                return None
            self._startle(now)

        # Perception first, memory second (2026-10-30).  The event key is what
        # a repeat is measured against, and the prediction error is what
        # curiosity is made of - both are needed before the gate can judge.
        # A frame the gate then rejects still updates the running event model,
        # which is correct: that is perception, not memory.
        #
        # The event that is closing takes its summary with it (2026-10-31):
        # `what` keeps the first frame (the verbatim trace), `summary` keeps
        # the event model (the gist).  Fuzzy-trace theory says a person keeps
        # both, independently (Reyna 2016; DATA-5), so neither replaces the
        # other - the model is captured before _segment replaces it.
        before = self.segments.get(kind) or {}
        old_key = before.get("key")
        old_model = list(before.get("model") or [])
        key = self._segment(kind, payload, now, attention)
        if old_key and key != old_key and old_model:
            closing = self._find(old_key)
            if closing is not None:
                closing["summary"] = old_model
        error = self.last_error
        summary = list((self.segments.get(kind) or {}).get("model") or [])

        # Habituation: the same content, met again and again and again.
        # Only for a bot with a body: without one there is no response to
        # decrement, and every older test keeps asserting the old policy.
        if self.body is not None:
            salience *= 1.0 - P.HABITUATION_STRENGTH * self._habituation(
                kind, payload, now)

        amount = 1.0 + 0.5 * len(payload.get("what") or [])
        gate = self.policy["min_salience"]
        if self.body is not None and not self.asleep:
            # Precision-weighted prediction error: the same error is more
            # informative when the model has been reliable.  The floor keeps
            # a cold start from switching learning off (OPEN-28).
            confidence = max(P.PREDICTION_CONFIDENCE_FLOOR,
                             self.last_confidence)
            salience = min(1.0, salience
                           + P.CURIOSITY_GAIN * self.body.surprise(
                               error * confidence, now))
            self.body.work(now, amount)
            gate = self.body.gate(gate, now)

        passed = salience >= gate
        # The panel's microphone reports what the gate just decided, so the
        # operator can see *why* a second of sound was not kept instead of
        # guessing (2026-11-01).  Same two numbers the decision log keeps;
        # nothing about the content.
        self.last_gate = {"salience": round(salience, 4),
                          "gate": round(gate, 4),
                          "passed": bool(passed)}
        if self.body is not None and not self.asleep:
            self._log_decision(now, kind, salience, gate, passed, error, amount)

        # Gate 1: unimportant things are not memorized
        if not passed:
            self.total_dropped += 1
            return None

        # Gate 2: still inside the same event -> reinforce, never duplicate
        entry = self._find(key)
        if entry is not None:
            entry["hits"] += 1
            entry["salience"] = max(entry["salience"], salience)
            entry["payload"] = _merge_payload(entry["payload"], payload)
            if summary:
                entry["summary"] = summary      # the gist keeps moving
            self._rehearse(entry, now)      # a repeat is a rehearsal
            self.events_since_sleep += 1
            self._after_encoding(now, amount, new_event=False)
            return entry

        entry = {
            "key": key,
            "kind": kind,
            "payload": payload,
            "salience": salience,
            "when_first": now,
            "when_last_rehearsed": now,
            "hits": 1,
            "summary": summary,
            # The situation this event opened in.  It is an index for later
            # retrieval, not an episode field; promote() moves it to the
            # store's context index and drops it from the working entry.
            "context": list(self.context.get(kind) or []),
        }
        # A cue from the current situation may bring back an older episode.
        # A successful retrieval is rehearsal (Roediger & Karpicke 2006), so
        # the hit's existing clock moves forward; failure to cross the floor
        # changes nothing.  This happens once per new event, not per frame.
        if not self.asleep:
            hits = self.episodes.retrieve(
                kind, payload, context=self.context.get(kind),
                now=now, threshold=P.RETRIEVAL_THRESHOLD)
            if hits:
                self.episodes.rehearse(hits[0]["episode"], now)
                # A bound partner in the other modality came back with the
                # cue; rehearse it too (OPEN-35).
                for partner in hits[0].get("bound", []):
                    self.episodes.rehearse(partner, now)
                # The winner makes its close rivals temporarily harder to
                # reach (OPEN-27); this is not a forgetting curve.
                self.episodes.suppress_competitors(hits, now=now)
        self._to_focus(entry)
        self.total_recorded += 1
        self.events_since_sleep += 1
        self._after_encoding(now, amount, new_event=True)
        return entry

    def _after_encoding(self, now, amount, new_event=True):
        """
        What a memorised observation costs the body.

        Being engaged ends boredom.  It also adds to sleep pressure, because
        sleep need tracks waking plasticity and not only wall time (Tononi &
        Cirelli's synaptic homeostasis).

        Pressure is charged **once per event**, not once per observation.
        Found on 2026-10-31: `record()` is called for every passing frame, and
        this charged on all of them, so pressure followed the *device's frame
        rate* rather than the day.  One frame a second of ever-changing film
        put the bot to sleep in 5.5 minutes, and the live bot's ledger shows
        four sleeps and two startle-wakes in the two hours it was being fed
        (00:39-02:46).  A repeat inside the same event is the same event; only
        opening a new one is new experience.  The body's own `work()` was
        split off this way on 2026-10-30 for exactly the same reason.
        """
        if self.body is None:
            return
        self.body.engaged(now)
        if not self.asleep and new_event:
            self.pressure = min(1.0, self.pressure
                                + P.PRESSURE_PER_EVENT * amount)

    def _habituation(self, kind, payload, now):
        """
        How tired of this particular sight the bot is, 0..1.

        Rankin et al. 2009: a response decrement from repeated stimulation,
        with spontaneous recovery, and explicitly not sensory adaptation.
        The trace is keyed by content, not by event, so crossing an event
        boundary does not wipe it - the same cup is the same cup before and
        after the window rolls over.

        Kept beside the entry rather than on it: this is a property of the
        response, and putting it on the memory would be the kind of stored
        score DATA-5 removed.
        """
        key = _fingerprint(kind, payload)
        count, last = self._recent_hits.get(key, (0.0, now))
        decayed = count * math.exp(
            -max(0.0, now - last) / P.TAU_HABITUATION_RECOVERY_S)
        self._recent_hits[key] = (decayed + 1.0, now)

        if len(self._recent_hits) > 512:
            oldest = min(self._recent_hits,
                         key=lambda k: self._recent_hits[k][1])
            self._recent_hits.pop(oldest, None)

        return min(1.0, decayed / P.HABITUATION_SATURATION)

    def _log_decision(self, now, kind, salience, gate, passed, error, amount):
        """
        One line per gate decision, for calibration (2026-10-30).

        Why: the body constants are guesses, and the only way to stop guessing
        is to see what the gate actually did.  A line costs about a hundred
        bytes and there is one per observation, so a day at the phone's rate
        is a few megabytes - `decisions.jsonl`, rotated at 8 MB.

        What it does NOT record: anything about the content.  A salience, a
        threshold, two body numbers and a boolean.  No descriptor reaches this
        file, so IO-6 and DATA-5 are untouched.

        Never allowed to raise: a diagnostic that can end the bot is a bug.
        """
        try:
            import json as _json
            path = os.path.join(self.data_dir, "decisions.jsonl")
            try:
                if os.path.getsize(path) > 8 * 1024 * 1024:
                    os.replace(path, path + ".1")
            except OSError:
                pass
            line = _json.dumps({
                "t": round(now, 3),
                "k": kind,
                "s": round(salience, 4),
                "g": round(gate, 4),
                "f": round(self.body.fatigue(now), 4),
                "b": round(self.body.boredom(now), 4),
                "a": round(self.body.arousal(now), 4),
                "e": round(float(error), 4),
                "w": round(float(amount), 3),
                "ok": bool(passed),
            }, separators=(",", ":"))
            with open(path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
        except Exception:               # noqa: BLE001 - a log must not kill the bot
            pass

    # -- segmentation (OPEN-16 G, OPEN-21 point B) --------------------
    def _update_context(self, kind, situation, now):
        """
        Drift the situation vector for this sense.

        Howard & Kahana (2002) model temporal context as a slowly changing
        distributed state, not a timestamp: it carries the recent past and is
        the cue that brings earlier episodes back.  A leaky average is the
        smallest version of that; the 30 s is ours (parameters.py).
        """
        if not situation:
            return
        previous = self.context.get(kind)
        last = self.context_ts.get(kind)
        if not previous or len(previous) != len(situation):
            self.context[kind] = [float(v) for v in situation]
        else:
            dt = max(0.0, float(now) - float(last)) if last else 0.0
            alpha = 1.0 - math.exp(-dt / max(P.CONTEXT_TAU_S, 1e-9))
            self.context[kind] = [
                old + alpha * (new - old)
                for old, new in zip(previous, situation)
            ]
        self.context_ts[kind] = now

    def _predict(self, kind, situation, now):
        """
        Predict on several horizons, and score each prediction.

        Each horizon has its own leaky model and its own velocity; the
        prediction for horizon h is model + velocity * h, clamped to the
        descriptor's 0..1 range.  The model that is compared against the
        current input is the one from before this input was absorbed, so the
        error is a real prediction error, not a reconstruction.

        Confidence is 1 / (1 + variance of that horizon's errors): a stream
        that has been predictable earns confidence, and a noisy one does not.
        Novelty is the mean error discounted by confidence - a surprise in a
        confident model is informative; the same error in an unpredictable
        one is not.  None of these values is stored in a memory (DATA-5).
        """
        if not situation:
            return
        horizons = P.PREDICTION_HORIZONS_S
        states = self.predictors.setdefault(kind, {})
        histories = self.prediction_errors.setdefault(kind, {})
        errors = {}
        confidences = {}
        n = len(situation)

        for horizon in horizons:
            key = str(horizon)
            entry = states.get(key)
            if not entry or len(entry.get("model") or []) != n:
                states[key] = {
                    "model": [float(v) for v in situation],
                    "velocity": [0.0] * n,
                    "ts": now,
                }
                history = histories.setdefault(key, [])
                history.append(0.0)
                del history[:-P.PREDICTION_CONFIDENCE_WINDOW]
                errors[horizon] = 0.0
                confidences[horizon] = 0.0
                continue

            model = [float(v) for v in entry.get("model") or []]
            velocity = [float(v) for v in entry.get("velocity") or [0.0] * n]
            ts = float(entry.get("ts", now))
            dt = max(0.0, float(now) - ts)

            if dt <= 0.0:
                predicted = model
            else:
                predicted = [
                    max(0.0, min(1.0, m + v * horizon))
                    for m, v in zip(model, velocity)
                ]
                alpha = 1.0 - math.exp(
                    -dt / max(float(horizon), 1e-9))
                observed = [
                    (new - old) / dt for new, old in zip(situation, model)
                ]
                velocity = [
                    max(-P.PREDICTION_VELOCITY_MAX,
                        min(P.PREDICTION_VELOCITY_MAX,
                            v + alpha * (o - v)))
                    for v, o in zip(velocity, observed)
                ]
                model = [
                    old + alpha * (new - old)
                    for old, new in zip(model, situation)
                ]
                states[key] = {
                    "model": model, "velocity": velocity, "ts": now,
                }

            error = sum(abs(new - pred)
                        for new, pred in zip(situation, predicted)) / float(n)
            history = histories.setdefault(key, [])
            history.append(error)
            del history[:-P.PREDICTION_CONFIDENCE_WINDOW]
            errors[horizon] = error

            if len(history) < 2:
                confidences[horizon] = 0.0
            else:
                mean = sum(history) / float(len(history))
                variance = sum((x - mean) ** 2 for x in history) / float(
                    len(history))
                confidences[horizon] = 1.0 / (1.0 + variance)

        self.last_prediction = errors
        self.last_confidence = (
            sum(confidences.values()) / float(len(confidences))
            if confidences else 0.0)
        mean_error = (
            sum(errors.values()) / float(len(errors)) if errors else 0.0)
        self.last_novelty = max(
            0.0, min(1.0, mean_error * (1.0 - self.last_confidence)))
        self._observe_world_model(kind, situation, now)

    def _observe_world_model(self, kind, situation, now):
        """
        Train the shadow world model on this observation, if it can.

        The model sees only the bot's own descriptor stream and the current
        context.  It is scored before the update, so its reported error is an
        online test rather than a fit to the sample it just learned.
        """
        if not situation:
            return
        try:
            from core.world_model import OnlineWorldModel
            model = self.world_models.get(kind)
            if model is None or model.dim != len(situation):
                model = OnlineWorldModel(len(situation))
                self.world_models[kind] = model
            model.observe(
                situation, self.context.get(kind), now,
                hand_errors=self.last_prediction)
        except Exception:
            # A model experiment must never take the senses down with it.
            return

    def _segment(self, kind, payload, now, attention=1.0):
        """
        Decide which event this observation belongs to, and return its key.

        Default cut: the window expired (OPEN-16 primary rule).  That one is
        a clock, and attention has nothing to say about a clock.

        Early cut:   a prediction error running above this event's own
                     baseline (OPEN-21 point B), allowed at most once per
                     window slot so that a burst of changes cannot degrade
                     back into option E (one entry per frame).

        `attention` weighs that early cut and nothing else, and by exactly
        what it is already worth: 1.0 leaves the test as it was, 0.0 means
        nothing this moment counts as a change worth breaking for.

        This is D4's second half, and the evidence for it is auditory.
        Sussman 2017 L43: with two deviants close together in time, "the
        second deviant did not elicit MMN" while the sounds were ignored,
        and did once the listener attended.  L46 puts it flatly -
        "within-stream event formation, and not stream segregation, was
        precluded by ... attention".  Hearing therefore passes its focus.
        Vision passes nothing and keeps behaving exactly as before, because
        nobody has measured the same thing for sight: gating vision on an
        auditory result would be a second inference, not a citation.
        """
        state = self.segments.get(kind)
        situation = _payload_vector(payload)
        self._update_context(kind, situation, now)
        self._predict(kind, situation, now)
        window = float(self.policy["window_s"])
        slot = int(now // window) if window > 0 else 0

        if state is None:
            self.last_error = 0.0
            return self._open_segment(kind, payload, now, slot)

        expired = (now - state["started"]) >= window

        # Read the error *before* the model is allowed to absorb the input:
        # that ordering is the whole of "prediction error".  A slow drift
        # never gets here, because the model follows it, and frame-to-frame
        # noise never gets here, because it sits in the baseline as much as
        # it sits in the error.  What does get here is an abrupt jump.
        error = _prediction_error(state.get("model"), situation)
        self.last_error = error
        judged = error * max(0.0, min(1.0, float(attention)))
        raised = (
            judged >= float(self.policy["shock_floor"])
            and judged >= float(state.get("baseline", 0.0))
                           * float(self.policy["shock_ratio"])
        )
        early = raised and slot != state.get("shock_slot")

        # The model still learns the real error.  Attention decides what
        # breaks an event, never what the event turns out to have been.
        _integrate(state, situation, error, now, window,
                   float(self.policy["event_model_tau_s"]))

        if expired or early:
            return self._open_segment(kind, payload, now, slot,
                                      shock_slot=slot if early else None)
        return state["key"]

    def _open_segment(self, kind, payload, now, slot, shock_slot=None):
        self.segment_seq += 1
        key = _fingerprint(kind, {"event": self.segment_seq})
        self.segments[kind] = {
            "key": key,
            "seq": self.segment_seq,
            "started": now,
            # The event model starts from the frame that opened the event
            # and its baseline starts at nothing - Kurby & Zacks 2008:176,
            # the model is *reset based on the current sensory and
            # perceptual information available*, not carried over from the
            # event before it.  A list, not a tuple: this dict is written
            # to disk.
            "model": _payload_vector(payload) or None,
            "model_at": now,
            "baseline": 0.0,
            "shock_slot": shock_slot,
        }
        return key

    # -- the two short term layers ------------------------------------
    def _find(self, key):
        """An entry lives in the focus or in `recent`, never both."""
        for entry in self.consciousness:
            if entry["key"] == key:
                return entry
        for entry in self.recent:
            if entry["key"] == key:
                return entry
        return None

    def _rehearse(self, entry, now):
        """A repeat refreshes the clock - and brings it back into focus."""
        entry["when_last_rehearsed"] = now
        for i, held in enumerate(self.recent):
            if held is entry:                 # identity, not dict equality
                self.recent.pop(i)
                self._to_focus(entry)
                return

    def _to_focus(self, entry):
        """
        Put an entry in the focus.  If the focus is full, the least recently
        rehearsed one *sinks* into `recent` - OPEN-15 D: nothing is deleted
        just because a list hit its size (the old `total_dropped` eviction).
        """
        if len(self.consciousness) >= int(self.policy["conscious_capacity"]):
            stalest = min(self.consciousness,
                          key=lambda e: e["when_last_rehearsed"])
            self.consciousness.remove(stalest)
            self.recent.append(stalest)
        self.consciousness.append(entry)

    # ------------------------------------------------------------------
    # When to sleep - OPEN-12: two-process model, not a schedule
    # ------------------------------------------------------------------
    def _advance(self, now):
        """Integrate Process S up to `now` - exact exponential, never Euler.

        A clock that moved backwards (`dt <= 0`) is re-anchored without
        touching the pressure; there is nothing to integrate into the past.
        """
        self.pressure = P.advance_pressure(
            self.pressure, now - self.pressure_ts, self.asleep)
        self.pressure_ts = now

    def _wake_up(self, now):
        """The mechanics of any wake, whoever asked for it.

        Skeldon 2025 names what keeps you awake in exactly this situation
        **wake effort**: the pressure is still above the lower threshold, so
        without `aroused_until` the very next check would decide "sleep" and
        put the bot straight back down.  Shared by the startle path and the
        operator's, because the physiology is the same - only the count
        differs.
        """
        if not self.asleep:
            return False
        self._advance(now)      # the decay up to here belongs to that sleep
        self.asleep = False
        self.state_since = now
        self.aroused_until = now + float(self.policy["arousal_s"])
        return True

    def _startle(self, now):
        """OPEN-18b: a severe observation wakes the bot ("剧烈情况惊醒").

        Skeldon 2025 names what keeps you awake in exactly this situation
        **wake effort**: the pressure is still above the lower threshold, so
        without `aroused_until` the very next check would decide "sleep" and
        put the bot straight back down.
        """
        if self._wake_up(now):
            self.startle_count += 1

    def manual_wake(self, now=None):
        """Wake on request - a person, not the world.

        OPEN-18b gives the world one way to wake the bot: an observation
        salient enough to clear `startle_salience`.  This is the operator's
        way, added 2026-10-29 because the author wanted to start a session
        without waiting out an eight-hour night.  It is counted separately
        (`operator_wakes`, never `startle_count`) so the ledger can still
        tell a person from a thunderclap - they are not the same event and
        must not be averaged into one number.

        Returns True when it was asleep and is now awake; False when it was
        already awake (pressing the button twice is not an event).
        """
        now = time.time() if now is None else now
        if self._wake_up(now):
            self.operator_wakes += 1
            return True
        # Already awake: this is not a new wake and must not be counted as
        # one, but it does buy another alert window.  Without that, an
        # operator who wants a longer session has no way to hold the bot up -
        # the first tap expires after ten minutes and every later tap did
        # nothing (found while feeding it video on 2026-10-30).
        self.aroused_until = now + float(self.policy["arousal_s"])
        return False

    def transition(self, now=None):
        """
        The state change due right now, or None.

        Returns "fell_asleep", "woke", "cycle" (a mid-sleep pass, OPEN-18a)
        or None.  It only moves the state machine - consolidation belongs to
        sleep(), which is the one that calls this.
        """
        now = time.time() if now is None else now
        self._advance(now)
        upper, lower = P.thresholds(now)

        if self.asleep:
            if self.pressure <= lower:                     # sleep -> wake
                return "woke"
            if now - self.last_sleep_ts >= float(self.policy["sleep_cycle"]):
                return "cycle"                             # next sleep cycle
            return None

        # awake -> sleep, suppressed while the wake effort of a startle holds
        if now >= self.aroused_until and self.pressure >= upper:
            return "fell_asleep"
        return None

    def due(self, now=None):
        """True when one consolidation pass should run right now."""
        return self.transition(now) is not None

    def state(self, now=None):
        """'asleep' or 'awake', advancing the rhythm first."""
        now = time.time() if now is None else now
        self._advance(now)
        return "asleep" if self.asleep else "awake"

    def awake_seconds(self, now=None):
        """How long it has been in the *current* state, not since the pass."""
        now = time.time() if now is None else now
        return max(0.0, now - self.state_since)

    def sleep(self, now=None, reason="scheduled"):
        """
        Run one sleep pass.

        Key constraint: this is a **single non-blocking pass**.  The low-level
        reflex/CPG layer and the senses stay available throughout (PIPE-4);
        a full behavioural response still needs the arousal/startle gate.
        This is a simplified SWS-like consolidation pass, not a stage-accurate
        SWS/REM model (2026-12-28 review).  One sleep period runs several of
        these: at onset, once per 90-minute sleep cycle, and at waking
        (OPEN-18a).

        Phases (OPEN-15):
          1. flush the focus into `recent` - the focus is offline while asleep
          2. replay: salient entries get their clock refreshed
          3. forgetting: everything below the curve's floor is deleted
          4. transfer: what was replayed AND is >= 1 day old goes long term
          5. every registered subsystem consolidates and prunes itself
          6. the long term episode store forgets too (OPEN-14)
          7. bookkeeping
        """
        now = time.time() if now is None else now
        p = self.policy

        # --- phase 0: the rhythm decides what just happened ----------------
        transition = self.transition(now)
        if transition == "fell_asleep":
            self.asleep = True
            self.state_since = now
            self.aroused_until = 0.0
        elif transition == "woke":
            self.asleep = False
            self.state_since = now
            self.aroused_until = 0.0

        report = {
            "reason": reason,
            "started": datetime.fromtimestamp(now).isoformat(timespec="seconds"),
            "since_last_pass_s": round(now - self.last_sleep_ts, 1),
            "state_seconds": round(now - self.state_since, 1),
            "state": "asleep" if self.asleep else "awake",
            "transition": transition,
            "pressure": round(self.pressure, 3),
            "events_processed": self.events_since_sleep,
            "focus_in": len(self.consciousness),
            "recent_in": len(self.recent),
            "promoted": [],
            "dropped_below_threshold": 0,
            "replayed": 0,
            "stores": {},
        }

        # --- phase 1: flush the focus -------------------------------------
        while self.consciousness:
            self.recent.append(self.consciousness.pop(0))

        # --- phase 2: replay refreshes the clock of salient entries --------
        # (this is what buys them time on the curve; it replaces the old
        #  `replay_boost` strength patch, which stored a parameter instead)
        #
        # Arousal lowers the bar (OPEN-23): Tyng 2017 for the effect of
        # arousal on consolidation, Walker 2009 for it happening in sleep.
        # This is the body-state priority term; per-entry emotional arousal
        # is deliberately not stored on a memory (DATA-5).  Replay itself is
        # one simplified pass, not separate SWS and REM phases (2026-12-28).
        floor = float(p["replay_salience"])
        if self.body is not None:
            floor = self.body.replay_floor(floor, now)
        replayed = []
        for entry in self.recent:
            if entry["salience"] >= floor:
                entry["when_last_rehearsed"] = now
                replayed.append(entry)
                report["replayed"] += 1

        # --- phase 3: the curve decides who stays --------------------------
        # load = how crowded `recent` is: a crowded cache makes everything in
        # it effectively older (soft capacity), it does not evict anyone.
        load = len(self.recent) / float(max(1, int(p["recent_capacity"])))
        survivors = []
        for entry in self.recent:
            elapsed = max(0.0, now - entry["when_last_rehearsed"])
            if P.accessibility(elapsed, load) < float(p["forget_threshold"]):
                report["dropped_below_threshold"] += 1
                continue
            survivors.append(entry)
        self.recent = survivors

        # --- phase 4: selective transfer to long term ----------------------
        # Criterion (OPEN-15): sleep replayed it AND it is at least a day old.
        # `promote_threshold` is gone - it was a strength number, and the
        # decision is now "did sleep actually spend a replay on it".
        replayed_ids = {id(e) for e in replayed}
        still = []
        for entry in self.recent:
            age = now - entry.get("when_first", now)
            if id(entry) in replayed_ids and age >= float(p["promote_min_age"]):
                if self._promote(entry, now):
                    report["promoted"].append(entry["kind"])
                    continue        # transferred: it lives long term now
            still.append(entry)
        self.recent = still

        report["recent_out"] = len(self.recent)

        # --- phase 5: every registered subsystem consolidates and prunes ---
        for name, hooks in self.stores.items():
            store_report = {}
            try:
                if hooks["consolidate"]:
                    store_report["consolidated"] = hooks["consolidate"]()
                if hooks["forget"]:
                    store_report["forgotten"] = hooks["forget"]()
            except Exception as exc:      # one broken store must not ruin the pass
                store_report["error"] = f"{type(exc).__name__}: {exc}"
            report["stores"][name] = store_report

        # --- phase 6: long term forgets by the same curve (OPEN-14) --------
        report["episodes_forgotten"] = self.episodes.forget_pass(now=now)
        report["episodes"] = self.episodes.count()
        # One write for the whole pass: everything promote() and forget_pass()
        # did is on disk now, instead of once per transferred entry.
        self.episodes.save()

        # --- phase 7: bookkeeping ------------------------------------------
        self.last_sleep_ts = now
        self.events_since_sleep = 0
        self.sleep_reports.append(report)
        self.sleep_reports = self.sleep_reports[-int(p["max_sleep_reports"]):]

        # A pass is rest: capacity back, arousal gone (OPEN-23).  Repeating
        # this on the 90-minute mid-sleep passes is harmless - it is already
        # at rest by then.
        if self.body is not None:
            self.body.rest_fully(now)

        self._save()

        return report

    def _promote(self, entry, now=None):
        """Hand one entry to the long term episode store (OPEN-17)."""
        try:
            return bool(self.episodes.promote(
                entry, now=now, context=entry.get("context")))
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Observability
    # ------------------------------------------------------------------
    def stats(self):
        now = time.time()
        self._advance(now)
        upper, lower = P.thresholds(now)
        return {
            "consciousness": len(self.consciousness),
            "conscious_capacity": self.policy["conscious_capacity"],
            "recent": len(self.recent),
            "recent_capacity": self.policy["recent_capacity"],
            "episodes": self.episodes.count(),
            "events_since_sleep": self.events_since_sleep,
            # Time in the *current* state, not time since the last pass.  The
            # old name read as "how long it has been awake", which is wrong
            # during sleep; it stays for one schema version so an open panel
            # keeps working (2026-10-31).
            "state_duration_s": round(self.awake_seconds(now), 1),
            "awake_seconds": round(self.awake_seconds(now), 1),
            "state": "asleep" if self.asleep else "awake",
            "pressure": round(self.pressure, 3),
            "thresholds": [round(upper, 3), round(lower, 3)],
            "total_recorded": self.total_recorded,
            "total_dropped": self.total_dropped,
            "total_dropped_asleep": self.total_dropped_asleep,
            "startle_count": self.startle_count,
            "operator_wakes": self.operator_wakes,
            "sleep_count": len(self.sleep_reports),
            "registered_stores": sorted(self.stores),
            "last_sleep": self.sleep_reports[-1]["started"] if self.sleep_reports else None,
            "prediction": {
                "horizons": list(P.PREDICTION_HORIZONS_S),
                "errors": {
                    str(horizon): round(value, 4)
                    for horizon, value in self.last_prediction.items()
                },
                "confidence": round(self.last_confidence, 4),
                "novelty": round(self.last_novelty, 4),
            },
            "world_model": {
                kind: model.stats()
                for kind, model in self.world_models.items()
            },
        }

    def last_report(self):
        return self.sleep_reports[-1] if self.sleep_reports else None

    # ------------------------------------------------------------------
    # Persistence - only the pipeline's own ledger lives here; subsystem data
    # is written by the subsystems themselves.
    # ------------------------------------------------------------------
    def save(self):
        """
        Write the ledger now, without waiting for a sleep pass.

        `_save` used to be reachable only from `sleep()`, which runs at the
        onset of sleep, once per 90-minute cycle, and at the end - so a
        process killed in the afternoon lost everything since the previous
        sleep, silently, because the loop that restarts it (run_host.bat)
        says nothing about it.  Ten minutes is what the main loop asks for;
        this method is the door (2026-10-29).
        """
        self._save()

    def _state_path(self):
        return os.path.join(self.data_dir, "pipeline_state.json")

    def _load(self):
        path = self._state_path()
        state = statefile.load(path)
        if not isinstance(state, dict):
            return
        try:
            self.last_sleep_ts = state.get("last_sleep_ts", self.last_sleep_ts)
            self.total_recorded = state.get("total_recorded", 0)
            self.total_dropped = state.get("total_dropped", 0)
            self.total_dropped_asleep = state.get("total_dropped_asleep", 0)
            self.startle_count = state.get("startle_count", 0)
            self.operator_wakes = state.get("operator_wakes", 0)
            self.events_since_sleep = state.get("events_since_sleep", 0)
            self.sleep_reports = state.get("sleep_reports", [])
            self.consciousness = state.get("consciousness", [])
            self.recent = state.get("recent", [])
            self.segments = state.get("segments", {})
            self.segment_seq = state.get("segment_seq", 0)
            # Retrieval context survives a restart; a cue after a reboot
            # should still know what the room was like a moment ago.
            self.context = state.get("context", {}) or {}
            self.context_ts = state.get("context_ts", {}) or {}
            self.predictors = state.get("predictors", {}) or {}
            self.prediction_errors = state.get("prediction_errors", {}) or {}
            self.world_models = {}
            for kind, model_state in (state.get("world_models", {}) or {}).items():
                try:
                    from core.world_model import OnlineWorldModel
                    model = OnlineWorldModel(int(model_state["dim"]))
                    if model.load_state(model_state):
                        self.world_models[str(kind)] = model
                except Exception:
                    continue
            # OPEN-12: the rhythm itself survives a restart - a sleeping bot
            # that is switched off is still asleep when it comes back.
            self.asleep = state.get("asleep", self.asleep)
            self.pressure = float(state.get("pressure", self.pressure))
            self.pressure_ts = state.get("pressure_ts", self.pressure_ts)
            self.aroused_until = state.get("aroused_until", 0.0)
            self.state_since = state.get("state_since", self.last_sleep_ts)

            # Older ledgers called the layer below the focus `short_term`.
            legacy = state.get("short_term")
            if legacy:
                self.recent = self.recent + [e for e in legacy
                                             if isinstance(e, dict)]

            # Entries written before OPEN-15 did not carry the two clocks,
            # and entries written before DATA-7 carry a payload field per
            # vocabulary dimension - the name is as forbidden as the word
            # would have been (DATA-7 reading A).  Both are dropped on the
            # way in, so the next save is clean and an old observation stops
            # carrying something no clause allows.
            for entry in self.recent + self.consciousness:
                ts = entry.setdefault("when_last_rehearsed",
                                      entry.get("ts", time.time()))
                entry.setdefault("when_first", ts)
                entry.setdefault("hits", 1)
                payload = entry.get("payload")
                if isinstance(payload, dict):
                    for name in LEGACY_PAYLOAD_FIELDS:
                        payload.pop(name, None)

            # Time passed while the bot was "unconscious": everything decays
            # on the curve (no more multiplying `strength` by a constant).
            load = len(self.recent) / float(max(1, int(self.policy["recent_capacity"])))
            floor = float(self.policy["forget_threshold"])
            now = time.time()
            self.recent = [
                e for e in self.recent
                if P.accessibility(max(0.0, now - e["when_last_rehearsed"]),
                                   load) >= floor
            ]
            self.consciousness = [
                e for e in self.consciousness
                if P.accessibility(max(0.0, now - e["when_last_rehearsed"]),
                                   load) >= floor
            ]

            # Catch the rhythm up after the downtime: pressure kept moving
            # while the machine was off.  H- is always below H+, so the two
            # conditions can never both hold - this settles in one flip.
            for _ in range(4):
                self._advance(now)
                upper, lower = P.thresholds(now)
                if self.asleep and self.pressure <= lower:
                    self.asleep = False
                    self.state_since = now
                    continue
                if (not self.asleep and now >= self.aroused_until
                        and self.pressure >= upper):
                    self.asleep = True
                    self.state_since = now
                    continue
                break
        except Exception as exc:            # a half-migrated state is still not fatal
            sys.stderr.write("[memory] state ignored: %r\n" % (exc,))

    def _save(self):
        path = self._state_path()
        state = {
            "last_sleep_ts": self.last_sleep_ts,
            "state_since": self.state_since,
            "asleep": self.asleep,
            "pressure": self.pressure,
            "pressure_ts": self.pressure_ts,
            "aroused_until": self.aroused_until,
            "total_recorded": self.total_recorded,
            "total_dropped": self.total_dropped,
            "total_dropped_asleep": self.total_dropped_asleep,
            "startle_count": self.startle_count,
            "operator_wakes": self.operator_wakes,
            "events_since_sleep": self.events_since_sleep,
            "consciousness": self.consciousness,
            "recent": self.recent,
            "segments": self.segments,
            "segment_seq": self.segment_seq,
            "context": self.context,
            "context_ts": self.context_ts,
            "predictors": self.predictors,
            "prediction_errors": self.prediction_errors,
            "world_models": {
                kind: model.state()
                for kind, model in self.world_models.items()
            },
            "sleep_reports": self.sleep_reports,
            "last_updated": datetime.now().isoformat(),
        }
        statefile.save(path, state)
