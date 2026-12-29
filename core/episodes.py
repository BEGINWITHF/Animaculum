"""
Long term episodic store - the layer the memory pipeline transfers into.

Clause OPEN-17 (author's answer 2026-09-29: "new long term consciousness
store"): promotion no longer asks each subsystem for a `promote` hook.  The
pipeline owns this store directly, and what it keeps is deliberately small:

    {when_first, when_last_rehearsed, where, what, kind, summary}

Five of the fields are the event as it happened, and each has to pass DATA-5 -
it must also be a thing a human brain has (a time it first happened, a time it
was last recalled, a place, the content, and which sense it came through).
`summary` (2026-10-31) is the gist: the event model the pipeline was already
integrating while the event ran.  It is a sixth field rather than a replacement
for `what` because a person keeps two traces, not one - verbatim and gist,
encoded and stored independently (Reyna 2016; Brainerd & Reyna 2005).
Deliberately NOT stored here: `times_seen`, `memory_strength`, `salience` -
those are engineering parameters, not parts of an episode (DATA-4 / DATA-5).

Two notes on the time fields, because a review on 2026-11-01 asked whether they
are transport metadata.  `when_first` is the episode's place in time - a person
does have a sense of when something happened (Friedman 1993: reconstructed, not
read off a stamp); the float is this store's encoding of it.  `when_last_rehearsed`
is the rehearsal clock the forgetting curve reads, and "when I last recalled
this" is a human fact too, but it is a clock rather than content.  Transport
timestamps (device claim, host correction, receipt) are not stored here at all.
`kind` is the sense the episode came through (`seeing` / `hearing`), not a
semantic category; that is the modality dimension source monitoring gives a
person (Johnson, Hashtroudi & Lindsay 1993).

Clause OPEN-14: long term entries are forgotten by the same curve as
everything else, and only during sleep.  There is no "kept forever" layer.
"""

import json
import math
import os
import time

from core import categories
from core import statefile
from core.parameters import (
    CONTEXT_WEIGHT,
    FORGET_THRESHOLD,
    INTERFERENCE_COMPETITORS,
    INTERFERENCE_GAIN,
    INTERFERENCE_MAX,
    INTERFERENCE_RECOVERY_TAU_S,
    LONG_TERM_BUDGET,
    MULTISENSORY_BINDING_WINDOW_S,
    RETRIEVAL_CANDIDATES,
    accessibility,
)


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _content_vector(payload):
    """
    Pool one episode payload into a single descriptor.

    The episode's `what` is the same shape the pipeline writes: a dict with
    one `what` list, whose entries are either numbers or equal-length runs
    of numbers (regions/streams).  A cue is matched against this pooled
    vector, not against the exact bytes of the payload: a person recognises
    a similar situation, not an identical serialisation.
    """
    if not isinstance(payload, dict):
        return []
    value = payload.get("what")
    if not isinstance(value, (list, tuple)) or not value:
        return []
    if all(_is_number(v) for v in value):
        return [float(v) for v in value]
    if (all(isinstance(v, (list, tuple)) and v
            and all(_is_number(x) for x in v) for v in value)
            and len({len(v) for v in value}) == 1):
        rows = [[float(x) for x in v] for v in value]
        return [sum(column) / float(len(rows)) for column in zip(*rows)]
    return []


def _episode_key(kind, what):
    """Identity of an episode: same sense + same content = same episode."""
    if isinstance(what, str):
        body = what.strip().lower()
    else:
        body = json.dumps(what, sort_keys=True, default=str, ensure_ascii=False)
    return f"{kind}|{body}"


class LongTermEpisodes:
    """
    Holds episodes.  Storage and forgetting happen during sleep (OPEN-14);
    retrieval and its rehearsal happen during wake (OPEN-26).  The read side
    never creates an episode - it only brings existing ones back.
    """

    def __init__(self, data_dir="data/memory", budget=LONG_TERM_BUDGET):
        self.data_dir = data_dir
        self.budget = int(budget)
        self.episodes = []          # [{when_first, when_last_rehearsed, where, what, kind}]
        self._index = {}            # key -> position, rebuilt on load
        # Retrieval is a process, not a field: the context each episode was
        # encoded in and its pooled content vector live in this index, not
        # inside the episode dict (DATA-5).  Both are rebuilt on load.
        self._contexts = {}         # key -> flat context vector or None
        self._vectors = {}          # key -> pooled content vector
        # Retrieval-induced suppression: key -> (amount, at).  It is a
        # temporary retrieval state, not a memory field and not a second
        # forgetting curve; it recovers on its own (OPEN-27) and is not
        # written to disk.
        self._suppression = {}
        # Promotion happens one entry at a time inside sleep(), and rewriting
        # the whole file per entry was O(n^2) in the store's size: a pass that
        # transferred 300 entries wrote 22 MB and took 3.1 s under the same
        # lock the senses need (measured 2026-10-31).  Mark it dirty here and
        # let the sleep pass write once.
        self._dirty = False
        os.makedirs(data_dir, exist_ok=True)
        self._load()

    # ------------------------------------------------------------------
    # Write side - called by the pipeline during sleep
    # ------------------------------------------------------------------
    def promote(self, entry, now=None, context=None):
        """
        Move one short term entry into long term.

        Re-meeting something does NOT create a second episode: the existing
        one is refreshed instead (its `when_last_rehearsed` moves forward,
        which is what buys it more time on the forgetting curve).  Returns
        True when an episode now holds this content, False if it was refused.

        `context` is the slow perceptual situation the event was encoded in.
        It is kept in the separate retrieval index, not added to the episode
        fields (DATA-5); old episodes simply have no context and can still be
        found by content.
        """
        now = time.time() if now is None else now
        if not isinstance(entry, dict):
            return False

        kind = entry.get("kind")
        what = entry.get("payload")
        if kind is None or what is None:
            return False

        key = _episode_key(kind, what)
        pos = self._index.get(key)
        if pos is not None:
            # Re-seeing it is a rehearsal: same episode, later clock.
            self.episodes[pos]["when_last_rehearsed"] = now
            if context and not self._contexts.get(key):
                self._contexts[key] = [float(v) for v in context]
            self._dirty = True
            return True

        payload_where = None
        if isinstance(what, dict):
            payload_where = what.get("where")

        # A durable cross-modal link: if an episode of the other sense began
        # within the binding window, the two become each other's `bound`
        # partners.  This is an association, not a merged `what`; a person
        # can recall a sight and a sound as one occasion without the two
        # traces becoming one field (OPEN-37).
        start = float(entry.get("when_first", now))
        bound = []
        for other in self.episodes:
            if other.get("kind") == kind:
                continue
            other_start = other.get("when_first")
            if not isinstance(other_start, (int, float)):
                continue
            if abs(float(other_start) - start) > MULTISENSORY_BINDING_WINDOW_S:
                continue
            other_key = _episode_key(other.get("kind"), other.get("what"))
            if other_key == key or other_key in bound:
                continue
            bound.append(other_key)
            links = other.setdefault("bound", [])
            if key not in links:
                links.append(key)
            if len(bound) >= 3:
                break

        self._index[key] = len(self.episodes)
        self.episodes.append({
            "when_first": entry.get("when_first", now),
            "when_last_rehearsed": now,
            "where": payload_where,
            "what": what,
            "kind": kind,
            # A list of content-free episode keys in the other modality.
            # It is an association, not an engineering score; old episodes
            # load with an empty list.
            "bound": bound,
            # The gist, when the pipeline had one.  Old entries load with
            # None rather than a fabricated summary (2026-10-31).
            "summary": entry.get("summary"),
        })
        self._vectors[key] = _content_vector(what)
        if context:
            self._contexts[key] = [float(v) for v in context]
        self._dirty = True
        return True

    def forget_pass(self, now=None):
        """
        Forget what the curve has taken away, then respect the budget.

        Only called from sleep() - clause OPEN-14.  Returns how many were
        deleted, because a store that reports 0 forever is not forgetting.
        """
        now = time.time() if now is None else now
        # One crowded layer makes everything in it effectively older (soft
        # capacity, OPEN-15 D) instead of evicting the weakest entry.
        load = len(self.episodes) / float(max(1, self.budget))

        kept = []
        for ep in self.episodes:
            elapsed = max(0.0, now - ep.get("when_last_rehearsed", now))
            if accessibility(elapsed, load) < FORGET_THRESHOLD:
                continue
            kept.append(ep)

        deleted = len(self.episodes) - len(kept)

        # Budget is a hard engineering ceiling, not a memory rule: if the
        # curve alone did not get us under it, drop the least recently
        # rehearsed (oldest `when_last_rehearsed` first).
        if len(kept) > self.budget:
            kept.sort(key=lambda e: e.get("when_last_rehearsed", 0))
            deleted += len(kept) - self.budget
            kept = kept[-self.budget:]      # keep the most recently rehearsed
            kept.sort(key=lambda e: e.get("when_first", 0))

        self.episodes = kept
        self._reindex()
        if deleted:
            self._dirty = True
        return deleted

    # ------------------------------------------------------------------
    # Read side - reports and tests
    # ------------------------------------------------------------------
    def count(self):
        return len(self.episodes)

    def find(self, kind, what):
        """The episode holding this content, or None."""
        pos = self._index.get(_episode_key(kind, what))
        return self.episodes[pos] if pos is not None else None

    def rehearse(self, episode, now=None):
        """
        A successful retrieval is itself a rehearsal.

        Roediger & Karpicke (2006) is the evidence that retrieval does more
        than read: it changes what survives later.  This only moves the
        existing `when_last_rehearsed` clock; it does not add a strength
        field (DATA-5).
        """
        now = time.time() if now is None else now
        if not isinstance(episode, dict):
            return False
        episode["when_last_rehearsed"] = now
        self._dirty = True
        return True

    def suppression_of(self, key, now=None):
        """
        How hard this episode is to reach right now, 0..1.

        Retrieval-induced forgetting decays; it is not stored on the episode
        and it is not the forgetting curve (OPEN-27).  A missing entry is
        zero suppression, so an old store needs no migration.
        """
        now = time.time() if now is None else now
        entry = self._suppression.get(key)
        if not entry:
            return 0.0
        amount, at = entry
        if amount <= 0.0:
            return 0.0
        decayed = float(amount) * math.exp(
            -max(0.0, now - float(at)) / INTERFERENCE_RECOVERY_TAU_S)
        return max(0.0, min(INTERFERENCE_MAX, decayed))

    def suppress_competitors(self, hits, now=None,
                             competitors=INTERFERENCE_COMPETITORS):
        """
        The winner of a retrieval makes its close rivals temporarily harder.

        `hits` is the list returned by `retrieve()`, best first.  The first
        hit is the winner and is not suppressed; the next few lose a little
        accessibility, capped and recovering with INTERFERENCE_RECOVERY_TAU_S.
        Anderson, Bjork & Bjork (1994) and Storm & Levy (2012) are the
        evidence that this is inhibition rather than a second decay.
        """
        now = time.time() if now is None else now
        for hit in list(hits)[1:1 + max(0, int(competitors))]:
            key = hit.get("key")
            if not key:
                continue
            amount = self.suppression_of(key, now)
            amount = min(INTERFERENCE_MAX, amount + INTERFERENCE_GAIN)
            self._suppression[key] = (amount, now)
        return True

    def retrieve(self, kind, payload, context=None, k=RETRIEVAL_CANDIDATES,
                 now=None, threshold=None):
        """
        Bring back the episodes a cue makes available.

        A cue is (content, context).  Content is the pooled descriptor of the
        current observation; context is the slow perceptual situation around
        it.  The score is content similarity, weighted by how well the
        retrieval context matches the context the episode was encoded in,
        multiplied by the episode's current availability - an available
        memory that cannot be reached now is not retrieved (Tulving &
        Pearlstone 1966).

        Returns a list of dicts, best first:
            {"episode", "key", "score", "content", "context", "availability",
             "suppression", "bound"}
        `bound` is the other-modality episodes that started in the same
        binding window; it is computed at retrieval time, not stored on the
        episode.  It never writes to the episode; the caller may `rehearse()`.
        """
        now = time.time() if now is None else now
        cue = _content_vector(payload)
        if not cue:
            return []
        cue_context = [float(v) for v in context] if context else None

        hits = []
        for key, pos in self._index.items():
            episode = self.episodes[pos]
            if episode.get("kind") != kind:
                continue
            content = self._vectors.get(key) or []
            if len(content) != len(cue):
                continue
            content_sim = categories.similarity(cue, content)

            stored_context = self._contexts.get(key)
            if cue_context and stored_context \
                    and len(cue_context) == len(stored_context):
                context_sim = categories.similarity(cue_context, stored_context)
            else:
                # No context on one side is not evidence against the match;
                # old episodes predate this index and must stay reachable.
                context_sim = 1.0
            context_factor = (
                (1.0 - CONTEXT_WEIGHT) + CONTEXT_WEIGHT * context_sim)

            availability = self.accessibility_of(episode, now)
            reach = 1.0 - self.suppression_of(key, now)
            score = max(0.0, min(1.0,
                                 content_sim * context_factor * availability * reach))
            if threshold is not None and score < threshold:
                continue
            hits.append({
                "episode": episode,
                "key": key,
                "score": round(score, 4),
                "content": round(content_sim, 4),
                "context": round(context_sim, 4),
                "availability": round(availability, 4),
                "suppression": round(1.0 - reach, 4),
            })

        hits.sort(key=lambda hit: hit["score"], reverse=True)
        hits = hits[:max(1, int(k))]

        # Cross-modal binding at retrieval, not in the episode fields.  A
        # sight and a sound whose events began within the binding window are
        # treated as one occasion for recall: retrieving either brings the
        # other along.  The episode schema is untouched (OPEN-32/OPEN-35).
        for hit in hits:
            episode = hit["episode"]
            bound = [self.episodes[self._index[linked]]
                     for linked in (episode.get("bound") or [])
                     if linked in self._index]
            if not bound:
                # Old episodes predate the persisted link; fall back to the
                # event start times for this read, without writing anything.
                other_kind = ("hearing" if episode.get("kind") == "seeing"
                              else "seeing")
                start = episode.get("when_first")
                if isinstance(start, (int, float)):
                    for other in self.episodes:
                        if other.get("kind") != other_kind:
                            continue
                        other_start = other.get("when_first")
                        if not isinstance(other_start, (int, float)):
                            continue
                        if abs(float(other_start) - float(start)) <= \
                                MULTISENSORY_BINDING_WINDOW_S:
                            bound.append(other)
                            if len(bound) >= 3:
                                break
            hit["bound"] = bound

        return hits

    def accessibility_of(self, ep, now=None):
        """Current availability of one episode (nothing is stored, DATA-4)."""
        now = time.time() if now is None else now
        load = len(self.episodes) / float(max(1, self.budget))
        return accessibility(max(0.0, now - ep.get("when_last_rehearsed", now)),
                             load)

    def stats(self):
        return {
            "episodes": len(self.episodes),
            "budget": self.budget,
            "kinds": sorted({e.get("kind") for e in self.episodes
                             if e.get("kind")}),
        }

    # ------------------------------------------------------------------
    # Persistence - the pipeline's own ledger, written here
    # ------------------------------------------------------------------
    def _state_path(self):
        return os.path.join(self.data_dir, "episodes.json")

    def _reindex(self):
        self._index = {_episode_key(e.get("kind"), e.get("what")): i
                       for i, e in enumerate(self.episodes)}
        self._vectors = {
            _episode_key(e.get("kind"), e.get("what")):
                _content_vector(e.get("what"))
            for e in self.episodes
        }
        # A context without an episode is an orphan; drop it here rather than
        # letting a deleted episode keep a key alive.
        self._contexts = {key: value for key, value in self._contexts.items()
                          if key in self._index}
        self._suppression = {key: value for key, value in self._suppression.items()
                             if key in self._index}
        # Drop links to episodes that no longer exist, and a self-link if an
        # old file has one.
        for key, pos in self._index.items():
            episode = self.episodes[pos]
            episode["bound"] = [
                linked for linked in (episode.get("bound") or [])
                if linked in self._index and linked != key
            ]

    def _load(self):
        data = statefile.load(self._state_path())
        loaded = data.get("episodes", []) if isinstance(data, dict) else []
        self.episodes = [e for e in loaded if isinstance(e, dict)]
        for episode in self.episodes:
            episode.setdefault("summary", None)     # written before 2026-10-31
            episode.setdefault("bound", [])         # written before 2026-11-01
        contexts = data.get("contexts", {}) if isinstance(data, dict) else {}
        self._contexts = {
            str(key): [float(v) for v in value]
            for key, value in contexts.items()
            if isinstance(value, (list, tuple)) and value
        }
        self._reindex()

    def save(self):
        """Write the store once, if anything has changed since the last write."""
        if self._dirty:
            self._save()
            self._dirty = False

    def _save(self):
        path = self._state_path()
        # `contexts` is a retrieval index, not a memory field: it sits beside
        # the episodes so a cue can find them after a restart, but no episode
        # dict carries it (DATA-5).
        contexts = {key: value for key, value in self._contexts.items()
                    if key in self._index and value}
        statefile.save(path, {"episodes": self.episodes,
                              "contexts": contexts})
