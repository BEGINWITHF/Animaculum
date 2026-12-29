"""
A small imitation loop: hear a unit, try to say it, hear the attempt back,
correct the motor offset, and try again.

This is the missing half of the word learner.  `Words.observe` already
builds a perceptual target from what the world said; `Voice.imitate` turns
that target into a motor command; `Words._self_heard` compares the room's
return with the target and moves `Words.motor`.  This class only decides
*when* to practise and *which* unit, so the mechanism stays testable without
a running host.

It is not a text-to-speech shim and it does not use a phoneme alphabet: the
target is a formant pair, the attempt is a CV syllable, and the error is a
relative formant distance.
"""


class ImitationLoop:
    """Schedule a few attempts per heard unit; stop when it is close enough."""

    def __init__(self, max_attempts=3, gap_s=3.0, tolerance=0.12):
        self.max_attempts = max(1, int(max_attempts))
        self.gap_s = float(gap_s)
        self.tolerance = float(tolerance)
        self.attempts = {}          # unit -> attempts started
        self.last = {}              # unit -> wall clock of last attempt
        self.done = set()           # units that came within tolerance
        self.started = 0
        self.succeeded = 0
        self.last_error = None
        self._seen_at = None

    def _absorb(self, words):
        """Read the result of the last self-hearing, if it was an attempt."""
        result = getattr(words, "last_imitation", None)
        if not isinstance(result, dict):
            return
        at = result.get("at")
        if at == self._seen_at:
            return
        self._seen_at = at
        self.last_error = result.get("error")
        if self.last_error is not None and self.last_error <= self.tolerance:
            self.succeeded += 1
            self.done.add(result.get("unit"))

    def consider(self, words, voice, heard_units, now, body=None):
        """
        Return commands for one attempt, or [].

        `heard_units` are the learned units in the buffer that just arrived;
        the caller has already excluded the bot's own voice.  Only one
        attempt is in flight at a time; the target window is the lock.
        """
        self._absorb(words)
        if words is None or voice is None:
            return []
        if words.imitation_target(now) is not None:
            return []
        for unit in dict.fromkeys(int(item) for item in (heard_units or [])):
            if unit in self.done:
                continue
            if self.attempts.get(unit, 0) >= self.max_attempts:
                continue
            if now - self.last.get(unit, -1e9) < self.gap_s:
                continue
            calls = voice.imitate(words, unit, now, body)
            if not calls:
                continue
            self.attempts[unit] = self.attempts.get(unit, 0) + 1
            self.last[unit] = now
            self.started += 1
            return calls
        return []

    def stats(self):
        return {
            "started": self.started,
            "succeeded": self.succeeded,
            "attempts": {str(unit): count
                         for unit, count in self.attempts.items()},
            "done": sorted(int(unit) for unit in self.done),
            "last_error": self.last_error,
        }
