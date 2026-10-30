"""
The first output: a voice made of pitch and duration, not words.

WHY THIS IS THE SHAPE IT IS
---------------------------
The author asked how a person's speech command leaves the body, so that the
same path could be built here.  The answer, from the speech-motor literature,
is that it is not a lookup of a word: it is a hierarchy with a loop.

    concept  ->  formulation  ->  articulation  ->  sound
                      ^                              |
                      +---- auditory feedback -------+

* DIVA (Rowe & Guenther 2026, Clin Linguist Phon) names three control
  processes: "feedforward control, auditory feedback control, and
  somatosensory feedback control."
* Active inference (Bradshaw, Press & Davis 2026, Psychon Bull Rev) puts it
  as "a common process of minimization of sensory prediction errors", and
  says compensation and adaptation to perturbed auditory feedback fall out
  of that loop.

The bot has the last two boxes only.  It has no concept layer (IO-6: no
stored language, no names) and no formulation layer (no phonology, no
lexicon).  What it *does* have is a body state - fatigue, boredom, arousal,
prediction error - and an articulator, which here is a sine wave.

So this file implements the articulatory end of that hierarchy and nothing
above it.  What comes out is **prosody, not speech**: pitch height, pitch
direction, duration, rhythm.  That is deliberately the infant's first
channel - before words, a baby communicates distress and contentment by
prosody alone - and it is honest: a category index cannot be pronounced.

WHY IT IS NOT A VOICE PACK
--------------------------
Nothing here is a recording of a person.  Every sound is generated from the
body state, so the mapping can be read, tested and argued with:

    arousal high      -> higher pitch, sharper onset, shorter notes
    fatigue high      -> lower pitch, longer notes, falling contour
    boredom high      -> low, sparse, repeated
    calm              -> nothing at all

WHAT IS STILL MISSING
---------------------
The feedback half.  A person hears their own voice and corrects within about
a hundred milliseconds; that is what makes the loop a loop rather than a
loudspeaker.  The phone could do it - its microphone is already open - but
that is the next clause, not this one, and pretending to have it would be
the kind of claim this repository is written against.
"""

import math

from core import parameters as P

# Note = (frequency_hz, duration_ms).  Frequency 0 is silence.
SILENCE = (0, 90)


def _notes(base_hz, count, note_ms, gap_ms, rise_hz=0.0):
    """
    A short contour: `count` notes starting at `base_hz`, stepping by
    `rise_hz` (negative falls), with a small silence between them.
    """
    out = []
    for i in range(count):
        hz = max(60, int(base_hz + rise_hz * i))
        out.append((hz, int(note_ms)))
        if i < count - 1:
            out.append(SILENCE[:1] + (int(gap_ms),))
    return out


# The three things it has to say, and how they sound.  All numbers are
# # ASSUMPTION: there is no literature for a robot's prosody, and inventing a
# citation for one would be worse than labelling the guess.
CALLS = {
    # A gasp: high, sharp, three quick notes that climb - arousal is high and
    # something is wrong.
    "startle": {
        "notes": [(700, 90), (0, 45), (780, 90), (0, 45), (860, 110)],
        "why": "something moved faster than expected",
    },
    # A sigh: low, long, falling - tired, and it wants to stop.
    "tired": {
        "notes": [(240, 320), (0, 60), (200, 380), (0, 40), (170, 520)],
        "why": "spent",
    },
    # A hum: low, short, repeated - nothing has happened for a while.
    "bored": {
        "notes": [(190, 140), (0, 120), (190, 140), (0, 380), (170, 160)],
        "why": "nothing worth looking at",
    },
}


class Voice:
    """
    Decides when the bot speaks, and what it says.

    `consider()` is called from the main loop on every cycle.  It returns a
    command only when one of the three conditions is met and enough time has
    passed since the last call - the same habituation principle that governs
    what it looks at (Rankin 2009), applied to what it emits.  A creature
    that repeats the same call every second is not communicating; it is a
    smoke alarm.
    """

    def __init__(self):
        self.last_spoken = {}          # kind -> timestamp
        self.last_startles = None
        self.spoken_count = 0
        self.last_call = None
        self.last_call_at = None
        # The last few things it said, with the body state that made it say
        # them.  Kept so the panel can show the voice without a phone in the
        # room - the queue is for the device, this is for the person.
        self.log = []

    def _quiet_long_enough(self, kind, now):
        # # ASSUMPTION: five seconds between different calls, five minutes
        # before the same call can repeat.  A name is a call: saying "that
        # one" every five seconds while the same object sits there is the
        # smoke alarm again.
        gap = P.VOICE_REPEAT_S if (
            kind in ("tired", "bored") or kind.startswith("name")) \
            else P.VOICE_GAP_S
        return now - self.last_spoken.get(kind, -1e9) >= gap

    def consider(self, pipeline, body, now):
        """
        The one decision this file makes: speak, or stay quiet.

        Returns a command dict, or None.
        """
        if body is None or pipeline is None:
            return None

        startles = pipeline.startle_count
        if self.last_startles is None:
            self.last_startles = startles
        fresh_startle = startles > self.last_startles
        self.last_startles = startles

        if fresh_startle and self._quiet_long_enough("startle", now):
            return self._record("startle", now, body, pipeline)

        # A sleeping creature does not chat.  It can still cry out - that is
        # what the startle branch above is - but fatigue and boredom are
        # waking states and must not produce a voice from a sleeping bot.
        if pipeline.asleep:
            return None

        if body.fatigue(now) >= P.VOICE_FATIGUE_AT and \
                self._quiet_long_enough("tired", now):
            return self._record("tired", now, body, pipeline)

        if body.boredom(now) >= P.VOICE_BOREDOM_AT and \
                self._quiet_long_enough("bored", now):
            return self._record("bored", now, body, pipeline)

        return None

    def name(self, words, scene, now, body=None, minimum_lift=2.0):
        """
        Say the sound that keeps arriving with what is in front of it.

        Not naming in the human sense: it emits the learned template, not a
        word of ours.  That is the point - IO-6 constrains what it stores,
        not what it emits, so the mouth is free; what it has to say is only
        what it has heard and can reproduce.

        Same repeat rule as the calls: a creature that repeats one sound
        every second is a smoke alarm.
        """
        if words is None or not scene:
            return None
        best = words.guess(scene, top=1)
        if not best:
            return None
        lift, unit, _count = best[0]
        if lift < minimum_lift:
            return None
        # One word per unit, five minutes apart - but different words may be
        # said close together.  Naming three objects in a row is a
        # conversation; repeating one name is a stuck record.
        slot = "name:%d" % unit
        if not self._quiet_long_enough(slot, now):
            return None

        partials = words.render(unit)
        if not partials:
            return None

        self.last_spoken[slot] = now
        self.last_call = "name"
        self.last_call_at = now
        self.spoken_count += 1
        self.log.append({
            "t": round(now, 1), "call": "name",
            "why": "the sound that keeps arriving with this",
            "notes": partials, "unit": unit, "lift": lift,
            "fatigue": round(body.fatigue(now), 3) if body else 0.0,
            "boredom": round(body.boredom(now), 3) if body else 0.0,
            "arousal": round(body.arousal(now), 3) if body else 0.0,
            "asleep": False,
        })
        del self.log[:-20]
        return {"cmd": "say", "call": "name",
                "why": "the sound that keeps arriving with this",
                "f1": partials["f1"], "f2": partials["f2"], "ms": 250}
    
    def _record(self, kind, now, body, pipeline):
        """Say it, and keep the receipt: what was said, and from what state."""
        command = self._say(kind, now)
        self.log.append({
            "t": round(now, 1),
            "call": kind,
            "why": command["why"],
            "notes": command["notes"],
            "fatigue": round(body.fatigue(now), 3),
            "boredom": round(body.boredom(now), 3),
            "arousal": round(body.arousal(now), 3),
            "asleep": bool(pipeline.asleep),
        })
        del self.log[:-20]
        return command

    def _say(self, kind, now):
        self.last_spoken[kind] = now
        self.spoken_count += 1
        self.last_call = kind
        self.last_call_at = now
        call = CALLS[kind]
        return {
            "cmd": "tone",
            "call": kind,
            "why": call["why"],
            "notes": [list(note) for note in call["notes"]],
        }
