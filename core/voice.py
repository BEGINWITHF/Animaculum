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
stored language, no names) and no formulation layer in the linguistic sense
(no lexicon of ours, no syntax).  What it *does* have is a body state -
fatigue, boredom, arousal, prediction error - an articulator, and, since the
word learner began, a small inventory of vowel units it built itself.

So this file implements the articulatory end and one step above it.  It
starts with **prosody**: pitch height, direction, duration, rhythm.  That is
the infant's first channel - before words, a baby communicates distress and
contentment by prosody alone.  On top of it, `name()` now makes the first
canonical phrases: two syllables taken from the units that keep arriving
with a scene, reduplicated or variegated, with a short gap between them.

That is babble, not language.  There is still no meaning attached to a
sequence, no syntax, no consonants, and nothing longer than two syllables.

WHY IT IS NOT A VOICE PACK
--------------------------
Nothing here is a recording of a person.  Every sound is generated from the
body state, so the mapping can be read, tested and argued with:

    arousal high      -> higher pitch, sharper onset, shorter notes
    fatigue high      -> lower pitch, longer notes, falling contour
    boredom high      -> low, sparse, repeated
    calm              -> nothing at all

WHAT THE FEEDBACK HALF DOES NOW
-------------------------------
A person hears their own voice and corrects within about a hundred
milliseconds; that is what makes the loop a loop rather than a loudspeaker.
The phone's microphone, and now the panel's, feed the sound back through the
same ear.  `words.expect_self` arms one target per syllable, and each one
that comes back drifts the template toward what actually left the mouth
(CAP-11 stage 3).  Oller & Eilers (1988) is the reason this is not optional:
canonical babbling depends on hearing.

WHAT IS STILL MISSING
---------------------
Meaning, syntax, consonants, and anything longer than the current two
syllables.  A phrase is a shape made of sounds the bot already knows; it is
not a word that refers to anything, and nothing here can be read back as a
sentence.
"""

import math

from core import parameters as P

# Note = (frequency_hz, duration_ms).  Frequency 0 is silence.
SILENCE = (0, 90)


def stop_burst_hz(f2):
    """
    Where a stop release would sit for this vowel: near its own F2, clamped.

    A stop's place of articulation is carried by the burst spectrum, and the
    burst sits near the following vowel's F2 locus (Stevens & Blumstein 1978,
    JASA 64:1358-1368; Dorman, Studdert-Kennedy & Raphael 1977 showed burst
    and transition are functionally equivalent place cues).  The number is
    derived from the learned unit, not chosen from a phoneme table.
    """
    try:
        value = float(f2)
    except (TypeError, ValueError):
        return 1500
    return int(max(500, min(4000, round(value))))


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

    @staticmethod
    def _with_transition(command, previous):
        """Attach a glide from the previous syllable's formants, if any."""
        if previous:
            command["from_f1"] = previous["f1"]
            command["from_f2"] = previous["f2"]
            command["transition_ms"] = int(P.VOICE_TRANSITION_MS)
        return command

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

    def name(self, words, scene, now, body=None, minimum_lift=2.0,
             scene_at=None, prompted=False):
        """
        Say the sound that keeps arriving with what is in front of it, as a
        short canonical phrase rather than one vowel.

        Two syllables, from the units the scene is actually associated with:

            reduplicated  the same unit twice   (lift is clearly highest)
            variegated    the two best units    (the two are close)

        The reduplicated form comes first in development - MacNeilage & Davis
        (2000) trace the internal structure of early word forms to the
        mandibular oscillation frame - and the variegated one needs two
        distinct units, which is de Boer's (2000) contrast condition for a
        vowel inventory.  Neither is a word of ours: the units are templates
        it built from what it heard (IO-6, DATA-7).

        Returns a list of commands (say, gap, say), or [] for silence.  The
        gap is a `tone` command with frequency 0, which both mouths already
        understand, so no protocol changed.

        Same repeat rule as the calls: a creature that repeats one sound
        every second is a smoke alarm.
        """
        if words is None or not scene:
            return []
        # A name is about something present.  The last scene is still in
        # `last_induction` after the room goes dark, and naming it forever is
        # a stuck record, not speech (2026-11-02).
        if scene_at is not None and \
                now - float(scene_at) > P.VOICE_NAME_MAX_AGE_S:
            return []
        ranked = [row for row in words.guess(scene, top=4)
                  if row[0] >= minimum_lift]
        if not ranked:
            return []

        # A form this scene already uses wins: a word has to keep its shape,
        # or it is a new word every time (de Boer 2000, self-organisation).
        bound = None
        phrase_for = getattr(words, "phrase_for", None)
        if phrase_for is not None:
            bound = phrase_for(scene, minimum=1)
        if bound:
            units = [int(unit) for unit in bound]
        else:
            units = self._choose_units(ranked)
        units = units[:max(1, int(P.VOICE_SYLLABLES_MAX))]

        # A phrase is one utterance for the repeat rule, not one per syllable.
        slot = "name:" + "-".join(str(unit) for unit in units)
        if prompted:
            if now - self.last_spoken.get(slot, -1e9) < float(
                    P.VOICE_PROMPTED_REPEAT_S):
                return []
        elif not self._quiet_long_enough(slot, now):
            return []

        rendered = []
        for unit in units:
            partials = words.render(unit)
            if partials:
                rendered.append((unit, partials))
        if not rendered:
            return []

        # Count this use only now that the phrase will actually be said.
        # Counting it earlier made every cycle increment the form, so a
        # scene reached "settled" without ever being named twice (found
        # 2026-11-02: one form showed 64 uses after nine utterances).
        spoken_units = [unit for unit, _partials in rendered]
        bind = getattr(words, "bind_phrase", None)
        if bind is not None:
            bind(scene, spoken_units)
        # M5: remember what was said for a short while; a contingent repeat
        # from the caregiver can then confirm the form (social feedback).
        expect = getattr(words, "expect_understanding", None)
        if expect is not None:
            expect(scene, spoken_units, now)

        self.last_spoken[slot] = now
        self.last_call = "name"
        self.last_call_at = now
        self.spoken_count += 1
        self.log.append({
            "t": round(now, 1), "call": "name",
            "why": "the sound that keeps arriving with this",
            "notes": [partials for _unit, partials in rendered],
            "units": [unit for unit, _partials in rendered],
            # The referent this form is bound to, for the diary: without it
            # there is no way to tell "the scene never recurred" from "the
            # binding is broken" (2026-11-02).
            "scene": scene,
            "lift": ranked[0][0],
            "fatigue": round(body.fatigue(now), 3) if body else 0.0,
            "boredom": round(body.boredom(now), 3) if body else 0.0,
            "arousal": round(body.arousal(now), 3) if body else 0.0,
            "asleep": False,
        })
        del self.log[:-20]

        commands = []
        previous = None
        for index, (unit, partials) in enumerate(rendered):
            if index:
                commands.append({
                    "cmd": "tone", "call": "gap",
                    "why": "between syllables",
                    "notes": [[0, int(P.VOICE_SYLLABLE_GAP_MS)]],
                })
            command = {
                "cmd": "say", "call": "name",
                "why": "the sound that keeps arriving with this",
                "f1": partials["f1"], "f2": partials["f2"],
                "ms": int(P.VOICE_SYLLABLE_MS),
                # A canonical syllable is CV, not V.  The stop's place is
                # carried by its release burst, which sits near the vowel's
                # own F2 locus (Stevens & Blumstein 1978); nothing here is a
                # phoneme label, it is the shape of the learned unit.
                "onset": "stop",
                "burst_hz": stop_burst_hz(partials["f2"]),
                # The referent travels with the sound so the room path can
                # ask "did I hear the scene I meant?" once the phrase comes
                # back (M3a, 2026-11-02).  It is not stored by the device.
                "scene": scene,
                "unit": unit, "syllable": index + 1,
                "of": len(rendered),
            }
            commands.append(self._with_transition(command, previous))
            previous = partials
        # Trailing pause: a later phrase may already be queued behind this
        # one, and without it the two would run together into one string.
        commands.append({
            "cmd": "tone", "call": "gap",
            "why": "after the phrase",
            "notes": [[0, int(P.VOICE_PHRASE_GAP_MS)]],
        })
        return commands
    
    def imitate(self, words, unit, now, body=None):
        """
        Try to say one heard unit, and arm its external target for feedback.

        The command carries the *motor* realisation (`words.render`), while
        `expect_imitation` keeps the perceptual target (`words.target_formants`).
        The next self-hearing compares the two and moves the motor offset.
        """
        if words is None or not (0 <= int(unit) < len(words.templates)):
            return []
        target = words.target_formants(unit)
        partials = words.render(unit)
        if target is None or partials is None:
            return []
        slot = "imitate:%d" % int(unit)
        if now - self.last_spoken.get(slot, -1e9) < P.VOICE_GAP_S:
            return []
        self.last_spoken[slot] = now
        self.last_call = "imitate"
        self.last_call_at = now
        self.spoken_count += 1
        words.expect_imitation(unit, target[0], target[1], now, window=6.0)
        self.log.append({
            "t": round(now, 1), "call": "imitate",
            "why": "trying to say what I heard",
            "unit": int(unit),
            "f1": partials["f1"], "f2": partials["f2"],
            "target_f1": round(float(target[0]), 1),
            "target_f2": round(float(target[1]), 1),
            "fatigue": round(body.fatigue(now), 3) if body else 0.0,
            "boredom": round(body.boredom(now), 3) if body else 0.0,
            "asleep": False,
        })
        del self.log[:-20]
        return [
            {"cmd": "say", "call": "imitate",
             "why": "trying to say what I heard",
             "f1": partials["f1"], "f2": partials["f2"],
             "ms": int(P.VOICE_SYLLABLE_MS),
             "onset": "stop", "burst_hz": stop_burst_hz(partials["f2"]),
             "unit": int(unit)},
            {"cmd": "tone", "call": "gap", "why": "after the attempt",
             "notes": [[0, int(P.VOICE_SYLLABLE_GAP_MS)]]},
        ]

    def speak_pair(self, words, first, second, now, body=None):
        """
        Say two word forms together, with a longer gap at the boundary.

        This is the production half of `OPEN-56`: `Words.compose` gives the
        units and the boundary, and the mouth keeps the boundary audible.
        It does not invent which two scenes to name - the caller decides that.
        Returns a list of commands, or [].
        """
        if words is None or not first or not second:
            return []
        composed = words.compose(first, second)
        if not composed:
            return []
        units = composed["units"]
        boundary = int(composed["boundary"])
        slot = "pair:%s|%s" % (first, second)
        if not self._quiet_long_enough(slot, now):
            return []

        rendered = []
        for unit in units:
            partials = words.render(unit)
            if not partials:
                return []
            rendered.append((unit, partials))
        if not rendered:
            return []

        # M5 for two words: a caregiver repeating the whole pair can confirm
        # both forms once each, not only a single name.
        expect = getattr(words, "expect_pair_understanding", None)
        if expect is not None:
            expect(first, second, units, boundary, now)

        self.last_spoken[slot] = now
        self.last_call = "pair"
        self.last_call_at = now
        self.spoken_count += 1
        self.log.append({
            "t": round(now, 1), "call": "pair",
            "why": "two things named together",
            "notes": [partials for _unit, partials in rendered],
            "units": [unit for unit, _partials in rendered],
            "boundary": boundary,
            "fatigue": round(body.fatigue(now), 3) if body else 0.0,
            "boredom": round(body.boredom(now), 3) if body else 0.0,
            "arousal": round(body.arousal(now), 3) if body else 0.0,
            "asleep": False,
        })
        del self.log[:-20]

        commands = []
        previous = None
        m1b = None
        for index, (unit, partials) in enumerate(rendered):
            if index:
                between_words = index == boundary
                commands.append({
                    "cmd": "tone", "call": "gap",
                    "why": ("between words" if between_words
                            else "between syllables"),
                    "notes": [[0, int(P.VOICE_PHRASE_GAP_MS if between_words
                                      else P.VOICE_SYLLABLE_GAP_MS)]],
                })
                if between_words:
                    # Optional M1b branch: no coarticulation across the
                    # 250 ms silent phrase gap, so the second word's own
                    # profile is not smeared by the first word's formants.
                    # Default off keeps existing behavior unchanged.
                    if m1b is None:
                        from core import multiword
                        m1b = multiword.m1b_enabled()
                    if m1b:
                        previous = None
            command = {
                "cmd": "say", "call": "pair",
                "why": "two things named together",
                "f1": partials["f1"], "f2": partials["f2"],
                "ms": int(P.VOICE_SYLLABLE_MS),
                "onset": "stop", "burst_hz": stop_burst_hz(partials["f2"]),
                "scene": "%s|%s" % (first, second),
                "unit": unit, "syllable": index + 1,
                "of": len(rendered),
            }
            commands.append(self._with_transition(command, previous))
            previous = partials
        commands.append({
            "cmd": "tone", "call": "gap", "why": "after the phrase",
            "notes": [[0, int(P.VOICE_PHRASE_GAP_MS)]],
        })
        return commands

    def speak_triple(self, words, first, second, third, now, body=None):
        """
        Say three word forms together with a longer gap at both boundaries.

        The M4 extension beyond `speak_pair`: `Words.compose_sequence` gives
        the units and two word boundaries; each boundary gets the phrase gap
        and a caregiver repeating the whole sequence can confirm all three
        forms once each.
        """
        if words is None or not first or not second or not third:
            return []
        scenes = [first, second, third]
        compose = getattr(words, "compose_sequence", None)
        composed = compose(scenes) if compose is not None else None
        if not composed:
            return []
        units = composed["units"]
        boundaries = [int(value) for value in composed["boundaries"]]
        slot = "triple:%s|%s|%s" % (first, second, third)
        if not self._quiet_long_enough(slot, now):
            return []

        rendered = []
        for unit in units:
            partials = words.render(unit)
            if not partials:
                return []
            rendered.append((unit, partials))
        if not rendered:
            return []

        expect = getattr(words, "expect_sequence_understanding", None)
        if expect is not None:
            expect(scenes, units, boundaries, now)

        self.last_spoken[slot] = now
        self.last_call = "triple"
        self.last_call_at = now
        self.spoken_count += 1
        self.log.append({
            "t": round(now, 1), "call": "triple",
            "why": "three things named together",
            "notes": [partials for _unit, partials in rendered],
            "units": [unit for unit, _partials in rendered],
            "boundaries": boundaries,
            "fatigue": round(body.fatigue(now), 3) if body else 0.0,
            "boredom": round(body.boredom(now), 3) if body else 0.0,
            "arousal": round(body.arousal(now), 3) if body else 0.0,
            "asleep": False,
        })
        del self.log[:-20]

        commands = []
        previous = None
        m1b = None
        for index, (unit, partials) in enumerate(rendered):
            if index:
                between_words = index in boundaries
                commands.append({
                    "cmd": "tone", "call": "gap",
                    "why": ("between words" if between_words
                            else "between syllables"),
                    "notes": [[0, int(P.VOICE_PHRASE_GAP_MS if between_words
                                      else P.VOICE_SYLLABLE_GAP_MS)]],
                })
                if between_words:
                    if m1b is None:
                        from core import multiword
                        m1b = multiword.m1b_enabled()
                    if m1b:
                        previous = None
            command = {
                "cmd": "say", "call": "triple",
                "why": "three things named together",
                "f1": partials["f1"], "f2": partials["f2"],
                "ms": int(P.VOICE_SYLLABLE_MS),
                "onset": "stop", "burst_hz": stop_burst_hz(partials["f2"]),
                "scene": "|".join(str(scene) for scene in scenes),
                "unit": unit, "syllable": index + 1,
                "of": len(rendered),
            }
            commands.append(self._with_transition(command, previous))
            previous = partials
        commands.append({
            "cmd": "tone", "call": "gap", "why": "after the phrase",
            "notes": [[0, int(P.VOICE_PHRASE_GAP_MS)]],
        })
        return commands

    def _choose_units(self, ranked):
        """
        Which syllables this scene's form gets, from the ranking it has.

        Reduplication needs no explanation; three different syllables are
        variegated babble, and the third must not be much weaker than the
        second.  Both rules follow the proportions Smith, Brown-Sweeney &
        Stoel-Gammon (1989) and Mitchell & Kent (1990) describe.
        """
        top = ranked[0]
        ratio = float(P.VOICE_REDUPLICATION_RATIO)
        if len(ranked) > 1 and top[0] >= ratio * ranked[1][0]:
            return [top[1], top[1]]                  # reduplicated
        if len(ranked) >= 3 and ranked[2][0] >= ranked[1][0] / ratio:
            return [top[1], ranked[1][1], ranked[2][1]]   # three, variegated
        if len(ranked) > 1:
            return [top[1], ranked[1][1]]            # two, variegated
        return [top[1], top[1]]                      # only one known sound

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
