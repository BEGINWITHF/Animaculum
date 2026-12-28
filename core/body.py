"""
The parts of a person that are not memory: tiredness, boredom, being startled.

OPEN-23 (2026-10-30).  The author's framing, and it is the reason this module
exists at all:

    "人会注意力涣散，会累。干活久了不能保持一开始的记忆水平。"

Until now the bot had three body numbers that nothing read (fatigue_level was
only ever decremented, so it sat at 0.0 forever) and one clock - sleep
pressure - that rose with wall time and with nothing else.  Working had no
cost.  This module is that cost.

What is modelled, and what the literature actually supports
-----------------------------------------------------------

FATIGUE - the capacity side.  Hockey's "latent decrement": capacity falls with
time on task while performance is protected for a while by extra effort, and
the cost surfaces as accepting less, not as failing more.  Boksem & Tops
(2008, Brain Res Rev 59:125-139) frame fatigue as a cost/benefit signal: "a
drive to abandon behaviour when energetical costs exceed perceived benefits".
For us the observable is what gets through the gate, so fatigue raises the bar
and the bot becomes pickier - it stops taking everything, which is also the
only honest way this system has to protect its own memory.

Direction: [SOURCE] Boksem & Tops 2008; Hockey 1997, 2013; Warm, Parasuraman
& Matthews 2008 (Human Factors 50:433-441).
Magnitude: [ASSUMPTION] no published rate for a non-human agent.  The scale is
anchored to the one firm number in the vigilance literature - sensitivity
falls about 19% over 30 min of watch (Haubert et al. 2018, Front Psychol
9:237: d' 3.88 -> 3.13 in three 10-min blocks) - so the shipped rate is set so
that roughly half an hour of continuous looking reaches fatigue ~= 0.5.

BOREDOM - the engagement side.  Eastwood et al. (2012, Perspect Psychol Sci
7:482-495) define it as the aversive state of being unable to engage attention
with what is there, attributed to the environment; Bench & Lench (2013, Behav
Sci 3:459-472) add that its output is seeking a new goal.  Here it is dead
simple: time since anything was worth remembering.  Boredom lowers the gate a
little - an unengaged mind takes what it can get - which is the shape Bench &
Lench describe, not a claim about feeling.

Direction: [SOURCE] Eastwood et al. 2012; Bench & Lench 2013.
Magnitude: [ASSUMPTION] no published onset time constant exists.  Wilson et
al. (2014, Science 345:75-77) got aversive boredom out of 6-15 min of
undemanding solitude, which is the only window the literature offers; the
shipped 10 min sits inside it and is a guess, not a measurement.

AROUSAL - the consolidation side.  Tyng et al. (2017, Front Psychol 8:1454):
"the amygdala's involvement in emotional processing strengthens the memory
network by modulating memory consolidation; thus, emotional content is
remembered better than neutral content".  Here arousal is not an emotion: it
is a transient value raised by prediction error, and it lowers the replay
floor at the next sleep, so a startling period gets sorted more generously.

Direction: [SOURCE] Tyng et al. 2017; McGaugh & Roozendaal 2002.
Sleep prioritisation: [SOURCE] Walker 2009 (Ann NY Acad Sci 1156:168-197), not
Tyng - Tyng does not discuss sleep.
Magnitude: [ASSUMPTION] no usable effect size in the review.

CURIOSITY - the sampling side.  Not a U-shaped bonus written by hand: the
literature is explicit that the inverted-U is *emergent* from maximising
learning progress (Gottlieb & Oudeyer 2018, Nat Rev Neurosci 19:758-770;
Oudeyer, Gottlieb & Lopes 2016: an intrinsic reward "proportional to the
decrease of prediction errors").  So what is computed here is the decrease in
prediction error itself.  Predictable input gives no progress; unlearnable
input gives none either; only the learnable middle pays - which reproduces
Kidd, Piantadosi & Aslin (2012, PLoS ONE 7:e36399) without hard-coding their
1.25-bit optimum.

Direction: [SOURCE] as above.
Magnitude: [ASSUMPTION] the gain is a guess.

What is NOT modelled, and why
-----------------------------
* Hunger, thirst, pain, temperature: no metabolism, no tissue, no
  nociceptors.  The author's call, 2026-10-30 - these are human problems.
* Recovery with diminishing returns (a second break restores less than the
  first - Ross, Russell & Helton 2014, Exp Brain Res 232:2061-2071): there is
  no discrete "break" event in this system to hang it on.  Fatigue simply
  decays with time, which is the coarser version of the same thing.
* Working-memory precision (Bays, Catalao & Husain 2009, J Vis 9:10) has no
  honest place here: it is a limit on what can be *retained and reported*, and
  this bot never reports anything.  Applying it to the induction threshold
  would be a different mechanism wearing the citation.
"""

import collections
import math
import time

from core import parameters as P
from core import emotion as emotion_tools


class Body:
    """
    Three scalars that change what the bot does, computed from the clock.

    Valence, arousal and fatigue are derived from the last event and the time
    since it, the same way sleep pressure is - nothing is recomputed into a
    stored score.  What *is* stored (since 2026-10-31) is the event and its
    timestamp: without that, a restart was a free night's sleep and a deploy
    healed every ache, while sleep pressure and the memory it costs both
    survived.  The curve does the rest: five minutes of downtime and the body
    wakes up five minutes fresher, as it should.
    """

    def __init__(self, now=None):
        now = time.time() if now is None else now
        self._fatigue = 0.0
        self._fatigue_ts = now
        self._engaged_ts = now
        self._arousal = 0.0
        self._arousal_ts = now
        self._errors = collections.deque(maxlen=P.CURIOSITY_HISTORY)
        # Action outcomes are their own channel: one action is one sample,
        # and mixing it with the vision stream would corrupt both histories
        # (2026-11-02).
        self._action_errors = collections.deque(
            maxlen=P.CURIOSITY_HISTORY)
        # Last learning-progress bonus from each channel (0..1), kept apart
        # for the operator panel so a falling forward-model error and a
        # falling sensory prediction error are not read as one number
        # (OPEN-51, 2026-12-19).  Read-outs only, not memories.
        self.last_sensory_surprise = 0.0
        self.last_action_surprise = 0.0
        self.work_units = 0.0
        self.engaged_count = 0
        # OPEN-24: valence is the slow axis.  0.5 is neutral; consonant sound
        # moves it up, dissonant sound down.  The direction is sourced
        # (Pillay 2026: dissonant intervals rated sadder and more tragic;
        # Di Stefano 2026: consonant intervals positive across two language
        # groups); the scale is ours.
        self._valence = 0.5
        self._valence_ts = now
        # A slow layer above valence: what survives across events (OPEN-31).
        self._mood = 0.5
        self._mood_ts = now
        # Curiosity as a drive that outlives one event (OPEN-33).
        self._curiosity = 0.0
        self._curiosity_ts = now
        # Slow arousal, the second affect dimension (OPEN-34).
        self._mood_arousal = 0.0
        self._mood_arousal_ts = now
        self._emotion = {"label": "neutral", "scores": {}, "score": 0.0,
                         "confidence": 0.0}

    # -- persistence ----------------------------------------------------

    def state(self):
        """
        What a restart needs: the clocks behind each curve, never the scores.

        A value plus its timestamp is enough because every reading is
        `value * exp(-dt/tau)`; storing the decayed number instead would make
        the body fresher every time it was saved.
        """
        return {
            "fatigue": self._fatigue,
            "fatigue_ts": self._fatigue_ts,
            "engaged_ts": self._engaged_ts,
            "arousal": self._arousal,
            "arousal_ts": self._arousal_ts,
            "valence": self._valence,
            "valence_ts": self._valence_ts,
            "mood": self._mood,
            "mood_ts": self._mood_ts,
            "curiosity": self._curiosity,
            "curiosity_ts": self._curiosity_ts,
            "mood_arousal": self._mood_arousal,
            "mood_arousal_ts": self._mood_arousal_ts,
            "work_units": self.work_units,
            "engaged_count": self.engaged_count,
            "emotion": self._emotion,
            "errors": list(self._errors),
        }

    def load(self, state):
        """Restore `state()`, letting the curves catch up with the downtime."""
        if not isinstance(state, dict):
            return
        self._fatigue = float(state.get("fatigue", self._fatigue))
        self._fatigue_ts = float(state.get("fatigue_ts", self._fatigue_ts))
        self._engaged_ts = float(state.get("engaged_ts", self._engaged_ts))
        self._arousal = float(state.get("arousal", self._arousal))
        self._arousal_ts = float(state.get("arousal_ts", self._arousal_ts))
        self._valence = float(state.get("valence", self._valence))
        self._valence_ts = float(state.get("valence_ts", self._valence_ts))
        self._mood = float(state.get("mood", self._mood))
        self._mood_ts = float(state.get("mood_ts", self._mood_ts))
        self._curiosity = float(state.get("curiosity", self._curiosity))
        self._curiosity_ts = float(state.get("curiosity_ts", self._curiosity_ts))
        self._mood_arousal = float(state.get("mood_arousal",
                                             self._mood_arousal))
        self._mood_arousal_ts = float(state.get("mood_arousal_ts",
                                                self._mood_arousal_ts))
        self.work_units = float(state.get("work_units", self.work_units))
        self.engaged_count = int(state.get("engaged_count",
                                           self.engaged_count))
        emotion = state.get("emotion")
        if isinstance(emotion, dict):
            self._emotion = emotion
        errors = state.get("errors")
        if isinstance(errors, list):
            self._errors = collections.deque(
                [float(x) for x in errors], maxlen=P.CURIOSITY_HISTORY)

    # -- state ----------------------------------------------------------

    def valence(self, now=None):
        """
        0 = unpleasant, 0.5 = neutral, 1 = pleasant - and it moves slowly.

        The window is measured, not chosen: on four minutes of film dialogue
        harmonicity decorrelates from 0.41 at one second to 0.08 at five, so
        a passage's tonal character lasts about four seconds
        (TAU_VALENCE_S).  That is why valence is slow and arousal is fast -
        the same split Gu et al. 2026 found between the two axes.
        """
        now = time.time() if now is None else now
        dt = max(0.0, now - self._valence_ts)
        neutral = 0.5
        return max(0.0, min(1.0, neutral + (self._valence - neutral) * math.exp(
            -dt / P.TAU_VALENCE_S)))

    def mood(self, now=None):
        """
        The slow affective layer, 0..1, decaying toward neutral much slower
        than valence (OPEN-31).  It is not a memory and carries no label; a
        person has a mood that outlasts the last thing they heard.
        """
        now = time.time() if now is None else now
        dt = max(0.0, now - self._mood_ts)
        neutral = 0.5
        return max(0.0, min(1.0, neutral + (self._mood - neutral) * math.exp(
            -dt / P.MOOD_TAU_S)))

    def curiosity(self, now=None):
        """
        The sustained information-seeking drive, 0..1 (OPEN-33).

        The per-event `surprise()` bonus is the spark; this is the flame that
        takes a few minutes to go out.  It is not habituation: habituation is
        a response decrement to the same stimulus, curiosity is a drive to
        sample something new.
        """
        now = time.time() if now is None else now
        dt = max(0.0, now - self._curiosity_ts)
        return max(0.0, min(1.0,
                            self._curiosity * math.exp(
                                -dt / P.CURIOSITY_DECAY_TAU_S)))

    def mood_arousal(self, now=None):
        """The slow arousal layer, 0..1 (OPEN-34)."""
        now = time.time() if now is None else now
        dt = max(0.0, now - self._mood_arousal_ts)
        return max(0.0, min(1.0, self._mood_arousal * math.exp(
            -dt / P.MOOD_AROUSAL_TAU_S)))

    def felt_arousal(self, now=None):
        """What the emotion read-out uses: fast arousal plus its slow tail."""
        return max(0.0, min(1.0,
                            (1.0 - P.MOOD_AROUSAL_WEIGHT) * self.arousal(now)
                            + P.MOOD_AROUSAL_WEIGHT * self.mood_arousal(now)))

    def emotion(self):
        """
        The current discrete read-out: {"label", "scores", "score",
        "confidence"}.  `score` is how much evidence the winner has;
        `confidence` is how far it leads the runner-up, which is how safe the
        name is.  A contested act has a respectable score and a near-zero
        confidence, and the panel shows both.

        Labels are for the panel and the log, not for memory: nothing is
        stored (DATA-5) and no category key ever carries one (IO-6).  The
        scores are what would be compared; the word is a convenience.
        """
        return self._emotion

    def fatigue(self, now=None):
        """0 = rested, 1 = done.  Decays while nothing is being processed."""
        now = time.time() if now is None else now
        dt = max(0.0, now - self._fatigue_ts)
        return max(0.0, min(1.0, self._fatigue
                            * math.exp(-dt / P.TAU_FATIGUE_REST_S)))

    def boredom(self, now=None):
        """0 = engaged, 1 = nothing worth looking at for a long time."""
        now = time.time() if now is None else now
        idle = max(0.0, now - self._engaged_ts)
        return max(0.0, min(1.0, 1.0 - math.exp(-idle / P.BOREDOM_RISE_S)))

    def arousal(self, now=None):
        """Transient, raised by prediction error, gone within minutes."""
        now = time.time() if now is None else now
        dt = max(0.0, now - self._arousal_ts)
        return max(0.0, min(1.0, self._arousal
                            * math.exp(-dt / P.TAU_AROUSAL_S)))

    # -- events ---------------------------------------------------------

    def work(self, now=None, amount=1.0):
        """
        One observation was processed.  `amount` is how much of it there was:
        a frame with six regions is more work than one with a single blob.

        Fatigue accumulates with *time spent working*, not with the number of
        observations.  That distinction was invisible until a video feed
        arrived at 5 fps and made the bot tired fifty times faster than the
        same wall-clock time through a phone at 0.1 fps - the same thirty
        minutes, 8100 observations instead of 180.  A person tires with the
        time, so the rate is per second and `amount` only scales the effort
        within that second.
        """
        now = time.time() if now is None else now
        # A long gap is not work: the decay has already been applied, and
        # charging fatigue for it would punish the bot for being left alone.
        dt = max(0.0, min(now - self._fatigue_ts, P.FATIGUE_GAP_CAP_S))
        base = self.fatigue(now)
        effort = max(0.0, float(amount)) / 2.0     # one region-pair = 1.0
        self._fatigue = min(
            1.0, base + P.FATIGUE_PER_SECOND * dt * effort)
        self._fatigue_ts = now
        self.work_units += float(amount)

    def engaged(self, now=None):
        """Something was worth remembering - the cure for boredom."""
        now = time.time() if now is None else now
        self._engaged_ts = now
        self.engaged_count += 1

    def surprise(self, error, now=None):
        """
        Record this observation's prediction error and return the curiosity
        bonus, 0..1.

        The bonus is the *decrease* in error, not the error itself: a steady
        high error means "unlearnable" and pays nothing, a steady zero means
        "nothing to learn" and pays nothing, and only the middle where the
        model is actually improving pays.  This is the learning-progress
        account (Oudeyer, Gottlieb & Lopes 2016), and it is why the Goldilocks
        curve falls out instead of being written in.
        """
        now = time.time() if now is None else now
        error = max(0.0, float(error))

        bonus = 0.0
        if self._errors:
            mean = sum(self._errors) / float(len(self._errors))
            if mean > 0.0:
                bonus = max(0.0, (mean - error) / mean)
            bonus = min(1.0, bonus)

        self.last_sensory_surprise = float(bonus)
        self._errors.append(error)
        if bonus > 0.0:
            self._curiosity = min(
                1.0, self.curiosity(now) + P.CURIOSITY_GAIN * bonus)
            self._curiosity_ts = now
        if error > 0.0:
            self._arouse(error, now)
        return bonus

    def social_signal(self, positive=True, now=None):
        """
        A contingent caregiver response is a nonverbal social signal (M5).

        It moves valence only - it does not write a memory field (DATA-5) and
        it is not a text reward.  Kuhl (2004) and Goldstein & Schwade (2008)
        describe social gating and contingent feedback as learning signals;
        the size of this step is an assumption in `core.parameters`.
        """
        now = time.time() if now is None else float(now)
        step = float(P.SOCIAL_VALENCE_GAIN)
        delta = step if positive else -step
        current = self.valence(now)
        self._valence = max(0.0, min(1.0, current + delta))
        self._valence_ts = now
        return self.valence(now)

    def action_surprise(self, error, now=None):
        """
        The same learning-progress rule, on the consequences of actions.

        The forward model predicts what an action will do to the next view
        (Wolpert et al. 1998).  When that prediction improves, curiosity
        rises - the intrinsic reward is the decrease in error, not the error
        itself (Oudeyer, Gottlieb & Lopes 2016).  This history is separate
        from the sensory one on purpose: an action is one sample, a frame
        stream is many, and mixing them would make both meaningless.
        """
        now = time.time() if now is None else now
        error = max(0.0, float(error))

        bonus = 0.0
        if self._action_errors:
            mean = sum(self._action_errors) / float(len(self._action_errors))
            if mean > 0.0:
                bonus = max(0.0, (mean - error) / mean)
            bonus = min(1.0, bonus)

        self.last_action_surprise = float(bonus)
        self._action_errors.append(error)
        if bonus > 0.0:
            self._curiosity = min(
                1.0, self.curiosity(now) + P.ACTION_CURIOSITY_GAIN * bonus)
            self._curiosity_ts = now
        if error > 0.0:
            self._arouse(error, now)
        return bonus

    def _slow_arousal(self, now):
        """Move the slow arousal layer toward the fast one (OPEN-34)."""
        step = 1.0 - math.exp(
            -max(0.0, now - self._mood_arousal_ts) / P.MOOD_AROUSAL_TAU_S)
        self._mood_arousal += step * (self.arousal(now) - self._mood_arousal)
        self._mood_arousal_ts = now

    def _arouse(self, error, now):
        peak = min(1.0, error / P.AROUSAL_ERROR_REF)
        if peak > self.arousal(now):
            self._arousal = peak
            self._arousal_ts = now
        self._slow_arousal(now)

    def heard(self, descriptor, now=None, tonality=None):
        """
        A sound can raise arousal on its own, without being surprising.

        Gu, Shao, Li & Fan 2026 (Sci Rep, PMC12859068) found rhythmic
        regularity and spectral flux the strong predictors of arousal across
        1,802 music excerpts (CCC 0.73).  OPEN-24 put those two into the
        descriptor - index 6 is flux, index 7 is onset rate - so music that
        moves fast raises the body the way it raises a listener's.

        Direction is sourced; the gains are ours (no paper maps an acoustic
        feature to a bodily arousal number for an agent), so this only ever
        raises: a quiet passage does not calm it down.  Calming is decay's
        job, and that one is measured (Tyng 2017 for the consolidation side,
        TAU_AROUSAL_S for the rate).
        """
        if not descriptor or len(descriptor) < 8:
            return
        now = time.time() if now is None else now
        flux = max(0.0, min(1.0, float(descriptor[6])))
        onsets = max(0.0, min(1.0, float(descriptor[7])))
        peak = min(1.0, P.AROUSAL_FLUX_GAIN * flux
                   + P.AROUSAL_ONSET_GAIN * onsets)
        if peak > self.arousal(now):
            self._arousal = peak
            self._arousal_ts = now
        self._slow_arousal(now)

        # Valence, slowly: consonance reads as pleasant and dissonance as
        # sad or tragic (Pillay et al. 2026, 303 listeners, 13 intervals;
        # Di Stefano et al. 2026 across English and Mandarin speakers).  The
        # descriptor's harmonicity is the periodicity of the sound, which is
        # the cheap stand-in for consonance - a consonant chord's partials
        # line up and repeat, a rough one does not.
        if len(descriptor) > 8:
            harmonicity = max(0.0, min(1.0, float(descriptor[8])))
            target = harmonicity
            if tonality is not None:
                mode_value, confidence = tonality[0], tonality[1]
                confidence = max(0.0, min(1.0, float(confidence)))
                if confidence > 0.0:
                    # Gu et al. 2026: harmonic complexity *and* mode drive
                    # valence.  With a confident key the two share the
                    # answer; with no key the consonance stands alone.
                    # # ASSUMPTION: half and half - no paper weighs them.
                    target = (harmonicity * (1.0 - 0.5 * confidence)
                              + 0.5 * confidence * float(mode_value))
            step = 1.0 - math.exp(-max(0.0, now - self._valence_ts)
                                  / P.TAU_VALENCE_S)
            self._valence += step * (target - self._valence)
            self._valence_ts = now

            # The slow layer follows the fast one, not the raw sound: a mood
            # is built from many moments, not from one (OPEN-31).
            mood_step = 1.0 - math.exp(
                -max(0.0, now - self._mood_ts) / P.MOOD_TAU_S)
            self._mood += mood_step * (self._valence - self._mood)
            self._mood_ts = now

            # OPEN-24: the discrete read-out.  Scores are kept, not just the
            # label: "joy 0.41 / anger 0.38" is an honest answer where "joy"
            # alone would overstate it.
            self._emotion = emotion_tools.assess(
                descriptor, self.valence(now), self.felt_arousal(now), tonality)

    def rest_fully(self, now=None):
        """A night's sleep.  Capacity back, arousal gone."""
        now = time.time() if now is None else now
        self._fatigue = 0.0
        self._fatigue_ts = now
        self._arousal = 0.0
        self._arousal_ts = now

    # -- policy ---------------------------------------------------------

    def gate(self, base, now=None):
        """
        The salience bar, moved by how the body is doing.

        Tired -> pickier (Hockey: the cost of continuing rises, so less is
        taken).  Bored -> less picky (Eastwood/Bench: an unengaged mind takes
        what it can get).  Clamped so no state can close the door entirely or
        leave it wide open.
        """
        value = (float(base)
                 + P.FATIGUE_GATE * self.fatigue(now)
                 - P.BOREDOM_GATE * self.boredom(now)
                 # A low mood narrows the door a little; a good one widens
                 # it.  The sign is Bower's mood-congruent account, the size
                 # is ours (OPEN-31).
                 + P.MOOD_GATE * (0.5 - self.mood(now))
                 # Sustained curiosity makes the bot take a little more
                 # (OPEN-33); it is not the same term as the per-event bonus.
                 - P.CURIOSITY_GATE * self.curiosity(now))
        # Never below 0.21.  An empty frame scores exactly 0.2 on
        # `visual_salience` (0.2 with no regions), so a bored bot must not be
        # able to let "nothing there" through the door - boredom is a search
        # for engagement, not a licence to remember the absence of one.
        return max(0.21, min(0.95, value))

    def replay_floor(self, base, now=None):
        """
        The salience an entry needs for replay at the next sleep.

        Arousal lowers it: Tyng 2017 for the consolidation effect, Walker 2009
        for it being expressed during sleep.  Per-entry arousal would be more
        faithful and is not done, because storing a number on a memory is
        exactly what DATA-5 removed - so the boost is global and this comment
        is the price of that.  The sleep pass itself remains a single
        simplified SWS-like replay/transfer pass, not a two-stage SWS/REM
        model (2026-12-28 review).
        """
        value = float(base) - P.AROUSAL_REPLAY_DROP * self.arousal(now)
        return max(0.3, min(0.95, value))
