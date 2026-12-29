"""
Action choice: let affordances compete, and let the forward model vote.

Cisek (2007) describes action selection as a competition between the
affordances a scene offers, not a single command computed after recognition;
Tucker & Ellis (1998) showed that seen objects potentiate actions.  This
module is the smallest version of that for the world: turning, moving and
reaching each get a score from what the eye is doing, and the highest wins.

The forward model adds a second voice: an action whose prediction error is
falling is an action the bot is learning, and `Oudeyer, Gottlieb & Lopes
(2016)` make learning progress - not raw surprise - the intrinsic reward.
The bonus is small; perception still decides most of the time.

Reaching is satiated after use (Rankin et al. 2009): the same affordance met
again and again stops winning, which is what lets the bot leave a thing it
has already touched instead of reaching at it forever.
"""

import math
import random

import numpy as np

from core.forward import frame_feature


# # ASSUMPTION (rendering): one pixel of foveal drift every five room steps
# (0.5 s at the room's 0.1 s action clock) and a 1 px amplitude.  Human
# fixational microsaccades are tiny and involuntary (Martinez-Conde, Macknik
# & Hubel 2004, already the source for the foveal saccade); the exact pixel
# size is a rendering choice, not a measured retinal angle.
MICROSACCADE_AMPLITUDE_PX = 1.0
MICROSACCADE_PERIOD_STEPS = 5
# Between microsaccades the eye does not sit still: a small drift wanders
# each step, then a microsaccade relocates the fixation by up to one pixel.
# Both are rendering choices, not measured retinal angles.
MICROSACCADE_DRIFT_PX = 0.2
MICROSACCADE_SEED = 20261220


class FixationalEyeMovements:
    """
    Small involuntary offsets while the eye holds a fixation.

    `advance()` is called after a movement that is not a saccade or head
    turn; `reset()` after either of those, because the gaze moved to a new
    fixation.  The offset is deterministic, so the same sequence of actions
    gives the same frames.
    """

    def __init__(self, amplitude=MICROSACCADE_AMPLITUDE_PX,
                 period=MICROSACCADE_PERIOD_STEPS,
                 drift=MICROSACCADE_DRIFT_PX, seed=MICROSACCADE_SEED):
        self.amplitude = float(amplitude)
        self.period = max(1, int(period))
        self.drift = max(0.0, float(drift))
        self.seed = int(seed)
        self.reset()

    def reset(self):
        self._steps = 0
        self._phase = 0
        self._rng = random.Random(self.seed)
        self.offset = (0.0, 0.0)

    def _bounded(self, x, y):
        radius = math.hypot(x, y)
        if radius > self.amplitude and radius > 0.0:
            scale = self.amplitude / radius
            x, y = x * scale, y * scale
        return (x, y)

    def advance(self):
        self._steps += 1
        x, y = self.offset
        if self._steps % self.period == 0:
            # Microsaccade: a new direction at (usually) full amplitude.
            self._phase += 1
            angle = self._rng.uniform(0.0, 2.0 * math.pi)
            radius = self.amplitude * self._rng.uniform(0.7, 1.0)
            x, y = radius * math.cos(angle), radius * math.sin(angle)
        elif self.drift > 0.0:
            # Ocular drift: small random walk between microsaccades.
            angle = self._rng.uniform(0.0, 2.0 * math.pi)
            step = self.drift * self._rng.uniform(0.5, 1.0)
            x += step * math.cos(angle)
            y += step * math.sin(angle)
        self.offset = self._bounded(x, y)
        return self.offset

    def center(self, x, y):
        """The fixation point including the current microsaccade offset."""
        return (float(x) + self.offset[0], float(y) + self.offset[1])


class ActionChooser:
    """One competition per step, with a short memory of having just reached."""

    def __init__(self, width=320, satiation=1.2, recovery=0.2,
                 curiosity=0.20):
        self.width = int(width)
        self.steps = 0
        self.side = 1
        self.saccade = (0.0, 0.0)
        self._target_x = None
        self.saccade_cooldown = 0
        self.last_saccade_side = 0
        self.turn_cooldown = 0
        self.reach_cooldown = 0
        self.reached_x = None
        self.satiation = 0.0
        self.satiation_step = float(satiation)
        self.recovery = float(recovery)
        self.curiosity = float(curiosity)

    # -- the voices ------------------------------------------------------

    @staticmethod
    def target(frame):
        """
        The strongest coloured column and how tall it is, or None.

        Colour is pre-attentive and unambiguous against this world's grey
        walls.  Vanishing points of blue/orange/green are the only things; the
        column tells the bearing, the vertical extent tells how close it is.
        This replaced the saliency centre, which sat on wall edges and made
        the bot turn forever (2026-11-02).
        """
        data = frame.astype(np.int16)
        span = data.max(axis=2) - data.min(axis=2)
        mask = span > 25
        if not bool(mask.any()):
            return None
        columns = mask.sum(axis=0)
        peak = int(columns.max())
        if peak <= 0:
            return None
        # Island around the strongest column: a patch is several columns
        # wide, and argmax alone would report its left edge.  The centre of
        # that run is the bearing.
        left = int(columns.argmax())
        right = left
        floor = peak * 0.5
        while left > 0 and columns[left - 1] >= floor:
            left -= 1
        while right + 1 < len(columns) and columns[right + 1] >= floor:
            right += 1
        x = int(round((left + right) / 2.0))
        height = float(mask[:, x].mean())
        return x, float(mask.mean()), height

    def affordances(self, frame, attention):
        """How strongly each action is offered by the current view."""
        width = frame.shape[1]
        found = self.target(frame)
        if found is None:
            self._target_x = None
            # Nothing coloured in view: turn the same way every time and look.
            return {"turn": 0.60, "move": 0.20, "reach": 0.0,
                    "saccade": 0.0, "turn_side": 1}

        self._target_x = found[0]
        offset = (found[0] - width / 2.0) / float(width)
        height = found[2]
        side = 1 if offset > 0 else -1

        scores = {
            "turn": 0.25 + 0.75 * min(1.0, abs(offset) * 2.0),
            "move": 0.10,
            "reach": 0.0,
            "saccade": 0.0,
            "turn_side": side,
        }
        if abs(offset) < 0.10:
            scores["move"] = 0.35 + 0.45 * (1.0 - min(1.0, height * 3.0))
        if height >= 0.18 and abs(offset) < 0.12:
            # A tall coloured column is a close thing; only then reach.
            scores["reach"] = 0.15 + 1.40 * min(1.0, height / 0.5)
        if 0.04 < abs(offset) < 0.28:
            # A small miss is an eye movement, not a head turn (Martinez-
            # Conde et al. 2004).
            scores["saccade"] = 0.35 + 1.20 * min(1.0, abs(offset) * 3.0)
        return scores

    def progress(self, forward, action):
        """Learning progress for one action, in -1..1 (0 when unknown)."""
        if forward is None:
            return 0.0
        values = forward.errors.get(action, [])
        if len(values) < 12:
            return 0.0
        recent = float(np.mean(values[-5:]))
        before = float(np.mean(values[-15:-10]))
        if before <= 1e-12:
            return 0.0
        return max(-1.0, min(1.0, (before - recent) / before))

    def choose(self, frame, attention, forward=None):
        """Return 'turn', 'move' or 'reach', with `side` in the chooser."""
        self.steps += 1
        if self.saccade_cooldown > 0:
            self.saccade_cooldown -= 1
        if self.turn_cooldown > 0:
            self.turn_cooldown -= 1
        if self.reach_cooldown > 0:
            self.reach_cooldown -= 1
        scores = self.affordances(frame, attention)
        if self.reach_cooldown > 0:
            # The thing that was just touched stays in front of it; reach is
            # not offered again for a while, and the same bearing is turned
            # away from harder (2026-11-02).
            scores["reach"] = 0.0
            if (self.reached_x is not None and self._target_x is not None
                    and abs(self._target_x - self.reached_x)
                    <= self.width * 0.15):
                scores["turn"] += 0.40
        if self.turn_cooldown > 0:
            # One turn should be enough to bring the target in; turning again
            # without moving first is how the old policy oscillated between
            # two things at the edge of the view (2026-11-02).
            scores["turn"] *= 0.25
            scores["move"] += 0.20
        if self.saccade_cooldown > 0:
            # Inhibition of return: do not go straight back to where the eye
            # just was (Klein 2000; Posner & Cohen 1984).
            scores["saccade"] = 0.0
        elif self.last_saccade_side and self.saccade[0] * self.last_saccade_side > 0:
            scores["saccade"] *= 0.5
        if self.steps % 6 == 0:
            # A creature that only ever goes straight gets stuck on a wall;
            # every few steps, looking around is worth something.
            scores["turn"] += 0.5
        for action in ("turn", "move", "reach"):
            if forward is not None:
                scores[action] += self.curiosity * self.progress(forward,
                                                                 action)
        scores["reach"] -= self.satiation
        self.side = int(scores["turn_side"])
        if self._target_x is not None:
            self.saccade = (self._target_x - frame.shape[1] / 2.0, 0.0)
        else:
            self.saccade = (0.0, 0.0)
        action = max(("turn", "move", "reach", "saccade"),
                     key=lambda name: scores[name])
        return action

    def used(self, action):
        """Tell the chooser what was just done, so the next step differs."""
        if action == "reach":
            self.satiation = self.satiation_step
            self.reach_cooldown = 15
            self.reached_x = self._target_x
        else:
            self.satiation = max(0.0, self.satiation - self.recovery)
        if action == "saccade":
            self.saccade_cooldown = 3
            self.last_saccade_side = (1 if self.saccade[0] > 0 else -1
                                      if self.saccade[0] < 0 else 0)
        if action == "turn":
            self.turn_cooldown = 2
