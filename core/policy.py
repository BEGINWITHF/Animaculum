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

import numpy as np

from core.forward import frame_feature


class ActionChooser:
    """One competition per step, with a short memory of having just reached."""

    def __init__(self, width=320, satiation=1.2, recovery=0.2,
                 curiosity=0.20):
        self.width = int(width)
        self.steps = 0
        self.side = 1
        self.saccade = (0.0, 0.0)
        self.saccade_cooldown = 0
        self.last_saccade_side = 0
        self.turn_cooldown = 0
        self.satiation = 0.0
        self.satiation_step = float(satiation)
        self.recovery = float(recovery)
        self.curiosity = float(curiosity)

    # -- the voices ------------------------------------------------------

    @staticmethod
    def colour_at(frame, centre):
        """How coloured a small patch at the attended point is, 0..1."""
        if centre is None:
            return 0.0
        x, y = int(centre[0]), int(centre[1])
        patch = frame[max(0, y - 4):y + 5,
                      max(0, x - 4):x + 5].astype(float)
        if not patch.size:
            return 0.0
        span = patch.max(axis=2) - patch.min(axis=2)
        return float(span.mean()) / 255.0

    def affordances(self, frame, attention):
        """How strongly each action is offered by the current view."""
        attention = attention or {}
        strength = float(attention.get("strength") or 0.0)
        centre = attention.get("center")
        fill = float(frame_feature(frame)[-1])
        colour = self.colour_at(frame, centre)

        offset = 0.0
        if centre is not None and self.width:
            offset = (centre[0] - self.width / 2.0) / float(self.width)
        side = 1 if offset > 0 else -1

        if strength < 0.30 or colour < 0.10:
            # A flat wall still has an edge that minMaxLoc calls a peak; do
            # not steer at it, just move through the room.  Colour is the
            # pre-attentive cue that tells a thing from a wall edge here.
            # When nothing is salient, turn the same way every time; a side
            # read off a meaningless (0, 0) peak made the bot alternate left
            # and right against a wall forever (2026-11-02).
            return {"turn": 0.60, "move": 0.20, "reach": 0.0,
                    "saccade": 0.0, "turn_side": 1}

        scores = {
            "turn": 0.25 + 0.75 * min(1.0, abs(offset) * 2.0),
            "move": 0.10,
            "reach": 0.0,
            "saccade": 0.0,
            "turn_side": side,
        }
        if abs(offset) < 0.08:
            scores["move"] = 0.35 + 0.45 * (1.0 - fill)
        if colour >= 0.20:
            # Reach only for what is actually under the fovea; a big thing
            # off to the side filled the view and made the old policy reach
            # at nothing (2026-11-02).
            scores["reach"] = 0.15 + 1.40 * fill
        if 0.04 < abs(offset) < 0.28:
            # A small miss is an eye movement, not a head turn: the fovea
            # can move within the view (Martinez-Conde et al. 2004).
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
        scores = self.affordances(frame, attention)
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
        centre = attention.get("center")
        if centre is not None:
            frame_h = frame.shape[0]
            self.saccade = (centre[0] - frame.shape[1] / 2.0,
                            centre[1] - frame_h / 2.0)
        else:
            self.saccade = (0.0, 0.0)
        action = max(("turn", "move", "reach", "saccade"),
                     key=lambda name: scores[name])
        return action

    def used(self, action):
        """Tell the chooser what was just done, so the next step differs."""
        if action == "reach":
            self.satiation = self.satiation_step
        else:
            self.satiation = max(0.0, self.satiation - self.recovery)
        if action == "saccade":
            self.saccade_cooldown = 3
            self.last_saccade_side = (1 if self.saccade[0] > 0 else -1
                                      if self.saccade[0] < 0 else 0)
        if action == "turn":
            self.turn_cooldown = 2
