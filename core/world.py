"""
A small world the bot can act in - the first piece of `M2`.

Why this exists
---------------
`IO-4` says the output is not a chat window: it is a consciousness that lands
in action.  Until now the only output was sound, so the loop stopped at the
speaker.  This module is the smallest world in which an action has a
consequence that comes back through the eyes:

    turn / move / reach  ->  the next frame changes

It is deliberately plain.  No physics engine, no images on disk, no external
model: a 320x240 field, a few coloured things, an agent with a pose.  The
world is the environment, not a memory - nothing here is stored by the bot
(`IO-5`, `IO-6`).

The action vocabulary is the one the literature uses for affordances:
turning, approaching, and reaching (`Tucker & Ellis 1998`; `Cisek 2007`).
The forward-model half is not here yet: `M2` will predict the next descriptor
before the action and compare it after (`Wolpert et al. 1998`).
"""

import math

import numpy as np


class Thing:
    """One object in the world: a coloured disc with an identity."""

    def __init__(self, ident, x, y, radius=12.0, color=(200, 200, 200)):
        self.ident = int(ident)
        self.x = float(x)
        self.y = float(y)
        self.radius = float(radius)
        self.color = tuple(int(c) for c in color)

    def distance_to(self, x, y):
        return math.hypot(self.x - float(x), self.y - float(y))


class World:
    """
    A deterministic 2-D world with one agent and a few things.

    Coordinates are image coordinates: x to the right, y down, heading in
    radians with 0 pointing right (positive turns clockwise on screen).
    Every method is pure with respect to the world except `step`, which
    advances the pose and the clock.
    """

    BACKGROUND = (18, 18, 18)
    AGENT = (240, 240, 240)

    def __init__(self, width=320, height=240, reach=34.0, speed=14.0,
                 turn_step=0.35):
        self.width = int(width)
        self.height = int(height)
        self.reach_radius = float(reach)
        self.speed = float(speed)
        self.turn_step = float(turn_step)
        self.agent = {"x": self.width * 0.25, "y": self.height * 0.5,
                      "heading": 0.0}
        self.time = 0.0
        self.things = [
            Thing(0, self.width * 0.62, self.height * 0.35, 14, (90, 200, 255)),
            Thing(1, self.width * 0.80, self.height * 0.66, 11, (255, 170, 90)),
            Thing(2, self.width * 0.45, self.height * 0.78, 9, (170, 255, 150)),
        ]

    # -- actions ---------------------------------------------------------

    def turn(self, direction=1.0):
        """Turn in place by one step; direction is -1, 0 or +1."""
        self.agent["heading"] = (self.agent["heading"]
                                 + float(direction) * self.turn_step) % (
                                     2.0 * math.pi)
        self.time += 0.1
        return {"action": "turn", "heading": round(self.agent["heading"], 3)}

    def move(self, amount=None):
        """Move forward; stop at the wall or at a thing."""
        distance = self.speed if amount is None else float(amount)
        heading = self.agent["heading"]
        nx = self.agent["x"] + math.cos(heading) * distance
        ny = self.agent["y"] + math.sin(heading) * distance
        nx = min(max(nx, 0.0), self.width - 1.0)
        ny = min(max(ny, 0.0), self.height - 1.0)
        blocked = None
        for thing in self.things:
            if thing.distance_to(nx, ny) < thing.radius + 2.0:
                blocked = thing.ident
                break
        if blocked is None:
            self.agent["x"], self.agent["y"] = nx, ny
        self.time += 0.1
        return {"action": "move", "x": round(self.agent["x"], 1),
                "y": round(self.agent["y"], 1), "blocked": blocked}

    def reach(self):
        """Try to touch a thing in front of the agent."""
        nearest = None
        best = float("inf")
        for thing in self.things:
            distance = thing.distance_to(self.agent["x"], self.agent["y"])
            if distance <= self.reach_radius + thing.radius and distance < best:
                nearest, best = thing, distance
        self.time += 0.1
        return {"action": "reach",
                "touched": nearest.ident if nearest is not None else None,
                "distance": round(best, 1) if nearest is not None else None}

    # -- observation -----------------------------------------------------

    def visible(self, field=math.pi * 0.75):
        """Things inside the forward cone, nearest first.  No pixels."""
        out = []
        for thing in self.things:
            dx = thing.x - self.agent["x"]
            dy = thing.y - self.agent["y"]
            angle = math.atan2(dy, dx)
            delta = (angle - self.agent["heading"] + math.pi) % (
                2.0 * math.pi) - math.pi
            if abs(delta) <= field / 2.0:
                out.append({"id": thing.ident,
                            "distance": round(math.hypot(dx, dy), 1),
                            "angle": round(delta, 3),
                            "color": thing.color})
        out.sort(key=lambda item: item["distance"])
        return out

    def render(self):
        """A BGR frame, the only thing an eye would get."""
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:] = self.BACKGROUND
        for thing in self.things:
            self._disc(frame, thing.x, thing.y, thing.radius, thing.color)
        # The agent is a short line from its centre, so heading is visible.
        x, y, heading = (self.agent["x"], self.agent["y"],
                         self.agent["heading"])
        self._line(frame, x, y, x + math.cos(heading) * 12.0,
                   y + math.sin(heading) * 12.0, self.AGENT, 2)
        self._disc(frame, x, y, 4.0, self.AGENT)
        return frame

    # -- drawing helpers -------------------------------------------------

    @staticmethod
    def _disc(frame, x, y, radius, color):
        height, width = frame.shape[:2]
        x0 = max(0, int(x - radius))
        x1 = min(width, int(x + radius) + 1)
        y0 = max(0, int(y - radius))
        y1 = min(height, int(y + radius) + 1)
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.ogrid[y0:y1, x0:x1]
        mask = (xx - x) ** 2 + (yy - y) ** 2 <= radius ** 2
        frame[y0:y1, x0:x1][mask] = color

    @staticmethod
    def _line(frame, x0, y0, x1, y1, color, thickness):
        steps = int(max(abs(x1 - x0), abs(y1 - y0)) * 2) + 1
        for i in range(steps + 1):
            t = i / float(steps)
            x = int(round(x0 + (x1 - x0) * t))
            y = int(round(y0 + (y1 - y0) * t))
            World._disc(frame, x, y, thickness, color)

    def state(self):
        """Everything needed to reproduce a step; not a memory."""
        return {"time": round(self.time, 2),
                "agent": {k: round(v, 3) for k, v in self.agent.items()},
                "things": [{"id": t.ident, "x": round(t.x, 1),
                            "y": round(t.y, 1)} for t in self.things]}
