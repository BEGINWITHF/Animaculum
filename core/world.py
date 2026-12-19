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
import time

import numpy as np

from core.forward import FEATURE_DIM, ForwardModel, frame_feature
from core.policy import ActionChooser, FixationalEyeMovements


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
    WALL = (52, 52, 52)

    def __init__(self, width=320, height=240, reach=34.0, speed=14.0,
                 turn_step=0.35, fovea_radius=0.20, fovea_blur=8):
        self.width = int(width)
        self.height = int(height)
        self.reach_radius = float(reach)
        self.speed = float(speed)
        self.turn_step = float(turn_step)
        # Acuity falls away from the centre of gaze (Strasburger et al.
        # 2011; Rosenholtz 2016).  The periphery is blurred, not thrown
        # away, so movement there can still catch the eye.
        self.fovea_radius = float(fovea_radius)
        self.fovea_blur = max(2, int(fovea_blur))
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
        if blocked is None and nx == self.agent["x"] and ny == self.agent["y"]:
            blocked = "wall"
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

    def render(self, fovea=True, fovea_center=None):
        """
        What the agent sees: a first-person view, not a map.

        A top-down map would let the eye see the agent and every thing at
        once, which is not what an eye is for.  Each column is one ray; the
        nearest thing (or wall) along it becomes a vertical strip, higher as
        it gets closer.  No labels, no text, no stored picture (IO-5).
        """
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:] = self.BACKGROUND
        horizon = self.height // 2
        fov = math.pi * 0.5
        for column in range(self.width):
            angle = (self.agent["heading"] - fov / 2.0
                     + (column + 0.5) / self.width * fov)
            hit = self._ray(angle)
            if hit is None:
                continue
            distance, color = hit
            if color is None:                      # a wall
                height = self.height
                color = self.WALL
            else:
                height = int(min(self.height,
                                 self.height * (12.0 / max(distance, 6.0))))
                shade = max(0.25, min(1.0, 1.0 - distance / 420.0))
                color = tuple(int(c * shade) for c in color)
            top = max(0, horizon - height // 2)
            bottom = min(self.height, horizon + height // 2)
            frame[top:bottom, column] = color
        if fovea:
            frame = self._foveate(frame, fovea_center)
        return frame

    def _foveate(self, frame, centre=None):
        """Blur the periphery, leave the centre of gaze sharp."""
        import cv2

        height, width = frame.shape[:2]
        small = cv2.resize(
            frame, (max(1, width // self.fovea_blur),
                    max(1, height // self.fovea_blur)),
            interpolation=cv2.INTER_AREA)
        blurred = cv2.resize(small, (width, height),
                             interpolation=cv2.INTER_LINEAR)
        if centre is None:
            centre = (width / 2.0, height / 2.0)
        yy, xx = np.mgrid[0:height, 0:width]
        radius = max(1.0, self.fovea_radius * width)
        distance = np.hypot(xx - float(centre[0]),
                            yy - float(centre[1])) / radius
        mask = np.clip(2.0 - distance, 0.0, 1.0)[:, :, None]
        return (frame * mask + blurred * (1.0 - mask)).astype(np.uint8)

    def render_map(self):
        """A top-down map, for the operator and for tests - not for the eye."""
        frame = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        frame[:] = self.BACKGROUND
        for thing in self.things:
            self._disc(frame, thing.x, thing.y, thing.radius, thing.color)
        x, y, heading = (self.agent["x"], self.agent["y"],
                         self.agent["heading"])
        self._line(frame, x, y, x + math.cos(heading) * 12.0,
                   y + math.sin(heading) * 12.0, self.AGENT, 2)
        self._disc(frame, x, y, 4.0, self.AGENT)
        return frame

    def _ray(self, angle):
        """Nearest thing or wall along one ray: (distance, color or None)."""
        dx, dy = math.cos(angle), math.sin(angle)
        ox, oy = self.agent["x"], self.agent["y"]
        best = float("inf")
        color = None
        for thing in self.things:
            fx, fy = thing.x - ox, thing.y - oy
            b = fx * dx + fy * dy
            c = fx * fx + fy * fy - thing.radius * thing.radius
            disc = b * b - c
            if disc < 0:
                continue
            distance = b - math.sqrt(disc)
            if 0 < distance < best:
                best, color = distance, thing.color
        # Walls: the frame is a room, so no ray escapes.
        for bound, origin, direction in ((0.0, ox, dx),
                                         (self.width - 1.0, ox, dx),
                                         (0.0, oy, dy),
                                         (self.height - 1.0, oy, dy)):
            if abs(direction) < 1e-9:
                continue
            distance = (bound - origin) / direction
            if 0 < distance < best:
                best, color = distance, None
        if best == float("inf"):
            return None
        return best, color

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

def list_runs(root):
    """
    The timestamped world runs under `root`, newest name last.

    A run is a directory whose name starts with `run-`; nothing else in the
    data root is a life.  Age is the directory's mtime, which is a file-system
    fact, not a memory.
    """
    import os

    if not os.path.isdir(root):
        return []
    runs = []
    for name in sorted(os.listdir(root)):
        path = os.path.join(root, name)
        if os.path.isdir(path) and name.startswith("run-"):
            runs.append({"name": name, "path": path,
                         "age_s": round(time.time() - os.path.getmtime(path),
                                        1)})
    return runs


def prune_runs(root, keep=5, dry_run=False):
    """
    Remove old `run-*` directories under `root`, keeping the newest `keep`.

    Only directories whose name starts with `run-` are candidates; anything
    else in the data root is left untouched.  Returns the removed run names
    (on a dry run, the names that would be removed).
    """
    import os
    import shutil

    keep = max(0, int(keep))
    runs = list_runs(root)
    if len(runs) <= keep:
        return []
    doomed = runs[:len(runs) - keep]
    removed = []
    for run in doomed:
        path = run["path"]
        name = run["name"]
        if not os.path.isdir(path) or not name.startswith("run-"):
            continue
        if not dry_run:
            shutil.rmtree(path)
        removed.append(name)
    return removed


def resolve_run(root, name):
    """
    The path of an existing run named `name` under `root`, or None.

    `--world-resume NAME` used to join any name and silently create a new
    run when it was mistyped.  Buys a check, not a new memory: a name is
    only one of the `run-*` directories `list_runs` can show, and a path
    separator is never allowed.
    """
    import os

    text = str(name or "")
    if not text or text != os.path.basename(text) or not text.startswith("run-"):
        return None
    path = os.path.join(str(root), text)
    return path if os.path.isdir(path) else None


class WorldEye:
    """
    The eye and the hand for the virtual world, in one object `main.py` can
    use where `CameraInput` sits.

    `see()` returns the current frame; `act(analysis)` chooses one action from
    that frame's attention and applies it, then advances the frame and teaches
    the forward model the consequence.  The chooser and the model are the ones
    from `core.policy` / `core.forward`; nothing here reads `world.visible()`.
    """

    def __init__(self):
        self.world = World()
        self.available = True
        # Gaze offset from the screen centre, in pixels.  A saccade moves the
        # fovea within the view; turning moves the whole head (2026-11-02).
        self.gaze = [0.0, 0.0]
        self.fixation = FixationalEyeMovements()
        self.frame = self.world.render(fovea_center=self._gaze_point())
        self.forward = ForwardModel(dim=FEATURE_DIM)
        self.chooser = ActionChooser(width=self.world.width)
        self.body = None          # set by the host in --world mode
        self.touched = []
        # Strict action success: every reach is one attempt, and it succeeds
        # only when the world reports a thing inside reach.  These are live
        # operator read-outs, not senses or memory (OPEN-66, 2026-12-20).
        self.reach_attempts = 0
        self.reach_successes = 0
        self.move_attempts = 0
        self.move_successes = 0
        self.turn_attempts = 0
        self.turn_successes = 0
        self.steps = 0
        self.started = time.time()
        self.run_name = None      # set by the host from --world-data

    def _gaze_point(self):
        return self.fixation.center(
            self.world.width / 2.0 + self.gaze[0],
            self.world.height / 2.0 + self.gaze[1])

    def saccade(self, dx, dy):
        """Move the fovea within the view, without turning the body."""
        limit_x = self.world.width * 0.25
        limit_y = self.world.height * 0.25
        self.gaze[0] = max(-limit_x, min(limit_x, self.gaze[0] + float(dx)))
        self.gaze[1] = max(-limit_y, min(limit_y, self.gaze[1] + float(dy)))
        return tuple(round(value, 1) for value in self.gaze)

    def see(self):
        """The frame the eye would get now."""
        return self.frame

    def act(self, analysis=None):
        """One action from what was attended, then the next frame."""
        attention = (analysis or {}).get("attention")
        before = frame_feature(self.frame)
        action = self.chooser.choose(self.frame, attention, self.forward)
        if action == "turn":
            self.turn_attempts += 1
            self.turn_successes += 1
            self.world.turn(self.chooser.side)
        elif action == "saccade":
            self.saccade(*self.chooser.saccade)
        elif action == "move":
            self.move_attempts += 1
            outcome = self.world.move()
            if outcome["blocked"] is not None:
                action = "turn"
                self.world.turn(self.chooser.side)
            else:
                self.move_successes += 1
        else:
            outcome = self.world.reach()
            self.reach_attempts += 1
            if outcome["touched"] is not None:
                self.reach_successes += 1
                if outcome["touched"] not in self.touched:
                    self.touched.append(outcome["touched"])
        self.chooser.used(action)
        if action in ("turn", "saccade"):
            self.fixation.reset()
        else:
            self.fixation.advance()
        self.frame = self.world.render(fovea_center=self._gaze_point())
        error = self.forward.observe(
            before, action, frame_feature(self.frame))
        if self.body is not None:
            self.body.action_surprise(error)
        self.steps += 1
        return action

