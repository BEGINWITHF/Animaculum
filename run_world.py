"""
Drive the minimal world through the bot's own eye.

This is the second step of `M2`: the world's first-person frames go through
`SensorySystem.see_frame`, every memorised frame is recorded like any other
sight, and the next action is chosen from what the eye attended to - not from
the world's object list.  The policy is still hand-written; affordance
competition and a forward model come next.

Run:
    python run_world.py --steps 120
    python run_world.py --steps 120 --frame view.png --map map.png
"""

import argparse
import os
import time

import numpy as np

from core.body import Body
from core.memory_pipeline import MemoryPipeline, visual_salience
from core.sensory import SensorySystem
from core.world import World


def centre_fill(frame):
    """
    How much of the middle of the view is neither wall nor background.

    A pre-attentive proximity cue: a thing that fills the centre is close.
    No distance is read from the world, only from the picture.
    """
    width = frame.shape[1]
    strip = frame[:, int(width * 0.40):int(width * 0.60)].astype(int)
    background = np.array(World.BACKGROUND, dtype=int)
    wall = np.array(World.WALL, dtype=int)
    not_background = np.abs(strip - background).sum(axis=2) > 12
    not_wall = np.abs(strip - wall).sum(axis=2) > 12
    return float((not_background & not_wall).mean())


def steer(frame, attention, step, cooldown=0):
    """Turn toward the attended column, move while it is small, reach when close."""
    width = frame.shape[1]
    if cooldown > 0:
        return ("turn", 1.0)          # look somewhere else after a reach
    attention = attention or {}
    centre = attention.get("center")
    strength = float(attention.get("strength") or 0.0)
    if centre is None or strength < 0.20:
        # Nothing is salient: wander, but do not steer at the (0, 0) that
        # minMaxLoc returns for a flat wall.
        return ("move",) if step % 5 else ("turn", 1.0)
    offset = centre[0] - width / 2.0
    if abs(offset) > width * 0.15:
        return ("turn", 1.0 if offset > 0 else -1.0)
    if centre_fill(frame) > 0.35 or step % 9 == 8:
        return ("reach",)
    return ("move",)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--data", default=os.path.join("data", "world"))
    parser.add_argument("--frame", default=None,
                        help="write the last first-person view to a PNG")
    parser.add_argument("--map", default=None,
                        help="write the last top-down map to a PNG")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    world = World()
    senses = SensorySystem(data_dir=args.data)
    pipeline = MemoryPipeline(data_dir=os.path.join(args.data, "memory"))
    body = Body()
    pipeline.body = body

    touched = []
    kept = dropped = 0
    cooldown = 0
    actions = {"turn": 0, "move": 0, "reach": 0}
    for step in range(args.steps):
        frame = world.render()
        result = senses.see_frame(frame, source="world")
        analysis = result.get("analysis") or {}
        what = analysis.get("what") or []
        entry = pipeline.record(
            "seeing", {"what": what},
            salience=visual_salience(senses.seeing.last_induction,
                                     senses.seeing.known_objects),
            attention=senses.seeing.focus_level,
        )
        if entry is None:
            senses.seeing.undo_last()
            dropped += 1
        else:
            kept += 1

        attention = analysis.get("attention")
        action = steer(frame, attention, step, cooldown)
        cooldown = max(0, cooldown - 1)
        actions[action[0]] += 1
        if action[0] == "turn":
            world.turn(action[1])
        elif action[0] == "move":
            outcome = world.move()
            if outcome["blocked"] is not None:
                action = ("turn", 1.0)
                actions["move"] -= 1
                actions["turn"] += 1
                world.turn(1.0)
        else:
            outcome = world.reach()
            cooldown = 5
            if outcome["touched"] is not None and \
                    outcome["touched"] not in touched:
                touched.append(outcome["touched"])

        if not args.quiet and step % 10 == 0:
            centre = (attention or {}).get("center")
            strength = (attention or {}).get("strength")
            print("step %3d  centre %-12s  s %.2f  %-6s  things %d  kept %d"
                  % (step, centre, float(strength or 0.0), action[0],
                     len(senses.seeing.known_objects), kept))

    print("\ntouched %s" % touched)
    print("actions %s" % actions)
    print("seen %d  kept %d  dropped %d  categories %d"
          % (args.steps, kept, dropped, len(senses.seeing.known_objects)))
    if args.frame:
        import cv2
        cv2.imwrite(args.frame, world.render())
        print("view: %s" % args.frame)
    if args.map:
        import cv2
        cv2.imwrite(args.map, world.render_map())
        print("map: %s" % args.map)


if __name__ == "__main__":
    main()
