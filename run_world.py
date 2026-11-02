"""
Drive the minimal world with a hand-written policy.

This is not the bot's action selection yet - it is the harness that proves
the world, the eye and the actions fit together.  `M2` will replace
`choose()` with affordance competition and a forward model.

Run:
    python run_world.py --steps 200
"""

import argparse
import math

from core.world import World


def choose(world, done=()):
    """Turn toward the nearest thing, move to it, reach.  Returns an action."""
    seen = [item for item in world.visible() if item["id"] not in done]
    if not seen:
        return ("turn", 1.0)
    nearest = seen[0]
    if nearest["distance"] <= world.reach_radius + 12.0:
        return ("reach",)
    # Turn until the thing is inside one turn step; a finer threshold would
    # oscillate around it, because `turn` always moves by a whole step.
    if abs(nearest["angle"]) > world.turn_step + 0.02:
        return ("turn", 1.0 if nearest["angle"] > 0 else -1.0)
    return ("move",)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--x", type=float, default=None)
    parser.add_argument("--y", type=float, default=None)
    parser.add_argument("--heading", type=float, default=None)
    parser.add_argument("--frame", default=None,
                        help="write the final view to a PNG (a test artifact)")
    args = parser.parse_args()

    world = World()
    if args.x is not None:
        world.agent["x"] = args.x
    if args.y is not None:
        world.agent["y"] = args.y
    if args.heading is not None:
        world.agent["heading"] = args.heading

    touched = []
    blocked = 0
    turns = moves = reaches = 0
    for step in range(args.steps):
        action = choose(world, touched)
        if action[0] == "turn":
            turns += 1
            world.turn(action[1])
        elif action[0] == "move":
            moves += 1
            result = world.move()
            if result["blocked"] is not None:
                blocked += 1
        else:
            reaches += 1
            result = world.reach()
            if result["touched"] is not None and \
                    result["touched"] not in touched:
                touched.append(result["touched"])
                print("step %d: touched %d at %.1f"
                      % (step, result["touched"], result["distance"]))

        if step % 20 == 0:
            pose = world.state()["agent"]
            print("step %d: (%.1f, %.1f) heading %.2f  visible %s"
                  % (step, pose["x"], pose["y"], pose["heading"],
                     [item["id"] for item in world.visible()]))
        if len(touched) == len(world.things):
            break

    print("\ntouched %s" % touched)
    print("turn %d  move %d  reach %d  blocked %d  time %.1f"
          % (turns, moves, reaches, blocked, world.time))
    if args.frame:
        import cv2
        cv2.imwrite(args.frame, world.render())
        print("frame: %s" % args.frame)


if __name__ == "__main__":
    main()
