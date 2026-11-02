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

from core.body import Body
from core.forward import FEATURE_DIM, ForwardModel, frame_feature
from core.memory_pipeline import MemoryPipeline, visual_salience
from core.policy import ActionChooser
from core.sensory import SensorySystem
from core.world import World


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
    actions = {"turn": 0, "move": 0, "reach": 0}
    forward = ForwardModel(dim=FEATURE_DIM)
    chooser = ActionChooser(width=world.width)
    frame = world.render()
    for step in range(args.steps):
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
        before = frame_feature(frame)
        action = chooser.choose(frame, attention, forward)
        actions[action] += 1
        if action == "turn":
            world.turn(chooser.side)
        elif action == "move":
            outcome = world.move()
            if outcome["blocked"] is not None:
                action = "turn"
                actions["move"] -= 1
                actions["turn"] += 1
                world.turn(chooser.side)
        else:
            outcome = world.reach()
            if outcome["touched"] is not None and \
                    outcome["touched"] not in touched:
                touched.append(outcome["touched"])
        chooser.used(action)

        # The action has happened; the next picture is the consequence, and
        # the forward model learns from the difference (Wolpert et al. 1998).
        frame = world.render()
        error = forward.observe(before, action, frame_feature(frame))
        body.action_surprise(error)

        if not args.quiet and step % 10 == 0:
            centre = (attention or {}).get("center")
            strength = (attention or {}).get("strength")
            error = forward.mean_error() or 0.0
            print("step %3d  centre %-12s  s %.2f  %-6s  things %d  kept %d"
                  "  fwd %.4f"
                  % (step, centre, float(strength or 0.0), action,
                     len(senses.seeing.known_objects), kept, error))

    print("\ntouched %s" % touched)
    print("actions %s" % actions)
    print("seen %d  kept %d  dropped %d  categories %d"
          % (args.steps, kept, dropped, len(senses.seeing.known_objects)))
    print("forward error: %s" % {
        action: (round(forward.mean_error(action), 4)
                 if forward.mean_error(action) is not None else None)
        for action in sorted(actions)})
    print("curiosity %.3f" % body.curiosity())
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
