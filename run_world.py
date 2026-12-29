"""
Drive the minimal world through the bot's own eye.

The world's first-person frames go through `SensorySystem.see_frame`, every
memorised frame is recorded like any other sight, and `WorldEye` chooses the
next action from what the eye attended to - not from the world's object list.
The policy is still hand-written (`core.policy`); affordance competition and a
forward model are in place, and the model runs in shadow.

Run:
    python run_world.py --steps 120
    python run_world.py --steps 120 --frame view.png --map map.png
"""

import argparse
import os

from core.body import Body
from core.memory_pipeline import MemoryPipeline, visual_salience
from core.sensory import SensorySystem
from core.world import WorldEye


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

    eye = WorldEye()
    senses = SensorySystem(data_dir=args.data)
    pipeline = MemoryPipeline(data_dir=os.path.join(args.data, "memory"))
    body = Body()
    pipeline.body = body
    eye.body = body

    kept = dropped = 0
    actions = {"turn": 0, "saccade": 0, "move": 0, "reach": 0}
    frame = eye.see()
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

        action = eye.act(analysis)
        actions[action] = actions.get(action, 0) + 1
        frame = eye.see()

        if not args.quiet and step % 10 == 0:
            centre = (analysis.get("attention") or {}).get("center")
            print("step %3d  centre %-12s  %-7s  gaze %s  things %d  kept %d"
                  "  fwd %.4f"
                  % (step, centre, action, eye.gaze,
                     len(senses.seeing.known_objects), kept,
                     eye.forward.mean_error() or 0.0))

    print("\ntouched %s" % eye.touched)
    print("actions %s" % actions)
    print("gaze %s" % (eye.gaze,))
    print("seen %d  kept %d  dropped %d  categories %d"
          % (args.steps, kept, dropped, len(senses.seeing.known_objects)))
    print("forward error: %s" % {
        action: (round(eye.forward.mean_error(action), 4)
                 if eye.forward.mean_error(action) is not None else None)
        for action in sorted(actions)})
    print("curiosity %.3f" % body.curiosity())
    # The world driver keeps its own memory ledger too; save it like the
    # senses so a finished run is inspectable (M6, 2026-12-19).
    pipeline.save()
    senses._save_state(force=True)
    if args.frame:
        import cv2
        cv2.imwrite(args.frame, eye.see())
        print("view: %s" % args.frame)
    if args.map:
        import cv2
        cv2.imwrite(args.map, eye.world.render_map())
        print("map: %s" % args.map)


if __name__ == "__main__":
    main()
