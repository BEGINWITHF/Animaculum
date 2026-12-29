"""
Run the habitat without the HTTP host: a fast way to watch the room learn.

    python run_habitat.py --steps 120
    python run_habitat.py --steps 120 --frame room.png
    python run_habitat.py --steps 120 --data data/habitat --fresh

The loop is the same shape as `main.py --world`: one frame through
`SensorySystem`, one half second of the room's microphone through
`HostIngest`, then one action.  The brain never reads a button id or a
TV flag; those stay in `core.habitat`.
"""

import argparse
import os
import threading
import time

from core import statefile
from core.body import Body
from core.habitat import HabitatEye
from core.host_ingest import HostIngest
from core.imitation import ImitationLoop
from core.memory_pipeline import MemoryPipeline, visual_salience
from core.sensory import SensorySystem
from core.seeing import scene_key
from core.teacher import build_teacher, TeacherLoop
from core.teacher_voice import build_teacher_voice
from core.voice import Voice


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--data", default=os.path.join("data", "habitat"))
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--frame", default=None,
                        help="write the last first-person view to a PNG")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--tv-video", default=None,
                        help="play a local video file on the television")
    parser.add_argument("--phone-video", default=None,
                        help="play a local video file on the phone screen")
    args = parser.parse_args()

    data = args.data
    if args.fresh:
        data = os.path.join(data, time.strftime("run-%Y%m%d-%H%M%S"))
    os.makedirs(data, exist_ok=True)
    world_path = os.path.join(data, "world_state.json")
    eye = HabitatEye(state=statefile.load(world_path))
    eye.run_name = os.path.basename(data)
    media_feeds = []
    if args.tv_video:
        from core.media_feed import attach_video
        media_feeds.append((attach_video(eye.habitat, args.tv_video, "tv"),
                            "tv"))
    if args.phone_video:
        from core.media_feed import attach_video
        media_feeds.append((attach_video(eye.habitat, args.phone_video,
                                         "phone"), "phone"))

    senses = SensorySystem(os.path.join(data, "senses"))
    pipeline = MemoryPipeline(data_dir=os.path.join(data, "memory"),
                              policy={"min_salience": 0.15})
    body = Body()
    body.load(statefile.load(os.path.join(data, "body_state.json")))
    pipeline.body = body
    eye.body = body
    ingest = HostIngest(senses, pipeline, threading.RLock(),
                        learn=lambda *a, **k: None)
    voice = Voice()
    imitation = ImitationLoop()
    teacher_loop = TeacherLoop(build_teacher(), period_s=3.0)
    teacher_voice = build_teacher_voice()
    said = 0
    answer = {}

    for step in range(args.steps):
        for feed, target in media_feeds:
            feed.apply(eye.habitat, target=target, now=eye.habitat.time)
        result = senses.see_frame(eye.see(), source="world")
        analysis = result.get("analysis") or {}
        what = analysis.get("what") or []
        entry = pipeline.record(
            "seeing", {"what": what},
            salience=visual_salience(senses.seeing.last_induction,
                                     senses.seeing.known_objects),
        )
        if entry is None:
            senses.seeing.undo_last()

        action = teacher_loop.consider(eye.habitat.teacher_observation(),
                                       eye.habitat.time)
        if action:
            eye.habitat.teacher_action(action, teacher_voice)

        answer = ingest("sound", eye.hear(0.5).tobytes(),
                        {"device": "room", "sample_rate": eye.rate,
                         "channels": 1})

        action = eye.act(analysis)

        imitation_calls = []
        if answer and not answer.get("self"):
            imitation_calls = imitation.consider(
                senses.words, voice, answer.get("heard_units") or [],
                time.time(), body)

        # OPEN-57: name the attended thing, not the whole-frame category set.
        scene = scene_key(senses.seeing)
        calls = imitation_calls or ([] if pipeline.asleep else
                                    voice.name(senses.words, scene, time.time(),
                                               body, scene_at=getattr(
                                                   senses.seeing,
                                                   "last_induction_at", 0.0)))
        if calls:
            for command in calls:
                if command.get("cmd") == "say" and command.get("f1"):
                    senses.words.expect_self(command["f1"], command["f2"],
                                             time.time(), window=5.0)
            eye.speak(calls)
            said += 1

        if not args.quiet and (step % 10 == 0 or calls):
            tag = ("IMITATE %s" % calls[0].get("f1")) if imitation_calls else (
                ("SAY %s" % calls[0].get("f1")) if calls else "")
            print("step %3d  %-7s  tv %-3s phone %-3s  units %d  %s"
                  % (step, action,
                     "on" if eye.habitat.tv_on else "off",
                     "on" if eye.habitat.phone_on else "off",
                     len(senses.words.templates), tag))

    statefile.save(world_path, eye.state())
    for feed, _target in media_feeds:
        feed.close()
    # A short run still has to persist the memory ledger, not only the
    # senses; the evaluator reads these counters (M6, 2026-12-19).
    pipeline.save()
    statefile.save(os.path.join(data, "body_state.json"), body.state())
    senses._save_state(force=True)
    print("\n%s" % eye.state())
    print("actions %d  said %d  units %d  pairs %d  heard %s"
          % (args.steps, said, len(senses.words.templates),
             len(senses.words.pairs), answer.get("recorded")))
    print("imitation %s" % imitation.stats())
    print("teacher %s" % (teacher_loop.teacher.stats()
                          if hasattr(teacher_loop.teacher, "stats")
                          else "scripted"))
    if args.frame:
        import cv2
        cv2.imwrite(args.frame, cv2.cvtColor(eye.see(), cv2.COLOR_RGB2BGR))
        print("view: %s" % args.frame)


if __name__ == "__main__":
    main()
