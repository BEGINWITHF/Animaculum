"""
Pure AI - Sensory Experience Only
The AI experiences the world ONLY through hearing and seeing
No text input, no text output - like a real human baby
"""

import cv2
import numpy as np
import os
import time
import sys
import subprocess
import threading
from datetime import datetime
from core.sensory import SensorySystem
from core.pure_learning import PureLearningSystem
from core.memory_pipeline import MemoryPipeline, visual_salience, audio_salience
from core.parameters import VOICE_TTL_S
from core import parameters as P
from core.host_ingest import HostIngest
from core.imitation import ImitationLoop
from core.teacher import build_teacher, TeacherLoop
from core.teacher_voice import build_teacher_voice
from core.uplink import ObservationServer, API_VERSION
from core import control as control_panel
from core import statefile
from core import voice_identity
from core.body import Body
from core.voice import Voice
from core.seeing import scene_key
from core import hardware
import uplink_config

# Initialize systems
senses = SensorySystem()
brain = PureLearningSystem()
pipeline = MemoryPipeline()

# The operator's stop button, and the only thing that ends the main loop
# cleanly.  A `while True` meant the only exits were Ctrl+C and a kill, and a
# kill skips the save in `finally` - which is how a day of sensing can vanish.
STOP_EVENT = threading.Event()

# How often the memory ledger is written without a sleep pass behind it.
# See the comment in the loop for why ten minutes and why it is a guess.
SAVE_INTERVAL_S = 600.0

# How long the panel may call a device "live" after its last observation.
# This is display policy, not a memory rule and not a psychological quantity;
# it lives here so the JS does not carry a second magic number.
DEVICE_STALE_S = 90.0

# STEP-2 / CAP-6: the uplink server runs on its own thread and shares this
# brain with the sensing loop.  Everything that touches the three memory
# layers, the sensory ledgers or the state files they write goes through
# here, on both threads, so one is never mid-sleep while the other records.
INGEST_LOCK = threading.RLock()


def arm_self_voice(senses, commands):
    """
    Arm the self-hearing window when a device takes a `say` command.

    CAP-11 stage 3: the mouth should not be filed as something the world
    said.  The window has to start when playback starts, and that moment is
    the device's poll - not the host's queue, which can be a whole poll
    interval earlier (2026-10-31).
    """
    for command in commands or []:
        if command.get("cmd") == "say" and command.get("f1"):
            senses.words.expect_self(command["f1"], command["f2"],
                                     time.time(), window=5.0)


def register_stores(pipeline, senses, brain):
    """
    Attach every long term store to the memory pipeline.

    Each store must expose forget() that really deletes - a store which only
    lowers a strength value never forgets anything.
    """
    pipeline.register(
        "hearing",
        # IO-6 (2026-10-29): hearing has nothing left to strengthen during
        # sleep - the word-keyed ledger that `consolidate_auditory_memory`
        # raised and decayed went out with the rest of the text path.  What
        # hearing keeps is pruned by the same forget hook as everything else.
        forget=senses.hearing.forget_pass,
    )
    pipeline.register(
        "seeing",
        # DATA-5 (2026-10-29): no consolidate pass.  What it did was lower a
        # strength number that is no longer stored, and a pass whose whole
        # job is multiplying a score never deletes anything.
        forget=senses.seeing.forget_pass,
    )
    pipeline.register("learning", forget=brain.forget_pass)
    pipeline.register("sensory", forget=senses.forget_pass)
    # 2026-10-31: the vocabulary forgets like everything else.  A word that
    # has not been heard for months goes; hearing it again rehearses it.
    pipeline.register("words", forget=senses.words.forget_pass)

class MicrophoneInput:
    """Handles microphone input for hearing"""
    def __init__(self):
        self.available = False
        try:
            import pyaudio
            self.pyaudio = pyaudio
            self.audio = pyaudio.PyAudio()
            self.chunk = 1024
            self.format = pyaudio.paInt16
            self.channels = 1
            self.rate = 44100
            self.available = True
        except ImportError:
            print("pyaudio not installed. Install with: pip install pyaudio")
    
    def listen(self, duration=2):
        """Listen for sounds"""
        if not self.available:
            return None
        
        try:
            stream = self.audio.open(format=self.format,
                                   channels=self.channels,
                                   rate=self.rate,
                                   input=True,
                                   frames_per_buffer=self.chunk)
            
            frames = []
            for _ in range(0, int(self.rate / self.chunk * duration)):
                data = stream.read(self.chunk)
                frames.append(data)
            
            stream.stop_stream()
            stream.close()
            
            # Convert to numpy array
            audio_data = np.frombuffer(b''.join(frames), dtype=np.int16)
            
            # Analyze sound
            volume = np.abs(audio_data).mean() / 32768.0
            return {"volume": float(volume), "data": audio_data}
        except Exception as e:
            return None

class CameraInput:
    """Handles camera input for seeing"""
    def __init__(self):
        self.available = False
        try:
            cap = cv2.VideoCapture(0)
            if cap.isOpened():
                self.available = True
                cap.release()
        except:
            pass
    
    def capture(self):
        """Capture a frame"""
        if not self.available:
            return None
        
        try:
            cap = cv2.VideoCapture(0)
            ret, frame = cap.read()
            cap.release()
            if ret:
                return frame
        except:
            pass
        return None


def sense_once(camera, mic):
    """
    One pass of both senses, then a sleep check if one is due.

    Everything the brain touches runs under INGEST_LOCK, because the uplink
    server feeds the same pipeline from its own thread: the three memory
    layers, the sensory ledgers and every state file they write are shared,
    and one thread must not be mid-sleep while the other records a frame.
    """
    with INGEST_LOCK:
        # 1. SEE - Camera captures environment
        if getattr(camera, "world", None) is not None:
            # Virtual world (M2): the eye gets a rendered frame, and after it
            # has been perceived the same object chooses one action.  Nothing
            # here reads the world's object list (2026-11-02).
            frame = camera.see()
            result = senses.see_frame(frame, source="world")
        elif camera.available:
            # SensorySystem opens the camera and analyses the frame itself,
            # so there is no second capture here - one frame per cycle.
            result = senses.see_camera()
        else:
            result = None

        # Salience gate (CAP-7): the host decides what is worth
        # keeping, a frame with nothing new is not memorised
        if result and "analysis" in result:
            what = result["analysis"].get("what") or []
            entry = pipeline.record(
                "seeing",
                # The whole observation is its perceptual representation:
                # a flat list of numbers, ordered by priority, with no
                # key anywhere in it (DATA-7, Q1).  Never sorted - the
                # order is the content.
                {"what": what},
                salience=visual_salience(
                    senses.seeing.last_induction,
                    senses.seeing.known_objects,
                ),
            )

            # The input half of STEP-2 (OPEN-10).  Until this, the loop
            # only slept - perception never reached learning, which is
            # what OPEN-10 found and then parked.  It learns from a
            # frame that was memorised and from no other: the one gate
            # decides both, so a frame too dull to remember is too dull
            # to learn from, and there is no second threshold anywhere.
            #
            # The sequence is `last_induction`, not `what`.  Those are
            # the ledger keys the regions joined, in the order the
            # frame's contents caught the eye - a key is a content-free
            # index, which is exactly what OPEN-21 C ruled an episodic
            # index to be (Quest L10), and the order is the priority
            # order fixed by OPEN-21 A.  No word, and no number standing
            # for a thing.
            if entry is None:
                # Perception runs before the gate (the salience came
                # from it), so a frame the gate threw away has already
                # touched the category ledger.  Put that back: a
                # sleeping bot must not learn from what it refuses to
                # remember (PIPE-4, IO-6).
                senses.seeing.undo_last()
            brain.learn_from(entry, senses.seeing.last_induction,
                             surprise=pipeline.last_error)

            if getattr(camera, "world", None) is not None:
                # One action per perceived frame; the action's outcome is
                # the next frame, and the forward model learns from the
                # difference (M2, 2026-11-02).
                camera.act(result.get("analysis") or {})

        # 2. HEAR - Microphone captures sounds
        if mic.available:
            sound = mic.listen(duration=1)
            # A real room always has a noise floor and the bot cannot avoid
            # hearing it (2026-10-31).  Only a digitally silent buffer is
            # skipped; whether the room tone is worth remembering is the
            # gate's decision below, not this branch's.
            if sound and sound.get("data") is not None and \
                    np.any(sound.get("data")):
                # OPEN-22: hear the samples, not a volume number.  The old
                # line handed `hear_sound("sound")` a constant string that
                # was never audio, and wrote {"volume_band": ...} - one
                # integer with no symbol in it, which neither DATA-5 nor any
                # learning system could use.  The path is left in place for
                # IO-6 to settle; nothing in the loop calls it now.
                volume = sound["volume"]
                sensed = senses.hear_samples(
                    sound.get("data"), getattr(mic, "rate", 44100))
                what = (sensed or {}).get("what") or []

                # OPEN-24/25: the body answers to hearing, not to memory.
                body_now = getattr(pipeline, "body", None)
                if body_now is not None and what:
                    body_now.heard(what[0],
                                   tonality=senses.hearing.tonality())

                # One gate for both senses and one rule behind it:
                # memorise first, learn only from what was memorised.
                entry = pipeline.record(
                    "hearing",
                    {"what": what},
                    salience=audio_salience(volume),
                    # D4's second half: while attention is elsewhere, a
                    # change in what is being heard does not break the event
                    # it sits in (Sussman 2017 L43 - the second deviant
                    # "did not elicit MMN" while ignored; L46 - within-stream
                    # event formation, not segregation, is what attention
                    # precludes).  Focus decides that and nothing else.
                    attention=senses.hearing.focus_level,
                    duration_s=float(len(sound.get("data"))) / float(
                        getattr(mic, "rate", 44100)),
                )
                if entry is None:
                    # Same rule as the eye above (PIPE-4, IO-6).
                    senses.hearing.undo_last()
                else:
                    if getattr(senses, "words", None) is not None:
                        # CAP-11: learn words only from what was memorised.
                        # OPEN-57: the referent is the category attention is
                        # on, not every category present in the frame.
                        scene = scene_key(senses.seeing)
                        senses.words.observe(sound.get("data"),
                                             getattr(mic, "rate", 44100), scene)
                brain.learn_from(entry, senses.hearing.last_induction,
                                 surprise=pipeline.last_error)

        # 3. SLEEP WHEN DUE - one pass, never blocks the sensing loop.
        # OPEN-12: `due()` is Process S crossing a circadian-modulated
        # threshold, or a 90-minute sleep cycle while already asleep.
        if pipeline.due():
            report = pipeline.sleep(reason="scheduled")
            print()
            print(f"  {report['state']}: {report['transition']} "
                  f"pressure={report['pressure']} "
                  f"replayed={report['replayed']} "
                  f"dropped={report['dropped_below_threshold']} "
                  f"recent={report['recent_out']} "
                  f"episodes={report['episodes']}")


def start_uplink():
    """
    Bring up the CAP-5 HTTP uplink, or explain why not and carry on.

    Two ways to end up disabled: the port cannot be bound, or the token is
    still the placeholder from the example file.  Both are operator fixes,
    and neither should take the bot down with it - it is meant to be resident
    24/7 (GOAL-2), so local sensing keeps running either way.
    """
    cfg = None
    try:
        cfg = uplink_config.load()
    except (OSError, ValueError) as exc:
        # A hand-edited file with a trailing comma must not stop the bot.
        print("Uplink:  DISABLED - cannot read configs/uplink.json (%s)" % exc)
        return None

    if cfg["token"] in uplink_config.PLACEHOLDER_TOKENS:
        print("Uplink:  DISABLED - %r is a placeholder token" % cfg["token"])
        print("         put a random string in configs/uplink.json, or delete")
        print("         the file so a real one gets generated")
        return None

    ingest = HostIngest(senses, pipeline, INGEST_LOCK, learn=brain.learn_from)
    server = ObservationServer(
        ingest,
        bind=cfg["bind"],
        port=cfg["port"],
        token=cfg["token"],
        ttl_s=VOICE_TTL_S,
    )
    try:
        host, port = server.start()
    except (OSError, ValueError) as exc:
        print("Uplink:  DISABLED - %s" % exc)
        print("         fix configs/uplink.json and restart")
        return None

    print("Uplink:  %s:%s  POST /%s/observations" % (host, port, API_VERSION))
    print("         set `host` in each device's copy of configs/uplink.json")
    server.ingest = ingest
    return server


_GPU_CACHE = {"at": 0.0, "value": {"available": False}}


def gpu_status():
    """
    The host's GPU, if it has one.

    The panel runs on the machine that does the thinking, so "remote GPU" is
    this machine's GPU seen from the operator's browser.  `nvidia-smi` is
    asked once every five seconds; a machine without it answers
    `{"available": false}` instead of pretending.  # ASSUMPTION: five seconds
    is a panel refresh, not a measurement.
    """
    now = time.time()
    if now - _GPU_CACHE["at"] < 5.0:
        return _GPU_CACHE["value"]

    value = {"available": False}
    query = ("name,utilization.gpu,memory.used,memory.total,"
             "temperature.gpu,power.draw")
    try:
        flags = 0x08000000 if os.name == "nt" else 0     # CREATE_NO_WINDOW
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=" + query,
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3, creationflags=flags)
        line = (done.stdout or "").strip().splitlines()
        if done.returncode == 0 and line:
            parts = [item.strip() for item in line[0].split(",")]

            def number(text):
                try:
                    return float(text)
                except (TypeError, ValueError):
                    return None

            used, total = number(parts[2]), number(parts[3])
            value = {
                "available": True,
                "name": parts[0],
                "util_percent": number(parts[1]),
                "memory_used_mb": used,
                "memory_total_mb": total,
                "memory_percent": (100.0 * used / total
                                   if used is not None and total else None),
                "temperature_c": number(parts[4]),
                "power_w": number(parts[5]),
                "at": round(now, 1),
            }
    except (OSError, subprocess.SubprocessError):
        pass
    _GPU_CACHE.update({"at": now, "value": value})
    return value


class Operator:
    """
    What the control panel is allowed to ask, and nothing more.

    Three verbs, because each one has to be defensible:

        status  reading the body - state, pressure, counters, what is held.
                No perception is exposed: `stats()` is the pipeline's own
                ledger, not what the camera saw (CAP-7, DATA-5).
        wake    `pipeline.manual_wake()` - a person, counted separately from
                a startle.  It cannot fabricate a memory; it only lifts the
                sleep gate, the same gate OPEN-18b lifts for a loud noise.
        stop    set STOP_EVENT.  The loop leaves, `finally` saves, the
                process exits.  This is exactly what Ctrl+C does, without
                needing to be at the keyboard.

    Everything runs under INGEST_LOCK, because the uplink thread is writing
    to the same structures at the same time (STEP-2 / CAP-6).
    """

    def __init__(self, senses, pipeline, brain):
        self.senses = senses
        self.pipeline = pipeline
        self.brain = brain
        self.body = pipeline.body
        self.voice = None
        self.ingest = None
        self.world = None
        self.teacher = None
        self.started = time.time()
        self.uplink = None
        # Optional evaluation history JSONL shown in the panel's trend card.
        self.history_path = None
        self._history_cache = None
        # A new process, a new identity.  The panel compares this instead of
        # guessing from uptime going backwards (2026-10-31).
        self.boot_id = os.urandom(6).hex()

    def status(self):
        with INGEST_LOCK:
            current_senses = (self.senses if self.senses is not None
                              else senses)
            current_pipeline = (self.pipeline if self.pipeline is not None
                                else pipeline)
            current_brain = (self.brain if self.brain is not None
                             else brain)
            stats = current_pipeline.stats()
            overall = current_senses.get_overall_state()
            brain_stats = getattr(current_brain, "get_stats", None)
            learning = brain_stats() if callable(brain_stats) else {}
            uplink_stats = self.uplink.stats if self.uplink is not None else None
            pending = self.uplink.pending if self.uplink is not None else 0
            body = None
            if self.body is not None:
                body = {
                    "fatigue": round(self.body.fatigue(), 3),
                    "boredom": round(self.body.boredom(), 3),
                    "arousal": round(self.body.arousal(), 3),
                    "valence": round(self.body.valence(), 3),
                    "mood": round(self.body.mood(), 3),
                    "curiosity": round(self.body.curiosity(), 3),
                    "mood_arousal": round(self.body.mood_arousal(), 3),
                    "emotion": self.body.emotion()["label"],
                    "emotion_score": self.body.emotion()["score"],
                    "emotion_confidence": self.body.emotion()["confidence"],
                    "work_units": round(self.body.work_units, 1),
                    "engaged_count": self.body.engaged_count,
                    "sensory_surprise": round(
                        self.body.last_sensory_surprise, 3),
                    "action_surprise": round(
                        self.body.last_action_surprise, 3),
                }
            voice = None
            if self.voice is not None:
                voice = {
                    "spoken": self.voice.spoken_count,
                    "last": self.voice.last_call,
                    "at": self.voice.last_call_at,
                    "log": list(self.voice.log)[-8:],
                }
            recent_sleeps = [
                {k: r.get(k) for k in
                 ("started", "reason", "state", "pressure", "replayed",
                  "promoted", "dropped_below_threshold")}
                for r in current_pipeline.sleep_reports[-3:]
            ]
        world = None
        if self.world is not None:
            forward = {}
            for action in ("turn", "move", "reach"):
                value = self.world.forward.mean_error(action)
                forward[action] = None if value is None else round(value, 4)
            world = {
                "run": getattr(self.world, "run_name", None),
                "age_s": round(time.time() - getattr(
                    self.world, "started", time.time()), 1),
                "steps": int(getattr(self.world, "steps", 0)),
                "touched": list(getattr(self.world, "touched", [])),
                "reach_attempts": int(getattr(
                    self.world, "reach_attempts", 0)),
                "reach_successes": int(getattr(
                    self.world, "reach_successes", 0)),
                "move_attempts": int(getattr(
                    self.world, "move_attempts", 0)),
                "move_successes": int(getattr(
                    self.world, "move_successes", 0)),
                "turn_attempts": int(getattr(
                    self.world, "turn_attempts", 0)),
                "turn_successes": int(getattr(
                    self.world, "turn_successes", 0)),
                "joint_attention_episodes": int(getattr(
                    getattr(self.world, "habitat", None),
                    "joint_attention_episodes", 0)),
                "forward": forward,
            }
            # The habitat has states the old test range never had.  These are
            # operator read-outs, not fields the brain reads; the eye still
            # only sees the frame and the ear only hears PCM.
            room = getattr(self.world, "state", None)
            if callable(room):
                try:
                    room = room() or {}
                except Exception:          # noqa: BLE001 - a panel must not crash the bot
                    room = {}
                world["tv"] = bool(room.get("tv_on"))
                world["phone"] = bool(room.get("phone_on"))
                world["caregiver"] = bool(room.get("caregiver"))
            teacher = getattr(self, "teacher", None)
            if teacher is not None:
                teacher_stats = getattr(teacher, "stats", None)
                world["teacher"] = (
                    teacher_stats() if callable(teacher_stats)
                    else {"backend": type(teacher).__name__})

        payload = dict(stats)
        payload.update({
            "now": datetime.now().isoformat(timespec="seconds"),
            # What a client can rely on.  Without these, a renamed field shows
            # up as a silent dash on an old panel; with them, a mismatch is
            # visible, and a restarted host is recognisable without guessing
            # from uptime (2026-10-31).
            "schema_version": 3,
            "boot_id": self.boot_id,
            "uptime_s": round(time.time() - self.started, 1),
            "senses": overall,
            "learning": learning,
            "words": (current_senses.words.stats()
                      if current_senses is not None
                      and getattr(current_senses, "words", None)
                      else None),
            "uplink": uplink_stats,
            # Panel display policy; not a memory field and not a parameter
            # the bot's behaviour reads.
            "device_stale_s": DEVICE_STALE_S,
            # How many observations arrived with a clock the host had to
            # correct.  A count, not a field on a memory (Friedman 1993).
            "clock_adjustments": int(getattr(self.ingest, "clock_adjustments", 0)),
            "commands_pending": pending,
            # None unless --world; otherwise a small read-out for the panel's
            # operator view (not a memory, not a sensory channel).
            "world": world,
            "history": self.history_summary(),
            "body": body,
            "voice": voice,
            "sleep_recent": recent_sleeps,
            "hardware": hardware.snapshot(),
            "gpu": gpu_status(),
            # CAP-10: what the knobs are currently set to, so the panel's
            # sliders show the truth rather than the last thing typed.
            "params": {
                "min_salience": current_pipeline.policy["min_salience"],
                "replay_salience": current_pipeline.policy["replay_salience"],
                "startle_salience": current_pipeline.policy["startle_salience"],
                "recent_capacity": current_pipeline.policy["recent_capacity"],
                "fatigue_gate": P.FATIGUE_GATE,
                "boredom_gate": P.BOREDOM_GATE,
                "voice_fatigue": P.VOICE_FATIGUE_AT,
                "voice_boredom": P.VOICE_BOREDOM_AT,
            },
        })
        return payload

    def history_summary(self, limit=48):
        """
        Compact evaluation-history trend for the operator panel.

        Reads `<data_root>/evaluation_history.jsonl` read-only, caches for
        15 s, and keeps only the last `limit` points of each series so a
        multi-day file does not bloat every status poll.
        """
        path = getattr(self, "history_path", None)
        if not path or not os.path.exists(path):
            return None
        now = time.time()
        cached = getattr(self, "_history_cache", None)
        if cached and now - cached[0] < 15.0:
            return cached[1]
        try:
            from core.evaluation import load_history, summarize_history
            rows = load_history(path)
            if not rows:
                payload = None
            else:
                metrics = []
                for item in summarize_history(rows):
                    series = [float(value)
                              for value in item.get("series", [])]
                    metrics.append({
                        "metric": item["metric"],
                        "first": item["first"],
                        "last": item["last"],
                        "delta": item["delta"],
                        "points": item["points"],
                        "series": [round(value, 4)
                                   for value in series[-int(limit):]],
                    })
                payload = {"snapshots": len(rows), "metrics": metrics}
        except Exception:                   # noqa: BLE001 - a panel must not crash
            payload = None
        self._history_cache = (now, payload)
        return payload

    def world_frame(self):
        """
        One JPEG of the virtual world for the operator panel.

        It is a live view, not a record: the frame is encoded when asked for
        and never written to disk or passed into memory (`IO-5`).  None when
        the host is not running the world.
        """
        if self.world is None:
            return None
        try:
            import cv2
            ok, buffer = cv2.imencode(".jpg", self.world.see())
            return buffer.tobytes() if ok else None
        except Exception:                  # noqa: BLE001 - a panel must not crash the bot
            return None

    def wake(self):
        with INGEST_LOCK:
            woke = pipeline.manual_wake()
            state = pipeline.state()
        if woke:
            print("\n[control] woken by the operator - %s" % state)
        return {"ok": True, "woke": woke, "state": state}

    # CAP-10: the knobs that may be turned while the bot is running.  A
    # whitelist, not a config editor: anything not named here is refused, so
    # a typo cannot quietly replace the token or the data directory.
    LIVE_PARAMS = {
        "min_salience": (0.05, 0.90),
        "replay_salience": (0.30, 0.95),
        "startle_salience": (0.50, 1.00),
        "recent_capacity": (10, 200),
        "fatigue_gate": (0.0, 0.60),
        "boredom_gate": (0.0, 0.40),
        "voice_fatigue": (0.10, 0.90),
        "voice_boredom": (0.10, 0.99),
    }
    DEVICE_PARAMS = {
        "capture_interval_ms": (100, 10000),
        "frame_height": (240, 1080),
        "audio_idle_ms": (0, 20000),
    }

    def set_params(self, changes):
        """
        Change a parameter now, without a restart, and say what was refused.

        Two kinds live here.  The host's own policy is a dict and module
        constants - changing them takes effect on the next observation
        because nothing caches them.  The device's capture settings are not
        ours to change: they go out as a CAP-9 command and the phone applies
        them on its next poll, which is why the answer says "forwarded"
        rather than "applied".
        """
        applied, forwarded, rejected = {}, {}, {}
        device = {}

        for name, value in changes.items():
            # Membership first: an unknown name is refused for being unknown,
            # not for whatever its value happened to parse to.
            if name not in self.DEVICE_PARAMS and name not in self.LIVE_PARAMS:
                rejected[name] = "not a live parameter"
                continue

            try:
                number = float(value)
            except (TypeError, ValueError):
                rejected[name] = "not a number"
                continue

            if name in self.DEVICE_PARAMS:
                low, high = self.DEVICE_PARAMS[name]
                if not (low <= number <= high):
                    rejected[name] = "outside %s..%s" % (low, high)
                    continue
                device[name] = int(round(number))
                forwarded[name] = int(round(number))
                continue

            low, high = self.LIVE_PARAMS[name]
            if not (low <= number <= high):
                rejected[name] = "outside %s..%s" % (low, high)
                continue

            with INGEST_LOCK:
                if name == "recent_capacity":
                    self.pipeline.policy["recent_capacity"] = int(round(number))
                elif name in ("fatigue_gate",):
                    P.FATIGUE_GATE = number
                elif name in ("boredom_gate",):
                    P.BOREDOM_GATE = number
                elif name == "voice_fatigue":
                    P.VOICE_FATIGUE_AT = number
                elif name == "voice_boredom":
                    P.VOICE_BOREDOM_AT = number
                else:
                    self.pipeline.policy[name] = number
            applied[name] = number

        if device and self.uplink is not None:
            self.uplink.queue_command({"cmd": "config", "set": device})

        if applied or forwarded:
            print("\n[control] params %s %s"
                  % (applied, ("forwarded " + str(forwarded)) if forwarded else ""))

        return {"ok": True, "applied": applied, "forwarded": forwarded,
                "rejected": rejected}

    def stop(self):
        print("\n[control] stop requested - saving and leaving")
        STOP_EVENT.set()
        return {"ok": True, "stopping": True}

    def restart(self):
        """
        Save, leave, and let the supervisor start a fresh process.

        Nothing here can exec a new process safely - the parent batch file
        already does that, five seconds after this one exits.
        """
        print("\n[control] restart requested - saving and leaving")
        STOP_EVENT.set()
        return {"ok": True, "restarting": True}

    def hear(self, body, rate):
        """
        The panel's microphone, heard through the same ear as a phone's.

        It goes through HostIngest, not around it: silence floor, salience,
        the sleep gate and learning all apply exactly as they do to a device
        (CAP-7).  The panel is another sense organ, not a back door.
        """
        if self.ingest is None:
            return {"ok": False, "error": "no ingest"}
        meta = {"device": "panel", "sample_rate": int(rate), "channels": 1}
        answer = self.ingest("sound", body, meta) or {}
        return {"ok": True,
                "recorded": bool(answer.get("recorded")),
                "silence": bool(answer.get("silence")),
                "self": bool(answer.get("self")),
                "heard_f1": answer.get("heard_f1"),
                "heard_f2": answer.get("heard_f2"),
                "expected_f1": answer.get("expected_f1"),
                "expected_f2": answer.get("expected_f2"),
                "salience": answer.get("salience"),
                "gate": answer.get("gate"),
                "samples": len(body) // 2}


def start_control(operator):
    """
    Bring up the operator panel, or say why not and carry on.

    A panel that cannot bind must never take the bot down: the bot is the
    point, the panel is a convenience (GOAL-2).
    """
    try:
        cfg = control_panel.load_config()
    except (OSError, ValueError) as exc:
        print("Control: DISABLED - cannot read configs/control.json (%s)" % exc)
        return None

    if cfg["token"] in control_panel.PLACEHOLDER_TOKENS:
        print("Control: DISABLED - %r is a placeholder token" % cfg["token"])
        print("         delete configs/control.json so a real one gets made")
        return None

    server = control_panel.ControlServer(
        operator.status, operator.wake, operator.stop,
        params=operator.set_params, restart=operator.restart,
        audio=operator.hear,
        take=(lambda: operator.uplink.take_commands(
                  kinds={"say", "tone"})
              if getattr(operator, "uplink", None) is not None else None),
        world=operator.world_frame,
        voice_lab=voice_identity.panel_request,
        bind=cfg["bind"], port=cfg["port"], token=cfg["token"],
    )
    try:
        host, port = server.start()
    except (OSError, ValueError) as exc:
        print("Control: DISABLED - %s" % exc)
        return None

    print("Control: %s:%s  GET /  (operator panel, its own token)" % (host, port))
    return server


def main(host_only=False, world_mode=False, world_data=None, fresh=False,
         world_steps=None, tv_video=None, phone_video=None):
    """
    Main loop - AI experiences world through senses only
    No text input, no text output

    host_only is the shape the author switched to on 2026-10-29: the phone
    is the sense organ now, so the computer is a brain with an uplink and
    no eyes of its own.  Not "unplugged" - the difference matters, because
    two eyes on one brain would record the same moment twice as two
    different things.

    world_mode (`M2`, 2026-11-02) replaces the eyes and hands with the small
    virtual world: the same `see_frame`, the same gate, the same memory, but
    the frame comes from `World.render()` and one action follows each frame.
    `world_data` keeps that life in its own directory, and `fresh` starts a
    new run inside it instead of inheriting the live body's sleep pressure.
    """
    global pipeline, senses, brain
    data_root = "data"
    world_path = None
    if world_mode and world_data:
        data_root = os.path.abspath(world_data)
        if fresh:
            data_root = os.path.join(
                data_root, time.strftime("run-%Y%m%d-%H%M%S"))
        os.makedirs(data_root, exist_ok=True)
        pipeline = MemoryPipeline(data_dir=os.path.join(data_root, "memory"))
        senses = SensorySystem(data_dir=os.path.join(data_root, "senses"))
        brain = PureLearningSystem(data_dir=os.path.join(data_root, "pure"))
        print("World data: %s" % data_root)

    # Initialize sensory inputs
    mic = MicrophoneInput()
    camera = CameraInput()
    media_feeds = []
    if host_only:
        camera.available = False
        mic.available = False
        print("Host only: the phone is the sense organ (CAP-1).")
    if world_mode:
        pipeline.policy["min_salience"] = min(
            float(pipeline.policy.get("min_salience", 0.25)), 0.15)
        # # ASSUMPTION: the virtual room is a quiet room.  A caregiver's word
        # at two metres is ordinary speech, but the same 0.25 gate that keeps
        # a real room's noise out can also keep the lesson out; 0.15 is the
        # same value the author uses when feeding the live ear.
        from core.habitat import HabitatEye
        world_path = os.path.join(data_root, "world_state.json")
        camera = HabitatEye(state=statefile.load(world_path))
        camera.run_name = os.path.basename(data_root)
        media_feeds = []
        if tv_video:
            from core.media_feed import attach_video
            media_feeds.append((attach_video(camera.habitat, tv_video, "tv"),
                                "tv"))
        if phone_video:
            from core.media_feed import attach_video
            media_feeds.append((attach_video(camera.habitat, phone_video,
                                             "phone"), "phone"))
        mic.available = False
        print("World: first-person room in, voice/room out (M2 habitat).")
        print("       TV, buttons, phone, caregiver; audio through the same ear.")
    register_stores(pipeline, senses, brain)

    # OPEN-23 (2026-10-30): the body.  Fatigue, boredom and arousal live
    # outside the memory on purpose - they are the cost of using it, not part
    # of what is stored (DATA-5) - but they are still *this* bot's state, so
    # they survive a restart like sleep pressure and the memory do (2026-10-31).
    body = Body()
    body_path = os.path.join(data_root, "body_state.json")
    os.makedirs(os.path.dirname(body_path), exist_ok=True)
    body.load(statefile.load(body_path))
    pipeline.body = body
    if world_mode:
        # Action outcomes feed the same curiosity as sensory prediction
        # error, on their own history (2026-11-02).
        camera.body = body

    # CAP-9: the voice.  Decides whether to say anything, and what.
    voice = Voice()
    
    print("PURE AI - Sensory Experience")
    print("=" * 40)
    print("Microphone:", "Ready" if mic.available else "Not available")
    print("Camera:", "Ready" if camera.available else "Not available")
    print()
    print("The AI is experiencing the world...")
    print("Press Ctrl+C to stop")
    print("=" * 40)
    print()

    uplink = start_uplink()
    operator = Operator(senses, pipeline, brain)
    operator.history_path = os.path.join(
        data_root, "evaluation_history.jsonl")
    operator.voice = voice
    operator.ingest = uplink.ingest if uplink is not None else None
    operator.uplink = uplink
    operator.world = camera if world_mode else None
    world_ingest = None
    if world_mode:
        # The room's microphone is an observation like any other: it goes
        # through HostIngest, so the same silence floor, gate, word learner
        # and self-voice check apply.  Nothing is injected as text.
        world_ingest = (uplink.ingest if uplink is not None else
                        HostIngest(senses, pipeline, INGEST_LOCK,
                                   learn=brain.learn_from))
        operator.ingest = world_ingest
    imitation = ImitationLoop() if world_mode else None
    teacher_loop = None
    teacher_voice = None
    if world_mode:
        teacher_loop = TeacherLoop(build_teacher(), period_s=3.0)
        teacher_voice = build_teacher_voice()
        operator.teacher = teacher_loop.teacher
    if uplink is not None:
        # CAP-11 stage 3: the self-hearing window opens when the device takes
        # the command, because that is when playback starts.  It used to open
        # when the host queued it, up to a poll interval too early.
        uplink.on_commands = lambda commands: arm_self_voice(senses, commands)
    control = start_control(operator)
    print()

    # Main sensory loop
    try:
        cycle = 0
        last_saved = time.time()
        while not STOP_EVENT.is_set():
            cycle += 1
            if world_steps is not None and cycle > int(world_steps):
                break
            
            sense_once(camera, mic)
            for feed, target in media_feeds:
                feed.apply(camera.habitat, target=target,
                           now=camera.habitat.time)

            # The other agent gets a turn before the ear reads the room.
            # Its action is a gaze/point/word in the same world; the learner
            # never receives the teacher's dict.
            if teacher_loop is not None and getattr(camera, "habitat", None):
                action = teacher_loop.consider(
                    camera.habitat.teacher_observation(),
                    camera.habitat.time)
                if action:
                    camera.habitat.teacher_action(action, teacher_voice)

            # The room's ear.  It is one PCM buffer from the same microphone
            # model as any device; HostIngest decides what reached the gate.
            answer = {}
            if world_ingest is not None:
                try:
                    pcm = camera.hear(0.5)
                    if pcm is not None and len(pcm):
                        answer = world_ingest(
                            "sound", pcm.tobytes(),
                            {"device": "room", "sample_rate": camera.rate,
                             "channels": 1}) or {}
                except Exception as exc:      # noqa: BLE001 - sound must not kill the loop
                    print("\n[world] audio error: %s" % exc)

            # Imitation has priority over naming: a unit that just arrived
            # is a target to practise, not a reason to talk about the room.
            imitation_calls = []
            if (imitation is not None and answer
                    and not answer.get("self")):
                imitation_calls = imitation.consider(
                    senses.words, voice, answer.get("heard_units") or [],
                    time.time(), body)

            if imitation_calls:
                calls = imitation_calls
            else:
                # CAP-9: does it have anything to say?  One decision per
                # cycle, made here rather than inside the pipeline, because
                # speaking is output and the pipeline is memory.
                call = voice.consider(pipeline, body, time.time())
                if call is None:
                    # CAP-11 stage 2: the sound that keeps arriving with what
                    # is in front of it.  Said only when the association is
                    # strong and it has not just said it.  A name is a short
                    # phrase (2026-11-02): say, gap, say.
                    #
                    # A sleeping creature does not name things (2026-11-02):
                    # the guard in consider() only covers the prosodic calls,
                    # so the name branch used to talk in its sleep.
                    induction = [str(key) for key in
                                 (senses.seeing.last_induction or [])]
                    # OPEN-57: a single name is about the attended thing.
                    scene = scene_key(senses.seeing)
                    calls = []
                    if not pipeline.asleep:
                        # Three or two things in front of it, all with
                        # forms: say the richest phrase the constructions
                        # allow (M4 production).
                        triple = None
                        best_triple = getattr(senses.words, "best_triple", None)
                        if best_triple is not None:
                            triple = best_triple(induction)
                        if triple:
                            calls = voice.speak_triple(
                                senses.words, triple[0], triple[1],
                                triple[2], time.time(), body)
                        else:
                            pair = senses.words.best_pair(induction)
                            if pair:
                                calls = voice.speak_pair(
                                    senses.words, pair[0], pair[1],
                                    time.time(), body)
                    if not calls:
                        calls = ([] if pipeline.asleep else
                                 voice.name(senses.words, scene, time.time(),
                                            body, scene_at=getattr(
                                                senses.seeing,
                                                "last_induction_at", 0.0)))
                else:
                    calls = [call]
            if calls:
                if world_mode:
                    # The mouth is in the room now, not in a phone.  Arm the
                    # self-hearing window and put the synthesized syllables
                    # into the same air the microphone samples.
                    arm_self_voice(senses, calls)
                    camera.speak(calls)
                elif uplink is not None:
                    for command in calls:
                        uplink.queue_command(command)
                # CAP-11 stage 3 used to arm the self-hearing window here.
                # It is armed when the device *takes* the command now: the
                # phone polls every couple of seconds, so a window opened at
                # queue time could expire before the sound was ever played
                # (found 2026-10-31).
                # .get, not [.  A command without a reason took the whole
                # process down on 2026-10-30: one missing key in a print
                # statement, restarted by the supervisor, a whole teaching
                # session lost.  Output must never be able to kill the bot.
                spoken = [c for c in calls if c.get("cmd") == "say"]
                first = spoken[0] if spoken else calls[0]
                suffix = (" (%d syllables)" % len(spoken)
                          if len(spoken) > 1 else "")
                print("\n[voice] %s - %s%s"
                      % (first.get("call", "?"), first.get("why", ""),
                         suffix))

            # The ledger goes to disk on its own schedule, not only when
            # sleep happens to run.  A hard kill used to lose everything
            # since the last sleep pass - up to 90 minutes - and the restart
            # script said nothing about it, so the loss was invisible.
            #
            # # ASSUMPTION (engineering): ten minutes.  Short enough that a
            # crash costs a coffee break rather than an afternoon, long
            # enough that the file (about 80 kB) is not rewritten on every
            # frame.  The number is a guess, not a measurement.
            if time.time() - last_saved >= SAVE_INTERVAL_S:
                with INGEST_LOCK:
                    pipeline.save()
                    # The senses carry the word vocabulary; the same ten
                    # minutes applies to them, and to nothing shorter - they
                    # used to write on every frame (2026-10-31).
                    senses._save_state(force=True)
                    # The body's clocks travel with the mind's.
                    statefile.save(body_path, body.state())
                    if world_path is not None:
                        statefile.save(world_path, camera.state())
                # A multi-day trend snapshot: operator read-out, never a
                # memory field (DATA-5).  Keep a failure from stopping the loop.
                try:
                    from core.evaluation import append_history, summarize_live
                    append_history(
                        summarize_live(operator.status()),
                        os.path.join(data_root, "evaluation_history.jsonl"))
                except Exception:          # noqa: BLE001 - a report must not kill the bot
                    pass
                last_saved = time.time()

            # 4. REST - Brief pause between sensing
            time.sleep(0.5)
            
            # Print minimal status (no internal thoughts)
            if cycle % 20 == 0:  # Every 10 seconds
                with INGEST_LOCK:
                    stats = senses.get_overall_state()
                    # advances Process S as a side effect
                    state = pipeline.state()
                sys.stdout.write(f"\r{state}: p={pipeline.pressure:.2f} | ")
                sys.stdout.write(f"Awareness: {stats['awareness_level']:.2f} | ")
                sys.stdout.write(f"Load: {stats['sensory_load']:.2f} | ")
                sys.stdout.write(f"Cycle: {cycle}")
                sys.stdout.flush()
            
    except KeyboardInterrupt:
        print()
        print()
        print("Stopping sensory experience...")
        print("The AI keeps its memories.")
    finally:
        # Close the uplink first: a frame still in flight must not record
        # into a pipeline that is being torn down.  Then save under the same
        # lock the sensing loop used, and do it on any exit, not just Ctrl+C -
        # a stray exception used to skip the save entirely.
        if control is not None:
            control.stop()
        if uplink is not None:
            uplink.stop()
        with INGEST_LOCK:
            pipeline.sleep(reason="shutdown")
            senses._save_state(force=True)
            brain._save_state()
            statefile.save(body_path, body.state())
            if world_mode and world_path is not None:
                # The room persists too: the same walls and the same button
                # states when it wakes up, not a new random test range.
                statefile.save(world_path, camera.state())
            for feed, _target in media_feeds:
                feed.close()

if __name__ == "__main__":
    if "--world-prune" in sys.argv:
        from core.world import prune_runs
        root = os.path.join("data", "world_run")
        if "--world-data" in sys.argv:
            index = sys.argv.index("--world-data")
            if index + 1 < len(sys.argv):
                root = sys.argv[index + 1]
        keep = 5
        index = sys.argv.index("--world-prune")
        if index + 1 < len(sys.argv) and sys.argv[index + 1].isdigit():
            keep = int(sys.argv[index + 1])
        removed = prune_runs(root, keep=keep)
        print("pruned %d run(s) under %s (kept newest %d): %s"
              % (len(removed), root, keep,
                 ", ".join(removed) if removed else "none"))
        sys.exit(0)

    if "--world-list" in sys.argv:
        from core.world import list_runs
        root = os.path.join("data", "world_run")
        runs = list_runs(root)
        if not runs:
            print("no world runs under %s" % root)
        for run in runs:
            print("%s  %s  %.1f s" % (run["name"], run["path"],
                                     run["age_s"]))
        sys.exit(0)

    world = "--world" in sys.argv or "--world-resume" in sys.argv
    world_data = None
    if world:
        world_data = os.path.join("data", "world_run")
        if "--world-data" in sys.argv:
            index = sys.argv.index("--world-data")
            if index + 1 < len(sys.argv):
                world_data = sys.argv[index + 1]
        if "--world-resume" in sys.argv:
            index = sys.argv.index("--world-resume")
            if index + 1 < len(sys.argv):
                from core.world import resolve_run
                candidate = resolve_run(world_data, sys.argv[index + 1])
                if candidate is None:
                    print("no world run named %r under %s"
                          % (sys.argv[index + 1], world_data))
                    sys.exit(2)
                world_data = candidate
    world_steps = None
    if "--world-steps" in sys.argv:
        index = sys.argv.index("--world-steps")
        if index + 1 < len(sys.argv):
            world_steps = int(sys.argv[index + 1])
    tv_video = None
    if "--tv-video" in sys.argv:
        index = sys.argv.index("--tv-video")
        if index + 1 < len(sys.argv):
            tv_video = sys.argv[index + 1]
    phone_video = None
    if "--phone-video" in sys.argv:
        index = sys.argv.index("--phone-video")
        if index + 1 < len(sys.argv):
            phone_video = sys.argv[index + 1]
    main(host_only="--host-only" in sys.argv, world_mode=world,
         world_data=world_data, fresh="--fresh" in sys.argv,
         world_steps=world_steps, tv_video=tv_video,
         phone_video=phone_video)
