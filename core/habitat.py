"""
A small room the bot can live in - the first piece of `M2` habitat.

Why this exists
---------------
The old `core.world` is a test range: three coloured discs in a box, no
sound, no other creature, and it resets every run.  This module is the next
step the author asked for (2026-11-02): a persistent first-person room with
a television, two physical buttons, a phone, and a caregiver.

The boundary is unchanged:

    camera + microphone in, action out.

The brain gets a frame and a PCM buffer.  It never gets `tv_on`, a button
id, a video title, or a ``blocked``/``touched`` flag.  Those live in the
world engine, which is the environment, not a sense.  A button press is
visible because the next frame changes and audible because the room clicks;
that is the only feedback the bot receives.

What is deliberately absent
---------------------------
- no text, labels, menu, or URL reaches the bot;
- no external model, no pretrained video encoder;
- no direct video file or subtitle feed into `Words`;
- no haptic or collision signal.

Each screen cycles through a few generated scenes, each with its own pixels
and its own repeated CV word (the words are the teacher's side only).  The
tv currently shows a ball, a checkered cup or a split field; the phone shows
the outdoors or bands.  A real player can still replace the generated image
through `feed_tv`/`feed_phone`; the bot only ever sees pixels and hears PCM.
"""

import math
import time

import numpy as np

from core import formants, parameters as P
from core.forward import FEATURE_DIM, ForwardModel, frame_feature
from core.policy import ActionChooser, FixationalEyeMovements

SAMPLE_RATE = 16000
TV_WORD = (700.0, 1200.0)          # the red ball on the television
PHONE_WORD = (300.0, 2200.0)       # the outdoor scene on the phone

# Each screen shows more than one scene over time.  A scene is pixels and
# air - the words here are the teacher's side only and are never passed to
# the learner or written into memory (DATA-7).  Formants are spread across
# the vowel space so the ear can build distinct syllable templates for them.
TV_PROGRAMS = (
    {"word": "ball", "f1": 700.0, "f2": 1200.0},
    {"word": "cup", "f1": 320.0, "f2": 700.0},
    {"word": "wave", "f1": 1100.0, "f2": 2500.0},
    # 2026-12-28 new referent: audio precheck gives a new sound unit in
    # 30/32 rooms; visual precheck passes canonical TV view (<0.85).
    {"word": "moon", "f1": 130.0, "f2": 560.0},
)
PHONE_PROGRAMS = (
    {"word": "outside", "f1": 300.0, "f2": 2200.0},
    {"word": "wave", "f1": 1100.0, "f2": 2500.0},
    # Same new word on the phone screen with a different visual scene.
    {"word": "moon", "f1": 130.0, "f2": 560.0},
)
WORD_FORMANTS = {
    program["word"]: (program["f1"], program["f2"])
    for program in TV_PROGRAMS + PHONE_PROGRAMS
}
# # ASSUMPTION (engineering): three simulated minutes on each screen scene.
# Simulated time runs slower than wall time in the rooms, so a scene stays
# long enough for the teacher to present it many times and short enough that
# the cycle recurs within one session.
PROGRAM_PERIOD_S = 180.0


def _wrap(angle):
    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def _vowel(f1, f2, ms, rate=SAMPLE_RATE, burst=True,
           from_f1=None, from_f2=None, transition_ms=0.0):
    """
    One CV syllable: a glottal pulse train through two formant resonators.

    The same source-filter model the panel uses (Fant 1960).  A short noise
    burst stands in for a stop release, so the syllable has the CV shape the
    mouth already makes; nothing here is a phoneme label.  Optional
    `from_f1`/`from_f2` with `transition_ms` glide the formants from the
    preceding syllable (a coarticulated transition, Dorman et al. 1977).
    """
    count = max(1, int(rate * float(ms) / 1000.0))
    source = np.zeros(count, dtype=np.float64)
    period = max(1, int(rate / 120.0))
    source[::period] = 1.0
    transition_samples = int(rate * max(0.0, float(transition_ms)) / 1000.0)
    if from_f1 is not None and from_f2 is not None and transition_samples > 0:
        shaped = formants.glide_resonator(
            source, rate, float(from_f1), float(f1), 90.0,
            transition_samples)
        shaped = formants.glide_resonator(
            shaped, rate, float(from_f2), float(f2), 110.0,
            transition_samples)
    else:
        shaped = formants.resonator(source, rate, float(f1), 90.0)
        shaped = formants.resonator(shaped, rate, float(f2), 110.0)
    peak = float(np.max(np.abs(shaped))) if shaped.size else 0.0
    if peak <= 0:
        return np.zeros(count, dtype=np.float32)
    fade = max(1, min(count // 6, int(rate / 100)))
    envelope = np.ones(count, dtype=np.float64)
    envelope[:fade] = np.linspace(0.0, 1.0, fade)
    envelope[-fade:] = np.linspace(1.0, 0.0, fade)
    body = shaped / peak * 0.55 * envelope
    if not burst:
        return body.astype(np.float32)
    lead = max(1, int(rate * 0.020))
    out = np.zeros(lead + count, dtype=np.float64)
    out[lead:] = body
    # Deterministic release noise; no random state to persist.
    seed = 20261102
    for i in range(lead):
        seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
        noise = (seed / 0x7FFFFFFF) * 2.0 - 1.0
        out[i] = noise * 0.18 * (1.0 - i / float(lead))
    return out.astype(np.float32)


def _tone(hz, ms, rate=SAMPLE_RATE):
    count = max(1, int(rate * float(ms) / 1000.0))
    t = np.arange(count, dtype=np.float64) / float(rate)
    wave = np.sin(2.0 * math.pi * float(hz) * t)
    fade = max(1, min(count // 8, int(rate / 100)))
    wave[:fade] *= np.linspace(0.0, 1.0, fade)
    wave[-fade:] *= np.linspace(1.0, 0.0, fade)
    return (wave * 0.25).astype(np.float32)


def _click(rate=SAMPLE_RATE):
    count = max(1, int(rate * 0.035))
    seed = 99173
    out = np.zeros(count, dtype=np.float32)
    for i in range(count):
        seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
        out[i] = ((seed / 0x7FFFFFFF) * 2.0 - 1.0) * (1.0 - i / count) * 0.35
    return out


def _loop(seconds, pieces):
    """A mono float loop; `pieces` is [(offset_s, samples)]."""
    count = max(1, int(SAMPLE_RATE * float(seconds)))
    out = np.zeros(count, dtype=np.float32)
    for offset, samples in pieces:
        start = int(SAMPLE_RATE * float(offset)) % count
        end = min(count, start + len(samples))
        if end > start:
            out[start:end] += samples[:end - start]
    return out


class Habitat:
    """
    The room, its clock, and what the objects do.

    Coordinates are metres: x to the right, y into the room (the television
    is on the y=0 wall), heading 0 points along +x.  The methods here are the
    environment; only `render` and `audio` are read by the eye and ear.
    """

    WIDTH = 6.0
    DEPTH = 5.2
    HEIGHT = 2.8
    EYE_Z = 1.55
    FOV = math.radians(74.0)

    FLOOR = (34, 31, 28)
    CEILING = (22, 22, 24)
    WALL_X = (76, 74, 70)
    WALL_Y = (92, 88, 80)

    def __init__(self, width=320, height=240, state=None):
        self.width = int(width)
        self.height = int(height)
        self.agent = {"x": 3.0, "y": 4.05, "heading": -math.pi / 2.0}
        self.time = 0.0

        # Two physical buttons on a console under the television.
        self.buttons = [
            {"id": 0, "name": "tv", "x": 2.45, "y": 0.72, "z": 0.86,
             "color": (48, 70, 220), "down": 0.0},
            {"id": 1, "name": "phone", "x": 3.55, "y": 0.72, "z": 0.86,
             "color": (220, 150, 45), "down": 0.0},
        ]
        self.tv_on = False
        self.phone_on = False
        self.caregiver = {"x": 4.62, "y": 2.86, "heading": math.pi}
        self.caregiver_auto = True
        self.teacher = {"gaze": "bot", "point": None, "last_said": None}
        self._point_until = 0.0
        # How many distinct stretches of joint attention have started; a
        # live operator read-out, not memory (OPEN-60, OPEN-85).
        self.joint_attention_episodes = 0
        self._joint_last = None
        self._bot_voice_at = -1e9
        self._bot_voice_until = -1e9
        self._quiet_audio = False
        # A contingent repeat is scheduled after the learner finishes talking;
        # keep the screen/phone loops muted until that delayed word has
        # actually played so they cannot overlap it in the same 0.5 s window.
        self._quiet_until = 0.0
        self._last_look = {}
        self._press_flash = 0.0
        self._reach_flash = 0.0
        self._events = []                 # (at_s, float samples) transients
        self._tv_loops = [
            _loop(3.0, [
                (0.35, _vowel(program["f1"], program["f2"], 260)),
                (1.65, _vowel(program["f1"], program["f2"], 260)),
            ])
            for program in TV_PROGRAMS
        ]
        self._care_tv_loops = [
            _loop(4.0, [
                (0.95, _vowel(program["f1"], program["f2"], 260)),
            ])
            for program in TV_PROGRAMS
        ]
        self._care_phone_loops = [
            _loop(4.0, [
                (2.85, _vowel(program["f1"], program["f2"], 220)),
            ])
            for program in PHONE_PROGRAMS
        ]
        self._phone_loops = [
            self._make_phone_loop(program) for program in PHONE_PROGRAMS
        ]
        self._noise = np.random.RandomState(424242)
        # A real player (local file or a network video) can push pixels and
        # PCM here.  The bot still only sees a screen and hears a room; no
        # title, URL, or decoder metadata travels with them.
        self._tv_feed_frame = None
        self._tv_feed_audio = None
        self._phone_feed_frame = None
        self._phone_feed_audio = None
        if state:
            self.load(state)

    # -- persistence -----------------------------------------------------

    def state(self):
        return {
            "time": round(float(self.time), 3),
            "agent": {key: round(float(value), 4)
                      for key, value in self.agent.items()},
            "tv_on": bool(self.tv_on),
            "phone_on": bool(self.phone_on),
            "caregiver_auto": bool(self.caregiver_auto),
            "buttons": [round(float(b["down"]), 3) for b in self.buttons],
            "caregiver": {"x": round(float(self.caregiver["x"]), 3),
                          "y": round(float(self.caregiver["y"]), 3)},
        }

    def load(self, state):
        if not isinstance(state, dict):
            return
        try:
            agent = state.get("agent") or {}
            self.agent["x"] = min(max(float(agent.get("x", 3.0)), 0.35),
                                  self.WIDTH - 0.35)
            self.agent["y"] = min(max(float(agent.get("y", 4.05)), 0.35),
                                  self.DEPTH - 0.35)
            self.agent["heading"] = _wrap(float(agent.get("heading", 0.0)))
            self.time = max(0.0, float(state.get("time", 0.0)))
            self.tv_on = bool(state.get("tv_on", False))
            self.phone_on = bool(state.get("phone_on", False))
            self.caregiver_auto = bool(state.get("caregiver_auto", True))
            for index, value in enumerate(state.get("buttons") or []):
                if index < len(self.buttons):
                    self.buttons[index]["down"] = max(0.0, float(value))
            caregiver = state.get("caregiver") or {}
            self.caregiver["x"] = min(max(float(caregiver.get("x", 4.62)),
                                          0.35), self.WIDTH - 0.35)
            self.caregiver["y"] = min(max(float(caregiver.get("y", 2.86)),
                                          0.35), self.DEPTH - 0.35)
        except (TypeError, ValueError):
            pass

    # -- what each screen is showing right now --------------------------
    # Program selection is part of the world clock and is rebuilt from
    # `time`; no scene name is persisted in the world state or given to the
    # learner.  The teacher sees the current word in its own observation.

    def tv_program_index(self):
        return int(self.time // PROGRAM_PERIOD_S) % len(TV_PROGRAMS)

    def phone_program_index(self):
        return int(self.time // PROGRAM_PERIOD_S) % len(PHONE_PROGRAMS)

    def tv_program(self):
        return TV_PROGRAMS[self.tv_program_index()]

    def phone_program(self):
        return PHONE_PROGRAMS[self.phone_program_index()]

    # -- actions ---------------------------------------------------------

    def turn(self, direction=1.0, step=0.32):
        self.agent["heading"] = _wrap(
            self.agent["heading"] + float(direction) * float(step))
        self.time += 0.10

    def move(self, amount=0.34):
        heading = float(self.agent["heading"])
        nx = self.agent["x"] + math.cos(heading) * float(amount)
        ny = self.agent["y"] + math.sin(heading) * float(amount)
        nx = min(max(nx, 0.35), self.WIDTH - 0.35)
        ny = min(max(ny, 0.35), self.DEPTH - 0.35)
        # The console is solid; the agent has to go around it.  Whether it
        # moved is never returned: the next frame shows it.
        if not (1.55 < nx < 4.45 and ny < 1.02):
            self.agent["x"], self.agent["y"] = nx, ny
        self.time += 0.10

    def press(self):
        """Try to press the nearest button in front of the agent."""
        best = None
        best_d = 1.35
        for button in self.buttons:
            dx = button["x"] - self.agent["x"]
            dy = button["y"] - self.agent["y"]
            distance = math.hypot(dx, dy)
            if distance > best_d:
                continue
            if abs(_wrap(math.atan2(dy, dx)
                         - self.agent["heading"])) > 0.95:
                continue
            best, best_d = button, distance
        self._reach_flash = 3.0
        self.time += 0.10
        if best is None:
            return None
        best["down"] = 3.0
        self._press_flash = 3.0
        if best["id"] == 0:
            self.tv_on = not self.tv_on
        else:
            self.phone_on = not self.phone_on
        self._events.append((self.time, _click()))
        return best["id"]                 # the *world* may use it; the eye must not

    def reach(self):
        """A reach that does not find a button still moves the hand."""
        self._reach_flash = 3.0
        self.time += 0.10

    def feed_tv(self, frame=None, audio=None):
        """
        Replace the generated programme with a real screen and speaker.

        `frame` is RGB uint8, `audio` is mono float -1..1 at SAMPLE_RATE.
        This is a seam for a local player or a network video; it is not a
        second sense.  The bot still gets only the rendered screen and the
        mixed room audio.
        """
        if frame is not None:
            frame = np.asarray(frame, dtype=np.uint8)
            if frame.ndim == 2:
                frame = np.repeat(frame[:, :, None], 3, axis=2)
            if frame.ndim == 3 and frame.shape[2] == 3:
                self._tv_feed_frame = frame
        if audio is not None:
            self._tv_feed_audio = np.asarray(audio, dtype=np.float32).reshape(-1)

    def feed_phone(self, frame=None, audio=None):
        """The same seam for the phone's screen and its small speaker."""
        if frame is not None:
            frame = np.asarray(frame, dtype=np.uint8)
            if frame.ndim == 2:
                frame = np.repeat(frame[:, :, None], 3, axis=2)
            if frame.ndim == 3 and frame.shape[2] == 3:
                self._phone_feed_frame = frame
        if audio is not None:
            self._phone_feed_audio = np.asarray(
                audio, dtype=np.float32).reshape(-1)

    # -- the other agent -------------------------------------------------

    def _looking_at(self, x, y, cone=0.55):
        dx, dy = float(x) - self.agent["x"], float(y) - self.agent["y"]
        if math.hypot(dx, dy) < 0.05:
            return True
        delta = _wrap(math.atan2(dy, dx) - self.agent["heading"])
        return abs(delta) <= cone

    def teacher_observation(self):
        """
        What the teacher can see and hear, in a structured form.

        This dict is for the teacher only.  It is never passed to
        `SensorySystem` or `Words`; the learner sees a frame and hears PCM.
        """
        tv_word = self.tv_program()["word"]
        phone_word = self.phone_program()["word"]
        candidates = (
            ("tv", 3.0, 0.10, self.tv_on, tv_word),
            ("phone", 5.12, 1.95, self.phone_on, phone_word),
            ("caregiver", self.caregiver["x"], self.caregiver["y"],
             True, None),
        )
        looked, nearest = None, 1e9
        for name, x, y, on, word in candidates:
            current = self._looking_at(x, y)
            recent = (self.time - self._last_look.get(name, -1e9)) <= float(
                P.TEACHER_LOOK_RECENT_S)
            if not current and not recent:
                continue
            distance = math.hypot(x - self.agent["x"], y - self.agent["y"])
            score = distance + (0.0 if current else 5.0)
            if score < nearest:
                looked, nearest = name, score
        teacher_target = (self.teacher.get("point")
                          or self.teacher.get("gaze"))
        joint = None
        if (teacher_target in ("tv", "phone") and looked == teacher_target
                and (self.tv_on if teacher_target == "tv"
                     else self.phone_on)):
            joint = teacher_target
        if joint is not None and joint != self._joint_last:
            self.joint_attention_episodes += 1
        self._joint_last = joint
        return {
            "time": round(float(self.time), 3),
            "bot": {"looking_at": looked,
                    "vocalizing": (
                        self.time - self._bot_voice_at) < float(
                            P.TEACHER_VOCAL_RECENT_S)},
            "tv": {"on": bool(self.tv_on), "word": tv_word},
            "phone": {"on": bool(self.phone_on), "word": phone_word},
            "teacher": {"x": round(self.caregiver["x"], 2),
                        "y": round(self.caregiver["y"], 2)},
            # The teacher's structured view names the shared target when
            # learner and teacher attend the same on screen (the social
            # triangle of joint attention; Tomasello 2003, OPEN-60).
            "joint_attention": joint,
        }

    def _teacher_word(self, target):
        if target == "phone":
            return self.phone_program()["word"]
        return self.tv_program()["word"]

    def _formants_for_word(self, word, target):
        if word in WORD_FORMANTS:
            return WORD_FORMANTS[word]
        program = (self.phone_program() if target == "phone"
                   else self.tv_program())
        return (program["f1"], program["f2"])

    def teacher_action(self, action, voice=None):
        """
        Apply a teacher action to the world: gaze, point, or speech.

        The action comes from the teacher model; the learner never receives
        its dict.  Speech is placed in the room as PCM at the caregiver's
        position, so the same ear and gate apply.
        """
        name = str((action or {}).get("action") or "").lower()
        target = (action or {}).get("target")
        if name == "ask":
            # While the teacher waits for an answer, screen loops stay
            # silent so the learner hears only its own voice and the
            # teacher's contingent response, not the television echoing the
            # word it was asked to name (2026-12-26).
            self._quiet_audio = True
        elif name == "point" and (action or {}).get("why") == (
                "waiting for the learner's word"):
            pass
        else:
            self._quiet_audio = False
        if name in ("say", "repeat", "look", "point", "ask",
                    "repeat_sequence", "repeat_components", "quiet_listen"):
            self.caregiver_auto = False
        if name == "quiet_listen":
            # Default-off M1b quiet-listening window: keep visual screens on
            # but silence room/caregiver audio for a bounded duration.
            from core import multiword
            if multiword.m1b_enabled():
                try:
                    seconds = float((action or {}).get("seconds") or 0.5)
                except (TypeError, ValueError):
                    seconds = 0.5
                seconds = max(0.5, seconds)
                self._quiet_until = max(
                    float(getattr(self, "_quiet_until", 0.0)),
                    self.time + seconds)
            return action
        if name == "repeat_components":
            # Default-off M1b v2 branch: one teacher word per 0.5 s ear
            # window, matching the live reduplicated word forms through
            # component-wise acknowledgement.  Inert while the switch is off.
            from core import multiword
            if multiword.m1b_enabled():
                items = [item for item in ((action or {}).get("items") or [])
                         if isinstance(item, dict)]
                resolved = []
                for item in items:
                    text = str(item.get("text") or "").strip()
                    target = item.get("target")
                    if not text:
                        text = self._teacher_word(target)
                    if not text:
                        break
                    resolved.append((target, text))
                if len(resolved) >= 2:
                    start = self.time + 0.02
                    bot_until = float(getattr(
                        self, "_bot_voice_until", -1e9))
                    guard = float(getattr(
                        multiword, "REPEAT_SELF_GUARD_S", 0.0))
                    earliest = max(start, bot_until + 0.05)
                    if guard > 0.0 and bot_until > -1e8:
                        earliest = max(earliest, bot_until + guard)
                    if earliest > start:
                        window = 0.5
                        steps = math.ceil(
                            (earliest - self.time - 0.02) / window)
                        start = self.time + max(0, steps) * window + 0.02
                        if start < earliest:
                            start += window
                    texts = []
                    first_target = None
                    for index, (target, text) in enumerate(resolved):
                        f1, f2 = self._formants_for_word(text, target)
                        samples = np.asarray(
                            _vowel(f1, f2, 300), dtype=np.float32)
                        if not samples.size:
                            continue
                        at = start + index * 0.5
                        self._events.append((at, samples * 0.9))
                        self._quiet_until = max(
                            float(getattr(self, "_quiet_until", 0.0)),
                            at + samples.size / float(SAMPLE_RATE) + 0.05)
                        texts.append(text)
                        if first_target is None:
                            first_target = target
                    if texts:
                        self.teacher["last_said"] = " ".join(texts)
                        self.teacher["gaze"] = first_target or "bot"
                        self.teacher["point"] = None
            return action
        if name == "repeat_sequence":
            # Default-off M1b branch: repeat a short phrase as one acoustic
            # event that fits a single 0.5 s microphone chunk.  With the
            # switch off the action is inert, so live behavior is unchanged.
            from core import multiword
            if multiword.m1b_enabled():
                items = [item for item in ((action or {}).get("items") or [])
                         if isinstance(item, dict)]
                pairs = []
                texts = []
                for item in items:
                    text = str(item.get("text") or "").strip()
                    target = item.get("target")
                    if not text:
                        text = self._teacher_word(target)
                    if not text:
                        break
                    pairs.append(self._formants_for_word(text, target))
                    texts.append(text)
                if len(pairs) >= 2:
                    try:
                        pcm = multiword.single_chunk_sequence_pcm(
                            pairs,
                            ms_each=float(action.get(
                                "ms_each", multiword.DEFAULT_MS_EACH)),
                            gap_ms=float(action.get(
                                "gap_ms", multiword.DEFAULT_GAP_MS)),
                            rate=SAMPLE_RATE)
                    except ValueError:
                        pcm = None
                    if pcm is not None and pcm.size:
                        samples = (np.asarray(pcm, dtype=np.float32)
                                   / 32767.0)
                        # Place the whole sequence inside one 0.5 s ear
                        # window; if the learner is still speaking (or its
                        # recent-self tail window is still alive), delay to
                        # the same offset in a later window (turn taking).
                        start = self.time + 0.02
                        bot_until = float(getattr(
                            self, "_bot_voice_until", -1e9))
                        guard = float(getattr(
                            multiword, "REPEAT_SELF_GUARD_S", 0.0))
                        earliest = max(start, bot_until + 0.05)
                        if guard > 0.0 and bot_until > -1e8:
                            earliest = max(earliest, bot_until + guard)
                        if earliest > start:
                            window = 0.5
                            steps = math.ceil(
                                (earliest - self.time - 0.02) / window)
                            start = self.time + max(0, steps) * window + 0.02
                            if start < earliest:
                                start += window
                        self._quiet_until = max(
                            float(getattr(self, "_quiet_until", 0.0)),
                            start + samples.size / float(SAMPLE_RATE) + 0.05)
                        self._events.append((start, samples * 0.9))
                        self.teacher["last_said"] = " ".join(texts)
                        self.teacher["gaze"] = (
                            items[0].get("target") or "bot")
                        self.teacher["point"] = None
            return action
        if name in ("say", "repeat"):
            text = str((action or {}).get("text") or "").strip()
            if not text:
                text = self._teacher_word(target)
            samples = None
            if voice is not None:
                try:
                    samples = voice.speak(text, target=target)
                except Exception:          # noqa: BLE001 - a voice must not stop the room
                    samples = None
            if samples is None:
                f1, f2 = self._formants_for_word(text, target)
                samples = _vowel(f1, f2, 300)
            samples = np.asarray(samples, dtype=np.float32).reshape(-1)
            if samples.size:
                # Turn-taking: a caregiver does not start talking over the
                # learner's still-playing utterance.  Wait for the learner's
                # own scheduled speech to finish before placing the word in
                # the room; otherwise the two voices overlap in one buffer
                # and the learner's own-voice gate hides the caregiver.
                start = self.time + 0.15
                bot_until = float(getattr(self, "_bot_voice_until", -1e9))
                if bot_until > start:
                    earliest = bot_until + 0.05
                    # Align the delayed word just inside a 0.5 s microphone
                    # window so the whole word lands in one heard chunk
                    # instead of being split across two (2026-12-26).
                    window = 0.5
                    steps = math.ceil(
                        (earliest - self.time - 0.02) / window)
                    start = self.time + max(0, steps) * window + 0.02
                    if start < earliest:
                        start += window
                if name == "repeat":
                    self._quiet_until = max(
                        float(getattr(self, "_quiet_until", 0.0)),
                        start + samples.size / float(SAMPLE_RATE) + 0.05)
                self._events.append((start, samples * 0.9))
                self.teacher["last_said"] = text
                self.teacher["gaze"] = target or "bot"
            # A point at a different thing is stale once another word is
            # said; pointing while naming the same thing is kept (OPEN-60).
            if (self.teacher.get("point") is not None and target
                    and target != self.teacher.get("point")):
                self.teacher["point"] = None
        elif name == "look":
            self.teacher["gaze"] = target or "bot"
            self.teacher["point"] = None
        elif name in ("point", "ask"):
            self.teacher["point"] = target
            self.teacher["gaze"] = target or "bot"
            self._point_until = self.time + float(P.TEACHER_POINT_HOLD_S)
        return action

    def tick(self):
        """Advance the short visual transients once per action, not per look."""
        if (self.teacher.get("point") is not None
                and self.time >= self._point_until):
            self.teacher["point"] = None
        self._reach_flash = max(0.0, self._reach_flash - 1.0)
        self._press_flash = max(0.0, self._press_flash - 1.0)
        for button in self.buttons:
            button["down"] = max(0.0, button["down"] - 1.0)
        for name, x, y in (("tv", 3.0, 0.10),
                           ("phone", 5.12, 1.95),
                           ("caregiver", self.caregiver["x"],
                            self.caregiver["y"])):
            if self._looking_at(x, y):
                self._last_look[name] = self.time

    # -- the eye ---------------------------------------------------------

    def render(self, fovea=True, fovea_center=None):
        width, height = self.width, self.height
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        horizon = height // 2
        focal = width / (2.0 * math.tan(self.FOV / 2.0))
        depth = np.full(width, 1.0e9, dtype=np.float64)

        # Floor and ceiling; the wall strip is painted over them per column.
        for row in range(height):
            if row < horizon:
                shade = 0.55 + 0.45 * (row / max(1.0, horizon))
                frame[row, :] = tuple(int(c * shade) for c in self.CEILING)
            else:
                shade = 1.0 - 0.35 * ((row - horizon)
                                      / max(1.0, height - horizon))
                frame[row, :] = tuple(int(c * shade) for c in self.FLOOR)

        for column in range(width):
            angle = (self.agent["heading"] - self.FOV / 2.0
                     + (column + 0.5) / width * self.FOV)
            distance, side = self._wall(angle)
            depth[column] = distance
            top = horizon - (self.HEIGHT - self.EYE_Z) * focal / distance
            bottom = horizon + self.EYE_Z * focal / distance
            base = self.WALL_Y if side == "y" else self.WALL_X
            shade = max(0.42, min(1.0, 1.15 - distance / 8.0))
            color = tuple(int(c * shade) for c in base)
            y0 = max(0, int(round(top)))
            y1 = min(height, int(round(bottom)))
            if y1 > y0:
                frame[y0:y1, column] = color
                # A darker baseboard makes the floor line visible.
                board = min(y1, max(y0, int(round(bottom)) - 5))
                frame[board:y1, column] = tuple(int(c * 0.55) for c in color)

        self._draw_sprites(frame, depth, focal, horizon)
        self._draw_teacher_cue(frame, focal, horizon)

        if fovea:
            frame = self._foveate(frame, fovea_center)
        return frame

    def _wall(self, angle):
        dx, dy = math.cos(angle), math.sin(angle)
        ox, oy = self.agent["x"], self.agent["y"]
        best, side = float("inf"), "y"
        for bound, origin, direction, name in (
                (0.02, ox, dx, "x"), (self.WIDTH - 0.02, ox, dx, "x"),
                (0.02, oy, dy, "y"), (self.DEPTH - 0.02, oy, dy, "y")):
            if abs(direction) < 1e-9:
                continue
            distance = (bound - origin) / direction
            if 0 < distance < best:
                best, side = distance, name
        return best, side

    def _sprite(self, image, mask, x, y, base_z, width_m, height_m,
                distance, frame, depth, focal, horizon):
        """Paste one billboard, column by column, behind whatever is nearer."""
        if distance <= 0.05:
            return
        delta = _wrap(math.atan2(y - self.agent["y"], x - self.agent["x"])
                      - self.agent["heading"])
        if abs(delta) > self.FOV * 0.62:
            return
        screen_x = (delta + self.FOV / 2.0) / self.FOV * self.width
        w_px = max(1, int(round(width_m * focal / distance)))
        h_px = max(1, int(round(height_m * focal / distance)))
        bottom = int(round(horizon + (self.EYE_Z - base_z) * focal / distance))
        left = int(round(screen_x - w_px / 2.0))
        top = bottom - h_px
        source_h, source_w = image.shape[:2]
        x0, x1 = max(0, left), min(self.width, left + w_px)
        y0, y1 = max(0, top), min(self.height, bottom)
        if x1 <= x0 or y1 <= y0:
            return
        # Resize once; a billboard is a few hundred pixels at most.
        import cv2
        resized = cv2.resize(image, (w_px, h_px),
                             interpolation=cv2.INTER_NEAREST)
        resized_mask = cv2.resize(mask.astype(np.uint8), (w_px, h_px),
                                  interpolation=cv2.INTER_NEAREST) > 0
        local0 = y0 - top
        local1 = y1 - top
        for column in range(x0, x1):
            if distance >= depth[column]:
                continue
            sx = min(w_px - 1, max(0, column - left))
            if local1 <= local0:
                continue
            rows = resized_mask[local0:local1, sx]
            if not rows.any():
                continue
            target = frame[y0:y1, column]
            target[rows] = resized[local0:local1, sx][rows]
            depth[column] = min(depth[column], distance)

    def _draw_sprites(self, frame, depth, focal, horizon):
        sprites = []
        tv = (3.0, 0.10)
        sprites.append((tv, 2.05, 1.18, 0.92, self._tv_image(),
                        self._rect_mask(160, 90), "tv"))
        for button in self.buttons:
            image, mask = self._button_image(button)
            sprites.append(((button["x"], button["y"]), 0.34, 0.34,
                            button["z"], image, mask, "button"))
        phone = (5.12, 1.95)
        sprites.append((phone, 0.32, 0.56, 0.98, self._phone_image(),
                        self._rect_mask(90, 160), "phone"))
        care = (self.caregiver["x"], self.caregiver["y"])
        sprites.append((care, 0.66, 1.78, 0.0,
                        *self._caregiver_image(self.teacher.get("gaze")),
                        "caregiver"))
        if self._reach_flash > 0:
            sprites.append(((self.agent["x"], self.agent["y"]), 0.34, 0.36,
                            1.02, *self._hand_image(), "hand"))

        rated = []
        for (x, y), width_m, height_m, base_z, image, mask, kind in sprites:
            distance = math.hypot(x - self.agent["x"], y - self.agent["y"])
            rated.append((distance, x, y, base_z, width_m, height_m,
                          image, mask, kind))
        for row in sorted(rated, key=lambda item: -item[0]):
            distance, x, y, base_z, width_m, height_m, image, mask, _kind = row
            self._sprite(image, mask, x, y, base_z, width_m, height_m,
                         distance, frame, depth, focal, horizon)

    def _tv_image(self):
        width, height = 160, 90
        if self._tv_feed_frame is not None:
            import cv2
            return cv2.resize(self._tv_feed_frame, (width, height),
                              interpolation=cv2.INTER_AREA)
        image = np.zeros((height, width, 3), dtype=np.uint8)
        if not self.tv_on:
            image[:] = (10, 10, 14)
            return image
        import cv2
        program = self.tv_program_index()
        phase = self.time * 1.6
        if program == 0:
            # A warm room, a table, and one red ball: the ball scene.
            image[:] = (170, 152, 120)
            cv2.rectangle(image, (0, height - 24), (width, height),
                          (82, 61, 44), -1)
            cx = int(width / 2 + math.sin(phase) * width * 0.22)
            cy = int(height - 24 - 18 + math.cos(phase * 0.8) * 4)
            cv2.circle(image, (cx, cy), 17, (215, 52, 38), -1)
            cv2.circle(image, (cx - 5, cy - 5), 4, (255, 130, 120), -1)
        elif program == 1:
            # A magenta-and-white checker with a yellow cup: different hue,
            # brightness and texture from the ball scene.
            image[:] = (255, 255, 255)
            for yy in range(0, height, 10):
                for xx in range(0, width, 10):
                    if ((xx // 10) + (yy // 10)) % 2 == 0:
                        image[yy:yy + 10, xx:xx + 10] = (255, 0, 255)
            cv2.rectangle(image, (65, 25), (97, 65), (30, 220, 240), -1)
            cv2.ellipse(image, (99, 45), (9, 13), 0, 0, 360,
                        (30, 220, 240), 4)
            cv2.rectangle(image, (62, 22), (100, 28), (20, 150, 200), -1)
        elif program == 2:
            # A yellow top half over a black bottom half: a third scene,
            # visually far from both the ball and the cup.
            image[:height // 2] = (0, 255, 255)
        else:
            # A fourth scene for the new moon word: purple field, pale
            # diamond and bright disc.  Distinct from the other TV scenes
            # under the canonical view (operator precheck).
            image[:] = (6, 2, 112)
            pts = np.array([[80, 2], [157, 45], [80, 87], [2, 45]],
                           dtype=np.int32)
            cv2.fillPoly(image, [pts], (57, 186, 164))
            cv2.circle(image, (80, 45), 15, (88, 196, 163), -1)
            image[:2, :] = (18, 18, 20)
            image[-2:, :] = (18, 18, 20)
            image[:, :2] = (18, 18, 20)
            image[:, -2:] = (18, 18, 20)
            return image
        cv2.rectangle(image, (0, 0), (width - 1, height - 1), (18, 18, 20), 5)
        return image

    def _phone_image(self):
        width, height = 90, 160
        if self._phone_feed_frame is not None:
            import cv2
            return cv2.resize(self._phone_feed_frame, (width, height),
                              interpolation=cv2.INTER_AREA)
        image = np.zeros((height, width, 3), dtype=np.uint8)
        if not self.phone_on:
            image[:] = (12, 12, 16)
            return image
        import cv2
        program = self.phone_program_index()
        if program == 0:
            image[:height // 2] = (155, 190, 225)      # sky
            image[height // 2:] = (72, 120, 62)        # ground
            cv2.rectangle(image, (16, 72), (26, 120), (86, 62, 38), -1)
            cv2.circle(image, (21, 62), 20, (54, 112, 54), -1)
        elif program == 1:
            # Blue and yellow horizontal bands: a second scene with a
            # different hue pattern and texture from the outdoor scene.
            image[:] = (255, 0, 0)
            for yy in range(0, height, 10):
                if (yy // 10) % 2 == 0:
                    image[yy:yy + 10, :] = (0, 255, 255)
        else:
            # Third phone scene for the new moon word: two-colour checker.
            image[:] = (141, 136, 70)
            step = 16
            for yy in range(0, height, step):
                for xx in range(0, width, step):
                    if ((xx // step) + (yy // step)) % 2 == 0:
                        image[yy:yy + step, xx:xx + step] = (83, 25, 46)
            image[:2, :] = (18, 18, 20)
            image[-2:, :] = (18, 18, 20)
            image[:, :2] = (18, 18, 20)
            image[:, -2:] = (18, 18, 20)
        return image

    def _caregiver_image(self, gaze=None):
        width, height = 64, 178
        image = np.zeros((height, width, 3), dtype=np.uint8)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2 = __import__("cv2")
        cv2.rectangle(image, (18, 58), (46, 132), (92, 90, 88), -1)
        cv2.rectangle(image, (18, 58), (46, 132), (92, 90, 88), -1)
        cv2.circle(image, (32, 34), 22, (176, 166, 156), -1)
        cv2.circle(image, (32, 34), 22, (176, 166, 156), -1)
        # The teacher's gaze is drawn where a person's is: the eyes turn
        # toward the target (left/right), so the learner can see it from
        # the frame alone.  Still pixels, not a field the brain reads.
        shift_x = self._teacher_gaze_shift(gaze)
        for eye_x in (24, 40):
            cv2.circle(image, (eye_x, 30), 4, (235, 235, 235), -1)
            cv2.circle(image, (eye_x + shift_x, 30), 3, (30, 30, 30), -1)
        cv2.ellipse(image, (32, 44), (7, 3), 0, 0, 180, (120, 100, 96), 1)
        cv2.rectangle(image, (16, 128), (28, 176), (40, 40, 46), -1)
        cv2.rectangle(image, (36, 128), (48, 176), (40, 40, 46), -1)
        mask[image.any(axis=2)] = 255
        return image, mask

    def _teacher_target_xyz(self, target):
        """World point a teacher cue aims at; None when there is no target."""
        if target == "tv":
            return (3.0, 0.10, 1.15)
        if target == "phone":
            return (5.12, 1.95, 1.10)
        if target == "bot":
            return (self.agent["x"], self.agent["y"], 1.15)
        return None

    def _teacher_gaze_shift(self, gaze):
        """Pupil offset in sprite pixels toward the gaze target."""
        point = self._teacher_target_xyz(gaze)
        if point is None:
            return 0
        gap = float(point[0]) - float(self.caregiver["x"])
        if gap < -0.15:
            return -2
        if gap > 0.15:
            return 2
        return 0

    def _project_point(self, x, y, z, focal, horizon):
        """World point to frame pixels, clamped for an off-screen target."""
        gap_x = float(x) - float(self.agent["x"])
        gap_y = float(y) - float(self.agent["y"])
        distance = math.hypot(gap_x, gap_y)
        if distance < 0.08:
            return None
        delta = _wrap(math.atan2(gap_y, gap_x) - self.agent["heading"])
        half = self.FOV / 2.0
        delta = max(-0.98 * half, min(0.98 * half, delta))
        screen_x = (delta + half) / self.FOV * self.width
        screen_y = horizon + (self.EYE_Z - float(z)) * focal / distance
        return (int(round(min(max(screen_x, 2), self.width - 3))),
                int(round(min(max(screen_y, 2), self.height - 3))))

    def _draw_teacher_cue(self, frame, focal, horizon):
        """A pointing arm from the caregiver toward the pointed-at thing."""
        target = self.teacher.get("point")
        point = self._teacher_target_xyz(target)
        if point is None:
            return
        start = self._project_point(self.caregiver["x"],
                                    self.caregiver["y"], 1.22,
                                    focal, horizon)
        end = self._project_point(*point, focal, horizon)
        if start is None or end is None:
            return
        if math.hypot(end[0] - start[0], end[1] - start[1]) < 4:
            return
        import cv2
        # # ASSUMPTION (rendering): the arm and hand are sized as a
        # pre-attentive colour/luminance cue, not a new channel.  The hand
        # is the endpoint `ActionChooser.target` sees, so the learner's
        # eye turns or saccades toward what the teacher points at using
        # only the frame (OPEN-58, OPEN-60).
        skin = (198, 158, 126)
        cv2.line(frame, start, end, skin, 9, cv2.LINE_AA)
        cv2.circle(frame, end, 12, skin, -1, cv2.LINE_AA)

    def _button_image(self, button):
        size = 40
        image = np.zeros((size, size, 3), dtype=np.uint8)
        mask = np.zeros((size, size), dtype=np.uint8)
        cv2 = __import__("cv2")
        pressed = button["down"] > 0.0
        radius = 13 if pressed else 16
        cv2.circle(image, (size // 2, size // 2), radius,
                   tuple(int(c * (0.6 if pressed else 1.0))
                         for c in button["color"]), -1)
        cv2.circle(image, (size // 2, size // 2), radius,
                   (235, 235, 235), 1)
        mask[image.any(axis=2)] = 255
        return image, mask

    def _hand_image(self):
        width, height = 54, 70
        image = np.zeros((height, width, 3), dtype=np.uint8)
        mask = np.zeros((height, width), dtype=np.uint8)
        cv2 = __import__("cv2")
        cv2.rectangle(image, (16, 24), (38, 70), (198, 158, 126), -1)
        cv2.circle(image, (27, 22), 17, (198, 158, 126), -1)
        cv2.rectangle(image, (14, 10), (20, 28), (198, 158, 126), -1)
        cv2.rectangle(image, (23, 6), (29, 28), (198, 158, 126), -1)
        cv2.rectangle(image, (32, 8), (38, 28), (198, 158, 126), -1)
        mask[image.any(axis=2)] = 255
        return image, mask

    @staticmethod
    def _rect_mask(width, height):
        return np.full((height, width), 255, dtype=np.uint8)

    def _foveate(self, frame, centre=None):
        import cv2
        height, width = frame.shape[:2]
        small = cv2.resize(frame, (max(1, width // 8), max(1, height // 8)),
                           interpolation=cv2.INTER_AREA)
        blurred = cv2.resize(small, (width, height),
                             interpolation=cv2.INTER_LINEAR)
        if centre is None:
            centre = (width / 2.0, height / 2.0)
        yy, xx = np.mgrid[0:height, 0:width]
        radius = max(1.0, 0.20 * width)
        distance = np.hypot(xx - float(centre[0]),
                            yy - float(centre[1])) / radius
        mask = np.clip(2.0 - distance, 0.0, 1.0)[:, :, None]
        return (frame * mask + blurred * (1.0 - mask)).astype(np.uint8)

    # -- the ear ---------------------------------------------------------

    def _make_phone_loop(self, program):
        """Outdoor ambience plus the word for the scene on the phone."""
        return _loop(5.0, [
            (0.45, _tone(2100, 70) * 0.45),
            (0.62, _tone(2500, 55) * 0.35),
            (2.00, _vowel(program["f1"], program["f2"], 180)),
            (3.10, _tone(1900, 80) * 0.40),
            (4.40, _vowel(program["f1"], program["f2"], 180)),
        ])

    def _gain(self, x, y):
        distance = math.hypot(x - self.agent["x"], y - self.agent["y"])
        angle = _wrap(math.atan2(y - self.agent["y"],
                                 x - self.agent["x"])
                      - self.agent["heading"])
        front = 0.45 + 0.55 * (0.5 + 0.5 * math.cos(angle))
        return front / (1.0 + 0.42 * distance)

    def _add_loop(self, target, loop, gain, start):
        if not len(loop):
            return
        count = len(target)
        index = (start + np.arange(count, dtype=np.int64)) % len(loop)
        target += loop[index] * float(gain)

    def audio(self, seconds=0.5):
        """
        One microphone buffer: room tone, television, caregiver, phone,
        clicks, and the bot's own voice, mixed at the agent's position.

        Only a waveform crosses.  There is no "tv_is_on" field in the
        returned value; a listener has to hear the difference.
        """
        count = max(1, int(round(float(seconds) * SAMPLE_RATE)))
        start = int(round(self.time * SAMPLE_RATE))
        out = np.zeros(count, dtype=np.float32)
        # A real room is never digitally silent.
        out += self._noise.normal(0.0, 0.006, count).astype(np.float32)

        tv_program = self.tv_program_index()
        phone_program = self.phone_program_index()
        quiet = bool(self._quiet_audio) or (
            self.time < float(getattr(self, "_quiet_until", 0.0)))
        if not quiet:
            if self.tv_on:
                if self._tv_feed_audio is not None and len(self._tv_feed_audio):
                    self._add_loop(out, self._tv_feed_audio,
                                   0.95 * self._gain(3.0, 0.1), start)
                else:
                    self._add_loop(out, self._tv_loops[tv_program],
                                   1.55 * self._gain(3.0, 0.1), start)
                if self.caregiver_auto:
                    self._add_loop(out, self._care_tv_loops[tv_program],
                                   1.55 * self._gain(self.caregiver["x"],
                                                     self.caregiver["y"]),
                                   start)
            if self.phone_on:
                if (self._phone_feed_audio is not None
                        and len(self._phone_feed_audio)):
                    self._add_loop(out, self._phone_feed_audio,
                                   0.80 * self._gain(5.12, 1.95), start)
                else:
                    self._add_loop(out, self._phone_loops[phone_program],
                                   1.10 * self._gain(5.12, 1.95), start)
                if self.caregiver_auto:
                    self._add_loop(out, self._care_phone_loops[phone_program],
                                   1.55 * self._gain(self.caregiver["x"],
                                                     self.caregiver["y"]),
                                   start)

        begin = self.time
        end = begin + seconds
        keep = []
        for at, samples in self._events:
            sample_end = at + len(samples) / float(SAMPLE_RATE)
            if sample_end < begin:
                continue
            if at > end:
                keep.append((at, samples))
                continue
            offset = int(round((max(at, begin) - begin) * SAMPLE_RATE))
            source = int(round((max(at, begin) - at) * SAMPLE_RATE))
            take = min(count - offset, len(samples) - source)
            if take > 0:
                out[offset:offset + take] += samples[source:source + take]
            if sample_end > end:
                keep.append((at, samples))
        self._events = keep
        self.time = end
        return (np.clip(out, -1.0, 1.0) * 32767.0).astype("<i2")

    def speak(self, commands):
        """Put the bot's own voice into the room at its mouth."""
        if commands:
            self._bot_voice_at = self.time
        at = self.time
        for command in commands or []:
            if command.get("cmd") == "say":
                f1 = float(command.get("f1") or 0.0)
                f2 = float(command.get("f2") or 0.0)
                ms = int(command.get("ms") or 250)
                burst = command.get("onset") == "stop"
                if f1 > 0 and f2 > 0:
                    samples = _vowel(
                        f1, f2, ms, burst=burst,
                        from_f1=command.get("from_f1"),
                        from_f2=command.get("from_f2"),
                        transition_ms=command.get("transition_ms", 0.0))
                    self._events.append((at, samples * 0.9))
                    at += ms / 1000.0 + (0.04 if burst else 0.0)
            elif command.get("cmd") == "tone":
                for note in command.get("notes") or []:
                    try:
                        hz, ms = float(note[0]), float(note[1])
                    except (TypeError, ValueError, IndexError):
                        continue
                    if hz > 0:
                        self._events.append((at, _tone(hz, ms)))
                    at += max(0.0, ms / 1000.0)
        if commands:
            self._bot_voice_until = max(
                float(getattr(self, "_bot_voice_until", -1e9)), float(at))


class HabitatEye:
    """
    The eye, the ear and the hand for `Habitat`, in the shape `main` uses.

    `act` returns the action it took, and nothing else.  There is no
    ``blocked`` or ``touched`` in this interface: whether a movement worked
    or a reach found a button is visible in the next frame, not told to the
    brain.
    """

    def __init__(self, width=320, height=240, state=None):
        self.habitat = Habitat(width=width, height=height, state=state)
        self.available = True
        self.world = self.habitat
        self.gaze = [0.0, 0.0]
        self.fixation = FixationalEyeMovements()
        self.frame = self.habitat.render(fovea_center=self._gaze_point())
        self.forward = ForwardModel(dim=FEATURE_DIM)
        self.chooser = ActionChooser(width=self.habitat.width)
        self.body = None
        # Strict action success for the live evaluator: one reach is one
        # attempt, and it succeeds only when `press()` found a button.  The
        # button id itself still stays in the world and never reaches the
        # brain (CAP-7).
        self.reach_attempts = 0
        self.reach_successes = 0
        self.move_attempts = 0
        self.move_successes = 0
        self.turn_attempts = 0
        self.turn_successes = 0
        self.steps = 0
        self.started = time.time()
        self.run_name = None
        self.rate = SAMPLE_RATE

    def _gaze_point(self):
        return self.fixation.center(
            self.habitat.width / 2.0 + self.gaze[0],
            self.habitat.height / 2.0 + self.gaze[1])

    def saccade(self, dx, dy):
        limit_x = self.habitat.width * 0.25
        limit_y = self.habitat.height * 0.25
        self.gaze[0] = max(-limit_x, min(limit_x, self.gaze[0] + float(dx)))
        self.gaze[1] = max(-limit_y, min(limit_y, self.gaze[1] + float(dy)))
        return tuple(round(value, 1) for value in self.gaze)

    def see(self):
        return self.frame

    def hear(self, seconds=0.5):
        return self.habitat.audio(seconds)

    def speak(self, commands):
        self.habitat.speak(commands)

    def act(self, analysis=None):
        attention = (analysis or {}).get("attention")
        before = frame_feature(self.frame)
        action = self.chooser.choose(self.frame, attention, self.forward)
        if action == "turn":
            self.turn_attempts += 1
            self.turn_successes += 1
            self.habitat.turn(self.chooser.side)
        elif action == "saccade":
            self.saccade(*self.chooser.saccade)
        elif action == "move":
            pos_before = (self.habitat.agent["x"], self.habitat.agent["y"])
            self.habitat.move()
            self.move_attempts += 1
            pos_after = (self.habitat.agent["x"], self.habitat.agent["y"])
            if pos_after != pos_before:
                self.move_successes += 1
        elif action == "reach":
            self.reach_attempts += 1
            if self.habitat.press() is not None:
                self.reach_successes += 1
        else:                                  # keep the vocabulary closed
            self.habitat.reach()
        self.chooser.used(action)
        self.habitat.tick()
        if action in ("turn", "saccade"):
            self.fixation.reset()
        else:
            self.fixation.advance()
        self.frame = self.habitat.render(fovea_center=self._gaze_point())
        error = self.forward.observe(
            before, action, frame_feature(self.frame))
        if self.body is not None:
            self.body.action_surprise(error)
        self.steps += 1
        return action

    def state(self):
        return self.habitat.state()
