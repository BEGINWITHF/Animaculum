"""
A teacher that lives in the habitat, not inside Animaculum.

The teacher is a second agent.  It can see the room and the learner's
behaviour, and it acts through the same kind of body the learner has: a
gaze, a point, and a voice.  Nothing it knows travels as text into the
learner; the learner only gets pixels and PCM.

Backends:

* `ScriptedTeacher` - a small contingent state machine.  It is the baseline
  and the fallback, and it works without a network.
* `LocalTeacher` - the decision comes from a local Ollama chat model
  (default: Bonsai 27B on the desktop host).  The model chooses *what to do
  next*; the same small wrapper enforces the teaching rules (one word, wait
  for attention, do not flood), because a raw model has no sense of a
  two-second turn.
* `DeepSeekTeacher` - retained for compatibility with older configs; the
  local model is the default provider in `configs/teacher.example.json`.

The teacher's observation is deliberately a structured view of the shared
world.  It is not a channel into the learner; the learner never sees this
dict.  A later version can replace it with the teacher's own camera.
"""

import json
import os
import time

from core.communication import DialoguePolicy

DEFAULT_ENDPOINT = "https://api.deepseek.com/chat/completions"
DEFAULT_MODEL = "deepseek-chat"
DEFAULT_LOCAL_ENDPOINT = "http://100.116.52.73:11435"
DEFAULT_LOCAL_MODEL = "bonsai-27b"

ALLOWED_ACTIONS = {"wait", "look", "point", "say", "repeat"}
ALLOWED_TARGETS = {"tv", "phone", "bot", "caregiver"}


def _load_config(path="configs/teacher.json"):
    try:
        with open(path, "r", encoding="utf-8") as handle:
            return json.load(handle)
    except (FileNotFoundError, ValueError, OSError):
        return {}


class ScriptedTeacher:
    """
    A caregiver that waits for attention, says one word, and repeats after
    the learner vocalises.  No language model and no text channel.
    """

    def __init__(self, say_gap=3.0, repeat_gap=1.5):
        self.say_gap = float(say_gap)
        self.repeat_gap = float(repeat_gap)
        self.last_say = {}

    def act(self, observation, now=None):
        now = float(observation.get("time", time.time())
                    if now is None else now)
        bot = observation.get("bot") or {}
        shared = observation.get("joint_attention")
        target = shared if shared in ("tv", "phone") else bot.get(
            "looking_at")
        if bot.get("vocalizing") and target in ("tv", "phone"):
            if now - self.last_say.get(target, -1e9) >= self.repeat_gap:
                self.last_say[target] = now
                return {"action": "repeat", "target": target,
                        "why": "the learner vocalised while looking at it"}
        if target in ("tv", "phone") and (observation.get(target) or {}).get("on"):
            if now - self.last_say.get(target, -1e9) >= self.say_gap:
                self.last_say[target] = now
                return {"action": "say", "target": target,
                        "why": "the learner is looking at this"}
        if target == "caregiver":
            return {"action": "look", "target": "bot",
                    "why": "the learner is looking at me"}
        # If attention never landed, a caregiver still calls once in a while.
        # This is the difference between "waiting forever" and "teaching".
        for name in ("tv", "phone"):
            if not (observation.get(name) or {}).get("on"):
                continue
            if now - self.last_say.get(name, -1e9) >= self.say_gap * 2.0:
                self.last_say[name] = now
                return {"action": "say", "target": name,
                        "why": "calling attention to this"}
        return {"action": "wait", "why": "wait for attention"}

    def stats(self):
        return {"backend": "scripted", "say_gap": self.say_gap}


def _prompt(observation):
    observation = observation or {}
    tv_word = ((observation.get("tv") or {}).get("word") or "ball")
    phone_word = ((observation.get("phone") or {}).get("word") or "outside")
    return (
        "You are the caregiver in a small room with a learner. "
        "The room has a television and a phone; each can be on or off, and "
        "each screen shows one scene at a time. "
        "The television currently shows the scene for the word '%s'; "
        "the phone currently shows the scene for the word '%s'. "
        "Teach like a person, not a label printer. "
        "Use the current word of the screen for the scene it is showing now: "
        "words change when a screen changes scene.\n"
        "Rules, in priority order:\n"
        "1. If bot.vocalizing is true and bot.looking_at is tv or phone, "
        "output repeat with target bot.looking_at and that screen's current "
        "word.\n"
        "2. Otherwise, if bot.looking_at is tv or phone AND that screen's "
        ".on is true, you MUST output say with target bot.looking_at and "
        "that screen's current word.\n"
        "3. Otherwise output wait.\n"
        "One short word per turn; do not flood it with words. "
        "`joint_attention` names the target both of you are looking at, "
        "or null.\n"
        "Return only one JSON object, no prose, from these forms:\n"
        '{"action":"wait"}\n'
        '{"action":"look","target":"bot|tv|phone"}\n'
        '{"action":"point","target":"tv|phone"}\n'
        '{"action":"say","target":"tv","text":"%s"}\n'
        '{"action":"say","target":"phone","text":"%s"}\n'
        '{"action":"repeat","target":"tv|phone","text":"current word"}\n'
        % (tv_word, phone_word, tv_word, phone_word)
        + "Observation:\n" + json.dumps(observation, ensure_ascii=False)
    )


def _parse_action(content):
    text = (content or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        action = json.loads(text)
    except ValueError:
        start, end = text.find("{"), text.rfind("}")
        if start < 0 or end <= start:
            raise
        action = json.loads(text[start:end + 1])
    if not isinstance(action, dict):
        raise ValueError("teacher action is not an object")
    name = str(action.get("action") or "").strip().lower()
    if name not in ALLOWED_ACTIONS:
        raise ValueError("unknown teacher action: %r" % name)
    target = action.get("target")
    if target is not None and str(target) not in ALLOWED_TARGETS:
        raise ValueError("unknown teacher target: %r" % target)
    clean = {"action": name}
    if target is not None:
        clean["target"] = str(target)
    text = action.get("text")
    if text is not None:
        text = str(text).strip()
        if text:
            clean["text"] = text[:80]
    if action.get("why"):
        clean["why"] = str(action["why"])[:160]
    return clean


def _no_space_script(text):
    """True for scripts that normally do not separate words with spaces."""
    for char in str(text or ""):
        code = ord(char)
        if (0x3040 <= code <= 0x30FF          # kana
                or 0x3400 <= code <= 0x9FFF   # CJK
                or 0xAC00 <= code <= 0xD7AF   # Hangul
                or 0x0E00 <= code <= 0x0E7F   # Thai
                or 0x0E80 <= code <= 0x0EFF   # Lao
                or 0x1000 <= code <= 0x109F   # Myanmar
                or 0x1780 <= code <= 0x17FF): # Khmer
            return True
    return False


def enforce_teaching_action(action, observation):
    """
    Apply the teaching rules the model was prompted with, not only parse them.

    The model may only say or repeat a word for a screen that is on and that
    the learner is looking at, may only repeat when the learner vocalised,
    may only point at an on screen, and its text is reduced to one
    whitespace-separated word (a non-segmented language cannot be split
    here).  Returns `(action, rejection_reason)`; `reason` is None when the
    action is accepted.  A rejected action falls back to the scripted
    caregiver rather than entering the room.
    """
    action = dict(action or {})
    name = action.get("action")
    target = action.get("target")
    observation = observation or {}
    bot = observation.get("bot") or {}
    screens = observation
    if name in ("say", "repeat"):
        if target not in ("tv", "phone"):
            return action, "speech needs a screen target"
        if not (screens.get(target) or {}).get("on"):
            return action, "target screen is off"
        if bot.get("looking_at") != target:
            return action, "learner is not looking at the target"
        if name == "repeat" and not bot.get("vocalizing"):
            return action, "learner did not vocalise"
        text = action.get("text")
        if text:
            words = str(text).split()
            if len(words) > 1:
                action["text"] = words[0]
            elif _no_space_script(text):
                from core import parameters as P
                if len(str(text)) > int(P.TEACHER_MAX_NO_SPACE_CHARS):
                    return action, "unsegmented text is longer than one word"
            expected = (screens.get(target) or {}).get("word")
            if isinstance(expected, str) and expected:
                actual = str(action.get("text") or text).strip().lower()
                if actual != expected.strip().lower():
                    return action, "word does not match the current screen scene"
    elif name == "point":
        if target not in ("tv", "phone") or not (
                (screens.get(target) or {}).get("on")):
            return action, "point target is not an on screen"
    return action, None


class DeepSeekTeacher:
    """
    The same teacher interface, decided by a DeepSeek chat model.

    The API key is read from the environment (or a configured variable); it
    is never stored in the repository.  Any network/parse failure falls back
    to the scripted teacher, so the room keeps running.
    """

    backoff_on_guard = True

    def __init__(self, api_key=None, model=DEFAULT_MODEL,
                 endpoint=DEFAULT_ENDPOINT, timeout=20.0, post=None,
                 fallback=None, temperature=0.3):
        self.api_key = api_key or ""
        self.model = model or DEFAULT_MODEL
        self.endpoint = endpoint or DEFAULT_ENDPOINT
        self.timeout = float(timeout)
        self._post = post
        self.fallback = fallback or ScriptedTeacher()
        self.temperature = float(temperature)
        self.last_error = None
        self.calls = 0
        self.failures = 0
        self.cooldown_skips = 0
        self._retry_after = None

    def _request(self, payload):
        if self._post is not None:
            return self._post(self.endpoint, payload, self.timeout)
        import requests
        return requests.post(
            self.endpoint,
            headers={"Authorization": "Bearer %s" % self.api_key,
                     "Content-Type": "application/json"},
            json=payload, timeout=self.timeout)

    def _payload(self, observation):
        return {
            "model": self.model,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system",
                 "content": "You are a careful caregiver. Return JSON only."},
                {"role": "user", "content": _prompt(observation)},
            ],
        }

    def _content(self, data):
        return data["choices"][0]["message"]["content"]

    def act(self, observation, now=None):
        if not self.api_key:
            self.last_error = "no DeepSeek API key"
            return self.fallback.act(observation, now)
        now_value = float((observation or {}).get("time", time.time())
                          if now is None else now)
        if self._retry_after is not None and now_value < self._retry_after:
            self.cooldown_skips += 1
            return self.fallback.act(observation, now)
        payload = self._payload(observation)
        try:
            self.calls += 1
            response = self._request(payload)
            if getattr(response, "status_code", 200) >= 400:
                raise RuntimeError("HTTP %s" % response.status_code)
            data = response.json()
            content = self._content(data)
            action = _parse_action(content)
            action, rejection = enforce_teaching_action(action, observation)
            if rejection is not None:
                raise ValueError("guard: %s" % rejection)
            self.last_error = None
            self._retry_after = None
            if hasattr(self, "_guard_streak"):
                self._guard_streak = 0
            return action
        except Exception as exc:          # noqa: BLE001 - a teacher must not stop the room
            from core import parameters as P
            self.failures += 1
            self.last_error = "%s: %s" % (type(exc).__name__, exc)
            guard_reject = str(exc).startswith("guard:")
            guard_miss = (guard_reject
                          and not getattr(self, "backoff_on_guard", True))
            if guard_miss:
                streak = int(getattr(self, "_guard_streak", 0)) + 1
                self._guard_streak = streak
                limit = int(getattr(self, "guard_failure_streak_limit", 0) or 0)
                if limit and streak >= limit:
                    self._guard_streak = 0
                    guard_miss = False
            if not guard_miss:
                self._retry_after = now_value + float(
                    P.TEACHER_FAILURE_BACKOFF_S)
            else:
                self._retry_after = None
            return self.fallback.act(observation, now)

    def stats(self):
        return {"backend": "deepseek", "model": self.model,
                "calls": self.calls, "failures": self.failures,
                "cooldown_skips": self.cooldown_skips,
                "last_error": self.last_error}


class LocalTeacher(DeepSeekTeacher):
    """
    Teacher backed by a local Ollama chat model (Bonsai on the desktop).

    Speaks Ollama's native `/api/chat` JSON protocol, with thinking disabled
    by default so one short turn returns a JSON action quickly and keeps the
    room's two-second turn rhythm.  No API key is required.
    """

    backoff_on_guard = False

    def __init__(self, model=DEFAULT_LOCAL_MODEL,
                 endpoint=DEFAULT_LOCAL_ENDPOINT, timeout=60.0, post=None,
                 fallback=None, temperature=0.3, think=False,
                 max_tokens=128):
        endpoint = str(endpoint or DEFAULT_LOCAL_ENDPOINT).rstrip("/")
        if not endpoint.endswith("/api/chat"):
            endpoint = endpoint + "/api/chat"
        super().__init__(
            api_key="local", model=model or DEFAULT_LOCAL_MODEL,
            endpoint=endpoint, timeout=timeout, post=post, fallback=fallback,
            temperature=temperature)
        self.think = bool(think)
        self.max_tokens = max(16, int(max_tokens))
        self._guard_streak = 0
        from core import parameters as _P
        self.guard_failure_streak_limit = int(_P.TEACHER_GUARD_STREAK_LIMIT)

    class _Response:
        def __init__(self, status_code, body):
            self.status_code = int(status_code)
            self._body = body

        def json(self):
            return json.loads(self._body.decode("utf-8"))

    def _request(self, payload):
        if self._post is not None:
            return self._post(self.endpoint, payload, self.timeout)
        import urllib.error
        import urllib.request
        data = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint, data=data,
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(request,
                                        timeout=self.timeout) as response:
                return self._Response(
                    getattr(response, "status", 200), response.read())
        except urllib.error.HTTPError as exc:
            return self._Response(exc.code, exc.read())

    def _payload(self, observation):
        return {
            "model": self.model,
            "stream": False,
            "format": "json",
            "think": self.think,
            "options": {
                "temperature": self.temperature,
                "num_predict": self.max_tokens,
            },
            "messages": [
                {"role": "system",
                 "content": "You are a careful caregiver. Return JSON only."},
                {"role": "user", "content": _prompt(observation)},
            ],
        }

    def _content(self, data):
        message = data.get("message") or {}
        content = message.get("content")
        if content is None:
            content = data.get("response") or ""
        return content

    def stats(self):
        return {"backend": "local", "model": self.model,
                "endpoint": self.endpoint,
                "calls": self.calls, "failures": self.failures,
                "cooldown_skips": self.cooldown_skips,
                "last_error": self.last_error}


class TeacherLoop:
    """Ask the teacher at a human turn rate, not at the frame rate."""

    def __init__(self, teacher, period_s=3.0, dialogue=True):
        self.teacher = teacher
        self.period_s = float(period_s)
        self.last = -1e9
        self.actions = 0
        self.dialogue = (DialoguePolicy(teacher.act) if dialogue else None)

    def consider(self, observation, now=None):
        now = time.time() if now is None else float(now)
        if now - self.last < self.period_s:
            return None
        self.last = now
        self.actions += 1
        if self.dialogue is not None:
            return self.dialogue.act(observation, now)
        return self.teacher.act(observation, now)

    def dialogue_stats(self):
        return self.dialogue.stats() if self.dialogue is not None else {}


def build_teacher(config_path="configs/teacher.json"):
    """
    Build the configured teacher, or the scripted baseline.

    A missing config, a missing key, or `provider: scripted` all produce the
    same safe teacher.  `configs/teacher.example.json` documents the fields.
    """
    config = _load_config(config_path)
    provider = str(config.get("provider") or "scripted").lower()
    if provider in ("local", "local-ollama", "ollama", "bonsai"):
        return LocalTeacher(
            model=config.get("model") or DEFAULT_LOCAL_MODEL,
            endpoint=config.get("endpoint") or DEFAULT_LOCAL_ENDPOINT,
            timeout=config.get("timeout_s", 60.0),
            temperature=config.get("temperature", 0.3),
            think=config.get("think", False),
            max_tokens=config.get("max_tokens", 128),
        )
    if provider in ("deepseek", "deepseek-chat"):
        env_name = config.get("api_key_env") or "DEEPSEEK_API_KEY"
        api_key = os.environ.get(env_name, "")
        if not api_key:
            print("Teacher: no %s; using the scripted caregiver." % env_name)
            return ScriptedTeacher()
        return DeepSeekTeacher(
            api_key=api_key,
            model=config.get("model") or DEFAULT_MODEL,
            endpoint=config.get("endpoint") or DEFAULT_ENDPOINT,
            timeout=config.get("timeout_s", 20.0),
        )
    return ScriptedTeacher()
