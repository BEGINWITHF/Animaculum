"""
Where a remote observation becomes a perception - the host half of CAP-7.

CAP-7 splits the work down the middle: the device is a dumb sense organ that
ships the raw picture or the raw waveform, and decoding, perception and the
salience gate all belong to the host (依据 PIPE-2 - when to memorise is the
host memory pipeline's decision, so a device may not judge for itself).

The author settled the ambiguity on 2026-09-30 when asked how raw "原始
观测" has to be: "在 ai 眼里他应该是能看到远端摄像机的画面（画面被实时传回
服务器），而服务器再让 ai 感知" - the picture comes back to the server in real
time and the server is what lets the AI perceive it.  So the pixels cross the
wire and the perception happens here, through exactly the same
`seeing.see_frame()` the local camera uses.

Nothing is stored as a picture either: see_frame() turns the frame into
features and drops it (IO-5), so a remote camera cannot smuggle a JPEG into
the bot's memory by arriving from somewhere else.

Like the rest of `core/`, opencv and numpy are imported where they are used
rather than at module level - that is what lets the test suite run on a bare
interpreter with nothing but pytest installed.
"""

import threading
import time

from core.memory_pipeline import audio_salience, visual_salience
from core.parameters import PROMOTE_MIN_AGE_S
from core.seeing import scene_key
from core.uplink import UplinkError

# What a decoded frame may cost.  The body limit is 8 MB of JPEG, and a JPEG
# compresses about 10:1, so an 8 MB file can decode to a 100-megapixel array -
# roughly 300 MB of RGB, before any of the seeing code runs on it.  A 4K frame
# is 8.3 MP, so 12 MP keeps every honest camera and refuses the bomb.
MAX_FRAME_PIXELS = 12_000_000

# Rates a compression/decimation stage can actually produce.  A missing header
# used to default to 44.1 kHz; the same default is kept for old clients, but a
# rate that is present and not on this list is refused instead of silently
# detuning every formant.
PLAUSIBLE_RATES = (8000, 11025, 12000, 16000, 22050, 32000, 44100, 48000)
DEFAULT_RATE = 44100


def _capture_time_detail(meta):
    """
    When the observation actually happened, and whether it had to be moved.

    Returns `(effective_seconds, adjusted)`.  `adjusted` is true when the
    claim was clamped (a clock in the future, or older than the bound) - the
    device's clock was wrong and the host had to choose.  The number is not
    stored on the memory: a person remembers when something happened, not
    what a device claimed and what the host corrected it to (Friedman 1993:
    time is reconstructed from order and context, not read off a stamp;
    DATA-5).  What is kept is a count, for the operator.
    """
    value = meta.get("captured_at")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None, False
    value = float(value)
    if value != value or value in (float("inf"), float("-inf")):
        return None, False

    # Epoch seconds are ~1.7e9 and epoch milliseconds ~1.7e12, so the unit is
    # unambiguous.  The Android client sent milliseconds for a month while
    # this side read seconds; every phone frame then looked like a clock from
    # the future and was clamped to "now", which quietly switched the whole
    # backlog feature off (found 2026-10-31).  The client sends seconds now,
    # and this still accepts both so an older APK keeps working.
    if value > 1e11:
        value /= 1000.0

    now = time.time()
    if value > now:
        return now, True
    oldest = now - float(PROMOTE_MIN_AGE_S)
    if value < oldest:
        return oldest, True
    return value, False


def _capture_time(meta):
    """The effective capture time alone (the detail is in _capture_time_detail)."""
    return _capture_time_detail(meta)[0]


def _jpeg_frame_size(body):
    """
    Width and height from a JPEG's SOF marker, without decoding it.

    The 12 MP ceiling used to be checked after `imdecode`, which is the
    moment the memory has already been spent.  Reading two numbers out of the
    header first makes the refusal cheap (found 2026-10-31).  Returns None
    when the bytes do not look like a JPEG, and the decoder gets to say so.
    """
    body = bytes(body[:64 * 1024])
    if len(body) < 4 or body[0:2] != b"\xff\xd8":
        return None
    index = 2
    while index + 9 <= len(body):
        if body[index] != 0xFF:
            index += 1
            continue
        marker = body[index + 1]
        if marker in (0xD8, 0xD9) or 0xD0 <= marker <= 0xD7:
            index += 2
            continue
        length = int.from_bytes(body[index + 2:index + 4], "big")
        if length < 2:
            return None
        # Every SOF except DHT/JPG/DAC (C4, C8, CC) carries the frame size.
        if (0xC0 <= marker <= 0xCF
                and marker not in (0xC4, 0xC8, 0xCC)):
            if index + 9 > len(body):
                return None
            height = int.from_bytes(body[index + 5:index + 7], "big")
            width = int.from_bytes(body[index + 7:index + 9], "big")
            return width, height
        index += 2 + length
    return None


def _vision_libs():
    try:
        import cv2
        import numpy as np
    except ImportError as exc:
        # Told to the device rather than swallowed: an uplink that answers
        # 200 for a frame nobody looked at would be a silent lie.
        raise UplinkError(503, "this host cannot see: %s" % exc) from None
    return cv2, np


def _audio_lib():
    try:
        import numpy as np
    except ImportError as exc:
        raise UplinkError(503, "this host cannot hear: %s" % exc) from None
    return np


class HostIngest:
    """
    Callable for `core.uplink.ObservationServer(deliver=...)`.

    `lock` serialises against the local sensing loop: the pipeline, the
    sensory ledgers and their state files are shared, and one thread must not
    be writing a JSON file while the other is mid-sleep.
    """

    def __init__(self, senses, pipeline, lock=None, learn=None):
        self.senses = senses
        self.pipeline = pipeline
        self.lock = lock if lock is not None else threading.RLock()
        # STEP-2 input half (OPEN-10).  The local eye and this one share a
        # pipeline, so they must share a way to learn from what was
        # memorised - otherwise a frame from a device would be remembered
        # and never learned from, and the bot would learn only from itself.
        self.learn = learn
        # How many observations arrived with a clock the host had to correct.
        # A count, not a field on the memory (Friedman 1993; DATA-5).
        self.clock_adjustments = 0
        # Units heard in the current phrase, and the scene they were heard
        # in.  A phrase is not one chunk: the panel sends half a second and
        # a syllable is 250 ms (2026-11-02).
        self._phrase = []
        self._phrase_scene = None
        self._phrase_at = 0.0
        # Heard unit sequence for multi-word contingent repetition, across
        # 0.5 s chunks.  Kept only while a pending phrase's unit sequence is
        # matched as a proper prefix; otherwise confirmation is delivered at
        # once exactly as before (2026-12-28).
        self._heard_units = []
        self._heard_scene = None
        self._heard_at = 0.0
        self._heard_pending = None
        self._heard_expected = []

    def __call__(self, channel, body, meta):
        with self.lock:
            if channel == "vision":
                return self._vision(body, meta)
            if channel == "sound":
                return self._sound(body, meta)
        raise UplinkError(415, "unsupported channel: %r" % (channel,))

    def _vision(self, body, meta):
        cv2, np = _vision_libs()
        size = _jpeg_frame_size(body)
        if size is not None and size[0] * size[1] > MAX_FRAME_PIXELS:
            # Refuse before decoding: the allocation is the attack.
            raise UplinkError(
                413, "frame too large: %d x %d (max %.0f MP)"
                % (size[0], size[1], MAX_FRAME_PIXELS / 1e6))
        frame = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            # A device that ships a truncated frame gets told so, rather than
            # having its failure recorded as a memory of nothing.
            raise UplinkError(400, "not a decodable jpeg frame")
        pixels = int(frame.shape[0]) * int(frame.shape[1])
        if pixels > MAX_FRAME_PIXELS:
            raise UplinkError(
                413, "frame too large after decoding: %.1f MP (max %.0f MP)"
                % (pixels / 1e6, MAX_FRAME_PIXELS / 1e6))

        device = meta.get("device") or "unnamed"
        result = self.senses.see_frame(frame, source="camera:%s" % device)
        if not result or "analysis" not in result:
            raise UplinkError(422, "frame could not be analysed")

        what = result["analysis"].get("what") or []

        # CAP-7: the gate is here, on the host, in the same place a frame
        # from the local camera meets it.  The device never sees the result.
        captured_at, adjusted = _capture_time_detail(meta)
        if adjusted:
            self.clock_adjustments += 1
        entry = self.pipeline.record(
            "seeing",
            {"what": what},
            salience=visual_salience(
                self.senses.seeing.last_induction,
                self.senses.seeing.known_objects,
            ),
            # Stamped by when it was seen, not when it arrived - see
            # _capture_time.  A device that was offline all day ships a
            # backlog, and that backlog has to remain a day of events
            # rather than one crowded moment.
            now=captured_at,
        )
        # STEP-2 input half (OPEN-10): learn from what was memorised, and
        # from nothing else - the same gate decides both.  A device frame
        # gets learned from exactly like a local one, which is the whole
        # point of sharing one pipeline between the two threads.
        if entry is None:
            # The gate said no - asleep, or too dull.  Perception has
            # already written the category ledger by then (it has to: the
            # salience it was judged by came from that induction), so take
            # it back.  Otherwise a sleeping bot grows categories from the
            # frames it is throwing away (PIPE-4, IO-6).
            self.senses.seeing.undo_last()
        if self.learn is not None:
            self.learn(entry, self.senses.seeing.last_induction,
                       surprise=self.pipeline.last_error)
        # Only the count crosses back.  The perceptual representation is the
        # bot's own; the device is an eye, not a reader.
        return {"channel": "vision", "recorded": entry is not None,
                "regions": len(what)}

    def _sound(self, body, meta):
        np = _audio_lib()
        if len(body) % 2:
            raise UplinkError(400, "pcm body must be an even number of bytes")
        samples = np.frombuffer(body, dtype="<i2")
        if samples.size == 0:
            raise UplinkError(400, "empty audio body")

        # The header said how many channels the bytes have; until 2026-10-31
        # nothing read it, so a stereo client was analysed as if its
        # interleaved samples were mono - every frequency doubled, every
        # formant wrong, and no error anywhere.  One or two channels are
        # accepted and two are mixed down here, on the host, where perception
        # lives (CAP-7).
        channels = int(meta.get("channels") or 1)
        if channels not in (1, 2):
            raise UplinkError(400, "unsupported channel count: %r" % (channels,))
        if channels == 2:
            if samples.size % 2:
                raise UplinkError(400, "stereo body is not whole frames")
            samples = samples.reshape(-1, 2).mean(axis=1).astype("<i2")

        volume = float(np.abs(samples).mean()) / 32768.0

        # A real room has a noise floor, and the author's rule is that the
        # bot cannot avoid it: room tone is part of what it hears, not
        # something a filter may throw away before the ear sees it.  Only a
        # digitally silent buffer is refused - there is literally nothing to
        # perceive - and whether the room tone is worth *remembering* is the
        # gate's decision (PIPE-4), not this function's.
        if not np.any(samples):
            # A digitally silent buffer ends any phrase being collected; it
            # is not itself perceived (2026-11-02).
            self._flush_phrase()
            words = getattr(self.senses, "words", None)
            if words is not None:
                body = getattr(self.pipeline, "body", None)
                self._flush_heard_sequence(words, body, time.time())
            return {"channel": "sound", "recorded": False, "silence": True}

        # OPEN-22: the same ear the local loop uses, behind the same gate.
        # A device ships PCM and hears nothing (CAP-7); the host is what
        # hears it, so the streams, the eleven descriptors and the category
        # index are all decided here - and none of them cross back.
        rate = int(meta.get("sample_rate") or DEFAULT_RATE)
        if rate not in PLAUSIBLE_RATES:
            # A 16 kHz client that forgot its header used to be analysed at
            # 44.1 kHz: every pitch and formant off by 2.75x, silently.
            raise UplinkError(
                400, "unsupported sample rate: %r (one of %s)"
                % (rate, ", ".join(str(r) for r in PLAUSIBLE_RATES)))
        # Through the body, not straight into the ear: the wrapper is what
        # raises load and awareness and what feeds the word learner
        # (CAP-11).  Calling `hearing.hear_samples` directly silently skipped
        # both, which is why a whole teaching session left `auditions` at 0.
        sensed = self.senses.hear_samples(samples, rate)
        what = (sensed or {}).get("what") or []

        heard_f1 = heard_f2 = None
        if what:
            try:
                from core import formants
                heard_f1 = round(formants.hz_from_fraction(
                    float(what[0][8])), 1)
                heard_f2 = round(formants.hz_from_fraction(
                    float(what[0][9])), 1)
            except (IndexError, TypeError, ValueError):
                pass
        words_now = getattr(self.senses, "words", None)
        expected = (words_now.expected_self()
                    if words_now is not None else None)
        expected_f1 = round(float(expected[0]), 1) if expected else None
        expected_f2 = round(float(expected[1]), 1) if expected else None

        # CAP-11 stage 3, extended 2026-10-31.  A person recognises their own
        # voice and does not file it as something the world said.  Until now
        # only the word learner made that distinction; the sound still reached
        # the auditory ledger, the body and memory as an external observation.
        # The expected formants are set when the device *takes* the command
        # (core/uplink.py `on_commands`), so the window starts when playback
        # does, not when the host queued it.
        words = getattr(self.senses, "words", None)
        heard_units = []
        heard_scene = None
        if words is not None and what:
            # The same read-only recognition the mouth uses: it says which
            # learned units this buffer contains, and learns nothing.  The
            # imitation loop needs the ids, not just the first formant pair.
            try:
                heard = words.recognize(samples, rate)
                heard_units = [int(unit) for unit, _similarity in heard]
                if heard_units:
                    ranked = words.comprehend(heard_units)
                    heard_scene = ranked[0][1] if ranked else None
            except Exception:                 # noqa: BLE001 - hearing must not kill the host
                heard_units, heard_scene = [], None
        if words is not None and what:
            own = any(words.is_self(stream) for stream in what)
            if own:
                # Perception already wrote the ledger to judge salience; take
                # it back.  No body, no memory, no word: my own voice is not
                # news about the room.
                self.senses.hearing.undo_last()
                return {"channel": "sound", "recorded": False, "self": True,
                        "heard_f1": heard_f1, "heard_f2": heard_f2,
                        "expected_f1": expected_f1,
                        "expected_f2": expected_f2,
                        "heard_units": heard_units,
                        "heard_scene": heard_scene}

        # OPEN-24/25: the body answers to *hearing*, not to memory.  A quiet
        # piece that never clears the gate can still move valence and
        # arousal - the gate is the decision to remember, not the decision
        # to feel (PIPE-4 governs records, not the body).
        body = getattr(self.pipeline, "body", None)
        if body is not None and what:
            body.heard(what[0], tonality=self.senses.hearing.tonality())

        captured_at, adjusted = _capture_time_detail(meta)
        if adjusted:
            self.clock_adjustments += 1
        entry = self.pipeline.record(
            "hearing",
            {"what": what},
            salience=audio_salience(volume),
            # D4's second half: an unattended change does not break the
            # event it sits in (Sussman 2017 L43/L46).  Same value, same
            # rule as the local ear - one pipeline, one notion of attention.
            attention=self.senses.hearing.focus_level,
            # Stamped by when it was heard, not when it arrived - the same
            # backlog rule the eye above follows, and the same bound.
            now=captured_at,
            # The block's duration is what a multisensory binding window
            # needs (OPEN-32); the host knows it from the sample count.
            duration_s=float(samples.size) / float(max(1, rate)),
        )
        if entry is None:
            # Same rule as the eye above: no memory, no category.
            self.senses.hearing.undo_last()
        else:
            # CAP-11: words are learned from what was *memorised*, not from
            # everything that arrived.  Putting this before the gate made the
            # vocabulary grow while the bot was asleep - the same PIPE-4
            # leak the categories had, one layer up.
            self._observe_words(samples, rate)
            # M5: if the external sound is a word form the learner just said,
            # while it still holds the referent, treat it as contingent
            # social feedback: one more use of the form and a small valence
            # lift.  It is detected from PCM recognition, not a text channel.
            if words is not None and (
                    heard_scene or heard_units or self._heard_units):
                self._note_hearing(words, body, heard_scene, heard_units,
                                   time.time())
        if self.learn is not None:
            self.learn(entry, self.senses.hearing.last_induction,
                       surprise=self.pipeline.last_error)
        # The gate's two numbers travel back with the answer so the panel can
        # say "heard, 0.15 < 0.25" instead of only "nothing worth keeping".
        decision = getattr(self.pipeline, "last_gate", None) or {}
        return {"channel": "sound", "recorded": entry is not None,
                "heard_f1": heard_f1, "heard_f2": heard_f2,
                "expected_f1": expected_f1, "expected_f2": expected_f2,
                "heard_units": heard_units, "heard_scene": heard_scene,
                "salience": decision.get("salience"),
                "gate": decision.get("gate")}

    def _reset_heard_sequence(self):
        self._heard_units = []
        self._heard_scene = None
        self._heard_at = 0.0
        self._heard_pending = None
        self._heard_expected = []

    def _deliver_hearing(self, words, body, scene, units, now):
        try:
            confirmed = words.acknowledge_hearing(
                scene, now, units=units)
        except Exception:                   # noqa: BLE001 - feedback is optional
            confirmed = False
        if confirmed and body is not None:
            body.social_signal(positive=True, now=now)
        elif not confirmed and body is not None:
            # A different known form inside the same short window is
            # corrective social feedback: undo one use and lower
            # valence slightly (M5, 2026-12-20).
            try:
                corrected = words.acknowledge_correction(
                    scene, now, units=units)
            except Exception:               # noqa: BLE001 - feedback is optional
                corrected = False
            if corrected:
                body.social_signal(positive=False, now=now)

    def _note_hearing(self, words, body, heard_scene, heard_units, now):
        """
        Accumulate consecutive chunk recognitions for a multi-word expected
        sequence.  When the pending phrase has a unit sequence (e.g. a pair or
        triple utterance), a chunks' units that are a proper prefix are held
        until the rest arrives (or silence/change flushes).  Any other case is
        delivered immediately, preserving single-word and partial-confirm
        behavior.
        """
        if not heard_units:
            self._flush_heard_sequence(words, body, now)
            return
        pending = getattr(words, "_expected_understanding", None)
        expected = []
        if isinstance(pending, dict):
            expected = [int(unit) for unit in (pending.get("units") or [])]
        if self._heard_units and (
                pending is not self._heard_pending
                or expected != self._heard_expected
                or now - self._heard_at > 1.5):
            self._flush_heard_sequence(words, body, now)
        if not self._heard_units:
            self._heard_pending = pending
            self._heard_expected = list(expected)
        self._heard_units.extend(int(unit) for unit in (heard_units or []))
        self._heard_scene = heard_scene or self._heard_scene
        self._heard_at = now
        if (len(expected) >= 2 and self._heard_units
                and len(self._heard_units) < len(expected)
                and expected[:len(self._heard_units)] == self._heard_units):
            hold = getattr(words, "continue_understanding", None)
            if hold is not None:
                hold(now)
            return
        scene = self._heard_scene
        units = list(self._heard_units)
        self._reset_heard_sequence()
        self._deliver_hearing(words, body, scene, units, now)

    def _flush_heard_sequence(self, words, body, now):
        if not self._heard_units:
            self._reset_heard_sequence()
            return
        scene = self._heard_scene
        units = list(self._heard_units)
        self._reset_heard_sequence()
        self._deliver_hearing(words, body, scene, units, now)

    def _observe_words(self, samples, rate):
        words = getattr(self.senses, "words", None)
        if words is None:
            return
        # OPEN-57: bind heard syllables to the thing attention is on, not to
        # every category present in the frame.
        scene = scene_key(self.senses.seeing)
        try:
            units = words.observe(samples, rate, scene)
        except Exception:                   # noqa: BLE001 - never kill the host
            return
        self._accumulate_phrase(scene, units, time.time())

    def _accumulate_phrase(self, scene, units, now):
        """
        Join syllables across chunks into one possible word form.

        # ASSUMPTION: units heard within 1.6 s in the same scene are one
        # phrase; silence or a scene change ends it.  The panel sends half a
        # second per request and the mouth makes 250 ms syllables, so a
        # two-syllable form is normally split across two requests.
        """
        if not units:
            self._flush_phrase()
            return
        if scene != self._phrase_scene or now - self._phrase_at > 1.6:
            self._flush_phrase()
            self._phrase_scene = scene
            self._phrase = []
        self._phrase.extend(int(unit) for unit in units)
        self._phrase_at = now

    def _flush_phrase(self):
        """Offer the finished sequence to cross-situational learning."""
        units = self._phrase[-3:]
        scene = self._phrase_scene
        self._phrase = []
        self._phrase_scene = None
        self._phrase_at = 0.0
        if not scene or len(units) < 2:
            return
        words = getattr(self.senses, "words", None)
        if words is None:
            return
        try:
            words.learn_phrase(scene, units)
        except Exception:                   # noqa: BLE001 - never kill the host
            pass
