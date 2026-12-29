"""
Embodied articulatory voice loop: motor plan -> body -> sound -> self-hearing.

This is the human-shaped vocal output path called for by the 2026-12-28 voice
design review:

    learned word / auditory target
        -> inverse body map -> articulatory motor command (jaw, tongue, lips)
        -> fixed vocal-tract body (voice identity + source-filter acoustics)
        -> PCM -> the same ear (formants.estimate / Words.profile)
        -> forward model prediction error -> motor + forward-model adaptation

It is deliberately NOT a text frontend and NOT a pretrained neural TTS.  All
inputs are internal numeric target/body parameters.  The body is a simplified
articulatory source-filter model; a future VocalTractLab backend can implement
the same `render_motor` interface without changing the motor/feedback loop.

Numbers in the body map are # ASSUMPTION (engineering) unless marked SOURCE:
they are calibrated so the existing auditory ear reads the nine benchmark
vowels back inside its self-hearing tolerance (< 0.30).
"""

from __future__ import annotations

import math

import numpy as np

from core import formants
from core import parameters as P
from core import voice_identity as V

SAMPLE_RATE = 16000

# # ASSUMPTION (engineering): simplified articulatory body map parameters.
# F1 is mostly jaw opening; F2 is mostly tongue backness plus lip rounding.
# The ranges cover the project's nine-vowel grid and the learned-unit range.
BASE_F1_MIN = 250.0       # closed jaw (Hz)
BASE_F1_RANGE = 560.0     # jaw 0 -> 1 (Hz)
BASE_F2_MAX = 2400.0      # front tongue / unrounded (Hz)
BASE_F2_TONGUE_DROP = 1300.0   # tongue back 0 -> 1 (Hz)
LIP_ROUND_DROP = 0.22     # fraction F2 drops at full lip rounding

# Inverse/feedback adaptation gains are # ASSUMPTION (engineering): DIVA-style
# motor correction rates, slow enough not to oscillate on one feedback error.
MOTOR_LEARNING_RATE = 0.8
FORWARD_LEARNING_RATE = 0.8

# # ASSUMPTION (engineering): how body state modulates phonation, not identity.
AROUSAL_F0_GAIN = 0.12
FATIGUE_F0_GAIN = 0.10
FATIGUE_BREATH_GAIN = 0.04
AROUSAL_BREATH_GAIN = 0.01


def body_state_values(body_state=None):
    """Read an optional body state as (arousal, fatigue, valence) -> 0..1."""
    if body_state is None:
        return 0.5, 0.0, 0.5
    if isinstance(body_state, dict):
        values = (
            float(body_state.get("arousal", 0.5)),
            float(body_state.get("fatigue", 0.0)),
            float(body_state.get("valence", 0.5)),
        )
    else:
        getters = []
        for name, default in (("arousal", 0.5), ("fatigue", 0.0),
                              ("valence", 0.5)):
            fn = getattr(body_state, name, None)
            try:
                getters.append(float(fn()) if callable(fn) else
                               float(getattr(body_state, name, default)))
            except Exception:                 # noqa: BLE001
                getters.append(default)
        values = tuple(getters)
    return tuple(max(0.0, min(1.0, v)) for v in values)


def _clamp01(value):
    return max(0.0, min(1.0, float(value)))


def _modulated_preset(identity, body_state=None, seed=None):
    """Identity stays fixed; body state only modulates bounded phonation."""
    preset = V.normalise_preset(identity)
    if preset.get("mode") == "impulse":
        # Articulatory body expects a voiced glottal source; keep identity
        # preset selectable but use the cheapest compatible default if not.
        preset = V.normalise_preset(V.WARM if identity in (None, "baseline")
                                    else identity)
    arousal, fatigue, _valence = body_state_values(body_state)
    base_f0 = float(preset.get("f0", 165.0))
    f0 = base_f0 * (1.0 + AROUSAL_F0_GAIN * (arousal - 0.5)
                    - FATIGUE_F0_GAIN * fatigue)
    preset["f0"] = max(70.0, min(300.0, f0))
    breath = float(preset.get("breath", 0.0))
    breath = breath + FATIGUE_BREATH_GAIN * fatigue \
        + AROUSAL_BREATH_GAIN * abs(arousal - 0.5)
    lo, hi, _ = V.RANGES["breath"]
    preset["breath"] = max(lo, min(hi, breath))
    if seed is not None:
        try:
            preset["seed"] = max(1, min(2147483647, int(seed)))
        except (TypeError, ValueError):
            pass
    return preset


def _air_noise(pcm, level=0.08, seed=20261228, rate=SAMPLE_RATE,
               band=(4200.0, 7500.0)):
    """
    Add a shaped, envelope-following breath/frication branch.

    Natural speech is not a pure harmonic buzz: quiet broadband air noise
    above 2 kHz gives the high-frequency breathiness/frication that a pure
    glottal pulse train lacks.  Deterministic LCG noise is band-limited in
    the frequency domain and follows the syllable envelope, so it cannot
    become a constant electrical hiss between syllables.
    """
    if not level or len(pcm) < 32:
        return pcm.astype(np.float32)
    data = np.asarray(pcm, dtype=np.float64)
    n = data.size
    state = int(seed) & 0x7FFFFFFF or 1
    raw = np.empty(n, dtype=np.float64)
    for i in range(n):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        raw[i] = (state / 0x7FFFFFFF) * 2.0 - 1.0
    spectrum = np.fft.rfft(raw)
    freqs = np.fft.rfftfreq(n, 1.0 / float(rate))
    lo, hi = float(band[0]), float(band[1])
    edge = max(100.0, min(600.0, (hi - lo) * 0.25))
    mask = np.zeros_like(freqs)
    mask[(freqs >= lo) & (freqs <= hi)] = 1.0
    up = (freqs >= lo) & (freqs < lo + edge)
    mask[up] = 0.5 - 0.5 * np.cos(np.pi * (freqs[up] - lo) / edge)
    dn = (freqs > hi - edge) & (freqs <= hi)
    mask[dn] = 0.5 + 0.5 * np.cos(
        np.pi * (freqs[dn] - (hi - edge)) / edge)
    noise = np.fft.irfft(spectrum * mask, n=n)
    noise_rms = float(np.sqrt(np.mean(noise * noise))) or 1.0
    # Follow the local syllable envelope, but keep some floor only where
    # speech is actually sounding (no hiss in digital gaps).
    env = np.abs(data)
    env = np.convolve(env, np.ones(400) / 400.0, mode="same")
    peak_env = float(np.max(env)) or 1.0
    env = np.clip(env / peak_env, 0.0, 1.0)
    rms = float(np.sqrt(np.mean(data * data))) or 1.0
    amplitude = rms * float(level) * 2.0
    out = data + (noise / noise_rms) * amplitude * env
    return out.astype(np.float32)


class ArticulatoryBody:
    """
    A fixed vocal body plus a learnable inverse body map.

    `identity` is a Voice Lab preset/name (fixed body/voice identity).
    The default is `young`: among the studied presets it is the one whose
    output the existing LPC ear reads reliably across the broader vowel grid
    (warm/clear/bright have known grid corner failures in the old ear).
    `tract_scale` scales all formants (larger vocal tract -> lower formants).
    `inverse_bias` is the learned motor bias in jaw/tongue/lip coordinates;
    it starts at zero and is adjusted by auditory feedback.
    """

    def __init__(self, identity="young", tract_scale=1.0,
                 inverse_bias=None, air_level=0.06):
        self.identity = V.normalise_preset(identity)
        if self.identity.get("mode") == "impulse":
            self.identity = V.normalise_preset(V.WARM)
        self.tract_scale = max(0.7, min(1.4, float(tract_scale)))
        self.air_level = max(0.0, min(0.15, float(air_level)))
        self.inverse_bias = [float(v) for v in
                             (inverse_bias or [0.0, 0.0, 0.0])][:3]
        while len(self.inverse_bias) < 3:
            self.inverse_bias.append(0.0)

    # -- body map: motor (jaw, tongue, lip, velum) -> acoustic targets -----
    def motor_to_formants(self, motor):
        jaw = _clamp01(motor[0])
        tongue = _clamp01(motor[1])
        lip = _clamp01(motor[2])
        f1 = self.tract_scale * (BASE_F1_MIN + BASE_F1_RANGE * jaw)
        f2 = self.tract_scale * (
            (BASE_F2_MAX - BASE_F2_TONGUE_DROP * tongue) *
            (1.0 - LIP_ROUND_DROP * lip))
        return float(f1), float(f2)

    # -- inverse body map: auditory target -> motor plan -------------------
    def inverse(self, target_f1, target_f2, use_bias=True):
        """Solve jaw/tongue/lip for an auditory (F1, F2) target."""
        f1 = float(target_f1) / self.tract_scale
        f2 = float(target_f2) / self.tract_scale
        jaw = (f1 - BASE_F1_MIN) / BASE_F1_RANGE
        if f2 >= BASE_F2_MAX - BASE_F2_TONGUE_DROP:
            tongue = (BASE_F2_MAX - f2) / BASE_F2_TONGUE_DROP
            lip = 0.0
        else:
            tongue = 1.0
            unrounded = BASE_F2_MAX - BASE_F2_TONGUE_DROP
            lip = (unrounded - f2) / max(1e-9, unrounded * LIP_ROUND_DROP)
        motor = [_clamp01(jaw), _clamp01(tongue), _clamp01(lip), 0.0]
        if use_bias:
            for i in range(3):
                motor[i] = _clamp01(motor[i] + self.inverse_bias[i])
        return motor

    def motor_plan(self, target_f1, target_f2):
        """Human-readable motor plan for one auditory target."""
        motor = self.inverse(target_f1, target_f2)
        f1, f2 = self.motor_to_formants(motor)
        return {
            "target_f1": float(target_f1),
            "target_f2": float(target_f2),
            "motor": motor,
            "motor_names": ("jaw", "tongue", "lip", "velum"),
            "body_target_f1": f1,
            "body_target_f2": f2,
        }

    # -- unvoiced consonants / aspiration / stops --------------------------
    def _noise_segment(self, ms=30.0, low_hz=1800.0, high_hz=6500.0,
                       amplitude=0.30, rate=SAMPLE_RATE, seed=20261228,
                       attack_ms=3.0, decay=True):
        """Deterministic vocal-tract-shaped unvoiced frication/burst noise."""
        count = max(1, int(round(float(rate) * float(ms) / 1000.0)))
        state = int(seed) & 0x7FFFFFFF or 1
        raw = np.empty(count, dtype=np.float64)
        for i in range(count):
            state = (state * 1103515245 + 12345) & 0x7FFFFFFF
            raw[i] = (state / 0x7FFFFFFF) * 2.0 - 1.0
        spec = np.fft.rfft(raw)
        freqs = np.fft.rfftfreq(count, 1.0 / float(rate))
        lo = max(80.0, min(float(low_hz), float(high_hz) - 100.0))
        hi = max(lo + 100.0, min(float(high_hz), 0.48 * float(rate)))
        edge = max(80.0, min(700.0, (hi - lo) * 0.25))
        mask = np.zeros_like(freqs)
        mask[(freqs >= lo) & (freqs <= hi)] = 1.0
        up = (freqs >= lo) & (freqs < lo + edge)
        mask[up] = 0.5 - 0.5 * np.cos(np.pi * (freqs[up] - lo) / edge)
        dn = (freqs > hi - edge) & (freqs <= hi)
        mask[dn] = 0.5 + 0.5 * np.cos(
            np.pi * (freqs[dn] - (hi - edge)) / edge)
        noise = np.fft.irfft(spec * mask, n=count)
        peak = float(np.max(np.abs(noise))) or 1.0
        noise = noise / peak
        attack = max(1, min(count // 2, int(rate * attack_ms / 1000.0)))
        env = np.ones(count, dtype=np.float64)
        env[:attack] = np.linspace(0.0, 1.0, attack) ** 0.7
        if decay:
            tail = np.linspace(1.0, 0.0, max(1, count - attack)) ** 0.8
            env[attack:] = tail
        else:
            rel = max(1, min(count // 3, int(rate * 0.008)))
            env[-rel:] *= np.linspace(1.0, 0.0, rel)
        # Body vowel peak is about 0.55 after voice_identity rendering.
        return (noise * env * 0.55 * float(amplitude)).astype(np.float32)

    # -- effectors ---------------------------------------------------------
    def render_motor(self, motor, ms=250.0, body_state=None,
                     from_motor=None, transition_ms=0.0, burst=True,
                     rate=SAMPLE_RATE, seed=None, f0_scale=1.0):
        """Turn an articulatory motor command into PCM (same voice body)."""
        f1, f2 = self.motor_to_formants(motor)
        from_f1 = from_f2 = None
        if from_motor is not None:
            from_f1, from_f2 = self.motor_to_formants(from_motor)
        preset = _modulated_preset(self.identity, body_state, seed=seed)
        preset["f0"] = max(70.0, min(300.0,
                                     float(preset.get("f0", 165.0))
                                     * float(f0_scale)))
        # Keep the formant target stable for the existing ear; naturalness
        # comes from consonant bursts, gaps, coarticulation and a gentle
        # syllable decay rather than from destabilising F0 within one vowel.
        pcm = V.render_vowel(
            preset, f1, f2, float(ms), burst=bool(burst), rate=int(rate),
            from_f1=from_f1, from_f2=from_f2,
            transition_ms=float(transition_ms))
        count = int(pcm.size)
        if count:
            t = np.linspace(0.0, 1.0, count, dtype=np.float64)
            env = 1.0 - 0.02 * t
            pcm = (pcm * env).astype(np.float32)
        pcm = _air_noise(pcm, level=self.air_level, seed=(seed or 20261228),
                         rate=rate)
        return pcm

    def render_plan(self, plan, ms=250.0, **kwargs):
        return self.render_motor(plan["motor"], ms=ms, **kwargs)

    def render_command(self, command, body_state=None, rate=SAMPLE_RATE,
                       seed=None):
        """Render one existing Voice command through the articulation body."""
        command = command or {}
        if command.get("cmd") == "tone":
            return self.render_call(command.get("notes") or [],
                                    body_state=body_state, rate=rate,
                                    seed=seed)
        if command.get("cmd") != "say":
            return np.zeros(0, dtype=np.float32)
        f1 = float(command.get("f1") or 550.0)
        f2 = float(command.get("f2") or 1500.0)
        motor = self.inverse(f1, f2)
        from_f1, from_f2 = command.get("from_f1"), command.get("from_f2")
        from_motor = None
        if from_f1 is not None and from_f2 is not None:
            from_motor = self.inverse(float(from_f1), float(from_f2))
        return self.render_motor(
            motor, ms=float(command.get("ms") or 250.0),
            body_state=body_state, from_motor=from_motor,
            transition_ms=float(command.get("transition_ms") or 0.0),
            burst=command.get("onset") == "stop", rate=rate, seed=seed)

    def render_call(self, notes, body_state=None, rate=SAMPLE_RATE,
                    seed=None):
        """Non-verbal calls go through the same voice identity body."""
        preset = _modulated_preset(self.identity, body_state, seed=seed)
        return V.render_notes(preset, notes, rate=int(rate)).astype(np.float32)

    def render_sequence(self, items, body_state=None, rate=SAMPLE_RATE,
                        coarticulation_ms=50.0, seed=None, burst=True,
                        gap_ms=35.0, phrase_pitch_drop=0.18,
                        accent_amount=0.09):
        """Render [(f1, f2, ms), ...] as syllables with coarticulation/gaps.

        Burst onsets, short gaps and a small phrase-level pitch declination
        are what make a sequence read as speech rather than a continuous
        synth tone; pass burst=False, gap_ms=0, phrase_pitch_drop=0 for raw
        connected vowels in tests.
        """
        pieces = []
        previous = None
        gap = np.zeros(max(0, int(round(rate * gap_ms / 1000.0))),
                       dtype=np.float32)
        n = max(1, len(items))
        base_seed = 20261228 if seed is None else int(seed)
        for index, (f1, f2, ms) in enumerate(items):
            motor = self.inverse(f1, f2)
            fraction = index / float(max(1, n - 1)) if n > 1 else 0.0
            accent = float(accent_amount) * math.sin(
                math.pi * (index % 4) / 2.0)
            f0_scale = (1.0 - float(phrase_pitch_drop) * fraction
                        + accent)
            # Each syllable gets a different micro-variation seed; repeating
            # the identical jitter/air-noise pattern every syllable sounded
            # mechanical/electronic.
            seg_seed = (base_seed + index * 7919) % 2147483647 or 1
            pcm = self.render_motor(
                motor, ms=float(ms), body_state=body_state,
                from_motor=previous,
                transition_ms=float(coarticulation_ms) if previous else 0.0,
                burst=bool(burst), rate=rate, seed=seg_seed,
                f0_scale=f0_scale)
            pieces.append(pcm)
            if gap.size and index < len(items) - 1:
                pieces.append(gap)
            previous = motor
        return (np.concatenate(pieces) if pieces
                else np.zeros(0, dtype=np.float32))

    def render_utterance(self, segments, body_state=None, rate=SAMPLE_RATE,
                         seed=20261228, coarticulation_ms=50.0,
                         phrase_pitch_drop=0.20, accent_amount=0.12,
                         gap_ms=0.0):
        """
        Render a sequence of articulatory segments including unvoiced timing.

        Segment dicts (numeric only, no text/phoneme labels):
          {"kind": "vowel", "f1": Hz, "f2": Hz, "ms": ms, "stress": 1.0}
          {"kind": "fricative", "ms": ms, "low": Hz, "high": Hz,
           "amplitude": 0..1}
          {"kind": "burst", "ms": ms, "f1": Hz, "f2": Hz, "amplitude": ..}
          {"kind": "aspirate", "ms": ms, "f1": Hz, "f2": Hz, "amplitude": ..}
          {"kind": "closure" | "pause", "ms": ms}
          {"kind": "call", "notes": [(Hz, ms), ...]}
        """
        items = [dict(seg or {}) for seg in (segments or [])]
        pieces = []
        previous_motor = None
        vowel_count = sum(1 for seg in items
                          if str(seg.get("kind")) == "vowel")
        vowel_index = 0
        base_seed = 20261228 if seed is None else int(seed)
        for index, seg in enumerate(items):
            kind = str(seg.get("kind") or "pause").lower()
            ms = float(seg.get("ms") or 0.0)
            seg_seed = (base_seed + index * 7919) % 2147483647 or 1
            if kind in ("closure", "pause", "silence"):
                pieces.append(np.zeros(max(0, int(round(
                    rate * ms / 1000.0))), dtype=np.float32))
            elif kind == "vowel":
                f1 = float(seg.get("f1") or 550.0)
                f2 = float(seg.get("f2") or 1500.0)
                motor = self.inverse(f1, f2)
                fraction = (vowel_index / float(max(1, vowel_count - 1))
                            if vowel_count > 1 else 0.0)
                accent = float(accent_amount) * float(
                    seg.get("stress", 1.0)) * math.sin(
                    math.pi * (vowel_index % 4) / 2.0)
                f0_scale = max(0.65, 1.0 - float(phrase_pitch_drop)
                               * fraction + accent)
                pcm = self.render_motor(
                    motor, ms=ms, body_state=body_state,
                    from_motor=previous_motor,
                    transition_ms=float(coarticulation_ms)
                    if previous_motor is not None else 0.0,
                    burst=bool(seg.get("burst", False)), rate=rate,
                    seed=seg_seed, f0_scale=f0_scale)
                pieces.append(pcm)
                previous_motor = motor
                vowel_index += 1
            elif kind == "fricative":
                low = float(seg.get("low", 2500.0))
                high = float(seg.get("high", 7000.0))
                amp = float(seg.get("amplitude", 0.22))
                pieces.append(self._noise_segment(
                    ms=ms, low_hz=low, high_hz=high, amplitude=amp,
                    rate=rate, seed=seg_seed + 131, decay=False))
            elif kind in ("burst", "aspirate"):
                f1 = float(seg.get("f1") or 500.0)
                f2 = float(seg.get("f2") or 1800.0)
                if kind == "burst":
                    low = max(300.0, f2 * 0.65)
                    high = min(8000.0, f2 * 2.1 + 600.0)
                    amp = float(seg.get("amplitude", 0.32))
                    decay = True
                else:
                    low = max(450.0, f1 * 0.7)
                    high = min(8000.0, f2 * 1.8 + 900.0)
                    amp = float(seg.get("amplitude", 0.16))
                    decay = False
                pieces.append(self._noise_segment(
                    ms=ms, low_hz=low, high_hz=high, amplitude=amp,
                    rate=rate, seed=seg_seed + 131, decay=decay))
            elif kind == "call":
                pieces.append(self.render_call(
                    seg.get("notes") or [], body_state=body_state,
                    rate=rate, seed=seg_seed))
            # A short gap after each segment when requested.
            if gap_ms and index < len(items) - 1:
                pieces.append(np.zeros(max(0, int(round(
                    rate * gap_ms / 1000.0))), dtype=np.float32))
        return (np.concatenate(pieces) if pieces
                else np.zeros(0, dtype=np.float32))

    def render_demo(self, rate=SAMPLE_RATE):
        preset = _modulated_preset(self.identity)
        return V.render_demo(preset, rate=int(rate)).astype(np.float32)

    # -- motor pronunciations for learned word/syllable units --------------
    def structure_for_targets(self, targets):
        """Return a motor plan sequence for a list of auditory targets."""
        return [self.motor_plan(f1, f2) for f1, f2 in targets]


class ForwardModel:
    """
    Efference-copy predictor: motor command -> predicted heard formants.

    Starts from the body map (the innate body) and adapts a small sensory
    bias from actual auditory feedback, matching the DIVA idea that a person
    predicts the sound of their own articulation and updates from error.
    """

    def __init__(self, body, bias=None):
        self.body = body
        self.bias = [float(v) for v in (bias or [0.0, 0.0])]

    def predict(self, motor):
        f1, f2 = self.body.motor_to_formants(motor)
        return f1 + self.bias[0], f2 + self.bias[1]

    def observe(self, motor, heard_f1, heard_f2, rate=FORWARD_LEARNING_RATE):
        """Update the forward model from one actual heard feedback sample."""
        pred1, pred2 = self.predict(motor)
        e1 = float(heard_f1) - (pred1 - self.bias[0])
        e2 = float(heard_f2) - (pred2 - self.bias[1])
        r = max(0.0, min(1.0, float(rate)))
        self.bias[0] += r * e1
        self.bias[1] += r * e2
        return self.predict(motor)


def heard_formants(pcm, rate=SAMPLE_RATE):
    """The same ear the bot uses for the world: formants.estimate."""
    est = formants.estimate(pcm, rate, count=2)
    if len(est) < 2:
        return None
    return float(est[0][0]), float(est[1][0])


class ArticulatoryVoiceLoop:
    """
    Closed loop: plan a motor target, speak, hear with the same ear, adapt.

    No separate speaker model and no external labels are involved.  The
    `body` is the fixed physical identity; the forward model is the
    efference-copy predictor; `plan` holds the motor command and predicted
    self-hearing result for the `Words.expect_self` gate.
    """

    def __init__(self, body, forward=None, motor_rate=MOTOR_LEARNING_RATE,
                 forward_rate=FORWARD_LEARNING_RATE):
        self.body = body
        self.forward = forward if forward is not None else ForwardModel(body)
        self.motor_rate = float(motor_rate)
        self.forward_rate = float(forward_rate)
        self.history = []

    def plan(self, target_f1, target_f2):
        plan = self.body.motor_plan(target_f1, target_f2)
        pred1, pred2 = self.forward.predict(plan["motor"])
        plan["predicted_heard_f1"] = pred1
        plan["predicted_heard_f2"] = pred2
        return plan

    def speak(self, target_f1, target_f2, ms=250.0, body_state=None,
              from_motor=None, transition_ms=0.0, burst=True,
              rate=SAMPLE_RATE, seed=None, adapt=True):
        """Speak one target, hear it back through the same ear, adapt."""
        plan = self.plan(target_f1, target_f2)
        pcm = self.body.render_motor(
            plan["motor"], ms=ms, body_state=body_state,
            from_motor=from_motor, transition_ms=transition_ms,
            burst=burst, rate=rate, seed=seed)
        heard = heard_formants(pcm, rate=rate)
        error = None
        if heard is not None:
            h1, h2 = heard
            error = (abs(h1 - plan["target_f1"]) / max(plan["target_f1"], 1.0)
                     + abs(h2 - plan["target_f2"]) / max(plan["target_f2"], 1.0))
            plan["heard_f1"] = h1
            plan["heard_f2"] = h2
            plan["heard_error"] = float(error)
            plan["forward_error"] = (
                abs(h1 - plan["predicted_heard_f1"]) /
                max(plan["predicted_heard_f1"], 1.0)
                + abs(h2 - plan["predicted_heard_f2"]) /
                max(plan["predicted_heard_f2"], 1.0))
            if adapt:
                self.adapt(plan, h1, h2)
        plan["pcm"] = pcm
        self.history.append(plan)
        self.history = self.history[-50:]
        return plan

    def adapt(self, plan, heard_f1, heard_f2):
        """Update forward model and inverse motor bias from feedback error."""
        motor = plan["motor"]
        self.forward.observe(motor, heard_f1, heard_f2,
                             rate=self.forward_rate)
        # Motor correction in articulatory coordinates, using body map gains.
        scale = self.body.tract_scale
        e1 = float(heard_f1) - float(plan["target_f1"])
        e2 = float(heard_f2) - float(plan["target_f2"])
        self.body.inverse_bias[0] = max(
            -0.45, min(0.45, self.body.inverse_bias[0]
                       - self.motor_rate * e1 / (BASE_F1_RANGE * scale)))
        # Tongue lowers F2; lip rounding also lowers it. Correct tongue first,
        # leaving lip bias for targets below the unrounded F2 range.
        if plan["target_f2"] / scale >= BASE_F2_MAX - BASE_F2_TONGUE_DROP:
            self.body.inverse_bias[1] = max(
                -0.45, min(0.45, self.body.inverse_bias[1]
                           + self.motor_rate * e2
                           / (BASE_F2_TONGUE_DROP * scale)))
        else:
            self.body.inverse_bias[2] = max(
                -0.45, min(0.45, self.body.inverse_bias[2]
                           + self.motor_rate * e2
                           / max(1.0, (BASE_F2_MAX - BASE_F2_TONGUE_DROP)
                                 * LIP_ROUND_DROP * scale)))
        # Recompute prediction from the now-updated forward model only on
        # the next plan; no separate stored sound is kept.
        return self.plan(plan["target_f1"], plan["target_f2"])

    def arm_words_self(self, words, plan, now, window=5.0):
        """Arm the existing Words self-hearing gate with predicted formants."""
        if words is None or plan is None:
            return None
        words.expect_self(plan["predicted_heard_f1"],
                          plan["predicted_heard_f2"], now, window=window)
        return plan

    def try_target(self, target_f1, target_f2, attempts=3, ms=250.0,
                   **kwargs):
        """Babbling-style repeated attempt; returns the last plan/error."""
        plan = None
        for _ in range(max(1, int(attempts))):
            plan = self.speak(target_f1, target_f2, ms=ms, **kwargs)
            if plan.get("heard_error") is not None and \
                    plan["heard_error"] < 0.30:
                break
        return plan
