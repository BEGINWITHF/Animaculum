"""
Voice identity for the vocal-tract output pipeline (Voice Lab).

The author asked for a tunable voice: not a recording or a text-to-speech
sound pack, but a source-filter voice that belongs to the bot and can be
checked by the bot's own ear.  The design is a deterministic Fant (1960)
source-filter synthesizer:

    glottal flow derivative -> cascade of resonators -> lip radiation /
    fade -> normalised PCM

Identity lives in F0, open/close quotient (OQ/SQ), jitter/shimmer, breath
noise, fixed upper formants F3-F5 and their bandwidths; the learned vowel's
F1/F2 stay the target the ear already knows (IO-6 / DATA-7).  This is not a
neural TTS or a recording: every sample is computed locally from a small
JSON preset.  Presets are the candidates from
Diary/articles/2026-12-21-voice-identity.md.

The module has no side effects on import and needs only numpy.  It is used
by the panel's Voice Lab and, once a preset is chosen, by the output
pipeline.
"""
import base64
import io
import json
import math
import os
import wave

import numpy as np

from core import formants

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PATH = os.path.join(ROOT, "configs", "voice-identity.json")
SAMPLE_RATE = 16000
SELF_HEARING_LIMIT = 0.30       # 2 * words.SELF_TOLERANCE
DEFAULT_SEED = 20261221

# The nine vowels used for the self-hearing check, in the original report
# (Diary/articles/2026-12-21-voice-identity.md).
SELF_HEARING_VOWELS = (
    ("ball", 700.0, 1200.0),
    ("outside", 300.0, 2200.0),
    ("a", 730.0, 1090.0),
    ("i", 270.0, 2290.0),
    ("u", 300.0, 870.0),
    ("e", 530.0, 1840.0),
    ("o", 500.0, 900.0),
    ("ae", 400.0, 2000.0),
    ("mid", 600.0, 1500.0),
)

# Slider bounds for the panel.  Values are deliberately generous around the
# studied presets; out-of-range values are clamped by `normalise_preset`.
RANGES = {
    "f0": (70.0, 300.0, 1.0),
    "oq": (0.30, 0.90, 0.01),
    "sq": (1.00, 6.00, 0.05),
    "jitter": (0.0, 0.05, 0.0005),
    "shimmer": (0.0, 0.15, 0.001),
    "breath": (0.0, 0.20, 0.001),
    "upper_f3": (1800.0, 4500.0, 25.0),
    "upper_f4": (2600.0, 5600.0, 25.0),
    "upper_f5": (3600.0, 7000.0, 25.0),
    "upper_bw3": (60.0, 600.0, 5.0),
    "upper_bw4": (60.0, 600.0, 5.0),
    "upper_bw5": (60.0, 700.0, 5.0),
    "bw1": (40.0, 300.0, 1.0),
    "bw2": (40.0, 400.0, 1.0),
    "seed": (1, 2147483647, 1),
}


def _impulse_preset(name="baseline"):
    """The pre-Voice-Lab path: 120 Hz impulses through F1/F2 resonators."""
    return {
        "name": name,
        "mode": "impulse",
        "f0": 120.0,
        "oq": 0.0,
        "sq": 0.0,
        "jitter": 0.0,
        "shimmer": 0.0,
        "breath": 0.0,
        "upper": [0.0, 0.0, 0.0],
        "upper_bw": [0.0, 0.0, 0.0],
        "bw1": 90.0,
        "bw2": 110.0,
        "seed": DEFAULT_SEED,
    }


BASELINE = _impulse_preset("baseline")
WARM = {
    "name": "warm",
    "mode": "glottal",
    "f0": 145.0,
    "oq": 0.60,
    "sq": 2.8,
    "jitter": 0.0045,
    "shimmer": 0.035,
    "breath": 0.035,
    "upper": [2500.0, 3450.0, 4450.0],
    "upper_bw": [180.0, 240.0, 340.0],
    "bw1": 95.0,
    "bw2": 120.0,
    "seed": DEFAULT_SEED,
}
CLEAR = {
    "name": "clear",
    "mode": "glottal",
    "f0": 165.0,
    "oq": 0.60,
    "sq": 3.2,
    "jitter": 0.0035,
    "shimmer": 0.025,
    "breath": 0.022,
    "upper": [2950.0, 4100.0, 5200.0],
    "upper_bw": [150.0, 200.0, 300.0],
    "bw1": 85.0,
    "bw2": 105.0,
    "seed": DEFAULT_SEED,
}
BRIGHT = {
    "name": "bright",
    "mode": "glottal",
    "f0": 185.0,
    "oq": 0.60,
    "sq": 2.8,
    "jitter": 0.0030,
    "shimmer": 0.020,
    "breath": 0.015,
    "upper": [3150.0, 4350.0, 5500.0],
    "upper_bw": [140.0, 190.0, 280.0],
    "bw1": 75.0,
    "bw2": 95.0,
    "seed": DEFAULT_SEED,
}
HIGH_UNSAFE = {
    "name": "high-unsafe",
    "mode": "glottal",
    "f0": 215.0,
    "oq": 0.55,
    "sq": 3.0,
    "jitter": 0.0030,
    "shimmer": 0.020,
    "breath": 0.014,
    "upper": [3300.0, 4550.0, 5700.0],
    "upper_bw": [135.0, 185.0, 270.0],
    "bw1": 70.0,
    "bw2": 90.0,
    "seed": DEFAULT_SEED,
}
# 2026-12-28 follow-up search: a higher/younger voice that stays inside the
# current ear's self-hearing window.  High-unsafe failed at 215 Hz because of
# its SQ/upper-formant interaction, not F0 alone; raising SQ and moving
# F3-F5 with their bandwidths fixes the /i/ F2 pole while keeping the higher
# pitch (220 Hz).  F3-F5 lowered toward VCTK median formant ranges on the
# 2026-12-28 comparison; still only an offline candidate until live-loop
# validation.
YOUNG = {
    "name": "young",
    "mode": "glottal",
    "f0": 220.0,
    "oq": 0.60,
    "sq": 3.8,
    "jitter": 0.0030,
    "shimmer": 0.020,
    "breath": 0.035,
    "upper": [2600.0, 3700.0, 5200.0],
    "upper_bw": [200.0, 260.0, 340.0],
    "bw1": 80.0,
    "bw2": 90.0,
    "seed": DEFAULT_SEED,
}
PRESETS = {
    "baseline": BASELINE,
    "warm": WARM,
    "clear": CLEAR,
    "bright": BRIGHT,
    "young": YOUNG,
    "high-unsafe": HIGH_UNSAFE,
}


def _clamp(value, low, high):
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = float(low)
    if value != value or value in (float("inf"), float("-inf")):
        value = float(low)
    return max(float(low), min(float(high), value))


def normalise_preset(preset=None):
    """
    Return a clean JSON-ready preset with every numeric field clamped.

    Unknown keys are dropped.  A missing or unknown preset returns a copy
    of the baseline, so a corrupt panel request cannot invent values.
    """
    if preset is None:
        preset = BASELINE
    if isinstance(preset, str):
        preset = PRESETS.get(preset, BASELINE)
    if not isinstance(preset, dict):
        preset = BASELINE
    base = dict(_impulse_preset())
    mode = str(preset.get("mode") or "").lower()
    if mode not in ("impulse", "glottal"):
        mode = "glottal" if any(
            key in preset for key in ("oq", "sq", "upper", "upper_bw")
        ) else base["mode"]
    out = {
        "name": str(preset.get("name") or base["name"])[:64],
        "mode": mode,
    }
    for key in ("f0", "oq", "sq", "jitter", "shimmer", "breath",
                "bw1", "bw2"):
        low, high, _step = RANGES[key]
        out[key] = _clamp(preset.get(key, {
            "f0": 120.0, "oq": 0.0, "sq": 0.0, "jitter": 0.0,
            "shimmer": 0.0, "breath": 0.0, "bw1": 90.0, "bw2": 110.0,
        }[key]), low, high)
    raw_upper = list(preset.get("upper") or [0.0, 0.0, 0.0])
    raw_upper = (raw_upper + [0.0, 0.0, 0.0])[:3]
    keys = ("upper_f3", "upper_f4", "upper_f5")
    out["upper"] = []
    for index, (key, value) in enumerate(zip(keys, raw_upper)):
        if mode == "impulse":
            out["upper"].append(0.0)
        else:
            low, high, _step = RANGES[key]
            out["upper"].append(_clamp(value if value else
                                       (2500.0, 3450.0, 4450.0)[index],
                                       low, high))
    raw_bw = list(preset.get("upper_bw") or [0.0, 0.0, 0.0])
    raw_bw = (raw_bw + [0.0, 0.0, 0.0])[:3]
    bwkeys = ("upper_bw3", "upper_bw4", "upper_bw5")
    out["upper_bw"] = []
    for index, (key, value) in enumerate(zip(bwkeys, raw_bw)):
        if mode == "impulse":
            out["upper_bw"].append(0.0)
        else:
            low, high, _step = RANGES[key]
            out["upper_bw"].append(_clamp(value if value else
                                          (180.0, 240.0, 340.0)[index],
                                          low, high))
    try:
        seed = int(preset.get("seed", DEFAULT_SEED))
    except (TypeError, ValueError):
        seed = DEFAULT_SEED
    out["seed"] = max(1, min(2147483647, seed))
    return out


def glottal_source(count, rate, f0, oq, sq, jitter, shimmer, breath, seed,
                   f0_end=None):
    """Flow derivative (combined glottal source + lip radiation), plus breath.

    `f0_end` is an optional falling/rising pitch contour across this vowel
    (None preserves the original constant-pitch behaviour of the identity).
    """
    out = np.zeros(count, dtype=np.float64)
    state = int(seed) & 0x7FFFFFFF
    if state == 0:
        state = 1

    def rand():
        nonlocal state
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        return (state / 0x7FFFFFFF) * 2.0 - 1.0

    pos = 0
    while pos < count:
        fraction = pos / float(max(1, count - 1))
        local_f0 = (float(f0) if f0_end is None else
                    float(f0) + (float(f0_end) - float(f0)) * fraction)
        period = rate / float(max(40.0, local_f0))
        period *= 1.0 + jitter * rand()
        amp = 1.0 + shimmer * rand()
        oq_c = min(0.9, max(0.3, float(oq)))
        open_len = period * oq_c
        n_open = max(2, int(round(open_len * sq / (1.0 + sq))))
        n_close = max(2, int(round(open_len / (1.0 + sq))))
        if pos < count and n_open > 0:
            t = np.arange(n_open, dtype=np.float64)
            seg = (0.5 * math.pi / (n_open / rate)) * np.sin(
                math.pi * t / n_open)
            end = min(count, pos + n_open)
            out[pos:end] += amp * seg[:end - pos]
        start_close = pos + n_open
        if start_close < count and n_close > 0:
            t = np.arange(n_close, dtype=np.float64)
            seg = -(0.5 * math.pi / (n_close / rate)) * np.sin(
                math.pi * t / n_close)
            end = min(count, start_close + n_close)
            out[start_close:end] += amp * seg[:end - start_close]
        pos += max(1, int(round(period)))
    rms = float(np.sqrt(np.mean(out * out))) if out.size else 0.0
    if rms > 0 and breath > 0:
        noise = np.array([rand() for _ in range(count)], dtype=np.float64)
        alpha = 0.35
        for i in range(1, count):
            noise[i] = noise[i - 1] + alpha * (noise[i] - noise[i - 1])
        noise_rms = float(np.sqrt(np.mean(noise * noise))) or 1.0
        out = out + breath * rms * noise / noise_rms
    return out


def _fade_envelope(count, rate, fade_ms=8.0):
    fade = max(1, min(count // 4, int(rate * fade_ms / 1000.0)))
    env = np.ones(count, dtype=np.float64)
    env[:fade] = np.linspace(0.0, 1.0, fade)
    env[-fade:] = np.linspace(1.0, 0.0, fade)
    return env


def render_vowel(preset, f1, f2, ms, burst=False, rate=SAMPLE_RATE,
                 from_f1=None, from_f2=None, transition_ms=0.0,
                 f0_end=None):
    """
    Render one vowel through the preset's voice.

    `preset=None` or mode `impulse` preserves the current 120 Hz impulse /
    F1-F2-resonator path.  Other presets use the glottal source and cascade
    F1/F2 + fixed upper formants.  Returns float32 in -1..1, deterministic.
    """
    voice = normalise_preset(preset)
    f1 = _clamp(f1, 100.0, 1400.0)
    f2 = _clamp(f2, 200.0, 5000.0)
    count = max(1, int(rate * float(ms) / 1000.0))
    transition = max(0, min(count, int(rate * max(0.0, float(transition_ms))
                                    / 1000.0)))
    if voice["mode"] == "impulse" and not (
            from_f1 is not None and from_f2 is not None and transition):
        source = np.zeros(count, dtype=np.float64)
        period = max(1, int(rate / 120.0))
        source[::period] = 1.0
        shaped = formants.resonator(source, rate, f1, 90.0)
        shaped = formants.resonator(shaped, rate, f2, 110.0)
    elif voice["mode"] == "impulse":
        source = np.zeros(count, dtype=np.float64)
        period = max(1, int(rate / 120.0))
        source[::period] = 1.0
        shaped = formants.glide_resonator(source, rate, float(from_f1),
                                          f1, 90.0, transition)
        shaped = formants.glide_resonator(shaped, rate, float(from_f2),
                                          f2, 110.0, transition)
    else:
        source = glottal_source(
            count, rate, voice["f0"], voice["oq"], voice["sq"],
            voice["jitter"], voice["shimmer"], voice["breath"],
            voice["seed"], f0_end=f0_end)
        if from_f1 is not None and from_f2 is not None and transition:
            shaped = formants.glide_resonator(
                source, rate, float(from_f1), f1, voice["bw1"], transition)
            shaped = formants.glide_resonator(
                shaped, rate, float(from_f2), f2, voice["bw2"], transition)
        else:
            shaped = formants.resonator(source, rate, f1, voice["bw1"])
            shaped = formants.resonator(shaped, rate, f2, voice["bw2"])
        for hz, bw in zip(voice["upper"], voice["upper_bw"]):
            if hz > 0 and bw > 0:
                shaped = formants.resonator(shaped, rate, hz, bw)
    peak = float(np.max(np.abs(shaped))) if shaped.size else 0.0
    if peak <= 0:
        return np.zeros(count, dtype=np.float32)
    env = _fade_envelope(count, rate, 8.0 if voice["mode"] == "glottal"
                         else 10.0)
    body = shaped / peak * 0.55 * env
    if not burst:
        return body.astype(np.float32)
    lead = max(1, int(rate * 0.020))
    out = np.zeros(lead + count, dtype=np.float64)
    out[lead:] = body
    # A stop release is a short vocal-tract-shaped noise burst, not raw
    # white hiss: generate deterministic noise, resonate it near the vowel's
    # F2 locus, then apply a smooth decaying window.  Raw white noise here
    # was audible as an electrical/static click on every syllable.
    seed = 20261102
    raw = np.zeros(lead, dtype=np.float64)
    for i in range(lead):
        seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
        raw[i] = (seed / 0x7FFFFFFF) * 2.0 - 1.0
    burst = formants.resonator(raw, rate, max(400.0, min(3200.0, f2)),
                               420.0)
    peak_burst = float(np.max(np.abs(burst))) if burst.size else 0.0
    if peak_burst > 1e-12:
        burst = burst / peak_burst
    window = np.sin(np.linspace(0.0, math.pi, lead)) ** 0.7
    out[:lead] = burst * window * 0.085
    return out.astype(np.float32)


def render_notes(preset, notes, rate=SAMPLE_RATE):
    """Render [(f0_hz, ms), ...] (0 Hz = silence) in the preset's voice."""
    voice = normalise_preset(preset)
    pieces = []
    for index, (hz, ms) in enumerate(notes or []):
        ms = max(0.0, float(ms))
        if hz <= 0 or ms <= 0:
            pieces.append(np.zeros(max(1, int(rate * ms / 1000.0)),
                                   dtype=np.float32))
            continue
        if voice["mode"] == "impulse":
            count = max(1, int(rate * ms / 1000.0))
            t = np.arange(count, dtype=np.float64) / float(rate)
            wave_ = np.sin(2.0 * math.pi * float(hz) * t) * 0.25
            fade = max(1, min(count // 8, int(rate / 100.0)))
            wave_[:fade] *= np.linspace(0.0, 1.0, fade)
            wave_[-fade:] *= np.linspace(1.0, 0.0, fade)
            pieces.append(wave_.astype(np.float32))
        else:
            call_voice = dict(voice)
            call_voice["f0"] = float(hz)
            call_voice["seed"] = (int(voice["seed"])
                                  + 1009 * (index + 1)) % 2147483647 or 1
            pieces.append(render_vowel(call_voice, 550.0, 1500.0, ms,
                                       burst=False, rate=rate))
    return (np.concatenate(pieces) if pieces
            else np.zeros(0, dtype=np.float32))


def render_demo(preset, rate=SAMPLE_RATE):
    """The audition sequence: two words, /a i u/, then the three calls."""
    voice = normalise_preset(preset)
    pieces = []

    def gap(ms):
        pieces.append(np.zeros(max(1, int(rate * ms / 1000.0)),
                               dtype=np.float32))

    for _ in range(2):
        pieces.append(render_vowel(voice, 700.0, 1200.0, 250,
                                   burst=True, rate=rate))
        gap(90)
    gap(250)
    for _ in range(2):
        pieces.append(render_vowel(voice, 300.0, 2200.0, 250,
                                   burst=True, rate=rate))
        gap(90)
    gap(250)
    for f1, f2 in ((730.0, 1090.0), (270.0, 2290.0), (300.0, 870.0)):
        pieces.append(render_vowel(voice, f1, f2, 250,
                                   burst=True, rate=rate))
        gap(150)
    gap(250)
    try:
        from core.voice import CALLS
    except Exception:                       # noqa: BLE001
        CALLS = {}
    for name in ("startle", "tired", "bored"):
        notes = (CALLS.get(name) or {}).get("notes") or []
        if notes:
            pieces.append(render_notes(voice, notes, rate=rate))
        gap(200)
    return (np.concatenate(pieces) if pieces
            else np.zeros(0, dtype=np.float32))


def to_pcm16(samples, amplitude=0.9):
    data = np.asarray(samples, dtype=np.float64).reshape(-1)
    peak = float(np.max(np.abs(data))) if data.size else 0.0
    if peak > 1e-9:
        data = data / peak * float(amplitude)
    return np.clip(data, -1.0, 1.0) * 32767.0


def wav_bytes(samples, rate=SAMPLE_RATE):
    """Mono 16-bit WAV bytes (for the panel's preview player)."""
    pcm = to_pcm16(samples).astype("<i2").tobytes()
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(rate))
        handle.writeframes(pcm)
    return buffer.getvalue()


def estimate_f0(samples, rate=SAMPLE_RATE):
    data = np.asarray(samples, dtype=np.float64)
    data = data - data.mean()
    n = len(data)
    if n < 512:
        return 0.0
    win = data[n // 4: n // 4 + min(n // 2, 4096)]
    corr = np.correlate(win, win, mode="full")[len(win) - 1:]
    lo = int(rate / 500.0)
    hi = min(int(rate / 60.0), len(corr) - 1)
    if lo >= hi:
        return 0.0
    lag = lo + int(np.argmax(corr[lo:hi]))
    return rate / lag if lag else 0.0


def spectral_centroid(samples, rate=SAMPLE_RATE):
    data = np.asarray(samples, dtype=np.float64)
    if data.size == 0:
        return 0.0
    spec = np.abs(np.fft.rfft(data * np.hanning(len(data))))
    freqs = np.fft.rfftfreq(len(data), 1.0 / rate)
    power = spec ** 2
    total = float(power.sum())
    return float((freqs * power).sum() / total) if total else 0.0


def analyze_vowel(preset, f1, f2, ms=250, rate=SAMPLE_RATE):
    """Measure a rendered vowel with the bot's own ear (formants.estimate)."""
    samples = render_vowel(preset, f1, f2, ms, burst=False, rate=rate)
    est = formants.estimate(samples, rate, count=2)
    if len(est) < 2:
        return {
            "target": [float(f1), float(f2)],
            "heard": [],
            "error": 9.0,
            "ok": False,
            "f0": round(estimate_f0(samples, rate), 1),
            "centroid": round(spectral_centroid(samples, rate), 1),
        }
    heard_f1, heard_f2 = float(est[0][0]), float(est[1][0])
    error = (abs(heard_f1 - f1) / float(f1)
             + abs(heard_f2 - f2) / float(f2))
    return {
        "target": [float(f1), float(f2)],
        "heard": [round(heard_f1, 1), round(heard_f2, 1)],
        "error": round(error, 4),
        "ok": bool(error < SELF_HEARING_LIMIT),
        "f0": round(estimate_f0(samples, rate), 1),
        "centroid": round(spectral_centroid(samples, rate), 1),
    }


def self_hearing_report(preset, vowels=None, ms=250, rate=SAMPLE_RATE):
    """Check every vowel in the grid; the same limit as Words._match_expected."""
    rows = []
    for label, f1, f2 in (vowels or SELF_HEARING_VOWELS):
        row = analyze_vowel(preset, f1, f2, ms=ms, rate=rate)
        row["label"] = str(label)
        rows.append(row)
    errors = [row["error"] for row in rows]
    failures = sum(1 for value in errors if value >= SELF_HEARING_LIMIT)
    return {
        "limit": SELF_HEARING_LIMIT,
        "max_error": round(max(errors), 4) if errors else 0.0,
        "mean_error": round(sum(errors) / len(errors), 4) if errors else 0.0,
        "failures": failures,
        "ok": failures == 0,
        "vowels": rows,
    }


def schema():
    """Metadata for the panel's Voice Lab sliders and preset picker."""
    presets = {name: normalise_preset(value)
               for name, value in PRESETS.items()}
    return {
        "sample_rate": SAMPLE_RATE,
        "self_hearing_limit": SELF_HEARING_LIMIT,
        "ranges": {key: {"min": low, "max": high, "step": step}
                   for key, (low, high, step) in RANGES.items()},
        "presets": presets,
        "vowels": [{"label": label, "f1": f1, "f2": f2}
                   for label, f1, f2 in SELF_HEARING_VOWELS],
    }


def panel_request(action, payload=None):
    """
    One request from the operator panel's Voice Lab.

    Actions: state (GET), preview (vowel or notes -> base64 WAV), analyze
    (self-hearing grid), save (atomically write configs/voice-identity.json),
    load (read it back).  Kept here so core/control.py stays decoupled from
    numpy and the Voice Lab tests cover the same calls the panel makes.
    """
    payload = payload if isinstance(payload, dict) else {}
    action = str(action or "state").strip().lower()
    if action in ("state", "get", "schema"):
        return {"ok": True, "schema": schema(), "current": load_saved()}
    preset = normalise_preset(payload.get("preset"))
    if action == "preview":
        kind = str(payload.get("kind") or "vowel").lower()
        if kind == "notes":
            notes = payload.get("notes") or []
            samples = render_notes(preset, notes)
        elif kind == "demo":
            samples = render_demo(preset)
        elif kind == "vowel":
            try:
                f1 = float(payload.get("f1", 700.0))
                f2 = float(payload.get("f2", 1200.0))
                ms = float(payload.get("ms", 250.0))
            except (TypeError, ValueError):
                return {"ok": False, "error": "bad vowel numbers"}
            samples = render_vowel(preset, f1, f2, ms,
                                   burst=bool(payload.get("burst", True)))
        else:
            return {"ok": False, "error": "unknown preview kind"}
        wav = wav_bytes(samples)
        return {
            "ok": True,
            "rate": SAMPLE_RATE,
            "samples": int(len(samples)),
            "wav_base64": base64.b64encode(wav).decode("ascii"),
            "preset": preset,
        }
    if action == "analyze":
        report = self_hearing_report(preset)
        return {"ok": True, "preset": preset, "report": report}
    if action == "save":
        return {"ok": True, "preset": save_preset(preset)}
    if action == "load":
        return {"ok": True, "preset": load_saved()}
    return {"ok": False, "error": "unknown action: %s" % action}


def load_saved(path=DEFAULT_PATH):
    """Load the chosen preset from disk, or return baseline."""
    try:
        with open(path, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        return normalise_preset(data)
    except (OSError, ValueError, TypeError):
        return normalise_preset(BASELINE)


def save_preset(preset, path=DEFAULT_PATH):
    """Atomically write a validated preset to disk."""
    out = normalise_preset(preset)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(tmp, path)
    return out
