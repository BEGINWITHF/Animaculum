"""
Optional neural-formant rendering of the same articulatory/voice plans.

This is the high-fidelity peripheral body for the human-shaped motor loop in
`core/voice_articulation.py`: the motor/prosody plan is converted to numeric
acoustic control frames (F0, F1-F3, spectral tilt, centroid, energy, voicing)
and rendered by the open-source HiFi-Glot model (MIT code and weights).  It is
NOT a text/TTS path and is never part of bot memory: it only turns numeric
speech-control parameters into PCM.

The model needs PyTorch and HiFi-Glot's source/checkpoint paths, so it is an
optional backend.  Without them, the pure source-filter `ArticulatoryBody`
remains the offline body.

2026-12-28 tremolo fix:
- F0 is one smooth phrase contour (gentle declination + a single broad
  accent) instead of resetting/jumping pitch every syllable;
- the voiced carrier stays continuous through consonants (no deep energy /
  pitch steps that produced 4-5 Hz tremolo), while unvoiced bursts/aspiration
  are overlaid from deterministic band-limited noise;
- formant/energy trajectories are smoothed across segment boundaries.
"""
from __future__ import annotations

import contextlib
import importlib.machinery
import json
import os
import sys
import types

import numpy as np

from core import formants
from core import voice_identity as V

ARTIC_SR = 44100
HOP = 512

# Control values inside the range of natural voiced VCTK frames (the training
# distribution from which the HiFi-Glot feature map was learned).
DEFAULT_TILT = -0.96
DEFAULT_CENTROID = 1150.0
DEFAULT_ENERGY = 8.0
DEFAULT_F3 = 2600.0


def _normalise_segments(segments):
    """Return (kind, ms, dict) items and the total planned duration in ms."""
    items = []
    for raw in (segments or []):
        seg = dict(raw or {})
        kind = str(seg.get("kind") or "pause").lower()
        ms = float(seg.get("ms") or 0.0)
        if kind == "call" and not ms:
            notes = seg.get("notes") or []
            ms = sum(float(note[1]) for note in notes if len(note) >= 2)
        items.append((kind, max(0.0, ms), seg))
    return items


def _hann_smooth(values, width):
    """Smooth columns with a normalised Hann window and edge padding."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    width = max(1, int(width))
    if width <= 1 or arr.shape[0] < 2:
        return arr.copy()
    if width % 2 == 0:
        width += 1
    half = width // 2
    kernel = np.hanning(width + 2)[1:-1]
    kernel = (kernel / float(kernel.sum())).astype(np.float32)
    padded = np.pad(arr, ((half, half), (0, 0)), mode="edge")
    out = np.empty_like(arr)
    for col in range(arr.shape[1]):
        out[:, col] = np.convolve(padded[:, col], kernel, mode="valid")
    return out


def _smooth_runs(values, width, active):
    """Smooth each contiguous active run separately (no bleed across pauses)."""
    arr = np.asarray(values, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr[:, None]
    out = arr.copy()
    active = np.asarray(active, dtype=bool)
    width = max(1, int(width))
    if width <= 1:
        return out
    index = 0
    count = arr.shape[0]
    while index < count:
        if not active[index]:
            index += 1
            continue
        end = index + 1
        while end < count and active[end]:
            end += 1
        if end - index >= 2:
            out[index:end] = _hann_smooth(arr[index:end], width)
        index = end
    return out


def utterance_to_feature_frames(segments, identity="young",
                                phrase_pitch_drop=0.015,
                                accent_amount=0.035,
                                coarticulation_ms=50.0,
                                stress_db=0.5,
                                consonant_energy_db=0.0,
                                rate=ARTIC_SR, hop=HOP):
    """Turn the numeric segment plan into smooth HiFi-Glot 8-D control rows."""
    preset = V.normalise_preset(identity)
    if preset.get("mode") == "impulse":
        preset = V.normalise_preset(V.YOUNG)
    base_f0 = float(preset.get("f0", 220.0))
    f3 = float((preset.get("upper") or [DEFAULT_F3])[0]) or DEFAULT_F3
    items = _normalise_segments(segments)
    total_ms = sum(ms for _, ms, _ in items)
    if not items or total_ms <= 0.0:
        return np.zeros((0, 8), dtype=np.float32)

    nframes = max(1, int(round(total_ms / 1000.0 * float(rate) / float(hop))))
    frame_ms = float(hop) / float(rate) * 1000.0
    t_ms = (np.arange(nframes, dtype=np.float64) + 0.5) * frame_ms
    frames = np.zeros((nframes, 8), dtype=np.float32)
    frames[:, 0] = base_f0
    frames[:, 1] = 550.0
    frames[:, 2] = 1500.0
    frames[:, 3] = f3
    frames[:, 4] = DEFAULT_TILT
    frames[:, 5] = DEFAULT_CENTROID
    frames[:, 6] = DEFAULT_ENERGY
    frames[:, 7] = 1.0

    # Look ahead so consonants without explicit targets sit on the upcoming
    # vowel's formant tract.
    next_vowel = [None] * len(items)
    upcoming = None
    for index in range(len(items) - 1, -1, -1):
        kind, _, seg = items[index]
        if kind == "vowel" and seg.get("f1") and seg.get("f2"):
            upcoming = (float(seg["f1"]), float(seg["f2"]))
        next_vowel[index] = upcoming

    custom_f0 = np.zeros(nframes, dtype=bool)
    silence_mask = np.zeros(nframes, dtype=bool)
    prev_f1, prev_f2 = 550.0, 1500.0
    prev_f0 = base_f0
    t0 = 0.0
    for index, (kind, ms, seg) in enumerate(items):
        t1 = t0 + ms
        is_last = index == len(items) - 1
        if is_last:
            mask = t_ms >= t0
        else:
            mask = (t_ms >= t0) & (t_ms < t1)
        nxt = next_vowel[index] or (prev_f1, prev_f2)

        if kind == "vowel":
            f1 = float(seg.get("f1") or prev_f1)
            f2 = float(seg.get("f2") or prev_f2)
            stress = float(seg.get("stress", 1.0))
            energy = DEFAULT_ENERGY - float(stress_db) * (1.0 - stress)
            if mask.any():
                frames[mask, 1] = f1
                frames[mask, 2] = f2
                frames[mask, 4] = DEFAULT_TILT
                frames[mask, 5] = DEFAULT_CENTROID
                frames[mask, 6] = energy
                frames[mask, 7] = 1.0
            prev_f1, prev_f2, prev_f0 = f1, f2, base_f0
        elif kind in ("burst", "aspirate"):
            f1 = float(seg.get("f1") or nxt[0])
            f2 = float(seg.get("f2") or nxt[1])
            centroid = 2200.0 if kind == "burst" else 1600.0
            if mask.any():
                # Keep the neural carrier voiced and nearly level; the actual
                # unvoiced burst/aspiration is overlaid as noise in
                # render_utterance().  Dropping energy/voicing here is what
                # made every syllable pump at ~4-5 Hz (audible tremolo).
                frames[mask, 1] = f1
                frames[mask, 2] = f2
                frames[mask, 4] = -0.90
                frames[mask, 5] = centroid
                frames[mask, 6] = DEFAULT_ENERGY + float(consonant_energy_db)
                frames[mask, 7] = 1.0
        elif kind == "fricative":
            low = float(seg.get("low", 2500.0))
            high = float(seg.get("high", 6500.0))
            if mask.any():
                frames[mask, 1] = float(seg.get("f1") or nxt[0])
                frames[mask, 2] = float(seg.get("f2") or nxt[1])
                frames[mask, 4] = -0.86
                frames[mask, 5] = 0.5 * (low + high)
                frames[mask, 6] = DEFAULT_ENERGY - 1.0
                frames[mask, 7] = 1.0
        elif kind == "call":
            notes = seg.get("notes") or []
            if notes and mask.any():
                rel = t_ms - t0
                offset = 0.0
                for note_index, note in enumerate(notes):
                    hz = float(note[0])
                    note_ms = max(0.0, float(note[1]))
                    if note_index == len(notes) - 1:
                        note_mask = mask & (rel >= offset)
                    else:
                        note_mask = mask & (rel >= offset) & (rel < offset + note_ms)
                    if note_mask.any():
                        if hz > 0.0:
                            frames[note_mask, 0] = hz
                            custom_f0[note_mask] = True
                            frames[note_mask, 1] = prev_f1
                            frames[note_mask, 2] = prev_f2
                            frames[note_mask, 4] = DEFAULT_TILT
                            frames[note_mask, 5] = DEFAULT_CENTROID
                            frames[note_mask, 6] = DEFAULT_ENERGY
                            frames[note_mask, 7] = 1.0
                        else:
                            custom_f0[note_mask] = True
                            silence_mask[note_mask] = True
                            frames[note_mask, 0] = prev_f0
                            frames[note_mask, 4] = DEFAULT_TILT
                            frames[note_mask, 5] = 0.0
                            frames[note_mask, 6] = -40.0
                            frames[note_mask, 7] = 0.0
                    offset += note_ms
            else:
                # No notes: keep an explicit pause.
                if mask.any():
                    silence_mask[mask] = True
                    frames[mask, 5] = 0.0
                    frames[mask, 6] = -40.0
                    frames[mask, 7] = 0.0
        else:  # closure / pause / silence
            if mask.any():
                silence_mask[mask] = True
                frames[mask, 0] = prev_f0
                frames[mask, 1] = prev_f1
                frames[mask, 2] = prev_f2
                frames[mask, 4] = DEFAULT_TILT
                frames[mask, 5] = 0.0
                frames[mask, 6] = -40.0
                frames[mask, 7] = 0.0
        t0 = t1

    # One continuous phrase F0 contour: gentle declination and a single broad
    # early accent, no per-syllable reset/alternation.
    total_s = max(1e-6, nframes * float(hop) / float(rate))
    seconds = (np.arange(nframes, dtype=np.float64) + 0.5) * float(hop) / float(rate)
    x = np.clip(seconds / total_s, 0.0, 1.0)
    f0_curve = base_f0 * (1.0 - float(phrase_pitch_drop) * x)
    if float(accent_amount):
        u = x / 0.22
        f0_curve = f0_curve * (1.0 + float(accent_amount) * u * np.exp(1.0 - u))
    active = ~silence_mask
    frames[~custom_f0, 0] = f0_curve[~custom_f0].astype(np.float32)
    if nframes >= 2:
        frames[:, 0:1] = _hann_smooth(frames[:, 0:1], 7)

    # Smooth formants over ~2x coarticulation time; smooth energy/tilt/centroid
    # so transitions glide instead of stepping.  Runs are smoothed separately
    # so a pause never drags the following voiced carrier down.
    coart_width = max(1, int(round(2.2 * float(coarticulation_ms) / 1000.0
                                   * float(rate) / float(hop))))
    if coart_width % 2 == 0:
        coart_width += 1
    coart_width = min(coart_width, 15)
    if coart_width > 1:
        frames[:, 1:3] = _smooth_runs(frames[:, 1:3], coart_width, active)
    frames[:, 4:6] = _smooth_runs(frames[:, 4:6], 5, active)
    energy_width = max(3, coart_width if coart_width > 1 else 5)
    if energy_width % 2 == 0:
        energy_width += 1
    frames[:, 6:7] = _smooth_runs(frames[:, 6:7], energy_width, active)

    # Keep explicit pauses/silences silent after smoothing.
    if silence_mask.any():
        frames[silence_mask, 4] = DEFAULT_TILT
        frames[silence_mask, 5] = 0.0
        frames[silence_mask, 6] = -40.0
        frames[silence_mask, 7] = 0.0
    return frames.astype(np.float32)


def _apply_leading_attack(frames, max_frames=20):
    """Ramp the voiced onset up across leading pause frames.

    An abrupt jump from silence (-40 dB / unvoiced) into a loud voiced frame
    makes the neural generator ring/beat for the first ~80 ms (heard as an
    opening tremble).  Use leading pause frames when present to glide
    energy in with a raised-cosine shape while keeping F0/formants steady.
    """
    arr = np.asarray(frames, dtype=np.float32).copy()
    if arr.ndim != 2 or arr.shape[0] < 2:
        return arr
    active = arr[:, 7] > 0.5
    if not active.any():
        return arr
    indices = np.where(active)[0]
    first_active = int(indices[0])
    leading = first_active
    if leading <= 0:
        return arr
    ramp_n = min(leading, max(1, int(max_frames)))
    first = arr[first_active].copy()
    for k in range(ramp_n):
        idx = first_active - ramp_n + k
        frac = (k + 1) / float(ramp_n)
        shape = 0.5 - 0.5 * np.cos(np.pi * frac)
        arr[idx, 0:4] = first[0:4]
        arr[idx, 4] = DEFAULT_TILT
        arr[idx, 5] = first[5]
        arr[idx, 6] = -40.0 + (first[6] + 40.0) * shape
        arr[idx, 7] = 1.0 if shape > 0.2 else 0.0
    return arr


def _apply_trailing_release(frames, max_frames=20):
    """Ramp the final voiced tail down across trailing pause frames.

    An abrupt energy/voicing drop into a trailing pause makes the neural
    generator ring/beat in the last syllable (heard as tail tremble).  Use a
    raised-cosine energy ramp over up to ``max_frames`` (~230 ms) of trailing
    pause while keeping F0/formants/tilt/centroid steady, then hand over to
    silence.  Rendering smooths the result afterwards.
    """
    arr = np.asarray(frames, dtype=np.float32).copy()
    if arr.ndim != 2 or arr.shape[0] < 2:
        return arr
    active = arr[:, 7] > 0.5
    if not active.any():
        return arr
    indices = np.where(active)[0]
    last_active = int(indices[-1])
    trailing = arr.shape[0] - last_active - 1
    if trailing <= 0:
        return arr
    ramp_n = min(trailing, max(1, int(max_frames)))
    last = arr[last_active].copy()
    for k in range(ramp_n):
        idx = last_active + 1 + k
        frac = (k + 1) / float(ramp_n)
        shape = 0.5 - 0.5 * np.cos(np.pi * frac)
        arr[idx, 0:4] = last[0:4]
        arr[idx, 4] = last[4]
        arr[idx, 5] = last[5]
        arr[idx, 6] = last[6] + (-40.0 - last[6]) * shape
        arr[idx, 7] = 1.0 if k < ramp_n - 1 else 0.0
    return arr


def smooth_feature_frames(frames, width=5):
    """Smooth continuous control trajectories while keeping voicing flags."""
    arr = np.asarray(frames, dtype=np.float32).copy()
    if arr.ndim != 2 or arr.shape[1] != 8 or arr.shape[0] < 2:
        return arr
    width = max(1, int(width))
    if width <= 1:
        return arr
    # Smooth inside contiguous same-voicing runs only; never bleed a pause's
    # energy into a neighboring voiced carrier or smear the binary flag.
    out = arr.copy()
    index = 0
    count = arr.shape[0]
    while index < count:
        flag = arr[index, 7]
        end = index + 1
        while end < count and arr[end, 7] == flag:
            end += 1
        if end - index >= 2:
            half = width // 2
            chunk = arr[index:end]
            pad = np.pad(chunk, ((half, half), (0, 0)), mode="edge")
            kernel = np.ones(width, dtype=np.float32) / float(width)
            for col in range(7):  # F0, F1-F3, tilt, centroid, energy
                out[index:end, col] = np.convolve(
                    pad[:, col], kernel, mode="valid")
            out[index:end, 7] = flag
        index = end
    return out


def consonant_noise_events(segments, seed=20261228):
    """Numeric unvoiced consonant events for the peripheral noise overlay."""
    events = []
    t_ms = 0.0
    event_index = 0
    for kind, ms, seg in _normalise_segments(segments):
        if kind in ("burst", "aspirate", "fricative") and ms > 0.0:
            f1 = float(seg.get("f1") or 550.0)
            f2 = float(seg.get("f2") or 1500.0)
            if kind == "burst":
                low = float(seg.get("low") or
                            max(1400.0, min(2600.0, f2 * 0.9)))
                high = float(seg.get("high") or 7500.0)
                amplitude = float(seg.get("amplitude", 0.10))
                decay, attack_ms = True, 1.2
            elif kind == "aspirate":
                low = float(seg.get("low") or
                            max(1000.0, min(2000.0, f1 * 0.9)))
                high = float(seg.get("high") or 6800.0)
                amplitude = float(seg.get("amplitude", 0.06))
                decay, attack_ms = False, 3.0
            else:
                low = float(seg.get("low", 2500.0))
                high = float(seg.get("high", 6500.0))
                amplitude = float(seg.get("amplitude", 0.06))
                decay, attack_ms = False, 3.0
            if amplitude > 0.0:
                event_seed = ((int(seed) + event_index * 7919) % 2147483647) or 1
                events.append({
                    "kind": kind,
                    "start_ms": t_ms,
                    "ms": ms,
                    "low_hz": low,
                    "high_hz": high,
                    "amplitude": amplitude,
                    "decay": decay,
                    "attack_ms": attack_ms,
                    "seed": event_seed,
                })
                event_index += 1
        t_ms += ms
    return events


def synthesize_consonant_noise(ms, low_hz, high_hz, amplitude,
                               seed=20261228, decay=True, attack_ms=2.0,
                               rate=ARTIC_SR):
    """Deterministic band-limited unvoiced noise (numeric, no samples)."""
    count = max(1, int(round(float(rate) * float(ms) / 1000.0)))
    state = int(seed) & 0x7FFFFFFF or 1
    raw = np.empty(count, dtype=np.float64)
    for index in range(count):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        raw[index] = (state / 0x7FFFFFFF) * 2.0 - 1.0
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
    attack = max(1, min(count // 2, int(float(rate) * float(attack_ms) / 1000.0)))
    env = np.ones(count, dtype=np.float64)
    if attack > 1:
        env[:attack] = np.linspace(0.0, 1.0, attack) ** 0.7
    if decay:
        env[attack:] = np.linspace(1.0, 0.0, max(1, count - attack)) ** 0.8
    else:
        release = max(1, min(count // 3, int(float(rate) * 0.008)))
        env[-release:] *= np.linspace(1.0, 0.0, release)
    out = noise * env * max(0.0, float(amplitude))
    return out.astype(np.float32)


# Ear calibration for neural output.  The default bot ear (formants.estimate:
# 8 kHz, 40 ms window, pre-emphasis 0.97, order 10, strict 400 Hz bandwidth)
# picks the broad F2 pole and a narrow 2.5 kHz pole on some HiFi-Glot outputs,
# giving errors above 1.0.  This pure-numpy LPC configuration was calibrated
# against the same benchmark vowels as voice_selftest (11.025 kHz, 30 ms,
# pre-emphasis 0.9, order 13, 800 Hz bandwidth limit) and matches the same ear
# contract, returning [(hz, bandwidth), ...].  It is only for the optional
# neural body's self-hearing; world hearing stays formants.estimate.
NEURAL_EAR_RATE = 8000.0
NEURAL_EAR_WINDOW_MS = 40.0
NEURAL_EAR_PREEMPHASIS = 0.94
NEURAL_EAR_ORDER = 8
NEURAL_EAR_BANDWIDTH = 600.0


def _burg_lpc(samples, order):
    """Burg LPC coefficients (pure numpy, stable on short neural windows)."""
    data = np.asarray(samples, dtype=np.float64)
    if data.size <= int(order):
        return None
    forward = data.copy()
    backward = data.copy()
    coefficients = np.zeros(int(order) + 1, dtype=np.float64)
    coefficients[0] = 1.0
    for step in range(1, int(order) + 1):
        f = forward[1:]
        b = backward[:-1]
        denominator = float(np.dot(f, f) + np.dot(b, b))
        if denominator <= 1e-30:
            break
        reflection = -2.0 * float(np.dot(f, b)) / denominator
        previous = coefficients.copy()
        updated = np.zeros(step + 1, dtype=np.float64)
        updated[0] = 1.0
        for index in range(1, step):
            updated[index] = (previous[index]
                              + reflection * previous[step - index])
        updated[step] = reflection
        coefficients = updated
        forward = f + reflection * b
        backward = b + reflection * f
    return coefficients


def _neural_window_formants(data):
    """One 30 ms window: F1/F2 roots from the calibrated neural LPC."""
    window = np.append(data[:1], data[1:]
                      - NEURAL_EAR_PREEMPHASIS * data[:-1])
    coefficients = _burg_lpc(window, NEURAL_EAR_ORDER)
    if coefficients is None:
        return None
    found = []
    for root in np.roots(coefficients):
        if np.imag(root) <= 0:
            continue
        hz = abs(np.angle(root)) * NEURAL_EAR_RATE / (2.0 * np.pi)
        bandwidth = -np.log(max(abs(root), 1e-9)) * NEURAL_EAR_RATE / np.pi
        if (formants.LOW_HZ <= hz <= formants.HIGH_HZ
                and bandwidth < NEURAL_EAR_BANDWIDTH):
            found.append((hz, bandwidth))
    found.sort(key=lambda item: item[0])
    if len(found) < 2:
        for root in np.roots(coefficients):
            if np.imag(root) <= 0:
                continue
            hz = abs(np.angle(root)) * NEURAL_EAR_RATE / (2.0 * np.pi)
            bandwidth = -np.log(max(abs(root), 1e-9)) * NEURAL_EAR_RATE / np.pi
            if (formants.LOW_HZ <= hz <= formants.HIGH_HZ
                    and NEURAL_EAR_BANDWIDTH <= bandwidth < 1000.0):
                found.append((hz, bandwidth))
        found.sort(key=lambda item: item[0])
    return found[:2] if len(found) >= 2 else None


def neural_formants(samples, rate=ARTIC_SR, count=2):
    """Calibrated formant measurement for the optional neural voice body.

    A 40 ms sliding Burg LPC window is evaluated over all energy-bearing windows
    and the median F1/F2 is returned, so onset/tail shape drift in the neural
    renderer does not flip the root choice.  Returns [(hz, bandwidth), ...]
    like ``formants.estimate``; world hearing stays on ``formants.estimate``.
    """
    if samples is None:
        return []
    data = np.asarray(samples, dtype=np.float64)
    if data.size < 128:
        return []
    target = max(16, int(round(data.size * NEURAL_EAR_RATE / float(rate))))
    spectrum = np.fft.rfft(data)
    keep = max(2, min(spectrum.size, target // 2 + 1))
    data = np.fft.irfft(spectrum[:keep], n=target)
    size = max(128, int(round(NEURAL_EAR_RATE
                              * NEURAL_EAR_WINDOW_MS / 1000.0)))
    if data.size <= size:
        found = _neural_window_formants(data)
    else:
        step = max(1, size // 4)
        windows = []
        for start in range(0, data.size - size + 1, step):
            chunk = data[start:start + size]
            energy = float(np.dot(chunk, chunk))
            windows.append((energy, start))
        peak = max((energy for energy, _start in windows), default=0.0)
        found_windows = []
        for energy, start in windows:
            if energy < 0.25 * peak:
                continue
            result = _neural_window_formants(data[start:start + size])
            if result is not None:
                found_windows.append(result)
        found = None
        if found_windows:
            found = [
                (float(np.median([row[index][0]
                                  for row in found_windows])),
                 float(np.median([row[index][1]
                                  for row in found_windows])))
                for index in range(2)]
    if not found:
        return []
    return [(round(float(hz), 1), round(float(bw), 1))
            for hz, bw in found[:int(count)]]


def neural_profile(samples, rate=ARTIC_SR):
    """Words-compatible 10-d profile measured with the neural ear.

    Produces the same layout as ``core.words.profile`` (8 band shares followed
    by ERB F1/F2 fractions) but reads F1/F2 with ``neural_formants`` instead of
    the default ``formants.estimate``.  Used only for self-hearing of the
    optional neural voice body so its own sound matches armed targets without
    drifting source-filter-trained templates.  Returns None when no vowel-like
    resonance can be measured.
    """
    data = np.asarray(samples, dtype=np.float64)
    if data.size < 64:
        return None
    spectrum = np.abs(np.fft.rfft(data))
    freqs = np.fft.rfftfreq(data.size, 1.0 / float(rate))
    from core import words as W
    edges = np.geomspace(W.BAND_LOW_HZ, W.BAND_HIGH_HZ, W.BANDS + 1)
    values = []
    for low, high in zip(edges[:-1], edges[1:]):
        band = spectrum[(freqs >= low) & (freqs < high)]
        values.append(float(band.mean()) if band.size else 0.0)
    total = sum(values)
    if total <= 0.0:
        return None
    bands = np.asarray(values, dtype=np.float64) / total
    found = neural_formants(data, rate, count=2)
    if len(found) < 2:
        return None
    f1 = formants.erb_fraction(found[0][0])
    f2 = formants.erb_fraction(found[1][0])
    if formants.hz_from_fraction(f1) > formants.MAX_F1_HZ:
        return None
    return np.concatenate([bands, np.array([f1, f2], dtype=np.float64)])


# Envelope validated for the calibrated neural ear (9 benchmark vowels + the
# 42-point grid: F1 270..730, F2 870..2290, F2-F1 >= 140).  Legacy templates
# can drift outside this region (e.g. F1~1050 / F2~1196 where the Burg LPC
# picks the wrong pole); the Words self-gate uses this guard to fall back to
# the default ear instead of trusting a neural-ear reading outside the
# calibrated range.
NEURAL_EAR_F1_RANGE = (200.0, 850.0)
NEURAL_EAR_F2_RANGE = (650.0, 2800.0)
NEURAL_EAR_MIN_SEPARATION = 150.0


def neural_ear_supports(f1, f2):
    """Is this formant target inside the calibrated neural-ear envelope?"""
    try:
        f1 = float(f1)
        f2 = float(f2)
    except (TypeError, ValueError):
        return False
    if not (NEURAL_EAR_F1_RANGE[0] <= f1 <= NEURAL_EAR_F1_RANGE[1]
            and NEURAL_EAR_F2_RANGE[0] <= f2 <= NEURAL_EAR_F2_RANGE[1]):
        return False
    return (f2 - f1) >= NEURAL_EAR_MIN_SEPARATION


class NeuralBackendSelector:
    """Opt-in utterance-level backend selector with source-filter fallback.

    Defaults to disabled (``enabled=False``) so existing callers keep the
    source-filter body.  When explicitly enabled with a neural voice, a whole
    utterance uses the neural renderer only if every formant target is inside
    the calibrated neural-ear envelope; otherwise the entire utterance falls
    back to ``source_filter`` and the default self-hearing ear.  Caller must
    also arm ``Words.expect_self`` with ``self_ear_for(segments)``.
    """

    FORMANT_KINDS = ("vowel", "burst", "aspirate", "fricative")

    def __init__(self, voice=None, enabled=False):
        self.voice = voice
        self.enabled = bool(enabled)

    @staticmethod
    def _normalise_segments(segments):
        return [dict(segment or {}) for segment in (segments or [])]

    def supports(self, segments):
        """True only if the whole utterance is inside the neural envelope."""
        items = self._normalise_segments(segments)
        if not items or self.voice is None:
            return False
        found_target = False
        for segment in items:
            kind = str(segment.get("kind") or "pause").lower()
            if kind not in self.FORMANT_KINDS:
                if kind in ("pause", "closure", "silence"):
                    continue
                return False
            f1 = segment.get("f1")
            f2 = segment.get("f2")
            if f1 is None or f2 is None:
                if kind == "vowel":
                    return False
                continue
            found_target = True
            if not neural_ear_supports(f1, f2):
                return False
        return found_target

    def mode_for(self, segments):
        if not self.enabled:
            return "source_filter"
        return "neural" if self.supports(segments) else "source_filter"

    def self_ear_for(self, segments):
        return "neural" if self.mode_for(segments) == "neural" else "default"

    def render(self, segments, source_filter, **kwargs):
        """Return ``(pcm, backend_name)`` with whole-utterance fallback.

        ``source_filter`` is a callable ``segments -> pcm`` supplied by the
        caller (e.g. the existing source-filter body).  Any neural renderer
        failure/exception falls back to source_filter for the whole utterance.
        """
        items = self._normalise_segments(segments)
        mode = self.mode_for(items)
        if mode == "neural":
            try:
                return self.voice.render_utterance(items, **kwargs), "neural"
            except Exception:                 # noqa: BLE001 - optional backend
                mode = "source_filter"
        return source_filter(items), "source_filter"


# Closed-loop calibration constants for the optional neural body.  The
# forward model is an efference-copy bias (commanded formants -> predicted
# self-hearing), and the inverse bias shifts the next command by the heard
# error.  Rates are deliberately soft because the neural body's formant
# landscape is nonlinear near close vowels (/a/ can flip root choice if a
# correction step is too large).
NEURAL_MOTOR_RATE = 0.30
NEURAL_FORWARD_RATE = 0.50
NEURAL_F1_RANGE = (100.0, 1200.0)
NEURAL_F2_RANGE = (200.0, 3600.0)
NEURAL_BIAS_FRACTION = 0.35
NEURAL_TRUST_MIN = 0.125
NEURAL_TRUST_SHRINK = 0.5


def _clamp_formants(f1, f2):
    return (min(NEURAL_F1_RANGE[1], max(NEURAL_F1_RANGE[0], float(f1))),
            min(NEURAL_F2_RANGE[1], max(NEURAL_F2_RANGE[0], float(f2))))


def _bounded_bias(bias, target):
    limit1 = NEURAL_BIAS_FRACTION * max(abs(float(target[0])), 1.0)
    limit2 = NEURAL_BIAS_FRACTION * max(abs(float(target[1])), 1.0)
    return [max(-limit1, min(limit1, float(bias[0]))),
            max(-limit2, min(limit2, float(bias[1])))]


def _formant_error(heard, reference):
    return (abs(float(heard[0]) - float(reference[0]))
            / max(abs(float(reference[0])), 1.0)
            + abs(float(heard[1]) - float(reference[1]))
            / max(abs(float(reference[1])), 1.0))


class NeuralForwardModel:
    """Efference-copy predictor for the optional neural voice body.

    Predicts the self-heard F1/F2 from the numeric control pair and adapts a
    two-component sensory bias from the neural ear.  No text, labels or
    external model are involved.
    """

    def __init__(self, bias=None, rate=NEURAL_FORWARD_RATE):
        self.bias = [float(v) for v in (bias or [0.0, 0.0])]
        self.rate = float(rate)

    def predict(self, control_f1, control_f2):
        return (float(control_f1) + self.bias[0],
                float(control_f2) + self.bias[1])

    def observe(self, control_f1, control_f2, heard_f1, heard_f2,
                rate=None):
        """Update the forward-model bias from one heard feedback sample."""
        command = [float(control_f1), float(control_f2)]
        heard = [float(heard_f1), float(heard_f2)]
        r = max(0.0, min(1.0, self.rate if rate is None else float(rate)))
        residual = [heard[0] - command[0], heard[1] - command[1]]
        bias = [self.bias[0] + r * (residual[0] - self.bias[0]),
                self.bias[1] + r * (residual[1] - self.bias[1])]
        self.bias = _bounded_bias(bias, command)
        return self.predict(control_f1, control_f2)


class NeuralVoiceLoop:
    """Closed loop: plan numeric control, render neural PCM, hear, adapt.

    Uses the neural ear (``neural_formants``) as self-hearing and updates both
    the forward model and a bounded inverse bias on the control pair.  This is
    the offline calibration path for the optional HiFi-Glot body; it is not
    wired into the live room loop.
    """

    def __init__(self, voice, forward=None, motor_rate=NEURAL_MOTOR_RATE,
                 forward_rate=NEURAL_FORWARD_RATE, ear=None):
        self.voice = voice
        self.forward = (forward if forward is not None
                        else NeuralForwardModel(rate=forward_rate))
        self.motor_rate = float(motor_rate)
        self.forward_rate = float(forward_rate)
        self.ear = ear or neural_formants
        self.inverse_bias = [0.0, 0.0]
        self.history = []
        self.search_state = {}

    def plan(self, target_f1, target_f2):
        target = _clamp_formants(target_f1, target_f2)
        control = _clamp_formants(target[0] + self.inverse_bias[0],
                                  target[1] + self.inverse_bias[1])
        predicted = self.forward.predict(control[0], control[1])
        return {
            "target_f1": target[0], "target_f2": target[1],
            "control_f1": control[0], "control_f2": control[1],
            "motor": [control[0], control[1]],
            "predicted_heard_f1": predicted[0],
            "predicted_heard_f2": predicted[1],
            "inverse_bias": list(self.inverse_bias),
        }

    def adapt(self, plan, heard_f1, heard_f2):
        """Update forward model and inverse control bias from hearing.

        The inverse step keeps a best-so-far control per target and shrinks
        its trust region when an attempt makes hearing worse.  This avoids
        walking across the LPC ear's root-flip boundary near close vowels
        (e.g. F1/F2 ~650/870) while still converging elsewhere.
        """
        self.forward.observe(plan["control_f1"], plan["control_f2"],
                             heard_f1, heard_f2, rate=self.forward_rate)
        target = (float(plan["target_f1"]), float(plan["target_f2"]))
        heard = (float(heard_f1), float(heard_f2))
        error = _formant_error(heard, target)
        used = list(plan.get("inverse_bias", self.inverse_bias))
        key = (round(target[0], 1), round(target[1], 1))
        state = self.search_state.get(key)
        if state is None:
            state = {"best_error": None, "best_bias": used,
                     "best_heard": heard, "scale": 1.0}
            self.search_state[key] = state
        best_error = state["best_error"]
        if best_error is None or error < best_error:
            state["best_error"] = error
            state["best_bias"] = used
            state["best_heard"] = heard
            scale = state["scale"]
            bias = [used[0] - self.motor_rate * scale * (heard[0] - target[0]),
                    used[1] - self.motor_rate * scale * (heard[1] - target[1])]
        elif state["scale"] <= NEURAL_TRUST_MIN + 1e-12:
            # Trust region exhausted: hold the best-known control instead
            # of alternating into a rejected basin.
            bias = list(state["best_bias"])
        else:
            state["scale"] = max(
                NEURAL_TRUST_MIN, state["scale"] * NEURAL_TRUST_SHRINK)
            scale = state["scale"]
            base = state["best_bias"]
            best_heard = state["best_heard"]
            bias = [base[0] - self.motor_rate * scale
                    * (best_heard[0] - target[0]),
                    base[1] - self.motor_rate * scale
                    * (best_heard[1] - target[1])]
        self.inverse_bias = _bounded_bias(bias, target)
        return self.plan(plan["target_f1"], plan["target_f2"])

    def speak(self, target_f1, target_f2, ms=260.0, identity="young",
              adapt=True):
        """Plan, render a steady neural vowel, hear it, and optionally adapt."""
        plan = self.plan(target_f1, target_f2)
        pcm = self.voice.render_vowel(
            plan["control_f1"], plan["control_f2"], ms=float(ms),
            identity=identity)
        heard = self.ear(pcm, ARTIC_SR)
        plan["pcm"] = pcm
        if len(heard) >= 2:
            h1, h2 = float(heard[0][0]), float(heard[1][0])
            plan["heard_f1"] = h1
            plan["heard_f2"] = h2
            plan["heard_error"] = _formant_error(
                (h1, h2), (plan["target_f1"], plan["target_f2"]))
            plan["forward_error"] = _formant_error(
                (h1, h2),
                (plan["predicted_heard_f1"], plan["predicted_heard_f2"]))
            if adapt:
                self.adapt(plan, h1, h2)
        self.history.append(plan)
        self.history = self.history[-50:]
        return plan

    def try_target(self, target_f1, target_f2, attempts=6, ms=260.0,
                   tolerance=0.30, **kwargs):
        """Repeated babbling-style attempts; returns the last plan."""
        plan = None
        for _ in range(max(1, int(attempts))):
            plan = self.speak(target_f1, target_f2, ms=ms, **kwargs)
            error = plan.get("heard_error")
            if error is not None and error < tolerance:
                break
        return plan


def _build_inference_stubs():
    """Lightweight placeholders for vendor top-level imports not used in inference.

    HiFi-Glot imports parselmouth (GPLv3), diffsptk, matplotlib, soundfile and
    nnAudio at module import time, but ``SourceFilterFormantSynthesisGenerator``
    inference never calls them.  Installing temporary stubs lets the optional
    renderer run from a small torch/torchaudio/safetensors/numpy environment
    without pulling GPLv3 Parselmouth or the heavy training extras.
    """
    def _module(name, package=False):
        module = types.ModuleType(name)
        module.__spec__ = importlib.machinery.ModuleSpec(
            name, loader=None, is_package=package)
        if package:
            module.__path__ = []
        return module

    stubs = {}
    for name in ("parselmouth", "diffsptk", "soundfile"):
        stubs[name] = _module(name)
    matplotlib = _module("matplotlib", package=True)
    matplotlib.use = lambda *args, **kwargs: None
    pylab = _module("matplotlib.pylab")
    matplotlib.pylab = pylab
    stubs["matplotlib"] = matplotlib
    stubs["matplotlib.pylab"] = pylab
    nn_audio = _module("nnAudio", package=True)
    features = _module("nnAudio.features")
    nn_audio.features = features
    stubs["nnAudio"] = nn_audio
    stubs["nnAudio.features"] = features
    return stubs


@contextlib.contextmanager
def _inference_stubs():
    """Temporarily substitute unused vendor imports, restoring sys.modules."""
    stubs = _build_inference_stubs()
    saved = {name: sys.modules.get(name) for name in stubs}
    try:
        sys.modules.update(stubs)
        yield
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def _lightweight_requested(lightweight):
    if lightweight is not None:
        return bool(lightweight)
    value = str(os.environ.get("HIFIGLOT_LIGHTWEIGHT", "")).strip().lower()
    return value in ("1", "true", "yes", "on")


class HiFiGlotVoice:
    """Optional HiFi-Glot neural formant renderer (MIT code + weights).

    ``lightweight=True`` (or env ``HIFIGLOT_LIGHTWEIGHT=1``) installs temporary
    import stubs for the unused vendor modules listed in
    ``_build_inference_stubs`` and restores ``sys.modules`` afterwards.  The
    default remains ``False`` so normal installs behave unchanged.

    Consonant noise overlay is opt-in (``with_consonants=False`` by default):
    default rendering keeps the neural model's own voiced transitions instead
    of layering periodic broadband bursts that sound like clicks/shakers.
    """

    def __init__(self, repo_path=None, checkpoint_path=None, device="cpu",
                 lightweight=None):
        repo = repo_path or os.environ.get("HIFIGLOT_REPO",
                                           "/tmp/opencode/HiFi-Glot")
        ckpt = checkpoint_path or os.environ.get(
            "HIFIGLOT_CHECKPOINT",
            "/tmp/opencode/hifiglot_model/model.safetensors")
        if repo not in sys.path:
            sys.path.insert(0, os.path.join(repo, "src"))
        lightweight = _lightweight_requested(lightweight)
        try:
            import torch
            from safetensors.torch import load_file
            # Import torchaudio before installing stubs so its own optional
            # backend probing sees the real environment, not the placeholders.
            try:
                import torchaudio  # noqa: F401
            except Exception:                 # noqa: BLE001 - vendor may not need
                pass
            with contextlib.ExitStack() as stack:
                if lightweight:
                    stack.enter_context(_inference_stubs())
                from neural_formant_synthesis.third_party.hifi_gan.env import (
                    AttrDict)
                from neural_formant_synthesis.models import (
                    SourceFilterFormantSynthesisGenerator)
        except Exception as exc:              # noqa: BLE001
            raise RuntimeError(
                "HiFi-Glot dependencies/model are not installed in this "
                "Python environment: %s" % (exc,))
        self.lightweight = lightweight
        self.torch = torch
        self.device = device
        with open(os.path.join(repo, "configs", "hifiglot",
                               "config_hifigan.json"), encoding="utf-8") as f:
            h = AttrDict(json.load(f))
        with open(os.path.join(repo, "configs", "hifiglot",
                               "config_feature_map.json"), encoding="utf-8") as f:
            fm = AttrDict(json.load(f))
        if not os.path.exists(ckpt):
            raise RuntimeError("HiFi-Glot checkpoint not found: %s" % ckpt)
        self.generator = SourceFilterFormantSynthesisGenerator(
            fm_config=fm, g_config=h, pretrained_fm=None, freeze_fm=False)
        self.generator.load_state_dict(load_file(ckpt))
        self.generator.eval()
        self._norm = self._make_normaliser(h)

    def _make_normaliser(self, h):
        # Same normalisation constants as the official inference script.
        class _N:
            pitch_lower = 5.64385618977
            pitch_upper = 8.96578428466
            f3_upper = 11.731319031
            tilt_lower, tilt_upper = -1.0, 1.0
            centroid_lower, centroid_upper = 0.0, 22050.0
            energy_lower, energy_upper = -40.0, 0.0

            @staticmethod
            def scale(value, upper, lower):
                return (2.0 * (value - lower) / (upper - lower) - 1.0)
        return _N()

    def render_features(self, frames, rate=ARTIC_SR):
        """Render [F0, F1, F2, F3, tilt, centroid, energy, voicing] rows."""
        arr = np.asarray(frames, dtype=np.float32)
        if arr.ndim != 2 or arr.shape[1] != 8 or arr.shape[0] == 0:
            return np.zeros(0, dtype=np.float32)
        torch = self.torch
        t = torch.tensor(arr, dtype=torch.float32)
        n = self._norm
        pitch = n.scale(torch.log2(t[:, 0].clamp(min=20.0)),
                        n.f3_upper, n.pitch_lower)
        formants = torch.stack([
            n.scale(torch.log2(t[:, 1 + j].clamp(min=50.0)),
                    n.f3_upper, n.pitch_lower)
            for j in range(3)], dim=-1)
        tilt = n.scale(t[:, 4], n.tilt_upper, n.tilt_lower)
        centroid = n.scale(t[:, 5], n.centroid_upper, n.centroid_lower)
        energy = n.scale(t[:, 6].clamp(min=n.energy_lower),
                         n.energy_upper, n.energy_lower)
        voicing = t[:, 7]
        nf = torch.stack([pitch, formants[:, 0], formants[:, 1],
                          formants[:, 2], tilt, centroid, energy, voicing],
                         dim=-1).transpose(0, 1).unsqueeze(0)
        with torch.no_grad():
            y, _ = self.generator(nf, t[:, 0].unsqueeze(0))
        out = y.detach().cpu().squeeze().numpy().astype(np.float64)
        out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
        peak = float(np.max(np.abs(out))) if out.size else 0.0
        if peak > 0:
            out = out / peak * 0.8
        return out.astype(np.float32)

    def render_vowel(self, f1, f2, ms=260.0, identity="young"):
        """Render one steady vowel through the neural body (numeric only)."""
        return self.render_utterance([
            {"kind": "vowel", "f1": float(f1), "f2": float(f2),
             "ms": float(ms)}],
            smooth_width=5, with_consonants=False, identity=identity,
            phrase_pitch_drop=0.08, accent_amount=0.035)

    def render_utterance(self, segments, smooth_width=5,
                         with_consonants=False, consonant_duck=0.10,
                         seed=20261228, **kwargs):
        frames = utterance_to_feature_frames(segments, **kwargs)
        if not with_consonants and frames.size:
            # With no consonant noise overlay the burst/aspirate/fricative
            # control rows would still inject periodic tilt/centroid jumps
            # into the neural carrier, heard as unstable breath puffs.  Keep
            # the voiced carrier on stable vowel-like tilt/centroid; formant
            # targets and F0 contour remain the articulation plan.
            active = frames[:, 7] > 0.0
            if active.any():
                frames[active, 4] = DEFAULT_TILT
                frames[active, 5] = DEFAULT_CENTROID
        # Shape both edges before the final feature smoothing so the ramps
        # themselves are smoothed too (unsmoothed edge ramps still produced
        # ~20-30 Hz amplitude flutter at the first/last syllable).
        frames = _apply_leading_attack(frames)
        frames = _apply_trailing_release(frames)
        if smooth_width and int(smooth_width) > 1:
            frames = smooth_feature_frames(frames, width=int(smooth_width))
        pcm = self.render_features(frames).astype(np.float64)
        if pcm.size == 0:
            return pcm.astype(np.float32)

        events = (consonant_noise_events(segments, seed=seed)
                  if with_consonants else [])
        if events:
            if consonant_duck and float(consonant_duck) > 0.0:
                times = np.arange(pcm.size, dtype=np.float64) / float(ARTIC_SR)
                gain = np.ones(pcm.size, dtype=np.float64)
                ramp = 0.012
                for event in events:
                    t0 = float(event["start_ms"]) / 1000.0
                    t1 = t0 + float(event["ms"]) / 1000.0
                    duck = (np.clip((times - (t0 - ramp)) / ramp, 0.0, 1.0)
                            * np.clip(((t1 + ramp) - times) / ramp, 0.0, 1.0))
                    duck = 0.5 - 0.5 * np.cos(np.pi * np.clip(duck, 0.0, 1.0))
                    gain = np.minimum(
                        gain, 1.0 - float(consonant_duck) * duck)
                pcm *= gain
            for event in events:
                noise = synthesize_consonant_noise(
                    ms=event["ms"], low_hz=event["low_hz"],
                    high_hz=event["high_hz"], amplitude=event["amplitude"],
                    seed=event["seed"], decay=event["decay"],
                    attack_ms=event["attack_ms"], rate=ARTIC_SR)
                start = int(round(float(event["start_ms"]) / 1000.0
                                  * ARTIC_SR))
                if start >= pcm.size:
                    continue
                end = min(pcm.size, start + noise.size)
                pcm[start:end] += noise[:end - start]

        # Tiny edge fades prevent click-like onsets/offsets, but do not chop
        # the interior of the utterance.
        if pcm.size > 32:
            fade = min(pcm.size // 4, int(0.008 * ARTIC_SR))
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            pcm[:fade] *= ramp
            pcm[-fade:] *= ramp[::-1]
        peak = float(np.max(np.abs(pcm))) if pcm.size else 0.0
        if peak > 0.0:
            pcm = pcm / peak * 0.8
        return pcm.astype(np.float32)
