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
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from core import voice_identity as V

ARTIC_SR = 44100
HOP = 512


def utterance_to_feature_frames(segments, identity="young",
                                phrase_pitch_drop=0.20,
                                accent_amount=0.12, coarticulation_ms=50.0,
                                rate=ARTIC_SR):
    """Turn the numeric segment plan into HiFi-Glot 8-D control rows."""
    preset = V.normalise_preset(identity)
    if preset.get("mode") == "impulse":
        preset = V.normalise_preset(V.YOUNG)
    base_f0 = float(preset.get("f0", 220.0))
    f3 = float((preset.get("upper") or [2600.0])[0]) or 2600.0
    tilt = -0.9
    centroid = 1400.0
    energy = 8.0
    items = [dict(seg or {}) for seg in (segments or [])]
    vowel_count = sum(1 for s in items
                      if str(s.get("kind") or "").lower() == "vowel")
    vowel_index = 0
    frames = []
    prev_f1, prev_f2 = 550.0, 1500.0
    prev_f0 = base_f0
    for seg in items:
        kind = str(seg.get("kind") or "pause").lower()
        ms = float(seg.get("ms") or 0.0)
        nframes = max(1, int(round(ms / 1000.0 * rate / HOP)))
        if kind == "vowel":
            f1 = float(seg.get("f1") or 550.0)
            f2 = float(seg.get("f2") or 1500.0)
            fraction = (vowel_index / float(max(1, vowel_count - 1))
                        if vowel_count > 1 else 0.0)
            accent = float(accent_amount) * float(seg.get("stress", 1.0)) \
                * np.sin(np.pi * (vowel_index % 4) / 2.0)
            f0 = base_f0 * max(0.65, 1.0 - phrase_pitch_drop * fraction
                               + accent)
            trans = max(1, int(round(coarticulation_ms / 1000.0
                                     * rate / HOP)))
            for j in range(nframes):
                u = min(1.0, (j + 1) / float(trans)) if trans else 1.0
                cf1 = prev_f1 + (f1 - prev_f1) * u
                cf2 = prev_f2 + (f2 - prev_f2) * u
                # gentle intonation fall inside long vowels, small enough
                # for the natural contour without destroying the vowel
                fall = 1.0 - 0.025 * (j / float(max(1, nframes - 1)))
                frames.append([f0 * fall, cf1, cf2, f3, tilt, centroid,
                               energy, 1.0])
            prev_f1, prev_f2, prev_f0 = f1, f2, f0
            vowel_index += 1
        elif kind in ("closure", "pause", "silence"):
            for _ in range(nframes):
                frames.append([prev_f0, prev_f1, prev_f2, f3, tilt,
                               0.0, -40.0, 0.0])
        elif kind == "fricative":
            low = float(seg.get("low", 2500.0))
            high = float(seg.get("high", 7000.0))
            c = 0.5 * (low + high)
            for _ in range(nframes):
                frames.append([prev_f0, prev_f1, prev_f2, f3,
                               -0.35, c, -8.0, 0.0])
        elif kind in ("burst", "aspirate"):
            f1 = float(seg.get("f1") or prev_f1)
            f2 = float(seg.get("f2") or prev_f2)
            c = 2800.0 if kind == "burst" else 1800.0
            en = -4.0 if kind == "burst" else -10.0
            for _ in range(nframes):
                frames.append([prev_f0, f1, f2, f3, -0.4, c, en, 0.0])
        elif kind == "call":
            for hz, note_ms in (seg.get("notes") or []):
                n = max(1, int(round(float(note_ms) / 1000.0
                                     * rate / HOP)))
                voiced = 1.0 if float(hz) > 0 else 0.0
                for _ in range(n):
                    frames.append([float(hz) if voiced else prev_f0,
                                   550.0, 1500.0, f3, tilt,
                                   centroid if voiced else 0.0,
                                   energy if voiced else -40.0, voiced])
    return np.asarray(frames, dtype=np.float32)


def smooth_feature_frames(frames, width=5):
    """Smooth continuous control trajectories while keeping voicing flags."""
    arr = np.asarray(frames, dtype=np.float32).copy()
    if arr.ndim != 2 or arr.shape[1] != 8 or arr.shape[0] < 2:
        return arr
    width = max(1, int(width))
    if width <= 1:
        return arr
    half = width // 2
    pad = np.pad(arr, ((half, half), (0, 0)), mode="edge")
    for col in range(7):  # F0, F1-F3, tilt, centroid, energy
        kernel = np.ones(width, dtype=np.float32) / float(width)
        arr[:, col] = np.convolve(pad[:, col], kernel, mode="valid")
    # Avoid smoothing the binary voicing flag; keep hard onsets/offsets.
    return arr


class HiFiGlotVoice:
    """Optional HiFi-Glot neural formant renderer (MIT code + weights)."""

    def __init__(self, repo_path=None, checkpoint_path=None, device="cpu"):
        repo = repo_path or os.environ.get("HIFIGLOT_REPO",
                                           "/tmp/opencode/HiFi-Glot")
        ckpt = checkpoint_path or os.environ.get(
            "HIFIGLOT_CHECKPOINT",
            "/tmp/opencode/hifiglot_model/model.safetensors")
        if repo not in sys.path:
            sys.path.insert(0, os.path.join(repo, "src"))
        try:
            import torch
            from safetensors.torch import load_file
            from neural_formant_synthesis.third_party.hifi_gan.env import (
                AttrDict)
            from neural_formant_synthesis.models import (
                SourceFilterFormantSynthesisGenerator)
        except Exception as exc:              # noqa: BLE001
            raise RuntimeError(
                "HiFi-Glot dependencies/model are not installed in this "
                "Python environment: %s" % (exc,))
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

    def render_utterance(self, segments, smooth_width=5, **kwargs):
        frames = utterance_to_feature_frames(segments, **kwargs)
        if smooth_width and int(smooth_width) > 1:
            frames = smooth_feature_frames(frames, width=int(smooth_width))
        pcm = self.render_features(frames)
        # Tiny edge fades prevent click-like onsets/offsets, but do not chop
        # the interior of the utterance.
        if pcm.size > 32:
            fade = min(pcm.size // 4, int(0.008 * ARTIC_SR))
            ramp = np.linspace(0.0, 1.0, fade, dtype=np.float32)
            pcm[:fade] *= ramp
            pcm[-fade:] *= ramp[::-1]
        return pcm.astype(np.float32)
