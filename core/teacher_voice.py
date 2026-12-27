"""
The teacher's mouth.

Two implementations:

* `CvVoice` - the room's own word voices.  No dependency, always available.
* `SapiVoice` - Windows' built-in speech synthesizer, so a language-model
  teacher can say short natural phrases.  It is used only by the teacher;
  the learner's own mouth remains the formant synthesizer.

The learner still hears the result as PCM from the room.  The voice is not a
channel into the learner.
"""

import os
import shutil
import subprocess
import sys
import tempfile
import wave

import numpy as np

from core import parameters as P
from core.habitat import WORD_FORMANTS, _vowel

WORDS = dict(WORD_FORMANTS)
FALLBACK = (550.0, 1500.0)
SAMPLE_RATE = 16000


class CvVoice:
    """Speak one of the room's learned CV words, or a neutral vowel."""

    def __init__(self):
        self.cache = {}

    def speak(self, text, target=None):
        key = (str(text or "").strip().lower(), str(target or ""))
        if key in self.cache:
            return self.cache[key]
        word = key[0]
        if word not in WORDS:
            word = str(target or "").strip().lower()
        if word not in WORDS:
            word = "ball"
        f1, f2 = WORDS[word]
        samples = _vowel(f1, f2, 300)
        self.cache[key] = samples
        return samples

    def speak_sequence(self, words, target=None, gap_s=None):
        """Speak two or more known words as one PCM utterance with gaps."""
        words = [str(word).strip().lower() for word in (words or [])
                 if str(word).strip()]
        if not words:
            return None
        if len(words) == 1:
            return self.speak(words[0], target=target)
        gap_s = float(P.TEACHER_SEQUENCE_GAP_S if gap_s is None else gap_s)
        key = ("sequence", tuple(words), str(target or ""), round(gap_s, 4))
        if key in self.cache:
            return self.cache[key]
        gap = np.zeros(int(round(SAMPLE_RATE * gap_s)), dtype=np.float32)
        pieces = []
        for index, word in enumerate(words):
            if index:
                pieces.append(gap)
            pieces.append(self.speak(word, target=target))
        samples = np.concatenate(pieces).astype(np.float32)
        self.cache[key] = samples
        return samples


class SapiVoice:
    """Windows SAPI as the teacher's voice; falls back to `CvVoice`."""

    def __init__(self, fallback=None):
        self.fallback = fallback or CvVoice()
        self.cache = {}
        self.failed = False

    @staticmethod
    def available():
        return sys.platform == "win32" and bool(shutil.which("powershell"))

    def _say_wav(self, text, directory):
        text_path = os.path.join(directory, "speech.txt")
        wav_path = os.path.join(directory, "speech.wav")
        script_path = os.path.join(directory, "speak.ps1")
        with open(text_path, "w", encoding="utf-8") as handle:
            handle.write(text)
        with open(script_path, "w", encoding="utf-8") as handle:
            handle.write(
                "Add-Type -AssemblyName System.Speech\n"
                "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
                "$s.SetOutputToWaveFile($env:TEACHER_WAV)\n"
                "$s.Speak([IO.File]::ReadAllText("
                "$env:TEACHER_TXT, [Text.Encoding]::UTF8))\n"
                "$s.Dispose()\n")
        env = dict(os.environ)
        env["TEACHER_WAV"] = wav_path
        env["TEACHER_TXT"] = text_path
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive",
             "-ExecutionPolicy", "Bypass", "-File", script_path],
            env=env, capture_output=True, timeout=30)
        if result.returncode != 0 or not os.path.exists(wav_path):
            raise RuntimeError("SAPI failed: %s"
                               % result.stderr.decode("utf-8", "replace")[:120])
        return wav_path

    @staticmethod
    def _read_wav(path):
        with wave.open(path, "rb") as handle:
            channels = handle.getnchannels()
            width = handle.getsampwidth()
            rate = handle.getframerate()
            frames = handle.readframes(handle.getnframes())
        if width != 2:
            raise ValueError("SAPI wrote %d-byte samples" % width)
        data = np.frombuffer(frames, dtype="<i2").astype(np.float64)
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)
        data /= 32768.0
        if rate != SAMPLE_RATE and data.size:
            target = max(1, int(round(data.size * SAMPLE_RATE / float(rate))))
            source_x = np.arange(data.size) / float(rate)
            target_x = np.arange(target) / float(SAMPLE_RATE)
            data = np.interp(target_x, source_x, data)
        peak = float(np.max(np.abs(data))) if data.size else 0.0
        if peak > 0:
            data = data / peak * 0.8
        return data.astype(np.float32)

    def speak(self, text, target=None):
        text = str(text or "").strip()
        if not text:
            return self.fallback.speak("", target)
        key = (text.lower(), str(target or ""))
        if key in self.cache:
            return self.cache[key]
        if self.failed:
            return self.fallback.speak(text, target)
        try:
            with tempfile.TemporaryDirectory(prefix="teacher_voice_") as tmp:
                wav_path = self._say_wav(text, tmp)
                samples = self._read_wav(wav_path)
            self.cache[key] = samples
            return samples
        except Exception as exc:          # noqa: BLE001 - a voice must not stop the room
            self.failed = True
            print("[teacher] SAPI unavailable (%s); using the CV voice." % exc)
            return self.fallback.speak(text, target)


    def speak_sequence(self, words, target=None, gap_s=None):
        words = [str(word).strip().lower() for word in (words or [])
                 if str(word).strip()]
        if not words:
            return None
        if len(words) == 1:
            return self.speak(words[0], target=target)
        gap_s = float(P.TEACHER_SEQUENCE_GAP_S if gap_s is None else gap_s)
        gap = np.zeros(int(round(SAMPLE_RATE * gap_s)), dtype=np.float32)
        pieces = []
        for index, word in enumerate(words):
            if index:
                pieces.append(gap)
            pieces.append(self.speak(word, target=target))
        return np.concatenate(pieces).astype(np.float32)


def build_teacher_voice(prefer_sapi=True):
    if prefer_sapi and SapiVoice.available():
        return SapiVoice()
    return CvVoice()
