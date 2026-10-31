"""
Sensory System - Pure sensory experience only
The AI experiences the world ONLY through hearing and seeing
No text input, no text output - like a real human baby
"""

import json
import os
import time
from datetime import datetime
from core import statefile
from core.hearing import HearingSystem
from core.seeing import SeeingSystem

class SensorySystem:
    """
    The AI's complete sensory system.
    Integrates hearing and seeing.
    Like a human experiencing the world through senses.
    """
    
    def __init__(self, data_dir="data/senses", save_interval=10.0):
        self.data_dir = data_dir
        os.makedirs(data_dir, exist_ok=True)
        
        # Initialize sense systems
        self.hearing = HearingSystem(os.path.join(data_dir, "hearing"))
        self.seeing = SeeingSystem(os.path.join(data_dir, "seeing"))

        # CAP-11 stage one: the hearing half of word learning.  Optional so a
        # caller can run without it; on by default because it costs a few
        # hundred microseconds per act of hearing.
        from core.words import Words
        self.words = Words()
        
        # Overall sensory state
        self.awareness_level = 0.3  # 0=unaware, 1=fully aware
        self.sensory_load = 0.0  # 0=no input, 1=overloaded
        self.fatigue_level = 0.0  # 0=rested, 1=exhausted

        # How often this may hit the disk.  It used to write on every act of
        # hearing and every frame - 86,400 writes a day, ~320 MB, with the
        # whole vocabulary in each one (measured 2026-10-31).  Ten seconds of
        # awareness and load is worth nothing; ten seconds of a newly learned
        # word is a fair price for not rewriting a file every second.
        self.save_interval = float(save_interval)
        self._last_save = 0.0

        self._load_state()
    
    def _load_state(self):
        """Load sensory state.  A corrupt file is quarantined, not ignored."""
        state_file = os.path.join(self.data_dir, "sensory_state.json")
        state = statefile.load(state_file)
        if not isinstance(state, dict):
            return
        self.awareness_level = state.get("awareness_level", 0.3)
        self.sensory_load = state.get("sensory_load", 0.0)
        self.fatigue_level = state.get("fatigue_level", 0.0)
        if getattr(self, "words", None) is not None and isinstance(
                state.get("words"), dict):
            self.words.load(state["words"])
    
    def _save_state(self, force=False):
        """Save sensory state, at most once per `save_interval`."""
        now = time.time()
        if not force and now - self._last_save < self.save_interval:
            return
        state_file = os.path.join(self.data_dir, "sensory_state.json")
        state = {
            "awareness_level": self.awareness_level,
            "sensory_load": self.sensory_load,
            "fatigue_level": self.fatigue_level,
            # CAP-11: word learning lives with the senses, and a vocabulary
            # that vanishes on restart is not a vocabulary.
            "words": self.words.state() if self.words is not None else None,
            "last_updated": datetime.now().isoformat()
        }
        statefile.save(state_file, state, indent=2)
        self._last_save = now
    
    def see_camera(self):
        """
        Capture and process camera input.
        Like opening your eyes.
        """
        return self._after_seeing(self.seeing.see_camera())

    def see_frame(self, frame, source="camera"):
        """
        Perceive one frame that arrived from anywhere.

        CAP-7 puts remote devices behind the host and the host is what
        perceives them, so a frame off the wire loads the body exactly the
        way one off the local camera does - same lift in load, same lift in
        awareness, same ledger.
        """
        return self._after_seeing(
            self.seeing.see_frame(frame, source=source))

    def _after_seeing(self, result):
        # Clamped, like the other two in this trio already were.  Left
        # unclamped it had climbed past 77 within ten minutes of a real run:
        # a number whose job is "how overloaded am I" had turned into a
        # counter, and only a night's sleep would ever have brought it back.
        self.sensory_load = min(1.0, self.sensory_load + 0.2)
        self.awareness_level = min(1.0, self.awareness_level + 0.1)
        self._save_state()
        return result
    
    def hear_samples(self, samples, sample_rate=44100, now=None):
        """
        One act of hearing, from raw samples: the only way in.

        IO-6 / DATA-7 (2026-10-29) took the old `hear_sound` away with the
        words it fed.  Sound arrives as samples or it does not arrive - the
        old signature took a string, and a string is a word.
        """
        result = self.hearing.hear_samples(samples, sample_rate, now=now)
        if result is None:
            return None
        self.sensory_load = min(1.0, self.sensory_load + 0.1)
        self.awareness_level = min(1.0, self.awareness_level + 0.05)
        self._save_state()
        return result

    def rest(self):
        """
        Rest and recover from sensory fatigue.
        Like closing your eyes and resting.
        """
        self.fatigue_level = max(0.0, self.fatigue_level - 0.3)
        self.sensory_load = max(0.0, self.sensory_load - 0.5)
        self.awareness_level = min(1.0, self.awareness_level + 0.2)
        self._save_state(force=True)
    
    def rest_for_the_night(self):
        """
        What sleep still owes the senses: the body's own reset.

        There is no consolidation pass here any more.  DATA-5 (2026-10-29)
        took the strength number away - episodes.py had already called it an
        engineering parameter - and both old passes did nothing but lower
        it.  `forget_pass` does the same reset as part of the night, so this
        exists only as the entry point the GUI presses.
        """
        self.fatigue_level = max(0.0, self.fatigue_level - 0.5)
        self.sensory_load = 0.0
        self.awareness_level = min(1.0, self.awareness_level + 0.3)

        self._save_state(force=True)

        return {
            "fatigue_reset": self.fatigue_level,
            "awareness_restored": self.awareness_level
        }
    
    def forget_pass(self):
        """
        Sleep-time reset of the body, called by MemoryPipeline.sleep().

        The `sensory_history` buffer this used to cap went out with IO-6
        (2026-10-29): its only writer took a text payload and called a
        method that no longer exists, it was never written to disk, and it
        was unbounded - a memory leak holding nothing worth having.
        """
        dropped = 0

        # Sensory load must not survive the night
        self.sensory_load = 0.0
        self.fatigue_level = max(0.0, self.fatigue_level - 0.5)
        self._save_state(force=True)
        return dropped

    def get_overall_state(self):
        """Get overall sensory state"""
        return {
            "awareness_level": self.awareness_level,
            "sensory_load": self.sensory_load,
            "fatigue_level": self.fatigue_level,
            "hearing": self.hearing.get_stats(),
            "seeing": self.seeing.get_stats()
        }
    
    def get_stats(self):
        """Get statistics"""
        return self.get_overall_state()
