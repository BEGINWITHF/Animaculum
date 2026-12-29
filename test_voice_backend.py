"""Pure tests for optional command-plan backend routing."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import voice_backend as B
from core import voice_neural as N


class _WordsRecorder:
    def __init__(self):
        self.calls = []

    def expect_self(self, f1, f2, now=None, window=2.0, ear="default"):
        self.calls.append((f1, f2, now, window, ear))


def _name_commands(f1=700.0, f2=1200.0):
    return [
        {"cmd": "say", "f1": f1, "f2": f2, "ms": 250},
        {"cmd": "tone", "notes": [[0, 90]]},
        {"cmd": "say", "f1": f1, "f2": f2, "ms": 250},
        {"cmd": "tone", "notes": [[0, 250]]},
    ]


def test_command_segments_maps_say_and_gap_tones():
    segs = B.command_segments([
        {"cmd": "say", "f1": 700.0, "f2": 1200.0, "ms": 250},
        {"cmd": "tone", "notes": [[0, 90]]},
        {"cmd": "tone", "notes": [[500.0, 120.0]]},
    ])
    assert [s["kind"] for s in segs] == ["vowel", "pause", "call"]
    assert segs[0]["ms"] == 250.0 and segs[1]["ms"] == 90.0
    assert segs[2]["notes"] == [[500.0, 120.0]]


def test_arm_self_default_and_disabled_selector_keep_default_ear():
    words = _WordsRecorder()
    result = B.arm_self_for_commands(words, _name_commands(), selector=None,
                                     now=10.0)
    assert result == {"ear": "default", "armed": 2}
    assert [row[4] for row in words.calls] == ["default", "default"]
    disabled = N.NeuralBackendSelector(voice=object(), enabled=False)
    words2 = _WordsRecorder()
    result2 = B.arm_self_for_commands(words2, _name_commands(),
                                      selector=disabled, now=11.0)
    assert result2 == {"ear": "default", "armed": 2}
    assert [row[4] for row in words2.calls] == ["default", "default"]


def test_arm_self_neural_enabled_supported_utterance_uses_neural_ear():
    selector = N.NeuralBackendSelector(voice=object(), enabled=True)
    words = _WordsRecorder()
    result = B.arm_self_for_commands(words, _name_commands(), selector=selector,
                                     now=12.0, window=4.0)
    assert result == {"ear": "neural", "armed": 2}
    assert [row[4] for row in words.calls] == ["neural", "neural"]
    assert all(row[2] == 12.0 and row[3] == 4.0 for row in words.calls)


def test_out_of_envelope_or_call_command_falls_back_whole_utterance():
    selector = N.NeuralBackendSelector(voice=object(), enabled=True)
    for commands in [
        _name_commands(1050.6, 1196.2),
        _name_commands(130.0, 560.0),
        _name_commands(700.0, 1200.0) + [
            {"cmd": "tone", "notes": [[500.0, 120.0]]}],
    ]:
        assert B.select_command_ear(commands, selector) == "default"
        words = _WordsRecorder()
        result = B.arm_self_for_commands(words, commands, selector=selector,
                                         now=20.0)
        assert result["ear"] == "default"
        assert all(row[4] == "default" for row in words.calls)
