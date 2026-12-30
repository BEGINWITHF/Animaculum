"""Tests for the offline prompt-aligned teacher ear prototype."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.habitat import _vowel, WORD_FORMANTS
from core.teacher_ear import PromptAlignedTeacherEar


def _vowel_pcm(f1, f2, ms=300, rate=16000, sigma=0.0, seed=0):
    data = np.asarray(_vowel(f1, f2, ms, rate=rate), dtype=np.float64)
    if sigma > 0:
        data = data + np.random.default_rng(seed).normal(0, sigma, len(data))
    data = np.clip(data, -1.0, 1.0)
    return (data * 32767.0).astype("<i2")


def test_fixed_teacher_ear_recognizes_clean_words():
    ear = PromptAlignedTeacherEar()
    for word, (f1, f2) in WORD_FORMANTS.items():
        result = ear.recognize(_vowel_pcm(f1, f2, 300))
        assert result is not None
        assert result["word"] == word
        assert result["similarity"] > 0.95


def test_aligned_exposures_recover_drifted_word():
    ear = PromptAlignedTeacherEar(lr=0.5)
    # A drifted moon-like form that starts misread as another word.
    drifted = _vowel_pcm(213.0, 1266.0, 300, sigma=0.006, seed=0)
    before = ear.recognize(drifted)
    assert before is not None
    assert before["word"] != "moon"
    for _ in range(5):
        assert ear.observe_aligned("moon", drifted) is True
    assert ear.exposures["moon"] == 5
    after = ear.recognize(
        _vowel_pcm(213.0, 1266.0, 300, sigma=0.006, seed=1))
    assert after is not None
    assert after["word"] == "moon"
    assert ear.stats()["exposures"]["moon"] == 5


def test_observe_aligned_rejects_unknown_word_and_silence():
    ear = PromptAlignedTeacherEar()
    assert ear.observe_aligned("not-a-word", _vowel_pcm(700, 1200)) is False
    silent = np.zeros(4800, dtype="<i2")
    assert ear.observe_aligned("ball", silent) is False
    assert ear.exposures["ball"] == 0


def test_fixed_ear_remains_unchanged_without_alignment_calls():
    ear = PromptAlignedTeacherEar()
    before = {word: np.array(vec, copy=True)
              for word, vec in ear.prototypes.items() if vec is not None}
    for word, (f1, f2) in WORD_FORMANTS.items():
        ear.recognize(_vowel_pcm(f1, f2, 300))
    assert ear.exposures == {word: 0 for word in WORD_FORMANTS}
    for word, vec in before.items():
        assert np.allclose(ear.prototypes[word], vec)


def test_prompt_word_for_action_reads_only_teacher_observation():
    from core.teacher_ear import prompt_word_for_action
    obs = {"tv": {"on": True, "word": "ball"},
           "phone": {"on": False, "word": "outside"}}
    assert prompt_word_for_action(
        {"action": "ask", "target": "tv"}, obs) == "ball"
    assert prompt_word_for_action(
        {"action": "point", "target": "tv",
         "why": "waiting for the learner's word"}, obs) == "ball"
    assert prompt_word_for_action(
        {"action": "point", "target": "phone",
         "why": "waiting for the learner's word"}, obs) is None
    assert prompt_word_for_action(
        {"action": "point", "target": "tv",
         "why": "pointing at something else"}, obs) is None
    assert prompt_word_for_action({"action": "say", "target": "tv"},
                                  obs) is None
    assert prompt_word_for_action({"action": "ask", "target": "tv"},
                                  {"tv": {"on": False, "word": "ball"}}) is None


def test_turn_calibrator_aligns_one_prompt_to_one_response():
    from core.teacher_ear import PromptAlignedTurnCalibrator
    ear = PromptAlignedTeacherEar(lr=0.5)
    calibrator = PromptAlignedTurnCalibrator(ear=ear)
    obs = {"tv": {"on": True, "word": "moon"},
           "phone": {"on": True, "word": "ball"}}
    drifted = _vowel_pcm(213.0, 1266.0, 300, sigma=0.006, seed=0)
    assert calibrator.observe_learner_sound(drifted) is None
    for index in range(5):
        prompt = calibrator.note_teacher_action(
            {"action": "ask", "target": "tv"}, obs)
        assert prompt == "moon"
        assert calibrator.observe_learner_sound(drifted) == "moon"
    # One prompt cannot label a second chunk.
    assert calibrator.observe_learner_sound(drifted) is None
    assert ear.exposures["moon"] == 5
    result = ear.recognize(
        _vowel_pcm(213.0, 1266.0, 300, sigma=0.006, seed=1))
    assert result is not None and result["word"] == "moon"
