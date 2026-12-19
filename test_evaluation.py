"""Tests for the read-only M6 evaluation summary (core/evaluation.py)."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import evaluate
from core.evaluation import evaluate as evaluate_data, format_report, summarize


def _write(root, rel, value):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_the_evaluation_summarizes_saved_state(tmp_path):
    _write(tmp_path, "memory/pipeline_state.json", {
        "total_recorded": 20, "total_dropped": 5,
        "total_dropped_asleep": 15, "recent": [{"x": 1}, {"x": 2}],
        "sleep_reports": [{"started": "t"}]})
    _write(tmp_path, "memory/episodes.json",
           {"episodes": [{"what": [1.0]}]})
    _write(tmp_path, "senses/seeing/seeing_state.json", {
        "known_objects": {"0": {"times_seen": 3}, "1": {"times_seen": 1}}})
    _write(tmp_path, "senses/hearing/hearing_state.json", {
        "auditory_ledger": {"0": {"times_seen": 2}}})
    words = {
        "format": 3,
        "templates": [[0.0] * 19, [0.1] * 19],
        "spreads": [0.0, 0.0],
        "last_heard": {"0": 0.0, "1": 0.0},
        "pairs": [[0, "0", 2], [1, "1", 1]],
        "scenes": {"0": 2, "1": 1},
        "units": {"0": 2, "1": 1},
        "phrases": [["0", [0], 2], ["1", [1, 0], 1]],
        "phrase_votes": [], "order": [["0", "1", 4]],
        "motor": [], "imitation": {"attempts": 4, "successes": 2},
        "feedback": 3, "social_confirmed": 2, "seen": 7,
    }
    _write(tmp_path, "senses/sensory_state.json", {"words": words})
    _write(tmp_path, "world_state.json",
           {"tv_on": True, "phone_on": False})

    metrics = evaluate_data(str(tmp_path))

    assert metrics["memory"]["recorded"] == 20
    assert metrics["memory"]["selectivity"] == 0.5
    assert metrics["memory"]["recent"] == 2
    assert metrics["memory"]["recent_load"] == round(2 / 65.0, 4)
    assert metrics["memory"]["episodes"] == 1
    assert metrics["seeing"]["categories"] == 2
    assert metrics["seeing"]["repeated_fraction"] == 0.5
    assert metrics["hearing"]["categories"] == 1
    assert metrics["hearing"]["repeated_fraction"] == 1.0
    assert metrics["words"]["units"] == 2
    assert metrics["words"]["associations"] == 2
    assert metrics["words"]["named_scenes"] == 2
    assert metrics["words"]["settled_scenes"] == 1
    assert metrics["words"]["naming_stability"] == 0.5
    assert metrics["words"]["imitation_success_rate"] == 0.5
    assert metrics["words"]["social_confirmations"] == 2
    assert metrics["words"]["self_heard"] == 3
    assert metrics["words"]["order_links"] == 4
    assert metrics["words"]["known_form_accuracy"] == 1.0
    assert metrics["world"]["present"] is True
    assert metrics["world"]["tv_on"] is True

    text = format_report(metrics, str(tmp_path))
    assert "naming stability 0.500" in text
    assert "self-heard 3" in text
    assert "not saved" in text


def test_an_empty_root_reports_defaults_not_a_crash(tmp_path):
    metrics = evaluate_data(str(tmp_path))
    assert metrics["memory"]["selectivity"] is None
    assert metrics["memory"]["episodes"] == 0
    assert metrics["words"]["known_form_accuracy"] is None
    assert metrics["world"]["present"] is False
    assert "—" in format_report(metrics)


def test_the_cli_can_print_json(tmp_path, capsys):
    _write(tmp_path, "memory/pipeline_state.json",
           {"total_recorded": 2, "total_dropped": 2})

    assert evaluate.main(["--data", str(tmp_path), "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["memory"]["recorded"] == 2
    assert parsed["memory"]["selectivity"] == 0.5


def test_summarize_accepts_legacy_short_term_entries():
    metrics = summarize({
        "pipeline": {"short_term": [{}, {}], "total_recorded": 1},
        "seeing": {}, "hearing": {}, "sensory": {}, "episodes": {},
    })
    assert metrics["memory"]["recent"] == 2
    assert metrics["words"]["naming_stability"] is None
