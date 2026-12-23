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
    assert metrics["words"]["heldout_form_accuracy"] == 0.5
    assert metrics["world"]["present"] is True
    assert metrics["world"]["tv_on"] is True

    text = format_report(metrics, str(tmp_path))
    assert "naming stability 0.500" in text
    assert "held-out-form comprehension 0.500" in text
    assert "self-heard 3" in text
    assert "not saved" in text


def test_an_empty_root_reports_defaults_not_a_crash(tmp_path):
    metrics = evaluate_data(str(tmp_path))
    assert metrics["memory"]["selectivity"] is None
    assert metrics["memory"]["episodes"] == 0
    assert metrics["words"]["known_form_accuracy"] is None
    assert metrics["words"]["heldout_form_accuracy"] is None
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


def test_live_summary_includes_action_and_forward_metrics():
    from core.evaluation import format_live_report, summarize_live

    payload = {
        "state": "awake", "pressure": 0.42,
        "total_recorded": 10, "total_dropped": 4,
        "total_dropped_asleep": 6, "recent": 3,
        "recent_capacity": 65, "episodes": 2, "sleep_count": 1,
        "senses": {
            "seeing": {"unique_objects": 5, "focus_level": 0.3},
            "hearing": {"sound_categories": 4, "focus_level": 0.2},
        },
        "prediction": {"errors": {"0.25": 0.1, "2.0": 0.2},
                       "confidence": 0.7, "novelty": 0.3},
        "body": {"fatigue": 0.1, "boredom": 0.2, "valence": 0.6,
                 "curiosity": 0.8, "sensory_surprise": 0.1,
                 "action_surprise": 0.2},
        "words": {
            "units": 3, "associations": 8, "auditions": 12,
            "named_scenes": 2, "phrases": 1, "feedback": 4,
            "social_confirmed": 1,
            "imitation": {"attempts": 4, "successes": 3,
                          "last": {"unit": 1}},
        },
        "world": {
            "steps": 20, "touched": [0, 2],
            "reach_attempts": 4, "reach_successes": 3,
            "move_attempts": 2, "move_successes": 1,
            "turn_attempts": 4, "turn_successes": 4,
            "joint_attention_episodes": 3,
            "forward": {"turn": 0.01, "move": 0.03, "reach": None},
            "tv_on": True, "phone_on": False,
            "teacher": {"backend": "scripted"},
        },
    }

    metrics = summarize_live(payload)

    assert metrics["live"] is True
    assert metrics["memory"]["selectivity"] == 0.5
    assert metrics["words"]["naming_stability"] == 0.5
    assert metrics["words"]["imitation_success_rate"] == 0.75
    assert metrics["action"]["steps"] == 20
    assert metrics["action"]["touched"] == 2
    assert metrics["action"]["reach_attempts"] == 4
    assert metrics["action"]["reach_successes"] == 3
    assert metrics["action"]["action_success_rate"] == 0.75
    assert metrics["action"]["move_success_rate"] == 0.5
    assert metrics["action"]["turn_success_rate"] == 1.0
    assert metrics["action"]["joint_attention_episodes"] == 3
    assert metrics["action"]["mean_forward_error"] == 0.02
    assert metrics["action"]["forward"]["reach"] is None
    assert metrics["action"]["teacher"] == "scripted"
    text = format_live_report(metrics)
    assert "mean forward error 0.020" in text
    assert "reach success 0.750 (3/4)" in text
    assert "move success 0.500 (1/2)" in text
    assert "turn success 1.000 (4/4)" in text
    assert "joint attention 3" in text
    assert "social confirmations 1" in text


def test_fetch_status_uses_the_control_bearer_and_config(tmp_path, monkeypatch):
    import urllib.request

    from core.evaluation import fetch_status

    cfg = tmp_path / "control.json"
    cfg.write_text(json.dumps({"bind": "0.0.0.0", "port": 8766,
                               "token": "secret-token"}), encoding="utf-8")
    seen = {}

    class Response:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"state":"awake","total_recorded":3}'

    def fake_urlopen(request, timeout):
        seen["url"] = request.full_url
        seen["auth"] = request.headers.get("Authorization")
        seen["timeout"] = timeout
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    payload = fetch_status(str(cfg), timeout=3.0)

    assert payload["state"] == "awake"
    assert seen["url"] == "http://127.0.0.1:8766/api/status"
    assert seen["auth"] == "Bearer secret-token"
    assert seen["timeout"] == 3.0


def test_the_live_cli_reports_a_missing_config_without_crashing(
        tmp_path, capsys):
    assert evaluate.main(["--live", "--config",
                          str(tmp_path / "missing.json")]) == 1
    assert "live evaluation failed" in capsys.readouterr().out


def test_history_records_snapshots_and_summarizes_a_trend(tmp_path):
    from core.evaluation import (
        append_history, format_trend, load_history, summarize_history,
    )

    path = str(tmp_path / "history.jsonl")
    first = {"live": True, "memory": {"recorded": 10, "episodes": 1,
                                      "selectivity": 0.5},
             "senses": {"visual_categories": 2, "sound_categories": 1},
             "words": {"units": 2, "associations": 3, "named_scenes": 1,
                       "settled_scenes": 0, "naming_stability": 0.0,
                       "imitation_success_rate": None, "self_heard": 0,
                       "social_confirmations": 0},
             "action": {"mean_forward_error": 0.10}}
    second = {"live": True, "memory": {"recorded": 20, "episodes": 3,
                                       "selectivity": 0.4},
              "senses": {"visual_categories": 3, "sound_categories": 2},
              "words": {"units": 4, "associations": 7, "named_scenes": 2,
                        "settled_scenes": 2, "naming_stability": 1.0,
                        "imitation_success_rate": 0.5, "self_heard": 3,
                        "social_confirmations": 2},
              "action": {"mean_forward_error": 0.04}}

    append_history(first, path, now=1000.0)
    append_history(second, path, now=2000.0)
    with open(path, encoding="utf-8") as handle:
        assert len(handle.readlines()) == 2

    rows = load_history(path)
    assert [row["at"] for row in rows] == [1000.0, 2000.0]
    trend = summarize_history(rows)
    by_name = {item["metric"]: item for item in trend}
    assert by_name["words.units"]["delta"] == 2.0
    assert by_name["words.settled_scenes"]["delta"] == 2.0
    assert by_name["action.mean_forward_error"]["delta"] == -0.06
    assert by_name["words.imitation_success_rate"]["points"] == 1
    text = format_trend(rows, path)
    assert "2 snapshots" in text
    assert "words.units" in text
    assert "delta +" in text


def test_history_ignores_bad_lines_and_reports_empty(tmp_path, capsys):
    from core.evaluation import load_history

    path = tmp_path / "history.jsonl"
    path.write_text(
        'not json\n{"at": 1, "metrics": {"words": {"units": 2}}}\n',
        encoding="utf-8")
    rows = load_history(str(path))
    assert len(rows) == 1 and rows[0]["at"] == 1
    assert evaluate.main(["--trend", str(tmp_path / "missing.jsonl")]) == 1
    assert "no evaluation history" in capsys.readouterr().out


def test_cli_record_appends_after_computing(tmp_path, capsys):
    _write(tmp_path, "memory/pipeline_state.json",
           {"total_recorded": 4, "total_dropped": 4})
    history = tmp_path / "hist.jsonl"
    assert evaluate.main(["--data", str(tmp_path), "--record",
                          str(history), "--json"]) == 0
    capsys.readouterr()
    assert evaluate.main(["--trend", str(history)]) == 0
    text = capsys.readouterr().out
    assert "1 snapshots" in text
    assert "memory.recorded" in text


def test_heldout_form_comprehension_drops_without_unit_associations():
    words = {
        "format": 3,
        "templates": [[0.0] * 19, [0.1] * 19],
        "spreads": [0.0, 0.0],
        "last_heard": {"0": 0.0, "1": 0.0},
        "pairs": [[0, "a", 2]],
        "scenes": {"a": 2, "b": 1},
        "units": {"0": 2, "1": 1},
        "phrases": [["a", [0], 2], ["b", [1], 2]],
        "phrase_votes": [], "order": [],
        "motor": [], "imitation": {}, "feedback": 0,
        "social_confirmed": 0, "seen": 2,
    }
    metrics = summarize({"sensory": {"words": words}})
    assert metrics["words"]["known_form_accuracy"] == 1.0
    assert metrics["words"]["heldout_form_accuracy"] == 0.5


def test_history_is_bounded_and_keeps_the_newest_rows(tmp_path):
    from core import parameters as P
    from core.evaluation import append_history, load_history

    path = str(tmp_path / "history.jsonl")
    before = P.EVALUATION_HISTORY_LIMIT
    P.EVALUATION_HISTORY_LIMIT = 3
    try:
        for step in range(7):
            append_history({"memory": {"recorded": step}}, path,
                           now=1000.0 + step)
        rows = load_history(path)
        assert len(rows) == 3
        assert [row["metrics"]["memory"]["recorded"] for row in rows] == [
            4, 5, 6]
    finally:
        P.EVALUATION_HISTORY_LIMIT = before


def test_trend_report_draws_a_sparkline(tmp_path):
    from core.evaluation import append_history, format_trend, load_history

    path = str(tmp_path / "history.jsonl")
    for step, value in enumerate((1, 2, 4, 3, 8)):
        append_history({"memory": {"recorded": value}}, path,
                       now=1000.0 + step)
    text = format_trend(load_history(path), path)
    assert any(char in text for char in "▁▂▃▄▅▆▇█")


def test_evaluation_reports_multi_unit_forms_and_construction_frames():
    from core.evaluation import summarize

    words_state = {
        "format": 3,
        "templates": [[0.0] * 10, [0.5] * 10],
        "spreads": [0.0, 0.0],
        "pairs": [[0, "a", 4], [1, "b", 4], [0, "c", 4]],
        "scenes": {"a": 5, "b": 5, "c": 5},
        "units": {"0": 5, "1": 5},
        "phrases": [["a", [0], 3], ["b", [1], 3], ["c", [0, 1], 3]],
        "order": [["a", "b", 2], ["a", "c", 2], ["b", "c", 2]],
        "phrase_votes": [],
    }
    metrics = summarize({"sensory": {"words": words_state}})
    words = metrics["words"]
    assert words["multi_unit_forms"] == 1
    assert words["three_plus_forms"] == 0
    assert words["construction_frames"] >= 1
