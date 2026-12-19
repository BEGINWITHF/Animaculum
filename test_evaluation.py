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
    assert metrics["action"]["mean_forward_error"] == 0.02
    assert metrics["action"]["forward"]["reach"] is None
    assert metrics["action"]["teacher"] == "scripted"
    text = format_live_report(metrics)
    assert "mean forward error 0.020" in text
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
