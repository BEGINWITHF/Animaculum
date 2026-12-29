"""Tests for the calibration inventory (calibrate.py + extended fit_params)."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import calibrate
import fit_params


def _write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def _clustered_rows(n=300):
    """The shape of the real world log: salience sits on the gate."""
    rows = []
    for index in range(n):
        rows.append({"t": index * 0.04, "k": "seeing",
                     "s": 0.25 if index % 3 else 0.08,
                     "g": 0.25, "f": 0.0, "b": 0.0, "a": 0.0,
                     "e": 0.0, "w": 1.5, "ok": bool(index % 3)})
    return rows


def test_a_clustered_log_is_not_adopted_as_a_fit(tmp_path, capsys):
    path = tmp_path / "decisions.jsonl"
    _write(path, _clustered_rows())

    code = fit_params.main([str(path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "NOT adopted" in out
    assert "to adopt:" not in out
    assert "not_identifiable_mismatch" in out


def test_fit_json_is_machine_readable_and_reports_ranges(tmp_path, capsys):
    path = tmp_path / "decisions.jsonl"
    _write(path, _clustered_rows())

    assert fit_params.main([str(path), "--json"]) == 0
    report = json.loads(capsys.readouterr().out)

    assert report["status"] == "not_identifiable_mismatch"
    assert report["adopt"] is False
    assert report["summary"]["fatigue"]["max"] == 0.0
    assert report["summary"]["salience"]["median"] == 0.25
    assert report["summary"]["kinds"]["seeing"]["n"] == 300


def test_calibration_scan_lists_logs_and_does_not_change_values(tmp_path,
                                                                 capsys):
    log = tmp_path / "world" / "memory" / "decisions.jsonl"
    _write(log, _clustered_rows())
    before = fit_params.P.FATIGUE_GATE

    report = calibrate.build_report(str(tmp_path),
                                    core_root=str(tmp_path / "no-core"))
    text = calibrate.format_report(report)

    assert [row["path"] for row in report["logs"]] == [str(log)]
    assert report["adoptable"] == []
    assert report["current"]["FATIGUE_GATE"] == before
    assert "ADOPTABLE FITS" in text
    assert "none" in text
    assert "NOT IDENTIFIABLE" in text
    assert "BOREDOM_GATE" in text
    assert "FATIGUE_GATE (needs continuous-work" in text


def test_assumption_markers_are_counted_with_their_constants(tmp_path):
    core = tmp_path / "core"
    core.mkdir()
    (core / "example.py").write_text(
        "# # ASSUMPTION: a guess\n"
        "GUESS_ONE = 0.5\n"
        "\n"
        "GUESS_TWO = 2.0  # ASSUMPTION: inline guess\n", encoding="utf-8")
    sites = calibrate.assumption_sites(str(core))

    assert sites["lines"] == 2
    assert sites["files"] == {"example.py": 2}
    assert set(sites["constants"]) == {"GUESS_ONE", "GUESS_TWO"}


def test_the_cli_prints_json(tmp_path, capsys):
    log = tmp_path / "decisions.jsonl"
    _write(log, _clustered_rows())

    assert calibrate.main(["--log", str(log), "--core",
                           str(tmp_path / "none"), "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["logs"][0]["status"] == "not_identifiable_mismatch"
    assert "not_identifiable" in parsed


def test_discover_logs_includes_rotated_files(tmp_path):
    logs = tmp_path / "run" / "memory"
    logs.mkdir(parents=True)
    (logs / "decisions.jsonl").write_text("", encoding="utf-8")
    (logs / "decisions.jsonl.1").write_text("", encoding="utf-8")
    (logs / "other.jsonl").write_text("", encoding="utf-8")
    assert [os.path.basename(path)
            for path in calibrate.discover_logs(str(tmp_path))] == [
                "decisions.jsonl", "decisions.jsonl.1"]
