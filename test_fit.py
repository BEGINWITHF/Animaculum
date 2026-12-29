"""
Tests for the calibration tool (fit_params.py, OPEN-23 follow-up).

The point of these tests is not that a number comes out.  It is that the tool
knows when a number is *not* identifiable, which is the honest half of
fitting: a gate fitted to data the gate itself produced is a mirror.

Run:
    python -m pytest test_fit.py -v
"""

import json
import os
import random
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import fit_params
from core import parameters as P


def write_log(path, rows):
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


def synthetic(n=400, low=0.2, high=0.75, gap=10.0, work=2.0, seed=3):
    rng = random.Random(seed)
    rows = []
    t = 0.0
    for _ in range(n):
        t += gap
        rows.append({"t": t, "k": "seeing", "s": rng.uniform(low, high),
                     "g": 0.25, "f": 0.0, "b": 0.1, "a": 0.0, "e": 0.05,
                     "w": work, "ok": True})
    return rows


def test_the_fit_reproduces_the_published_drop():
    """
    Given a salience spread and a frame rate, the returned gate must make
    acceptance fall by the amount Haubert et al. measured (19% in 30 min).
    """
    saliences = [r["s"] for r in synthetic()]

    got = fit_params.implied_gate(saliences, 10.0, 2.0)

    assert got is not None
    k, fresh, tired, achieved = got
    assert 0.0 < k <= 1.0
    assert tired > fresh
    assert achieved == pytest.approx(1.0 - fit_params.HUMAN_DROP_30MIN,
                                     abs=0.01)


def test_a_flat_salience_spread_is_not_identifiable():
    """Everything far above the gate: no gate rise can produce a 19% drop."""
    saliences = [0.9] * 300

    assert fit_params.implied_gate(saliences, 10.0, 2.0) is None


def test_no_work_means_no_fatigue_and_no_fit():
    got = fit_params.implied_gate([0.3, 0.4, 0.5], 10.0, 0.0)
    assert got is None or got[1] == pytest.approx(got[2])


def test_observed_rate_reads_the_log():
    rows = synthetic(n=20, gap=7.0, work=3.0)
    gap, work = fit_params.observed_rate(rows)
    assert gap == pytest.approx(7.0)
    assert work == pytest.approx(3.0)


def test_a_missing_log_says_so(tmp_path, capsys):
    code = fit_params.main([str(tmp_path / "nope.jsonl")])
    assert code == 2
    assert "no log" in capsys.readouterr().out


def test_a_tiny_log_warns_before_it_reports(tmp_path, capsys):
    path = tmp_path / "small.jsonl"
    write_log(path, synthetic(n=12))

    code = fit_params.main([str(path)])

    out = capsys.readouterr().out
    assert code == 0
    assert "below the" in out
    assert "FATIGUE_GATE" in out


def test_the_bootstrap_band_contains_the_estimate():
    saliences = [r["s"] for r in synthetic(n=300)]
    got = fit_params.implied_gate(saliences, 10.0, 2.0)
    assert got is not None

    band = fit_params.bootstrap(saliences, 10.0, 2.0, rounds=40)

    assert band is not None
    low, high = band
    assert low <= got[0] + 0.25 and got[0] - 0.25 <= high


def test_the_log_written_by_the_pipeline_is_readable(tmp_path):
    """The tool and the writer must agree on the format."""
    from core.body import Body
    from core.memory_pipeline import MemoryPipeline

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"))
    pipeline.body = Body(now=1000.0)
    pipeline.record("seeing", {"what": [[0.1, 0.2]]}, salience=0.9,
                    now=1000.0)

    path = os.path.join(str(tmp_path / "mem"), "decisions.jsonl")
    assert os.path.exists(path)

    rows = fit_params.load(path)
    assert len(rows) == 1
    assert rows[0]["ok"] is True
    assert 0.0 <= rows[0]["s"] <= 1.0
    assert "what" not in json.dumps(rows[0])      # no content in the log
