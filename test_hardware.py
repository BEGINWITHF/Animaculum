"""
Tests for the hardware card (2026-10-30).

What matters here is not the numbers - they are whatever the machine is
doing - but the two properties the panel depends on:

    a machine without psutil says "not available" instead of lying
    the process figure is ours, and it is smaller than the host's total

Run:
    python -m pytest test_hardware.py -v
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

from core import hardware
from core.memory_pipeline import MemoryPipeline


needs_psutil = pytest.mark.skipif(hardware.psutil is None,
                                  reason="psutil is not installed")


def test_without_psutil_it_says_so(monkeypatch):
    monkeypatch.setattr(hardware, "psutil", None)
    assert hardware.snapshot() == {"available": False}


@needs_psutil
def test_a_reading_has_the_fields_the_panel_draws():
    got = hardware.snapshot()

    assert got["available"] is True
    assert isinstance(got["cpu_percent"], float)
    assert 0.0 <= got["cpu_percent"] <= 100.0
    assert got["memory"]["total_gb"] > 0
    assert got["memory"]["used_gb"] <= got["memory"]["total_gb"]
    assert got["disk"]["free_gb"] <= got["disk"]["total_gb"]
    assert got["process"]["pid"] == os.getpid()
    assert got["process"]["rss_mb"] > 0


@needs_psutil
def test_our_share_is_not_the_whole_machine():
    got = hardware.snapshot()
    assert got["process"]["rss_mb"] < got["memory"]["total_gb"] * 1024


@needs_psutil
def test_a_dead_pid_does_not_break_the_card():
    got = hardware.snapshot(pid=2 ** 22)          # almost certainly unused
    assert got["available"] is True
    assert got["process"] is None or got["process"]["pid"] == 2 ** 22


@needs_psutil
def test_the_process_object_is_reused_so_cpu_is_not_always_zero():
    """
    A new psutil.Process() reports 0.0 on its first call, so making one per
    poll made the process CPU permanently zero.  Found on the live panel.
    """
    first = hardware._process_for(os.getpid())
    second = hardware._process_for(os.getpid())
    assert first is second


@needs_psutil
def test_the_status_payload_carries_it(tmp_path):
    from main import Operator

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"))
    op = Operator(None, pipeline, None)
    answer = op.status()

    assert "hardware" in answer
    assert answer["hardware"]["available"] is True
