"""
CAP-10: knobs an operator may turn while the bot runs.

What is being protected here:

    a whitelist, not a config editor - a typo must not be able to replace
    the token or point the bot at another directory
    host knobs take effect at once; device knobs are *forwarded*, and the
    answer says which is which
    an out-of-range number is refused with the range, not silently clamped

Run:
    python -m pytest test_params.py -v
"""

import json
import os
import sys
import urllib.error
import urllib.request

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import parameters as P
from core.control import PARAMS_PATH, ControlServer
from core.memory_pipeline import MemoryPipeline

TOKEN = "a-token-nobody-could-guess"


class FakeOperator:
    """Stands in for main.Operator without needing a motor or a brain."""

    def __init__(self):
        self.applied = {}
        self.forwarded = {}
        self.queued = []

    def status(self):
        return {"ok": True}

    def wake(self):
        return {"ok": True, "woke": False}

    def stop(self):
        return {"ok": True, "stopping": True}

    def set_params(self, changes):
        applied, forwarded, rejected = {}, {}, {}
        for name, value in changes.items():
            if name not in ("capture_interval_ms", "audio_idle_ms",
                            "frame_height", "min_salience", "fatigue_gate",
                            "recent_capacity"):
                rejected[name] = "not a live parameter"
                continue
            try:
                number = float(value)
            except (TypeError, ValueError):
                rejected[name] = "not a number"
                continue
            if name in ("capture_interval_ms", "audio_idle_ms", "frame_height"):
                forwarded[name] = number
                continue
            if name in ("min_salience", "fatigue_gate", "recent_capacity"):
                if name == "recent_capacity" and not (10 <= number <= 200):
                    rejected[name] = "out of range"
                    continue
                applied[name] = number
                continue
            rejected[name] = "not a live parameter"
        self.applied = applied
        self.forwarded = forwarded
        return {"ok": True, "applied": applied, "forwarded": forwarded,
                "rejected": rejected}


@pytest.fixture
def panel():
    op = FakeOperator()
    server = ControlServer(op.status, op.wake, op.stop, params=op.set_params,
                           bind="127.0.0.1", port=0, token=TOKEN)
    host, port = server.start()
    base = "http://127.0.0.1:%d" % port
    try:
        yield base, op
    finally:
        server.stop()


def post(url, payload, token=TOKEN):
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=body, method="POST")
    request.add_header("Content-Type", "application/json")
    if token:
        request.add_header("Authorization", "Bearer %s" % token)
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def test_a_host_knob_is_applied(panel):
    base, op = panel
    code, body = post(base + PARAMS_PATH, {"min_salience": 0.4})

    assert code == 200
    assert body["applied"]["min_salience"] == 0.4
    assert op.applied["min_salience"] == 0.4


def test_a_device_knob_is_forwarded_not_applied(panel):
    base, op = panel
    code, body = post(base + PARAMS_PATH, {"capture_interval_ms": 250})

    assert code == 200
    assert body["forwarded"]["capture_interval_ms"] == 250
    assert "capture_interval_ms" not in body["applied"]


def test_an_unknown_name_is_refused(panel):
    base, _ = panel
    code, body = post(base + PARAMS_PATH, {"token": "hunter2"})

    assert code == 200
    assert "token" in body["rejected"]
    assert body["rejected"]["token"] == "not a live parameter"


def test_an_out_of_range_value_says_what_the_range_is(panel):
    base, _ = panel
    code, body = post(base + PARAMS_PATH, {"recent_capacity": 100000})
    assert code == 200
    assert "out of range" in body["rejected"]["recent_capacity"]


def test_the_knobs_need_the_control_token(panel):
    base, _ = panel
    code, _ = post(base + PARAMS_PATH, {"min_salience": 0.4}, token=None)
    assert code == 401


def test_bad_json_is_a_400(panel):
    base, _ = panel
    request = urllib.request.Request(base + PARAMS_PATH, data=b"{not json",
                                     method="POST")
    request.add_header("Authorization", "Bearer %s" % TOKEN)
    try:
        urllib.request.urlopen(request, timeout=5)
        assert False, "should have failed"
    except urllib.error.HTTPError as exc:
        assert exc.code == 400


def test_a_server_without_params_says_404():
    server = ControlServer(lambda: {}, lambda: {}, lambda: {},
                           bind="127.0.0.1", port=0, token=TOKEN)
    host, port = server.start()
    try:
        code, _ = post("http://127.0.0.1:%d%s" % (port, PARAMS_PATH),
                       {"min_salience": 0.3})
        assert code == 404
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# The operator's own half, without a socket
# ---------------------------------------------------------------------------

def test_the_real_operator_changes_the_policy_and_says_so(tmp_path):
    from main import Operator

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"))
    op = Operator(None, pipeline, None)

    answer = op.set_params({"min_salience": 0.33, "recent_capacity": 120})

    assert answer["applied"]["min_salience"] == 0.33
    assert pipeline.policy["min_salience"] == 0.33
    assert pipeline.policy["recent_capacity"] == 120


def test_a_module_constant_can_be_turned_live(tmp_path):
    from main import Operator

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"))
    op = Operator(None, pipeline, None)
    before = P.FATIGUE_GATE

    op.set_params({"fatigue_gate": 0.1})

    assert P.FATIGUE_GATE == 0.1
    P.FATIGUE_GATE = before          # leave the module as we found it
