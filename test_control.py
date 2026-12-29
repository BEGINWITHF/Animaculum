"""
Tests for the operator panel (core/control.py).

What is being protected here, in the order it matters:

    CAP-6  the device channel stays one way; nothing on this panel can reach
           a device or pretend to be one
    CAP-7  the panel reads the bot's body, never what it saw
    OPEN-7 the token is a bearer token, and it is a *second* token - the
           uplink one on the phone must not open this door
    2026-10-29  the author asked for a way to send commands from the
           development machine, because stopping a console process from
           across the network is otherwise impossible without SSH

Run:
    python -m pytest test_control.py -v
"""

import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.control import (     # noqa: E402
    STOP_PATH,
    STATUS_PATH,
    VOICE_PATH,
    WAKE_PATH,
    ControlServer,
)
from core.memory_pipeline import MemoryPipeline     # noqa: E402
from core import parameters as P                    # noqa: E402

TOKEN = "a-control-token-nobody-could-guess"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def request(url, method="GET", token=None):
    headers = {}
    if token is not None:
        headers["Authorization"] = "Bearer %s" % token
    req = urllib.request.Request(url, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=5) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


@pytest.fixture
def panel():
    """A panel wired to three counters instead of a brain."""
    calls = {"status": 0, "wake": 0, "stop": 0}

    def status():
        calls["status"] += 1
        return {"state": "asleep", "pressure": 0.31, "thresholds": [0.55, 0.05]}

    def wake():
        calls["wake"] += 1
        return {"ok": True, "woke": True, "state": "awake"}

    def stop():
        calls["stop"] += 1
        return {"ok": True, "stopping": True}

    server = ControlServer(status, wake, stop,
                           bind="127.0.0.1", port=0, token=TOKEN)
    host, port = server.start()
    base = "http://127.0.0.1:%d" % port
    try:
        yield base, calls
    finally:
        server.stop()


# ---------------------------------------------------------------------------
# The door
# ---------------------------------------------------------------------------

def test_the_page_needs_no_token(panel):
    """The shell is public; every fact on it is behind the token."""
    base, _ = panel
    code, body = request(base + "/")
    assert code == 200
    assert b"operator panel" in body.lower()


def test_the_team_mark_is_served(panel):
    """Team Daydream's icon; the project logo itself is not designed yet."""
    base, _ = panel
    code, body = request(base + "/assets/team-daydream.png")
    assert code == 200
    assert body[:8] == b"\x89PNG\r\n\x1a\n"


def test_status_without_a_token_is_refused(panel):
    base, _ = panel
    code, _ = request(base + STATUS_PATH)
    assert code == 401


def test_a_wrong_token_is_refused(panel):
    base, calls = panel
    code, _ = request(base + STATUS_PATH, token="not-the-token")
    assert code == 401
    assert calls["status"] == 0


def test_every_element_id_on_the_page_is_unique(panel):
    """
    A repeated id is a silent bug: getElementById returns the first one, so the
    second read-out is written into the first one's row.  That happened to the
    panel's two "load" rows on 2026-10-31 - the memory load was overwritten by
    the sensory load every refresh - and nothing failed.
    """
    base, _ = panel
    _, body = request(base + "/")
    page = body.decode("utf-8")
    ids = re.findall(r'\bid="([^"]+)"', page)
    duplicates = sorted({name for name in ids if ids.count(name) > 1})
    assert duplicates == []


def test_the_panel_reads_both_surprise_channels(panel):
    """OPEN-51: sensory and action learning progress stay visibly separate."""
    base, _ = panel
    _, body = request(base + "/")
    page = body.decode("utf-8")
    assert 'id="sensorySurpriseV"' in page
    assert 'id="actionSurpriseV"' in page
    assert 'data-i18n="body.sensorySurprise"' in page
    assert 'data-i18n="body.actionSurprise"' in page
    assert "sensory_surprise" in page
    assert "action_surprise" in page


def test_the_page_reloads_itself_when_the_host_restarts(panel):
    """
    An open panel keeps the HTML it loaded, so after a deploy it showed the
    old project name and the old controls until somebody reloaded by hand
    (found 2026-10-31).  It watches boot_id, with uptime as the fallback for
    a host from before boot_id existed.
    """
    base, _ = panel
    _, body = request(base + "/")
    page = body.decode("utf-8")
    assert "bootId" in page
    assert "upAt" in page
    assert "location.reload()" in page


def test_audio_over_the_cap_is_refused_not_truncated(panel):
    """
    The panel used to read the first block of a larger body and answer
    {"ok": true} - audio the host never heard, reported as heard.
    """
    from core.control import AUDIO_MAX_BYTES
    base, _ = panel
    blob = b"\x00" * (AUDIO_MAX_BYTES + 2)
    req = urllib.request.Request(
        base + "/api/audio", data=blob, method="POST",
        headers={"Authorization": "Bearer " + TOKEN,
                 "Content-Type": "audio/pcm"})
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(req, timeout=5)
    assert caught.value.code == 413
    payload = json.loads(caught.value.read().decode("utf-8"))
    assert payload["max_bytes"] == AUDIO_MAX_BYTES


def test_an_oversized_body_is_refused_on_every_post_route(panel):
    """
    2026-11-01: only the audio routes checked the cap.  A huge /api/params
    body left its tail in the socket, where the next keep-alive request
    could read it as its own.
    """
    from core.control import AUDIO_MAX_BYTES
    base, _ = panel
    blob = b"{}" + b" " * AUDIO_MAX_BYTES
    req = urllib.request.Request(
        base + "/api/params", data=blob, method="POST",
        headers={"Authorization": "Bearer " + TOKEN,
                 "Content-Type": "application/json"})
    with pytest.raises(urllib.error.HTTPError) as caught:
        urllib.request.urlopen(req, timeout=5)
    assert caught.value.code == 413
    payload = json.loads(caught.value.read().decode("utf-8"))
    assert payload["max_bytes"] == AUDIO_MAX_BYTES


def test_one_second_of_a_48k_microphone_fits_under_the_cap():
    """
    2026-11-01: the cap was 64 KiB, but one second of s16 mono at 48 kHz is
    96,000 bytes.  Every full flush was refused with 413, so the panel's
    microphone could never be heard - and the refusal was displayed as
    "nothing worth keeping".
    """
    from core.control import AUDIO_MAX_BYTES
    assert AUDIO_MAX_BYTES >= 48_000 * 2
    assert AUDIO_MAX_BYTES < 48_000 * 2 * 2      # two seconds are still refused


def test_the_page_has_the_learning_readouts(panel):
    """The vocabulary and the key are in the status payload; show them."""
    base, _ = panel
    _, body = request(base + "/")
    page = body.decode("utf-8")
    for element in ("wordUnits", "wordPairs", "auditions", "feedback",
                    "wordForms", "keyV", "streams",
                    "senseLoad", "predConf", "predNovelty"):
        assert 'id="%s"' % element in page


def test_a_pasted_token_is_stripped_to_header_safe_characters(panel):
    """
    HTTP headers are ISO-8859-1.  A full-width character or a zero-width
    space picked up while pasting makes fetch throw before the request
    leaves the page, which looks like a dead host (2026-11-01).  The panel
    must clean the token and say so.
    """
    base, _ = panel
    _, body = request(base + "/")
    page = body.decode("utf-8")
    assert "function cleanToken" in page
    assert "ch.charCodeAt(0) >= 33 && ch.charCodeAt(0) <= 126" in page
    assert "token.cleaned" in page


def test_every_state_icon_the_script_reads_is_on_the_page(panel):
    """
    The icons are driven by ids, so a missing one is silent: the read-out
    simply stops moving.  Each id below is written by fill(), toggleMic()
    or stopMic().
    """
    base, _ = panel
    _, body = request(base + "/")
    page = body.decode("utf-8")
    for element in ("stateText", "voiceIcon", "micIcon",
                    "deviceIcon", "deviceNote"):
        assert 'id="%s"' % element in page
    assert 'class="ic-awake"' in page
    assert 'class="ic-asleep"' in page


def test_every_live_parameter_has_a_slider(panel):
    """A parameter that only exists in JSON is a parameter nobody turns."""
    base, _ = panel
    _, body = request(base + "/")
    page = body.decode("utf-8")
    for name in ("capture_interval_ms", "audio_idle_ms", "frame_height",
                 "min_salience", "replay_salience", "startle_salience",
                 "recent_capacity", "fatigue_gate", "boredom_gate",
                 "voice_fatigue", "voice_boredom"):
        assert 'data-name="%s"' % name in page


def test_every_knob_has_an_info_button_with_a_tip_in_both_languages(panel):
    """
    2026-11-01, the author: an info button beside every parameter, showing
    the detail on hover.  A missing tip key silently shows the raw key, so
    both languages are checked here.
    """
    import re

    base, _ = panel
    _, body = request(base + "/")
    page = body.decode("utf-8")

    names = re.findall(r'class="knob" data-name="([a-z_]+)"', page)
    assert len(names) == 11
    for name in names:
        assert 'data-i18n-tip="tip.%s"' % name in page, name
        assert page.count('"tip.%s":' % name) == 2, name
    assert page.count('class="info" type="button"') == len(names)
    assert 'id="tipbox"' in page
    for fn in ("function showTip", "function hideTip", "function tipElement"):
        assert fn in page


def test_every_section_has_an_info_button_in_both_languages(panel):
    """
    2026-11-01, the author: every section, not only every parameter.  Same
    rule - a missing key would show the raw key to the operator.
    """
    import re

    base, _ = panel
    _, body = request(base + "/")
    page = body.decode("utf-8")

    keys = re.findall(r'data-i18n-tip="tip\.card\.([a-z]+)"', page)
    assert len(keys) == 16
    assert len(set(keys)) == 16
    for key in keys:
        assert page.count('"tip.card.%s":' % key) == 2, key
    assert page.count('class="info cardinfo"') == 16


def test_the_panel_has_trend_charts_and_diagnostics(panel):
    """Every numeric read-out that is not a bar still has a visible place."""
    base, _ = panel
    _, body = request(base + "/")
    page = body.decode("utf-8")
    assert "if (Array.isArray(notes))" in page      # phrase notes -> last syllable
    for element in ("bodyChart", "affectChart", "predChart", "predErrChart",
                    "memChart", "hostChart",
                    "focusPair", "senseGain", "predErrors", "clockAdjust",
                    "deviceStale", "sightStats", "hearStats", "buildInfo",
                    "wakeCounts", "senseFlags", "keyConf", "wmTable",
                    "wmNote", "voiceBtn", "voiceNote", "worldCard",
                    "worldView", "worldNote"):
        assert 'id="%s"' % element in page


def test_the_panel_can_see_the_world_with_its_token():
    """The operator may look at the world; the frame is not a memory."""
    jpeg = b"\xff\xd8\xff\xd9"
    server = ControlServer(lambda: {}, lambda: {}, lambda: {},
                           world=lambda: jpeg, bind="127.0.0.1", port=0,
                           token=TOKEN)
    host, port = server.start()
    base = "http://127.0.0.1:%d" % port
    try:
        code, body = request(base + "/api/world.jpg", token=TOKEN)
        assert code == 200
        assert body == jpeg

        code, _ = request(base + "/api/world.jpg")
        assert code == 401
    finally:
        server.stop()

    idle = ControlServer(lambda: {}, lambda: {}, lambda: {},
                         bind="127.0.0.1", port=0, token=TOKEN)
    host, port = idle.start()
    try:
        code, _ = request("http://127.0.0.1:%d/api/world.jpg" % port,
                          token=TOKEN)
        assert code == 404
    finally:
        idle.stop()


def test_the_panel_can_open_a_syllable_with_a_stop(panel):
    """
    2026-11-02: a canonical syllable is CV.  The panel prepends a closure and
    a release burst centred on the learned vowel's F2 (Stevens & Blumstein
    1978); the phone keeps ignoring the new fields until it is rebuilt.
    """
    base, _ = panel
    _, body = request(base + "/")
    page = body.decode("utf-8")
    assert ("function makeVowelPcm(f1, f2, ms, burstHz, "
            "fromF1, fromF2, transitionMs)") in page
    assert ("function glideResonate(input, rate, startHz, endHz, "
            "bandwidth, transition)") in page
    assert 'command.onset === "stop"' in page
    assert "0.030" in page and "0.010" in page
    assert "Number(command.from_f1)" in page
    assert "Number(command.from_f2)" in page
    assert "Number(command.transition_ms)" in page


def test_the_panel_hears_its_own_voice_only_through_the_microphone(panel):
    """
    2026-11-02, the author: nothing may feed the bot except the camera and
    the microphone.  The old direct self-hear route (`/api/audio/self`) sent
    the played PCM straight back into the host; that is a private channel,
    not a sense organ, and it is gone.  The mouth is now heard only because
    the panel's open microphone picks up the speaker and room.
    """
    base, _ = panel
    _, body = request(base + "/")
    page = body.decode("utf-8")
    assert 'id="directSelf"' not in page
    assert "voiceLoop.direct" not in page
    assert "voiceLoop.muteUntil" not in page
    assert "/api/audio/self" not in page
    assert "voice.loop.selfDirect" not in page
    assert ("function makeVowelPcm(f1, f2, ms, burstHz, "
            "fromF1, fromF2, transitionMs)") in page
    assert "async function playPhrase" in page

    # The route itself is gone: even a valid token gets "not found", so no
    # client can bypass the microphone and room.
    code, answer = request(base + "/api/audio/self", method="POST",
                           token=TOKEN)
    assert code == 404
    assert json.loads(answer.decode("utf-8"))["error"] == "not found"


def test_the_panel_can_take_a_voice_command():
    """The panel can be the mouth when no phone is connected (2026-11-01)."""
    calls = []

    def take():
        calls.append(1)
        return [{"cmd": "say", "f1": 500, "f2": 1500, "ms": 250}]

    server = ControlServer(lambda: {}, lambda: {}, lambda: {},
                           take=take, bind="127.0.0.1", port=0, token=TOKEN)
    host, port = server.start()
    base = "http://127.0.0.1:%d" % port
    try:
        code, body = request(base + VOICE_PATH, token=TOKEN)
        assert code == 200
        payload = json.loads(body.decode("utf-8"))
        assert payload["commands"][0]["cmd"] == "say"
        assert calls == [1]

        code, _ = request(base + VOICE_PATH)
        assert code == 401
    finally:
        server.stop()


def test_an_empty_token_would_open_the_panel():
    with pytest.raises(ValueError):
        ControlServer(lambda: {}, lambda: {}, lambda: {}, token="")


def test_the_uplink_token_is_not_the_control_token(panel):
    """Two secrets, on purpose: a phone must not be a kill switch."""
    base, _ = panel
    code, _ = request(base + STOP_PATH, method="POST", token="uplink-token")
    assert code == 401


# ---------------------------------------------------------------------------
# The three verbs
# ---------------------------------------------------------------------------

def test_status_is_the_hosts_reading(panel):
    base, calls = panel
    code, body = request(base + STATUS_PATH, token=TOKEN)
    assert code == 200
    payload = json.loads(body)
    assert payload["state"] == "asleep"
    assert payload["thresholds"] == [0.55, 0.05]
    assert calls["status"] == 1


def test_wake_asks_the_host_once(panel):
    base, calls = panel
    code, body = request(base + WAKE_PATH, method="POST", token=TOKEN)
    assert code == 200
    assert json.loads(body)["state"] == "awake"
    assert calls["wake"] == 1


def test_stop_answers_before_it_stops(panel):
    """
    The operator must see `{"stopping": true}`, not a dead connection.

    A shutdown that happens while the response is half-written looks like a
    network fault from the other side, and the natural next move is to press
    the button again - on a process that has already saved and gone.
    """
    base, calls = panel
    code, body = request(base + STOP_PATH, method="POST", token=TOKEN)
    assert code == 200
    assert json.loads(body)["stopping"] is True

    deadline = time.time() + 3
    while calls["stop"] == 0 and time.time() < deadline:
        time.sleep(0.02)
    assert calls["stop"] == 1


def test_restart_answers_before_it_leaves():
    """The supervisor brings it back; the process only has to leave cleanly."""
    called = {"restart": 0}

    def restart():
        called["restart"] += 1
        return {"ok": True, "restarting": True}

    from core.control import RESTART_PATH, ControlServer
    server = ControlServer(lambda: {}, lambda: {}, lambda: {},
                           restart=restart, bind="127.0.0.1", port=0,
                           token=TOKEN)
    host, port = server.start()
    try:
        code, body = request("http://127.0.0.1:%d%s" % (port, RESTART_PATH),
                             method="POST", token=TOKEN)
        assert code == 200
        assert json.loads(body)["restarting"] is True

        deadline = time.time() + 3
        while called["restart"] == 0 and time.time() < deadline:
            time.sleep(0.02)
        assert called["restart"] == 1
    finally:
        server.stop()


def test_audio_needs_the_token_and_reaches_the_ear():
    """The panel's microphone goes through ingest, not around it."""
    heard = {}

    def audio(body, rate):
        heard["bytes"] = len(body)
        heard["rate"] = rate
        return {"ok": True, "recorded": True, "silence": False,
                "samples": len(body) // 2}

    from core.control import AUDIO_PATH, ControlServer
    server = ControlServer(lambda: {}, lambda: {}, lambda: {},
                           audio=audio, bind="127.0.0.1", port=0,
                           token=TOKEN)
    host, port = server.start()
    url = "http://127.0.0.1:%d%s" % (port, AUDIO_PATH)
    try:
        pcm = b"\x00\x01" * 800          # 1600 bytes of s16le
        request = urllib.request.Request(url, data=pcm, method="POST")
        request.add_header("Authorization", "Bearer " + TOKEN)
        request.add_header("Content-Type", "audio/pcm")
        request.add_header("X-Sample-Rate", "16000")
        with urllib.request.urlopen(request, timeout=5) as response:
            answer = json.loads(response.read())
        assert answer["recorded"] is True
        assert heard == {"bytes": 1600, "rate": 16000}

        # no token
        request = urllib.request.Request(url, data=pcm, method="POST")
        try:
            urllib.request.urlopen(request, timeout=5)
            assert False, "should have been refused"
        except urllib.error.HTTPError as exc:
            assert exc.code == 401

        # odd byte count is not s16le
        request = urllib.request.Request(url, data=b"\x00\x01\x02",
                                         method="POST")
        request.add_header("Authorization", "Bearer " + TOKEN)
        try:
            urllib.request.urlopen(request, timeout=5)
            assert False, "should have been refused"
        except urllib.error.HTTPError as exc:
            assert exc.code == 400
    finally:
        server.stop()


def test_an_unknown_path_is_not_a_gateway(panel):
    base, _ = panel
    code, _ = request(base + "/api/reboot", method="POST", token=TOKEN)
    assert code == 404


# ---------------------------------------------------------------------------
# The wake it triggers
# ---------------------------------------------------------------------------

def test_a_person_waking_it_is_counted_apart_from_a_startle(tmp_path):
    """
    OPEN-18b counts what the world did.  A person pressing a button is a
    different event and gets its own counter, so a later reading of the
    ledger can tell them apart instead of averaging them into one number.
    """
    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    pipeline.asleep = True
    before = pipeline.startle_count

    assert pipeline.manual_wake() is True
    assert pipeline.asleep is False
    assert pipeline.operator_wakes == 1
    assert pipeline.startle_count == before


def test_waking_an_awake_bot_is_not_an_event(tmp_path):
    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    assert pipeline.asleep is False
    assert pipeline.manual_wake() is False
    assert pipeline.operator_wakes == 0


def test_asking_again_buys_another_alert_window(tmp_path):
    """
    A second tap is not a second wake, but it does keep the bot up.  Without
    this an operator cannot hold a session open longer than ten minutes, and
    every observation after that is dropped as sleep (2026-10-30).
    """
    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    at = 5000.0
    pipeline.aroused_until = 0.0

    assert pipeline.manual_wake(now=at) is False
    first = pipeline.aroused_until
    assert first == at + P.AROUSAL_S

    assert pipeline.manual_wake(now=at + 300) is False
    assert pipeline.aroused_until == at + 300 + P.AROUSAL_S
    assert pipeline.operator_wakes == 0


def test_the_operator_count_survives_a_restart(tmp_path):
    data = str(tmp_path / "mem")
    pipeline = MemoryPipeline(data_dir=data, policy={"min_salience": 0.0})
    pipeline.asleep = True
    pipeline.manual_wake()
    pipeline.sleep(reason="test")

    reloaded = MemoryPipeline(data_dir=data, policy={"min_salience": 0.0})
    assert reloaded.operator_wakes == 1


def test_the_world_card_shows_joint_attention_episodes(panel):
    base, _ = panel
    _, body = request(base + "/")
    page = body.decode("utf-8")
    assert "joint_attention_episodes" in page
    assert "world.joints" in page
    assert "共同注意" in page


def test_the_panel_knows_three_word_calls(panel):
    base, _ = panel
    _, body = request(base + "/")
    page = body.decode("utf-8")
    assert "call.triple" in page and "why.triple" in page
    assert "三词" in page


def test_the_panel_has_an_evaluation_history_card(panel):
    base, _ = panel
    _, body = request(base + "/")
    page = body.decode("utf-8")
    for needle in ("historyCard", "histTable", "textSpark",
                   "hist.note", "tip.card.hist"):
        assert needle in page


def test_the_world_card_shows_strict_action_successes(panel):
    base, _ = panel
    _, body = request(base + "/")
    page = body.decode("utf-8")
    assert "reach_successes" in page and "reach_attempts" in page
    assert "move_successes" in page and "move_attempts" in page
    assert "turn_successes" in page and "turn_attempts" in page


def test_voice_lab_routes_need_token_and_use_the_callback():
    seen = []

    def lab(action, payload):
        seen.append((action, payload))
        if action == "state":
            return {"ok": True, "schema": {"presets": {}}, "current": {}}
        return {"ok": True, "action": action, "echo": payload.get("x")}

    server = ControlServer(lambda: {}, lambda: {}, lambda: {},
                           voice_lab=lab, bind="127.0.0.1", port=0,
                           token=TOKEN)
    host, port = server.start()
    base = "http://127.0.0.1:%d" % port
    try:
        code, _ = request(base + "/api/voice-lab")
        assert code == 401
        code, body = request(base + "/api/voice-lab", token=TOKEN)
        assert code == 200
        assert json.loads(body)["schema"] == {"presets": {}}

        req = urllib.request.Request(
            base + "/api/voice-lab",
            data=json.dumps({"action": "analyze", "x": 7}).encode("utf-8"),
            method="POST",
            headers={"Authorization": "Bearer " + TOKEN,
                     "Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as response:
            answer = json.loads(response.read().decode("utf-8"))
        assert answer["action"] == "analyze" and answer["echo"] == 7
        assert seen[-1][0] == "analyze"
    finally:
        server.stop()
