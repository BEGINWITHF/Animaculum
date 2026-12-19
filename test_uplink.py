"""
Tests for the capability part (STEP-2).

Design clauses:
    CAP-5  HTTP/REST over TCP out of the standard library
    CAP-6  v1 is one direction: device -> host, the reply is an ack
    CAP-7  the device ships raw bytes; perception and the gate stay on host
    CAP-8  the host address is configured by hand
    OPEN-7 a shared bearer token, industry standard (author, 2026-09-30)
    IO-5   a frame is sampled and dropped - never written down

Run:
    python -m pytest test_uplink.py -v
"""

import json
import os
import socket
import struct
import sys
import time
import urllib.error
import urllib.request

import pytest

# The transport half (CAP-5/CAP-6/CAP-8, OPEN-7) is standard library only and
# runs anywhere.  The perception half (CAP-7) needs the two libraries the bot
# itself needs, and skips rather than fails when they are missing.
try:
    import numpy as np
except ImportError:                     # pragma: no cover - bare interpreter
    np = None
try:
    import cv2
except ImportError:                     # pragma: no cover - bare interpreter
    cv2 = None

needs_numpy = pytest.mark.skipif(np is None, reason="numpy is not installed")
needs_cv2 = pytest.mark.skipif(cv2 is None, reason="opencv is not installed")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import uplink_config
from core.host_ingest import HostIngest
from core.memory_pipeline import MemoryPipeline
from core.seeing import SeeingSystem
from core.sensory import SensorySystem
from core.uplink import (
    HEALTH_PATH,
    OBSERVATION_PATH,
    ObservationServer,
    UplinkError,
)

TOKEN = "a-token-nobody-could-guess"
DEVICE = "desk-eye"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def get(url):
    request = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def post(url, body, headers=None):
    request = urllib.request.Request(
        url, data=body, headers=headers or {}, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, dict(response.headers), response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


def raw(headers, body=b"", port=0, host="127.0.0.1"):
    """
    Send a request written by hand, so a missing or absurd Content-Length
    can be tested - urllib always sets one correctly.
    """
    text = headers if headers.endswith("\r\n\r\n") else headers + "\r\n\r\n"
    with socket.create_connection((host, port), timeout=5) as sock:
        sock.sendall(text.encode("ascii") + body)
        chunks = []
        try:
            while True:
                data = sock.recv(4096)
                if not data:
                    break
                chunks.append(data)
        except OSError:
            pass
    return b"".join(chunks)


def status_of(response):
    return int(response.split(b" ", 2)[1])


def jpeg(green_box=True):
    """A real JPEG - imdecode on the host must have something to decode."""
    assert cv2 is not None and np is not None, "opencv and numpy are required"
    frame = np.zeros((96, 96, 3), dtype=np.uint8)
    if green_box:
        frame[20:70, 20:70] = (0, 255, 0)
    ok, buffer = cv2.imencode(".jpg", frame)
    assert ok
    return buffer.tobytes()


def pcm(volume, samples=4410):
    """Raw little endian s16le at a fixed amplitude - standard library only."""
    return struct.pack("<%dh" % samples,
                       *([int(32767 * volume)] * samples))


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def deliveries():
    return []


@pytest.fixture
def server(deliveries):
    def deliver(channel, body, meta):
        deliveries.append((channel, body, meta))
        return {"recorded": True}

    instance = ObservationServer(
        deliver, bind="127.0.0.1", port=0, token=TOKEN, max_body=65536)
    instance.start()
    yield instance
    instance.stop()


@pytest.fixture
def base(server):
    host, port = server.address
    return "http://127.0.0.1:%s" % port


@pytest.fixture
def host(tmp_path):
    """A whole host with a permissive gate, for the CAP-7 half."""
    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)
    ingest.spy = []
    real = pipeline.record

    def spy(kind, payload, salience=0.5, now=None, attention=1.0,
            duration_s=None):
        ingest.spy.append((kind, payload, salience))
        return real(kind, payload, salience=salience, now=now,
                    attention=attention)

    pipeline.record = spy
    return ingest


def observation_headers(content_type, token=TOKEN, **extra):
    headers = {
        "Content-Type": content_type,
        "Authorization": "Bearer %s" % token,
        "X-Device-Id": DEVICE,
    }
    headers.update(extra)
    return headers


# ---------------------------------------------------------------------------
# CAP-5 / CAP-6 / OPEN-7: the transport
# ---------------------------------------------------------------------------

def test_healthz_answers_without_a_token(base):
    status, _, body = get(base + HEALTH_PATH)
    assert status == 200
    assert json.loads(body) == {"ok": True}


def test_a_post_without_a_token_is_refused(base, deliveries):
    status, headers, body = post(
        base + OBSERVATION_PATH, b"\xff\xd8nobody",
        {"Content-Type": "image/jpeg"})

    assert status == 401
    # RFC 6750: tell the client which scheme it failed, nothing more.
    assert headers["WWW-Authenticate"].startswith("Bearer")
    assert json.loads(body)["ok"] is False
    assert deliveries == []


def test_a_wrong_token_is_refused(base, deliveries):
    status, _, _ = post(
        base + OBSERVATION_PATH, b"\xff\xd8nobody",
        observation_headers("image/jpeg", token="not-the-token"))

    assert status == 401
    assert deliveries == []


def test_a_frame_is_handed_to_deliver_verbatim(base, deliveries):
    # The transport never looks inside the body - that is CAP-7's job.
    frame = b"\xff\xd8\xff\xe0raw-jpeg-bytes"
    status, _, body = post(
        base + OBSERVATION_PATH, frame,
        observation_headers("image/jpeg", **{"X-Captured-At": "1759250000.5"}))

    assert status == 200
    assert json.loads(body) == {"ok": True}
    assert deliveries == [
        ("vision", frame,
         {"device": DEVICE, "captured_at": 1759250000.5,
          "sample_rate": None, "channels": None, "observation_id": ""}),
    ]


def test_the_reply_says_nothing_about_the_gate(base, deliveries):
    """CAP-7: the device must not learn what the host judged worth keeping."""
    _, _, body = post(
        base + OBSERVATION_PATH, b"\xff\xd8nobody",
        observation_headers("image/jpeg"))

    assert set(json.loads(body)) == {"ok"}


def test_audio_metadata_reaches_deliver(base, deliveries):
    body = pcm(0.5)
    status, _, _ = post(
        base + OBSERVATION_PATH, body,
        observation_headers(
            "audio/pcm", **{"X-Sample-Rate": "44100", "X-Channels": "1"}))

    assert status == 200
    channel, payload, meta = deliveries[0]
    assert channel == "sound"
    assert payload == body
    assert meta["sample_rate"] == 44100
    assert meta["channels"] == 1


def test_an_unsupported_media_type_is_refused(base, deliveries):
    status, _, body = post(
        base + OBSERVATION_PATH, b"whatever",
        observation_headers("application/json"))

    assert status == 415
    assert "image/jpeg" in json.loads(body)["supported"]
    assert deliveries == []


def test_a_missing_content_length_is_refused(base, server):
    """Without it the body has no defined end on a keep-alive connection."""
    _, port = server.address
    response = raw(
        "POST %s HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Authorization: Bearer %s\r\n"
        "Content-Type: image/jpeg" % (OBSERVATION_PATH, TOKEN), port=port)

    assert status_of(response) == 411


def test_an_oversized_body_is_refused_before_it_is_read(base, server):
    _, port = server.address
    response = raw(
        "POST %s HTTP/1.1\r\n"
        "Host: 127.0.0.1\r\n"
        "Authorization: Bearer %s\r\n"
        "Content-Type: image/jpeg\r\n"
        "Content-Length: 99999999" % (OBSERVATION_PATH, TOKEN), port=port)

    assert status_of(response) == 413


def test_an_unknown_path_is_404(base):
    status, _, _ = post(
        base + "/v1/commands", b"", observation_headers("image/jpeg"))
    assert status == 404


def test_an_unsupported_method_is_405_and_says_what_is_allowed(base):
    request = urllib.request.Request(
        base + OBSERVATION_PATH, data=b"", method="PUT")
    try:
        urllib.request.urlopen(request, timeout=5)
        pytest.fail("PUT must not be accepted")
    except urllib.error.HTTPError as exc:
        assert exc.code == 405
        assert exc.headers["Allow"] == "GET, POST"


def test_the_server_refuses_to_start_without_a_token(deliveries):
    with pytest.raises(ValueError):
        ObservationServer(lambda *a: None, bind="127.0.0.1", port=0, token="")


def test_a_deliver_rejection_is_reported_with_its_status(base, deliveries):
    def reject(channel, body, meta):
        raise UplinkError(422, "frame could not be analysed")

    instance = ObservationServer(reject, bind="127.0.0.1", port=0, token=TOKEN)
    instance.start()
    try:
        host, port = instance.address
        status, _, body = post(
            "http://127.0.0.1:%s%s" % (port, OBSERVATION_PATH),
            b"\xff\xd8nobody", observation_headers("image/jpeg"))
    finally:
        instance.stop()

    assert status == 422
    assert json.loads(body)["error"] == "frame could not be analysed"


def test_a_deliver_crash_becomes_500_and_the_server_survives(base):
    instance = ObservationServer(
        lambda *a: (_ for _ in ()).throw(RuntimeError("boom")),
        bind="127.0.0.1", port=0, token=TOKEN)
    instance.start()
    try:
        host, port = instance.address
        url = "http://127.0.0.1:%s%s" % (port, OBSERVATION_PATH)
        status, _, _ = post(url, b"x", observation_headers("image/jpeg"))
        # One bad frame must not take the host down with it.
        assert status == 500
        status, _, _ = post(
            url, b"x", observation_headers("audio/pcm"))
        assert status == 500
        assert get("http://127.0.0.1:%s%s" % (port, HEALTH_PATH))[0] == 200
    finally:
        instance.stop()


def test_rejected_requests_are_counted(base, server):
    post(base + OBSERVATION_PATH, b"x", {"Content-Type": "image/jpeg"})
    post(base + OBSERVATION_PATH, b"x", observation_headers("image/jpeg"))

    stats = server.stats
    assert stats["received"] == 1
    assert stats["rejected"] == 1
    assert set(stats["devices"]) == {"desk-eye"}


# ---------------------------------------------------------------------------
# CAP-7: the host is what perceives
# ---------------------------------------------------------------------------

@needs_cv2
def test_a_remote_frame_is_seen_through_the_local_eye(host):
    seen_before = len(host.senses.seeing.things_seen)

    result = host("vision", jpeg(), {"device": DEVICE})

    seen = host.senses.seeing.things_seen
    assert len(seen) == seen_before + 1
    # One consciousness (DATA-4): a remote eye is recorded as an eye, with
    # only its provenance telling it apart from the local camera.
    assert seen[-1]["type"] == "camera:%s" % DEVICE
    assert result["channel"] == "vision"
    assert isinstance(result["regions"], int)


@needs_cv2
def test_a_remote_frame_reaches_the_pipeline_with_a_salience(host):
    host("vision", jpeg(), {"device": DEVICE})

    assert [kind for kind, _, _ in host.spy] == ["seeing"]
    _, payload, salience = host.spy[0]
    assert set(payload) == {"what"}
    assert 0.0 <= salience <= 1.0


@needs_cv2
def test_a_corrupt_frame_is_rejected_and_never_memorised(host):
    seen_before = len(host.senses.seeing.things_seen)

    with pytest.raises(UplinkError) as excinfo:
        host("vision", b"certainly not a jpeg", {"device": DEVICE})

    assert excinfo.value.status == 400
    assert len(host.senses.seeing.things_seen) == seen_before
    assert host.spy == []


@needs_numpy
def test_room_tone_from_a_remote_mic_is_not_memorised(host):
    """The device transmits regardless (CAP-7); the filter lives here."""
    result = host("sound", pcm(0.0), {"device": DEVICE})

    assert result["silence"] is True
    assert host.spy == []


@needs_numpy
def test_the_body_answers_even_when_the_gate_refuses(tmp_path):
    """
    OPEN-24/25: the body answers to hearing, not to memory.  A sound the
    gate throws away is still felt - the gate decides what is remembered,
    not what is perceived.
    """
    from core.body import Body
    from core.host_ingest import HostIngest
    from core.memory_pipeline import MemoryPipeline
    from core.sensory import SensorySystem

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.99})
    pipeline.body = Body()
    ingest = HostIngest(SensorySystem(str(tmp_path / "senses")), pipeline)
    samples = 4410
    half = samples // 2
    values = []
    for index in range(samples):
        # Two halves with different spectral content: the change between
        # frames is what makes flux, and flux is what raises arousal.
        period = 5 if index < half else 1
        values.append(2000 if (index // period) % 2 else -2000)
    loud = struct.pack("<%dh" % samples, *values)

    result = ingest("sound", loud, {"device": DEVICE})

    assert result["recorded"] is False          # the gate said no
    assert pipeline.body.arousal() > 0.2         # the body heard it anyway


@needs_numpy
def test_room_tone_reaches_the_ear_and_is_only_the_gate_s_decision(host):
    """
    2026-10-31, the author: "杂音也应该是bot所获取的声音的一部分".  A quiet
    but non-silent buffer is heard - the old SILENCE_FLOOR used to refuse it
    before perception - and whether it is remembered is the gate's call.
    """
    samples = 4410
    quiet = struct.pack(
        "<%dh" % samples,
        *[int(32767 * 0.004 * ((i % 44) - 22) / 22.0) for i in range(samples)])

    result = host("sound", quiet, {"device": DEVICE})

    assert result["recorded"] is True          # permissive gate in this fixture
    assert host.spy and host.spy[0][1]["what"], "it must have been heard"
    assert host.spy[0][2] < 0.05               # and it is quiet, by salience


@needs_numpy
def test_the_sound_answer_says_why_the_gate_refused_it(tmp_path):
    """
    2026-11-01: the panel showed only "nothing worth keeping", which reads
    like a dead microphone.  The answer now carries the gate's own two
    numbers, nothing about the content.
    """
    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.90})
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)

    result = ingest("sound", pcm(0.01),
                    {"device": DEVICE, "sample_rate": 44100})

    assert result["recorded"] is False
    assert result["salience"] is not None
    assert result["gate"] == pytest.approx(0.90)
    assert result["salience"] < result["gate"]


@needs_numpy
def test_a_different_contingent_word_acts_as_correction(tmp_path):
    """M5: a different known form answering our name undoes one use."""
    import time

    from core.body import Body
    from core.memory_pipeline import MemoryPipeline
    from core.sensory import SensorySystem

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    body = Body(now=time.time())
    body.heard = lambda *args, **kwargs: None
    pipeline.body = body
    senses = SensorySystem(str(tmp_path / "senses"))
    words = senses.words
    words.scenes["0"] = 1
    words.scenes["1"] = 1
    words.bind_phrase("0", [0], count=2)
    words.bind_phrase("1", [1], count=1)
    words.expect_understanding("0", [0], now=time.time())
    words.recognize = lambda samples, rate: [(1, 1.0)]
    words.observe = lambda samples, rate, scene: [1]
    before = body.valence()

    ingest = HostIngest(senses, pipeline)
    raw_pcm = pcm(0.5)
    answer = ingest("sound", raw_pcm, {"device": "mic", "sample_rate": 16000})

    assert answer["recorded"] is True
    assert words.social_mismatches == 1
    assert words.phrases[("0", (0,))] == 1
    from core import parameters as P
    assert body.valence() == pytest.approx(
        before - P.SOCIAL_VALENCE_GAIN, abs=0.01)


@needs_numpy
def test_a_repeated_pair_from_the_room_confirms_both_forms(tmp_path):
    """M5: the caregiver repeating a two-word phrase confirms both forms."""
    import time

    from core.body import Body
    from core.memory_pipeline import MemoryPipeline
    from core.sensory import SensorySystem

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    body = Body(now=time.time())
    body.heard = lambda *args, **kwargs: None
    pipeline.body = body
    senses = SensorySystem(str(tmp_path / "senses"))
    words = senses.words
    words.bind_phrase("red", [0], count=1)
    words.bind_phrase("cup", [1, 2], count=1)
    words.expect_pair_understanding("red", "cup", [0, 1, 2], 1,
                                    now=time.time())
    words.recognize = lambda samples, rate: [
        (0, 1.0), (1, 1.0), (2, 1.0)]
    words.observe = lambda samples, rate, scene: [0, 1, 2]
    before = body.valence()

    ingest = HostIngest(senses, pipeline)
    raw_pcm = pcm(0.5)
    answer = ingest("sound", raw_pcm, {"device": "mic", "sample_rate": 16000})

    assert answer["recorded"] is True
    assert words.social_confirmed == 1
    assert words.phrases[("red", (0,))] == 2
    assert words.phrases[("cup", (1, 2))] == 2
    from core import parameters as P
    assert body.valence() == pytest.approx(
        before + P.SOCIAL_VALENCE_GAIN, abs=0.01)


def test_a_phrase_heard_across_chunks_becomes_a_form(host):
    """
    2026-11-02: the panel sends half a second per request, so a two-syllable
    form arrives as two chunks.  The accumulator must join them before
    cross-situational learning sees a word.
    """
    host._accumulate_phrase("1", [0, 1], now=100.0)
    host._flush_phrase()
    assert host.senses.words.phrase_votes[("1", (0, 1))] == 1

    host._accumulate_phrase("1", [0, 1], now=101.0)
    host._flush_phrase()
    assert host.senses.words.phrase_for("1", minimum=1) == [0, 1]


@needs_numpy
def test_a_loud_remote_sample_is_memorised(host):
    result = host("sound", pcm(0.5), {"device": DEVICE})

    assert result["recorded"] is True
    assert [kind for kind, _, _ in host.spy] == ["hearing"]
    # What memory is handed is the perceptual representation and not a
    # volume number: OPEN-22 D8 gives hearing the same `what` vision has -
    # a flat list of floats with no name anywhere in it.  A DC test signal
    # sits in the lowest cochlear band, so its pitch term is 0.
    assert sorted(host.spy[0][1]) == ["what"]
    descriptors = host.spy[0][1]["what"]
    assert descriptors, "a loud sample must describe at least one stream"
    for descriptor in descriptors:
        assert len(descriptor) == 11
        for value in descriptor:
            assert 0.0 <= value <= 1.0
    assert host.spy[0][2] == pytest.approx(1.0)


@needs_numpy
def test_a_late_observation_is_stamped_by_when_it_was_seen(tmp_path):
    """
    CAP-1 is half a feature without this.  A phone that was offline all day
    keeps what it saw and ships it when the host is back, so the backlog
    must be stamped by when it was seen: arriving at 6pm, a frame captured
    at 8am belongs to the eight-o-clock event, and OPEN-15's "a day old"
    has to mean a day since it happened rather than a day since it landed.
    """
    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    senses = SensorySystem(str(tmp_path / "senses"))
    stamps = []
    real = pipeline.record

    def spy(kind, payload, salience=0.5, now=None, attention=1.0,
            duration_s=None):
        stamps.append(now)
        return real(kind, payload, salience=salience, now=now,
                    attention=attention)

    pipeline.record = spy
    ingest = HostIngest(senses, pipeline)

    an_hour_ago = time.time() - 3600.0
    ingest("vision", jpeg(), {"device": "cam", "captured_at": an_hour_ago})
    assert stamps[0] == pytest.approx(an_hour_ago, abs=2.0)

    # A clock claiming the future is wrong, not prophetic.
    ingest("vision", jpeg(), {"device": "cam",
                              "captured_at": time.time() + 999999.0})
    assert stamps[1] == pytest.approx(time.time(), abs=5.0)

    # A week-old observation comes in at the edge rather than from whenever:
    # by then it is already past what the working layers call recent.
    ingest("vision", jpeg(), {"device": "cam",
                              "captured_at": time.time() - 7 * 86400.0})
    assert stamps[2] == pytest.approx(time.time() - 86400.0, abs=5.0)

    # And a device that claims nothing is stamped by the pipeline itself:
    # `record(now=None)` falls back to the wall clock, which is the local
    # eye's case too.  Nothing here passes a made-up moment for it.
    ingest("vision", jpeg(), {"device": "cam"})
    assert stamps[3] is None


@needs_cv2
def test_a_remote_frame_leaves_no_pixels_behind(host):
    """IO-5: whoever captured the frame, it is sampled and dropped."""
    host("vision", jpeg(), {"device": DEVICE})

    leftovers = [name for root, _, files in os.walk(os.path.dirname(str(host.pipeline.data_dir)))
                 for name in files
                 if os.path.splitext(name)[1].lower() in (".jpg", ".jpeg", ".png")]
    assert leftovers == []


def test_the_local_loop_and_an_uplink_share_one_lock(tmp_path):
    """Nothing may record while another thread is mid-sleep."""
    import threading

    lock = threading.RLock()
    ingest = HostIngest(
        SensorySystem(str(tmp_path / "s")),
        MemoryPipeline(data_dir=str(tmp_path / "m"), policy={"min_salience": 0.0}),
        lock,
    )
    assert ingest.lock is lock


# ---------------------------------------------------------------------------
# see_frame(): capture and perception, split for CAP-7
# ---------------------------------------------------------------------------

@needs_cv2
def test_see_frame_records_which_eye_it_came_through(tmp_path):
    seeing = SeeingSystem(str(tmp_path))

    observation = seeing.see_frame(
        np.zeros((64, 64, 3), dtype=np.uint8), source="camera:%s" % DEVICE)

    assert observation["type"] == "camera:%s" % DEVICE
    assert seeing.things_seen[-1] is observation
    assert seeing.last_capture is observation
    assert "analysis" in observation


def test_see_camera_still_reports_a_missing_eye(tmp_path):
    seeing = SeeingSystem(str(tmp_path))     # _check_camera is patched out
    assert seeing.see_camera() == {"error": "Camera not available"}


@needs_numpy
@needs_cv2
def test_a_remote_frame_lifts_the_body_like_the_local_eye(tmp_path):
    senses = SensorySystem(str(tmp_path))
    load_before, awareness_before = senses.sensory_load, senses.awareness_level

    senses.see_frame(np.zeros((64, 64, 3), dtype=np.uint8),
                     source="camera:%s" % DEVICE)

    assert senses.sensory_load == pytest.approx(load_before + 0.2)
    assert senses.awareness_level == pytest.approx(awareness_before + 0.1)


# ---------------------------------------------------------------------------
# CAP-8 / OPEN-7: the deployment file
# ---------------------------------------------------------------------------

def test_a_first_run_creates_a_config_with_a_real_token(tmp_path):
    path = str(tmp_path / "uplink.json")

    cfg = uplink_config.load(path, quiet=True)

    assert os.path.exists(path)
    assert cfg["token"] not in uplink_config.PLACEHOLDER_TOKENS
    assert len(cfg["token"]) >= 32
    with open(path, encoding="utf-8") as handle:
        assert json.load(handle)["token"] == cfg["token"]


def test_a_missing_key_falls_back_to_its_default(tmp_path):
    path = tmp_path / "uplink.json"
    path.write_text(json.dumps({"token": "hand-written"}), encoding="utf-8")

    cfg = uplink_config.load(str(path), quiet=True)

    assert cfg["token"] == "hand-written"
    assert cfg["port"] == uplink_config.DEFAULTS["port"]
    assert cfg["bind"] == uplink_config.DEFAULTS["bind"]


def test_a_bad_port_is_reported_not_accepted(tmp_path):
    path = tmp_path / "uplink.json"
    path.write_text(json.dumps({"token": "x", "port": "eight"}),
                    encoding="utf-8")

    with pytest.raises(ValueError):
        uplink_config.load(str(path), quiet=True)


def test_the_committed_example_is_not_a_usable_secret():
    with open(uplink_config.EXAMPLE_PATH, encoding="utf-8") as handle:
        example = json.load(handle)

    assert example["token"] in uplink_config.PLACEHOLDER_TOKENS


def test_the_example_documents_every_key_the_code_knows():
    with open(uplink_config.EXAMPLE_PATH, encoding="utf-8") as handle:
        example = json.load(handle)

    assert set(example) == set(uplink_config.DEFAULTS)


# ---------------------------------------------------------------------------
# CAP-8: what a device says when the hand-typed address is wrong
# ---------------------------------------------------------------------------

def write_config(tmp_path, **overrides):
    cfg = dict(uplink_config.DEFAULTS)
    cfg["token"] = TOKEN
    cfg["host"] = "127.0.0.1"
    cfg.update(overrides)
    path = tmp_path / "uplink.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    return str(path)


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_a_device_reaches_a_live_host_without_any_hardware(tmp_path, server):
    import device

    _, port = server.address
    path = write_config(tmp_path, port=port)

    assert device.main(["--config", path, "--no-eye", "--no-ear",
                        "--once"]) == 0


def test_a_device_ships_both_of_its_channels_to_a_live_host(tmp_path,
                                                            deliveries,
                                                            server):
    """
    CAP-2, from the sending side.  Every other device test here either
    turns both senses off or exercises a failure - this is the one that
    actually sends an observation, once for each channel a device is
    allowed to use, and checks that what left is what arrived.
    """
    import device

    _, port = server.address
    cfg = dict(uplink_config.DEFAULTS, token=TOKEN, port=port)

    frame = b"\xff\xd8\xff\xe0a-jpeg-a-device-would-read"
    device.push(cfg, "image/jpeg", frame)

    samples = struct.pack("<1024h", *([9000] * 1024))
    device.push(cfg, "audio/pcm", samples,
                extra={"X-Sample-Rate": "16000", "X-Channels": "1"})

    # CAP-2: vision and hearing, and a third channel would be a bug.
    assert [channel for channel, _, _ in deliveries] == ["vision", "sound"]
    # CAP-7: the transport carries bytes it never opened, so what arrived is
    # byte for byte what was sent - the host, not the wire, is what looks.
    assert deliveries[0][1] == frame
    assert deliveries[1][1] == samples
    assert deliveries[1][2]["sample_rate"] == 16000
    assert deliveries[1][2]["channels"] == 1


def test_a_device_refuses_the_placeholder_token(tmp_path):
    import device

    path = tmp_path / "uplink.json"
    path.write_text(json.dumps({"token": "CHANGE_ME"}), encoding="utf-8")

    assert device.main(["--config", str(path), "--no-eye", "--no-ear",
                        "--once"]) == 2


def test_a_device_explains_a_mistyped_address(tmp_path, capsys):
    import device

    path = write_config(tmp_path, port=free_port())

    assert device.main(["--config", path, "--no-eye", "--no-ear",
                        "--once"]) == 1
    # CAP-8 addresses are typed by hand, so the failure says which key to fix.
    out = capsys.readouterr().out
    assert "`host`" in out and "`port`" in out


def test_a_device_explains_a_token_mismatch(tmp_path):
    import device

    wrong = ObservationServer(
        lambda *a: None, bind="127.0.0.1", port=0, token="the-hosts-token")
    wrong.start()
    try:
        cfg = dict(uplink_config.DEFAULTS, token="not-the-hosts-token",
                   port=wrong.address[1])
        with pytest.raises(device.PushFailed) as excinfo:
            device.push(cfg, "image/jpeg", b"\xff\xd8frame")
    finally:
        wrong.stop()

    # The fix is a shared file, so the message names the file.
    assert "configs/uplink.json" in str(excinfo.value)
    assert "token" in str(excinfo.value)


def test_a_device_stamps_every_observation_with_when_it_was_taken():
    import device

    cfg = dict(uplink_config.DEFAULTS, token=TOKEN, device_id="desk-eye")
    headers = device.headers_for(cfg, "image/jpeg")

    assert headers["Content-Type"] == "image/jpeg"
    assert headers["Authorization"] == "Bearer %s" % TOKEN
    assert headers["X-Device-Id"] == "desk-eye"
    # The pipeline windows observations on a clock (OPEN-16), so the host
    # must learn when the sample happened, not when it arrived.
    assert float(headers["X-Captured-At"]) > 0


# ---------------------------------------------------------------------------
# 2026-10-31: identity, duplicates, and too much at once
# ---------------------------------------------------------------------------

def test_a_retried_observation_is_not_counted_twice(server, base, deliveries):
    """
    The device keeps an item until it sees a 200.  If the 200 is lost on the
    way back it sends the same bytes again - the same observation, not a new
    one (2026-10-31).
    """
    body = pcm(0.2)
    headers = observation_headers("audio/pcm",
                                  **{"X-Observation-Id": "phone:1:abc"})

    first = post(base + OBSERVATION_PATH, body, headers)
    second = post(base + OBSERVATION_PATH, body, headers)

    assert first[0] == 200 and second[0] == 200
    assert len(deliveries) == 1
    assert json.loads(second[2])["duplicate"] is True


def test_a_failed_delivery_lets_the_retry_through(base):
    """An id claimed by a delivery that then failed must not block the retry."""
    calls = []

    def deliver(channel, body, meta):
        calls.append(meta.get("observation_id"))
        raise UplinkError(422, "not today")

    instance = ObservationServer(deliver, bind="127.0.0.1", port=0,
                                 token=TOKEN)
    instance.start()
    try:
        url = "http://127.0.0.1:%s%s" % (instance.address[1], OBSERVATION_PATH)
        headers = observation_headers("audio/pcm",
                                      **{"X-Observation-Id": "same-id"})
        assert post(url, pcm(0.2), headers)[0] == 422
        assert post(url, pcm(0.2), headers)[0] == 422
    finally:
        instance.stop()

    assert calls == ["same-id", "same-id"]      # both attempts reached deliver


def test_more_observations_than_slots_is_refused_with_503(deliveries):
    """One phone sends serially; a burst must not grow a thread per request."""
    def deliver(channel, body, meta):
        deliveries.append((channel, body, meta))

    instance = ObservationServer(deliver, bind="127.0.0.1", port=0,
                                 token=TOKEN, max_concurrent=1)
    instance.start()
    base = "http://127.0.0.1:%s" % instance.address[1]
    slot = instance._httpd.uplink_slots
    assert slot.acquire(blocking=False)
    try:
        code, _headers, body = post(
            base + OBSERVATION_PATH, pcm(0.2),
            observation_headers("audio/pcm"))
    finally:
        slot.release()
        instance.stop()

    assert code == 503
    assert json.loads(body)["error"] == "busy"


def test_the_host_keeps_one_record_per_device(server, base):
    """
    `received` was global, so two devices looked like one and a silent phone
    could not be told from a quiet room (found 2026-10-31).
    """
    for name in ("phone-a", "phone-b"):
        post(base + OBSERVATION_PATH, pcm(0.2),
             observation_headers("audio/pcm", **{"X-Device-Id": name}))

    stats = server.stats
    assert set(stats["devices"]) == {"phone-a", "phone-b"}
    assert stats["devices"]["phone-a"]["received"] == 1
    assert stats["devices"]["phone-b"]["received"] == 1
    assert stats["devices"]["phone-a"]["last_seen"] > 0


def test_a_say_command_arms_the_self_hearing_window_when_taken(server, base):
    """
    The window must start when the device takes the command (playback), not
    when the host queued it - the phone polls every couple of seconds
    (2026-10-31).
    """
    seen = []
    server.on_commands = lambda commands: seen.extend(commands)
    server.queue_command({"cmd": "say", "call": "name",
                          "f1": 500.0, "f2": 1500.0, "ms": 250})

    url = base + "/v1/commands"
    request = urllib.request.Request(
        url, method="GET", headers={"Authorization": "Bearer %s" % TOKEN})
    with urllib.request.urlopen(request, timeout=5) as response:
        body = response.read()

    assert json.loads(body)["commands"]
    assert seen and seen[0]["cmd"] == "say"
    assert seen[0]["f1"] == 500.0


def test_a_panel_mouth_does_not_swallow_a_device_command(server):
    """
    2026-11-01: the panel takes commands from the same queue.  Taking a
    `config` command it cannot play would lose it for the phone.
    """
    server.queue_command({"cmd": "config", "set": {"interval_s": 2.0}})
    server.queue_command({"cmd": "say", "f1": 500.0, "f2": 1500.0, "ms": 250})

    taken = server.take_commands(kinds={"say", "tone"})

    assert [c["cmd"] for c in taken] == ["say"]
    assert [c["cmd"] for c in server.take_commands()] == ["config"]
