"""
Uplink: the host half of the capability part (STEP-2).

CAP-5  - HTTP/REST over TCP, served out of the Python standard library, so a
         self-hosting user installs nothing extra (that was one of CAP-5's two
         criteria) and the wire protocol survives a change of language - a
         Rust, C, MCU or browser client all ship an HTTP stack already.
CAP-6  - v1 is one direction only, device -> host.  The response is a bare
         acknowledgement; commands come later, stacked on top as a WebSocket
         without this being thrown away.
CAP-7  - the device is a dumb sense organ.  It ships the raw picture or the
         raw waveform; decoding, perception and the salience gate all happen
         behind `deliver`, on the host.  Settled by the author 2026-09-30:
         "在 ai 眼里他应该是能看到远端摄像机的画面（画面被实时传回服务器），
         而服务器再让 ai 感知" - the pixels cross the wire, nothing else does.
CAP-8  - a device finds the host by a manually configured address; see
         uplink_config.py.

Auth is the industry standard the author asked for when OPEN-7 was raised
(2026-09-30: "你按照行业标准就好"): an RFC 6750 bearer token in
`Authorization`, compared in constant time.  HTTPS is deliberately not part
of v1 - a self-signed certificate on a home LAN makes CAP-8's manual
addressing worse, not better - and is the remaining piece of OPEN-7 if the
port is ever reachable beyond the LAN.

This module imports the standard library and nothing else, so the transport
can be exercised without a camera, a microphone or a brain.
"""

import collections
import hmac
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

API_VERSION = "v1"
OBSERVATION_PATH = "/%s/observations" % API_VERSION
COMMANDS_PATH = "/%s/commands" % API_VERSION
HEALTH_PATH = "/healthz"

# The channel is the Content-Type, so a client needs no schema beyond the
# media types below.  `audio/pcm` is little endian signed 16 bit, interleaved.
VISION_TYPES = ("image/jpeg", "image/jpg")
SOUND_TYPES = ("audio/pcm",)

# A frame is ~100 KB and two seconds of 44.1 kHz s16le mono is ~176 KB, so
# 8 MB of headroom still cannot let one peer fill the host's memory.
DEFAULT_MAX_BODY = 8 * 1024 * 1024


class UplinkError(Exception):
    """
    Raised by `deliver` to reject an observation with a specific HTTP status.

    Anything else escaping `deliver` becomes a 500: one malformed frame must
    never take the host down with it.
    """

    def __init__(self, status, message):
        super().__init__(message)
        self.status = int(status)
        self.message = str(message)


def _channel_for(content_type):
    """Map a Content-Type onto a channel name, or None if we do not take it."""
    value = (content_type or "").split(";", 1)[0].strip().lower()
    if value in VISION_TYPES:
        return "vision"
    if value in SOUND_TYPES:
        return "sound"
    return None


def _header_int(headers, name):
    raw = headers.get(name)
    if raw is None:
        return None
    try:
        return int(str(raw).strip())
    except ValueError:
        return None


def _header_float(headers, name):
    raw = headers.get(name)
    if raw is None:
        return None
    try:
        return float(str(raw).strip())
    except ValueError:
        return None


class _Handler(BaseHTTPRequestHandler):
    """
    One request, one observation.

    The gate outcome is never written into the response: CAP-7 says the device
    does not get to learn what is worth remembering, so the reply stays a bare
    `{"ok": true}` no matter what the pipeline decided.
    """

    server_version = "AnimaculumUplink/%s" % API_VERSION
    protocol_version = "HTTP/1.1"

    # A client that connects and then says nothing holds its thread for ever:
    # ThreadingHTTPServer starts one per connection and the handler had no
    # read timeout at all (found 2026-10-31).  Thirty seconds is far longer
    # than any gap between a phone's frames and short enough that a phone
    # that walked out of range releases its thread.
    timeout = 30

    # The default access log would put a line on stdout for every frame, which
    # is noise in a 24/7 bot (GOAL-2).  Failures still get one short line,
    # because CAP-8 addresses are typed by hand and get mistyped.
    def log_message(self, fmt, *args):
        try:
            code = args[1] if len(args) > 1 else None
            if code is not None and int(code) >= 400:
                sys.stderr.write(
                    "[uplink] %s %s\n" % (self.address_string(), fmt % args))
        except (IndexError, TypeError, ValueError):
            pass

    def handle_one_request(self):
        # A phone that drops off the network mid-request used to print a
        # traceback from http.server's own error path.  On a link that is
        # expected to come and go (CAP-1: a device collects with the host
        # off) this is routine, not an incident.  A timeout is the same story
        # from the other side: the client connected and then stopped talking.
        try:
            super().handle_one_request()
        except (ConnectionResetError, ConnectionAbortedError,
                BrokenPipeError, TimeoutError):
            self.close_connection = True

    def _send_json(self, status, payload, headers=None, close=False):
        blob = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        if self.command == "POST":
            stats = getattr(self.server, "uplink_stats", None)
            if stats is not None:
                # Requests arrive on their own threads, so the counter needs
                # the same courtesy the rest of the host gets.
                with self.server.uplink_stats_lock:
                    stats["rejected" if status >= 400 else "received"] += 1
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(blob)))
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        if close:
            self.close_connection = True
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(blob)

    def _bearer_ok(self):
        header = self.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            return False
        presented = header[len("Bearer "):].strip().encode("utf-8")
        expected = self.server.uplink_token.encode("utf-8")
        # A token is a credential, not a hint - compare in constant time so
        # the response does not leak how many leading characters matched.
        return hmac.compare_digest(presented, expected)

    # -- GET ---------------------------------------------------------------

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == HEALTH_PATH:
            # CAP-6 keeps v1 to one direction, but a liveness probe is not a
            # command: CAP-8 addresses are configured by hand, and being able
            # to ask "is this the right port?" is what makes that bearable.
            return self._send_json(200, {"ok": True})
        if path == COMMANDS_PATH:
            # CAP-9 (2026-10-30): the one thing that travels host -> device.
            # The device pulls, so the host never needs a route back into a
            # phone's network - the same connection direction as before, with
            # a new kind of answer.
            if not self._bearer_ok():
                return self._send_json(
                    401, {"ok": False, "error": "unauthorised"},
                    headers={"WWW-Authenticate": 'Bearer realm="%s"'
                             % API_VERSION}, close=True)
            return self._send_json(200, {"ok": True,
                                         "commands": self.server.control_take()})
        return self._send_json(404, {"ok": False, "error": "not found"})

    # -- POST --------------------------------------------------------------

    def _drain(self, length, cap=1024 * 1024):
        """Read and throw away a bounded body before answering."""
        remaining = min(max(0, int(length)), cap)
        while remaining > 0:
            block = self.rfile.read(min(64 * 1024, remaining))
            if not block:
                break
            remaining -= len(block)

    def do_POST(self):
        slots = getattr(self.server, "uplink_slots", None)
        if slots is None:
            return self._deliver_post()
        if not slots.acquire(blocking=False):
            # More observations in flight than the host agreed to run at once.
            # Saying so is better than growing a thread per connection until
            # the machine stops answering (found 2026-10-31).  Drain first:
            # answering and closing while the client is still writing turns
            # the 503 into a reset, and the phone only sees a dead socket
            # (found 2026-11-02 in the flaky slot test).
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            self._drain(length)
            return self._send_json(503, {"ok": False, "error": "busy",
                                         "max_concurrent": self.server.uplink_max},
                                   close=True)
        try:
            return self._deliver_post()
        finally:
            slots.release()

    def _deliver_post(self):
        if self.path.split("?", 1)[0] != OBSERVATION_PATH:
            return self._send_json(404, {"ok": False, "error": "not found"},
                                   close=True)

        # Authenticate before reading a byte of the body: an unauthenticated
        # peer should cost the host as little as possible.  Still drain a
        # bounded body, or the client sees a reset instead of the 401
        # (the same lesson as the 503 and the control 413).
        if not self._bearer_ok():
            try:
                length = int(self.headers.get("Content-Length") or 0)
            except ValueError:
                length = 0
            if 0 < length <= 1024 * 1024:
                self._drain(length)
            return self._send_json(
                401,
                {"ok": False, "error": "unauthorised"},
                headers={"WWW-Authenticate": 'Bearer realm="%s"' % API_VERSION},
                close=True,
            )

        raw_length = self.headers.get("Content-Length")
        if raw_length is None:
            # Every client CAP-5 names - Rust, C, MCU, browser - sets this,
            # and without it the body has no defined end on a keep-alive
            # connection, so we refuse rather than guess.
            return self._send_json(411, {"ok": False, "error": "length required"},
                                   close=True)
        try:
            length = int(raw_length)
        except ValueError:
            return self._send_json(400, {"ok": False, "error": "bad content length"},
                                   close=True)
        if length < 0:
            return self._send_json(400, {"ok": False, "error": "bad content length"},
                                   close=True)

        # Check the declared size before reading anything.  Drain a bounded
        # amount first so the client can finish writing and read the 413.
        if length > self.server.uplink_max_body:
            # Only a body small enough to be in flight is worth draining; a
            # declared 99 MB with no bytes behind it must not block the host.
            if length <= 1024 * 1024:
                self._drain(length)
            return self._send_json(413, {"ok": False, "error": "body too large"},
                                   close=True)

        channel = _channel_for(self.headers.get("Content-Type"))
        if channel is None:
            # Drain the body so this connection stays usable, then refuse.
            self.rfile.read(length)
            return self._send_json(
                415,
                {"ok": False, "error": "unsupported media type",
                 "supported": list(VISION_TYPES + SOUND_TYPES)},
            )

        body = self.rfile.read(length)
        if len(body) != length:
            return self._send_json(400, {"ok": False, "error": "truncated body"},
                                   close=True)

        meta = {
            "device": (self.headers.get("X-Device-Id") or "").strip() or "unnamed",
            "captured_at": _header_float(self.headers, "X-Captured-At"),
            "sample_rate": _header_int(self.headers, "X-Sample-Rate"),
            "channels": _header_int(self.headers, "X-Channels"),
            "observation_id": (self.headers.get("X-Observation-Id")
                               or "").strip()[:200],
        }

        # A retried upload is the same observation, not a second one.  Claim
        # the id first; a delivery that fails releases it so the retry works.
        with self.server.uplink_stats_lock:
            device = self.server.uplink_devices.setdefault(
                meta["device"],
                {"received": 0, "last_seen": 0.0, "last_capture_at": None})
            device["received"] += 1
            device["last_seen"] = round(time.time(), 1)
            if meta.get("captured_at"):
                device["last_capture_at"] = meta["captured_at"]

        observation_id = meta["observation_id"]
        claimed = bool(observation_id) and self.server.uplink_claim(
            observation_id)
        if observation_id and not claimed:
            return self._send_json(200, {"ok": True, "duplicate": True})

        try:
            self.server.uplink_deliver(channel, body, meta)
        except UplinkError as exc:
            if claimed:
                self.server.uplink_release(observation_id)
            return self._send_json(exc.status, {"ok": False, "error": exc.message},
                                   close=exc.status >= 500)
        except Exception as exc:            # noqa: BLE001
            if claimed:
                self.server.uplink_release(observation_id)
            sys.stderr.write("[uplink] deliver failed: %r\n" % (exc,))
            return self._send_json(500, {"ok": False, "error": "internal error"},
                                   close=True)

        return self._send_json(200, {"ok": True})

    def _method_not_allowed(self):
        # Anything else would otherwise answer 501, which says "not
        # implemented yet" when the truth is "not allowed here".
        self._send_json(405, {"ok": False, "error": "method not allowed"},
                        headers={"Allow": "GET, POST"}, close=True)

    do_PUT = do_DELETE = do_PATCH = _method_not_allowed


class ObservationServer:
    """
    A threaded HTTP server that hands every observation to `deliver`.

    `deliver(channel, body, meta)` runs on the server's own thread; the caller
    is responsible for synchronising it against anything else that touches the
    brain.  HostIngest in core/host_ingest.py takes the lock for you.
    """

    def __init__(self, deliver, bind="0.0.0.0", port=8765, token="",
                 max_body=DEFAULT_MAX_BODY, ttl_s=60.0, max_concurrent=32):
        if not callable(deliver):
            raise TypeError("deliver must be callable")
        if not token:
            # An empty token would compare equal to an empty header, i.e. the
            # door would be open.  Refuse at construction, not at request time.
            raise ValueError("an empty bearer token leaves the uplink open")
        self._deliver = deliver
        self.bind = str(bind)
        self.port = int(port)
        self.token = str(token)
        self.max_body = int(max_body)
        # How many observations the host will process at once.  One phone
        # sends serially, so this is headroom, not a throughput limit.
        self.max_concurrent = max(1, int(max_concurrent))
        # CAP-9: a command the device did not collect in time is dropped.
        # The default mirrors VOICE_TTL_S; main passes the parameter through
        # so this module stays free of an import from the brain.
        self.ttl_s = float(ttl_s)
        # Called with the commands a device just took, before they are
        # forgotten.  The host uses it to arm the self-hearing window at
        # playback time instead of queue time (CAP-11, 2026-10-31).
        self.on_commands = None
        # A retried observation is not a new one.  The device keeps an item
        # until it sees a 200; if the 200 is lost on the way back it sends the
        # same bytes again, and without this the host would count the event
        # twice.  The client supplies `X-Observation-Id`; the host remembers
        # recent ids for ten minutes (found 2026-10-31).
        self.seen_max = 4096
        self.seen_ttl_s = 600.0
        self._seen = collections.OrderedDict()
        self._seen_lock = threading.Lock()
        self._httpd = None
        self._thread = None

    def claim(self, observation_id):
        """True the first time this id is seen; False for a retry."""
        now = time.time()
        with self._seen_lock:
            stale = [key for key, at in self._seen.items()
                     if now - at > self.seen_ttl_s]
            for key in stale:
                self._seen.pop(key, None)
            if observation_id in self._seen:
                return False
            self._seen[observation_id] = now
            while len(self._seen) > self.seen_max:
                self._seen.popitem(last=False)
            return True

    def release(self, observation_id):
        """Forget an id whose delivery failed, so the retry is allowed."""
        with self._seen_lock:
            self._seen.pop(observation_id, None)

    @property
    def running(self):
        return self._httpd is not None

    @property
    def address(self):
        """The bound (host, port) - useful when the configured port was 0."""
        if self._httpd is None:
            return None
        host, port = self._httpd.server_address[:2]
        return host, port

    @property
    def stats(self):
        if self._httpd is None:
            return {"received": 0, "rejected": 0, "devices": {}}
        httpd = self._httpd
        with httpd.uplink_stats_lock:
            out = dict(httpd.uplink_stats)
            out["devices"] = {name: dict(entry)
                              for name, entry in httpd.uplink_devices.items()}
        return out

    def start(self):
        if self._httpd is not None:
            raise RuntimeError("uplink server is already running")
        httpd = ThreadingHTTPServer((self.bind, self.port), _Handler)
        httpd.daemon_threads = True       # never hold the process open (GOAL-2)
        httpd.uplink_deliver = self._deliver
        httpd.uplink_token = self.token
        httpd.uplink_max_body = self.max_body
        httpd.uplink_stats = {"received": 0, "rejected": 0}
        httpd.uplink_stats_lock = threading.Lock()
        # One record per device, so a silent phone can be told from a quiet
        # room (found 2026-10-31).  Diagnostics only - nothing here is memory.
        httpd.uplink_devices = {}
        # CAP-9: what the host wants the device to do.  A list plus its lock,
        # because the sensing loop queues and the HTTP thread takes.
        httpd.uplink_commands = []
        httpd.uplink_commands_lock = threading.Lock()
        httpd.control_take = self.take_commands
        httpd.uplink_claim = self.claim
        httpd.uplink_release = self.release
        httpd.uplink_slots = threading.BoundedSemaphore(self.max_concurrent)
        httpd.uplink_max = self.max_concurrent
        self._httpd = httpd
        self._thread = threading.Thread(
            # A tight poll interval keeps stop() snappy: shutdown() only
            # notices the flag on the next tick.  One select() per 50 ms is
            # nothing for a process that is meant to sit resident all day.
            target=lambda: httpd.serve_forever(poll_interval=0.05),
            name="uplink", daemon=True)
        self._thread.start()
        return self.address

    def stop(self):
        httpd, thread = self._httpd, self._thread
        self._httpd = None
        self._thread = None
        if httpd is None:
            return
        httpd.shutdown()
        httpd.server_close()
        if thread is not None:
            thread.join(timeout=5)

    # -- CAP-9: host -> device ------------------------------------------

    def queue_command(self, command):
        """
        Put one command where the device will find it, and nowhere else.

        A command is a *request to act*, not an observation, so it is never
        stored, never learned from and never written to disk: if the device
        was not listening when it was said, the sentence is simply gone.
        """
        httpd = self._httpd
        if httpd is None:
            return False
        entry = dict(command)
        entry["queued_at"] = time.time()
        with httpd.uplink_commands_lock:
            httpd.uplink_commands.append(entry)
            # Bound the queue: a device that is gone must not let the host
            # accumulate a day of messages.
            del httpd.uplink_commands[:-32]
        return True

    def take_commands(self, kinds=None):
        """
        Hand over every live command and clear the queue.

        `kinds` narrows what one mouth is able to take.  The panel can only
        speak, so a `config` command must stay queued for the phone instead
        of being taken and dropped (2026-11-01); with no `kinds` the device
        still takes everything, as before.
        """
        httpd = self._httpd
        if httpd is None:
            return []
        now = time.time()
        with httpd.uplink_commands_lock:
            fresh = [c for c in httpd.uplink_commands
                     if now - float(c.get("queued_at", now)) <= self.ttl_s]
            if kinds is None:
                live = fresh
                httpd.uplink_commands = []
            else:
                wanted = set(kinds)
                live = [c for c in fresh if c.get("cmd") in wanted]
                httpd.uplink_commands = [c for c in fresh
                                         if c.get("cmd") not in wanted]
        for command in live:
            command.pop("queued_at", None)
        # The device is about to play these; this is the first moment the host
        # knows that.  A hook that raises must not lose the delivery.
        hook = self.on_commands
        if hook is not None and live:
            try:
                hook(live)
            except Exception:               # noqa: BLE001 - delivery first
                pass
        return live

    @property
    def pending(self):
        httpd = self._httpd
        if httpd is None:
            return 0
        with httpd.uplink_commands_lock:
            return len(httpd.uplink_commands)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.stop()
        return False
