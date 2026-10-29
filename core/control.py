"""
The operator's channel: look at the bot, ask it to wake, ask it to stop.

Why this exists
---------------
CAP-6 keeps the *device* channel one way: a phone posts observations and gets
a bare acknowledgement, and that stays exactly as it is.  This is a different
channel for a different caller - the person who owns the machine - and it
carries no perception in either direction.  It answers three questions and
nothing else:

    GET  /             a page with buttons on it
    GET  /api/status   what the bot is doing right now
    POST /api/wake     wake it
    POST /api/stop     let it shut down cleanly

Why a second token
------------------
The uplink token is on the phone.  If it also opened this door, a phone that
was lost or stolen would be a kill switch for the bot, and the phone is
supposed to be the least trusted component in the system (CAP-7 calls it a
dumb sense organ).  So `configs/control.json` holds its own secret, and the
two never cross.  Same scheme otherwise: an RFC 6750 bearer token compared
in constant time (OPEN-7).

Why the page is served without a token
--------------------------------------
The page is a shell.  It contains no reading of the bot at all - every fact
on it arrives from `/api/status`, which does need the token.  Serving the
shell openly means a browser can load it and then ask; it means nothing is
disclosed to a caller who has not authenticated.

What is *not* here
------------------
No command reaches a device: CAP-6 is untouched, and this server has no
route that could be mistaken for one.  No perception is readable here
either - `state` and `pressure` are the bot's own body, not what it saw
(CAP-7, DATA-5).

The uplink lives in `core/uplink.py`; this file shares its shape on purpose,
because two servers that behave differently on the same machine is how an
operator learns to guess.
"""

import hmac
import json
import os
import secrets
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(ROOT, "configs")
EXAMPLE_PATH = os.path.join(CONFIG_DIR, "control.example.json")
DEFAULT_PATH = os.path.join(CONFIG_DIR, "control.json")

PANEL_PATH = "/"
STATUS_PATH = "/api/status"
WAKE_PATH = "/api/wake"
STOP_PATH = "/api/stop"

DEFAULTS = {
    "bind": "0.0.0.0",
    "port": 8766,
    "token": "",
}

PLACEHOLDER_TOKENS = ("", "CHANGE_ME", "changeme", "replace-me")


# --- configuration ---------------------------------------------------------

def load_config(path=DEFAULT_PATH, create=True, quiet=False):
    """
    Read `configs/control.json`, making one with a fresh secret on first run.

    Deliberately not merged with `configs/uplink.json`: that file is copied
    to devices, and a control token has no business travelling with it.
    """
    if not os.path.exists(path):
        if not create:
            raise FileNotFoundError(path)
        _create(path, quiet=quiet)

    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError("%s must contain a JSON object" % path)

    cfg = dict(DEFAULTS)
    cfg.update({key: value for key, value in data.items() if key in DEFAULTS})

    try:
        cfg["port"] = int(cfg["port"])
    except (TypeError, ValueError) as exc:
        raise ValueError("%s: port must be a number" % path) from exc
    if cfg["port"] < 0 or cfg["port"] > 65535:
        raise ValueError("%s: port %r is not a valid port" % (path, cfg["port"]))

    if str(cfg["token"]) in PLACEHOLDER_TOKENS and not quiet:
        print("[control] WARNING: %s still holds a placeholder token. The "
              "panel refuses to start on one." % path)
    return cfg


def _create(path, quiet=False):
    """Copy the example into place and give it a real token."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    token = secrets.token_hex(24)

    if os.path.exists(EXAMPLE_PATH):
        with open(EXAMPLE_PATH, encoding="utf-8") as fh:
            cfg = json.load(fh)
        if not isinstance(cfg, dict):
            cfg = {}
    else:
        cfg = {}
    cfg = {**DEFAULTS, **cfg, "token": token}

    with open(path, "w", encoding="utf-8") as fh:
        json.dump(cfg, fh, indent=2, ensure_ascii=False)
        fh.write("\n")

    if not quiet:
        print("[control] created %s with a generated token" % path)
    return path


# --- the page --------------------------------------------------------------

PANEL_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>A_Nice_Bot</title>
<style>
  body { font: 14px/1.5 ui-monospace, Consolas, monospace; margin: 0;
         padding: 24px; background: #111; color: #ddd; }
  h1 { font-size: 16px; font-weight: 600; margin: 0 0 16px; color: #fff; }
  .row { display: flex; flex-wrap: wrap; gap: 24px; margin-bottom: 16px; }
  .card { border: 1px solid #2a2a2a; border-radius: 6px; padding: 12px 16px;
          min-width: 200px; }
  .k { color: #777; font-size: 12px; text-transform: uppercase; }
  .v { font-size: 20px; color: #fff; }
  button { font: inherit; padding: 8px 16px; border-radius: 4px;
           border: 1px solid #444; background: #1c1c1c; color: #ddd;
           cursor: pointer; }
  button:hover { background: #262626; }
  button.warn { border-color: #7a3b3b; color: #e9a0a0; }
  input { font: inherit; padding: 8px; background: #1c1c1c; color: #ddd;
          border: 1px solid #444; border-radius: 4px; width: 320px; }
  pre { background: #161616; border: 1px solid #2a2a2a; border-radius: 6px;
        padding: 12px; overflow: auto; color: #9c9; }
  .muted { color: #666; }
</style>
</head>
<body>
<h1>A_Nice_Bot &mdash; operator panel</h1>

<div class="row">
  <div class="card"><div class="k">state</div><div class="v" id="state">&mdash;</div></div>
  <div class="card"><div class="k">pressure</div><div class="v" id="pressure">&mdash;</div></div>
  <div class="card"><div class="k">memorised</div><div class="v" id="recorded">&mdash;</div></div>
  <div class="card"><div class="k">dropped asleep</div><div class="v" id="dropped">&mdash;</div></div>
</div>

<p>
  <input id="token" type="password" placeholder="control token">
  <button onclick="saveToken()">Remember</button>
</p>

<p>
  <button onclick="wake()">Wake</button>
  <button class="warn" onclick="shutdown()">Stop</button>
</p>

<p class="muted" id="note"></p>
<pre id="raw">no reading yet</pre>

<script>
const KEY = "anicebot.control.token";
const $ = id => document.getElementById(id);

function token() { return localStorage.getItem(KEY) || ""; }
function saveToken() {
  localStorage.setItem(KEY, $("token").value.trim());
  $("note").textContent = "token remembered in this browser";
  tick();
}
function note(text) { $("note").textContent = text; }

async function tick() {
  if (!token()) { note("paste the control token and press Remember"); return; }
  try {
    const r = await fetch("/api/status", {
      headers: { Authorization: "Bearer " + token() }
    });
    if (r.status === 401) { note("token refused"); return; }
    const s = await r.json();
    $("state").textContent = s.state;
    $("pressure").textContent = s.pressure.toFixed(2) + " / " +
      s.thresholds[1].toFixed(2) + " wake, " +
      s.thresholds[0].toFixed(2) + " sleep";
    $("recorded").textContent = s.total_recorded;
    $("dropped").textContent = s.total_dropped_asleep;
    $("raw").textContent = JSON.stringify(s, null, 2);
    note("live");
  } catch (e) {
    note("host not answering: " + e);
  }
}

async function act(path, label) {
  try {
    const r = await fetch(path, {
      method: "POST",
      headers: { Authorization: "Bearer " + token() }
    });
    const body = await r.json();
    note(label + ": " + JSON.stringify(body));
    setTimeout(tick, 500);
  } catch (e) {
    note(label + " failed: " + e);
  }
}
function wake() { act("/api/wake", "wake"); }
function shutdown() {
  if (confirm("Let the bot save and exit?")) act("/api/stop", "stop");
}

$("token").value = token();
tick();
setInterval(tick, 2000);
</script>
</body>
</html>
"""


# --- the server ------------------------------------------------------------

class _Handler(BaseHTTPRequestHandler):
    server_version = "NiceBotControl/1"
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        # Only failures. A panel polling twice a second would otherwise fill
        # a 24/7 log with its own heartbeat (GOAL-2).
        try:
            code = args[1] if len(args) > 1 else None
            if code is not None and int(code) >= 400:
                sys.stderr.write("[control] %s\n" % (fmt % args))
        except (IndexError, TypeError, ValueError):
            pass

    def handle_one_request(self):
        # A browser that closes the tab, or a phone that drops off the
        # network, used to print a full traceback from http.server's own
        # error path - once per closed connection, forever, into a log
        # nobody is watching.  A closed connection is not an event.
        try:
            super().handle_one_request()
        except (ConnectionResetError, ConnectionAbortedError,
                BrokenPipeError):
            self.close_connection = True

    def _send(self, status, payload, content_type="application/json"):
        blob = payload if isinstance(payload, bytes) else json.dumps(
            payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(blob)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(blob)

    def _bearer_ok(self):
        header = self.headers.get("Authorization", "")
        if not header.startswith("Bearer "):
            return False
        presented = header[len("Bearer "):].strip().encode("utf-8")
        expected = self.server.control_token.encode("utf-8")
        return hmac.compare_digest(presented, expected)

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in (PANEL_PATH, "/index.html"):
            return self._send(200, PANEL_HTML.encode("utf-8"), "text/html; charset=utf-8")
        if path == STATUS_PATH:
            if not self._bearer_ok():
                return self._send(
                    401, {"ok": False, "error": "unauthorised"},
                    "application/json")
            try:
                return self._send(200, self.server.control_status())
            except Exception as exc:        # noqa: BLE001 - a panel must not crash the bot
                return self._send(500, {"ok": False, "error": str(exc)})
        return self._send(404, {"ok": False, "error": "not found"})

    # -- POST --------------------------------------------------------------

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path not in (WAKE_PATH, STOP_PATH):
            return self._send(404, {"ok": False, "error": "not found"})
        if not self._bearer_ok():
            return self._send(401, {"ok": False, "error": "unauthorised"})

        # A body is allowed but not required; drain it so the connection is
        # not left in a half-read state.
        length = int(self.headers.get("Content-Length") or 0)
        if length:
            self.rfile.read(min(length, 65536))

        try:
            if path == WAKE_PATH:
                return self._send(200, self.server.control_wake())
            return self._send(200, self.server.control_stop())
        except Exception as exc:            # noqa: BLE001
            return self._send(500, {"ok": False, "error": str(exc)})

    def _method_not_allowed(self):
        self._send(405, {"ok": False, "error": "method not allowed"})
    do_PUT = do_DELETE = do_PATCH = _method_not_allowed


class ControlServer:
    """
    A threaded HTTP server that lets an operator look and ask.

    `status()`, `wake()` and `stop()` are callables supplied by the host.
    Keeping them outside this module means this file needs no import of the
    brain, and the tests can drive it with three lambdas.

    Shutdown: `stop()` is called *after* the response has been written, on
    its own thread, so the operator sees `{"stopping": true}` instead of the
    connection dying under them.
    """

    def __init__(self, status, wake, stop, bind="0.0.0.0", port=8766, token=""):
        for name, fn in (("status", status), ("wake", wake), ("stop", stop)):
            if not callable(fn):
                raise TypeError("%s must be callable" % name)
        if not token:
            # An empty token compares equal to an absent header, i.e. anyone
            # on the network could stop the bot.
            raise ValueError("an empty control token would leave the panel open")
        self._status = status
        self._wake = wake
        self._stop = stop
        self.bind = str(bind)
        self.port = int(port)
        self.token = str(token)
        self._httpd = None
        self._thread = None

    @property
    def running(self):
        return self._httpd is not None

    @property
    def address(self):
        if self._httpd is None:
            return None
        host, port = self._httpd.server_address[:2]
        return host, port

    def start(self):
        if self._httpd is not None:
            raise RuntimeError("control server is already running")
        httpd = ThreadingHTTPServer((self.bind, self.port), _Handler)
        httpd.daemon_threads = True
        httpd.control_status = self._status
        httpd.control_token = self.token
        httpd.control_wake = self._wake
        httpd.control_stop = self._stop_after_response
        self._httpd = httpd
        self._thread = threading.Thread(
            target=lambda: httpd.serve_forever(poll_interval=0.05),
            name="control", daemon=True)
        self._thread.start()
        return httpd.server_address[:2]

    def _stop_after_response(self):
        """Answer first, stop second."""
        threading.Thread(target=self._stop, name="control-stop",
                         daemon=True).start()
        return {"ok": True, "stopping": True}

    def stop(self):
        httpd = self._httpd
        if httpd is None:
            return
        httpd.shutdown()
        httpd.server_close()
        self._httpd = None
        self._thread = None
