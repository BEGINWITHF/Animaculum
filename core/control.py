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
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_DIR = os.path.join(ROOT, "configs")
EXAMPLE_PATH = os.path.join(CONFIG_DIR, "control.example.json")
DEFAULT_PATH = os.path.join(CONFIG_DIR, "control.json")

PANEL_PATH = "/"
STATUS_PATH = "/api/status"
# The team mark lives in the repository, not in this file: a panel that
# embeds a megabyte of base64 is a panel nobody can read.  Resized to 128 px
# so the page stays light.
ASSET_ROOT = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "assets")
TEAM_LOGO = "/assets/team-daydream.png"
WAKE_PATH = "/api/wake"
STOP_PATH = "/api/stop"
RESTART_PATH = "/api/restart"
AUDIO_PATH = "/api/audio"
PARAMS_PATH = "/api/params"

# The panel's microphone is sent as one request.  64 KB of s16 mono at
# 44.1 kHz is ~0.74 s; the panel flushes every ~0.5 s, so this is a ceiling
# on a single burst, not on a recording.  Over it the host refuses: it used to
# read the first 64 KB and answer `{"ok": true}` for audio it never heard
# (found 2026-10-31).
AUDIO_MAX_BYTES = 64 * 1024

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
<html lang="zh">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Animaculum</title>
<style>
:root {
  --bg: #080a0e;
  --bg2: #0c1017;
  --panel: #11161f;
  --panel2: #151b26;
  --line: #1e2634;
  --line2: #2a3446;
  --ink: #e9eef7;
  --dim: #8b96a8;
  --dim2: #5f6a7c;
  --accent: #5eead4;
  --accent2: #60a5fa;
  --warn: #f5b95f;
  --bad: #f07178;
  --good: #8ee08e;
}
* { box-sizing: border-box; }
html, body { height: 100%; }
body {
  margin: 0;
  padding: 0 0 40px;
  background:
    radial-gradient(1100px 500px at 12% -10%, rgba(94,234,212,.10), transparent 60%),
    radial-gradient(900px 460px at 92% 0%, rgba(96,165,250,.09), transparent 60%),
    linear-gradient(180deg, var(--bg2), var(--bg) 40%);
  color: var(--ink);
  font: 13px/1.55 -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
}
.wrap { max-width: 1560px; margin: 0 auto; padding: 0 26px; }
.top {
  position: sticky; top: 0; z-index: 20;
  display: flex; align-items: center; gap: 14px; flex-wrap: wrap;
  padding: 14px 0 12px; margin-bottom: 18px;
  border-bottom: 1px solid rgba(42,52,70,.7);
  background: rgba(8,10,14,.78);
  backdrop-filter: blur(14px);
}
.brand {
  width: 34px; height: 34px; border-radius: 10px;
  border: 1px solid rgba(94,234,212,.35);
  box-shadow: 0 0 0 3px rgba(94,234,212,.07);
  object-fit: cover;
}
h1 { font-size: 17px; font-weight: 650; margin: 0; letter-spacing: .2px; }
h1 .sub { display: block; font-size: 10px; font-weight: 500; letter-spacing: .16em;
          text-transform: uppercase; color: var(--dim2); margin-top: 2px; }
.top .spacer { flex: 1; }
.pill {
  padding: 4px 11px; border-radius: 999px; border: 1px solid var(--line2);
  font-size: 11px; letter-spacing: .08em; text-transform: uppercase;
  color: var(--dim); background: rgba(21,27,38,.8);
}
.pill.awake { color: #04201d; background: var(--accent); border-color: var(--accent);
              box-shadow: 0 0 18px rgba(94,234,212,.35); }
.pill.asleep { color: #0a0d12; background: #b7c0cf; border-color: #b7c0cf; }
.grid { display: grid; gap: 16px; grid-template-columns: repeat(12, minmax(0, 1fr)); }
.card {
  position: relative; overflow: hidden;
  background: linear-gradient(180deg, rgba(21,27,38,.92), rgba(14,18,26,.96));
  border: 1px solid var(--line); border-radius: 14px;
  padding: 18px 20px;
  box-shadow: 0 12px 30px rgba(0,0,0,.28), inset 0 1px 0 rgba(255,255,255,.03);
}
.card::before {
  content: ""; position: absolute; inset: 0 auto 0 0; width: 2px;
  background: linear-gradient(180deg, var(--accent), transparent 65%);
  opacity: .55;
}
.card h2 {
  font-size: 10.5px; letter-spacing: .16em; text-transform: uppercase;
  color: var(--dim2); margin: 0 0 14px; font-weight: 650;
  display: flex; align-items: center; gap: 8px;
}
.card h2::after {
  content: ""; flex: 1; height: 1px;
  background: linear-gradient(90deg, var(--line2), transparent);
}
.span3 { grid-column: span 3; } .span4 { grid-column: span 4; }
.span5 { grid-column: span 5; } .span6 { grid-column: span 6; }
.span8 { grid-column: span 8; } .span12 { grid-column: span 12; }
@media (max-width: 1180px) {
  .span3, .span4, .span5, .span6, .span8 { grid-column: span 12; }
}
.big { font-size: 26px; font-weight: 650; line-height: 1.05; letter-spacing: -.02em;
       font-variant-numeric: tabular-nums; }
.muted { color: var(--dim); }
.tiny { font-size: 11px; color: var(--dim2); }
.bar {
  height: 6px; border-radius: 999px; background: #1a2130; overflow: hidden;
  position: relative; margin: 7px 0 3px;
  box-shadow: inset 0 1px 2px rgba(0,0,0,.5);
}
.bar > i {
  display: block; height: 100%; width: 0; border-radius: 999px;
  background: linear-gradient(90deg, #2dd4bf, var(--accent));
  transition: width .25s ease;
}
.bar.warm > i { background: linear-gradient(90deg, #f59e0b, var(--warn)); }
.bar.hot > i  { background: linear-gradient(90deg, #ef4444, var(--bad)); }
.tick { position: absolute; top: -3px; bottom: -3px; width: 1px; background: #59657a; }
.row { display: flex; justify-content: space-between; align-items: baseline;
       gap: 10px; padding: 2px 0; }
.row span:first-child { color: var(--dim); font-size: 12px; }
.row span:last-child { font-variant-numeric: tabular-nums; }
canvas { width: 100%; height: 96px; display: block; border-radius: 10px;
         background: rgba(10,13,19,.55); }
table { width: 100%; border-collapse: collapse; }
td, th { text-align: left; padding: 6px 7px; border-bottom: 1px solid var(--line);
         font-size: 12px; }
tr:last-child td, tr:last-child th { border-bottom: none; }
th { color: var(--dim2); font-weight: 550; letter-spacing: .04em; }
tbody tr:hover { background: rgba(94,234,212,.035); }
button {
  font: inherit; font-size: 12.5px; padding: 8px 16px; border-radius: 9px;
  cursor: pointer; border: 1px solid var(--line2);
  background: linear-gradient(180deg, #1b2230, #151b26); color: var(--ink);
  transition: border-color .15s, background .15s, transform .05s;
}
button:hover { border-color: rgba(94,234,212,.5); background: #1c2534; }
button:active { transform: translateY(1px); }
button.warn { border-color: rgba(240,113,120,.45); color: #f6b3b7; }
button.warn:hover { background: rgba(240,113,120,.12); }
input {
  font: inherit; padding: 8px 10px; background: #0f141d; color: var(--ink);
  border: 1px solid var(--line2); border-radius: 9px; width: 280px;
}
input:focus { outline: none; border-color: rgba(94,234,212,.6);
              box-shadow: 0 0 0 3px rgba(94,234,212,.10); }
details { margin-top: 4px; }
summary { cursor: pointer; }
pre {
  background: #0b0f16; border: 1px solid var(--line); border-radius: 12px;
  padding: 12px; overflow: auto; max-height: 340px; color: #9fd3c4;
  font: 11.5px/1.5 ui-monospace, "Cascadia Mono", Consolas, monospace;
}
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%;
       background: var(--line2); margin-right: 7px; vertical-align: 1px; }
.dot.live { background: var(--accent); box-shadow: 0 0 8px rgba(94,234,212,.6); }
.dot.dead { background: var(--bad); }
.knobs { display: grid; grid-template-columns: 1fr 1fr; gap: 6px 34px; }
@media (max-width: 900px) { .knobs { grid-template-columns: 1fr; } }
.knobrow { display: flex; align-items: center; gap: 12px; padding: 4px 0; }
.kname { width: 140px; color: var(--dim); font-size: 12px; }
.knobrow input[type=range] {
  flex: 1; height: 4px; -webkit-appearance: none; appearance: none;
  background: #1a2130; border-radius: 999px; outline: none;
}
.knobrow input[type=range]::-webkit-slider-thumb {
  -webkit-appearance: none; width: 14px; height: 14px; border-radius: 50%;
  background: var(--accent); cursor: pointer; border: 2px solid #0a1216;
  box-shadow: 0 0 10px rgba(94,234,212,.45);
}
.knobrow input[type=range]::-moz-range-thumb {
  width: 14px; height: 14px; border-radius: 50%; background: var(--accent);
  cursor: pointer; border: 2px solid #0a1216;
}
.kval { width: 62px; text-align: right; font-variant-numeric: tabular-nums; }
.kunit { width: 24px; color: var(--dim2); font-size: 11px; }
.foot {
  max-width: 1560px; margin: 26px auto 0; padding: 16px 26px 0;
  border-top: 1px solid var(--line); display: flex; align-items: center;
  gap: 12px; color: var(--dim2); font-size: 11.5px;
}
.foot img { width: 22px; height: 22px; border-radius: 6px; }
.foot .spacer { flex: 1; }

</style>
</head>
<body>

<div class="top">
  <img class="brand" src="/assets/team-daydream.png" alt="Team Daydream"
       title="Team Daydream">
  <h1>Animaculum <span class="muted" style="font-size:11px;font-weight:400" data-i18n="subtitle">operator panel</span>
    <span class="muted" style="font-size:10px;font-weight:400;display:block" data-i18n="team">Team Daydream</span></h1>
  <span class="pill" id="state">—</span>
  <span class="muted" id="uptime">—</span>
  <span class="muted" id="note"></span>
  <span style="flex:1"></span>
  <button onclick="toggleLang()" id="langBtn">中文</button>
  <input id="token" type="password" data-i18n-ph="token.ph" placeholder="control token">
  <button onclick="saveToken()" data-i18n="token.save">Remember</button>
</div>

<div class="grid">

  <div class="card span4">
    <h2 data-i18n="rhythm">rhythm</h2>
    <div class="row">
      <div><span class="big" id="pressure">—</span> <span class="muted">/ 1.00</span></div>
      <div class="muted" id="thresholds">—</div>
    </div>
    <div class="bar" id="pressureBar"><i></i><span class="tick" data-side="lo"></span><span class="tick" data-side="hi"></span></div>
    <div class="muted" id="pressureHint">—</div>
    <canvas id="spark" width="600" height="120"></canvas>
    <div class="muted" data-i18n="rhythm.hint">pressure over the last few minutes</div>
  </div>

  <div class="card span4">
    <h2 data-i18n="body">body</h2>
    <div class="row"><span data-i18n="body.fatigue">fatigue</span><span id="fatigueV">—</span></div>
    <div class="bar warm" id="fatigueBar"><i></i></div>
    <div class="row"><span data-i18n="body.boredom">boredom</span><span id="boredomV">—</span></div>
    <div class="bar" id="boredomBar"><i></i></div>
    <div class="row"><span data-i18n="body.arousal">arousal</span><span id="arousalV">—</span></div>
    <div class="bar hot" id="arousalBar"><i></i></div>
    <div class="row"><span data-i18n="body.valence">valence</span><span id="valenceV">—</span></div>
    <div class="bar" id="valenceBar"><i></i></div>
    <div class="row"><span data-i18n="body.emotion">emotion</span><span id="emotionV">—</span></div>
    <div class="muted" id="bodyExtra">—</div>
  </div>

  <div class="card span4">
    <h2 data-i18n="voice">voice</h2>
    <div class="row">
      <div><span class="big" id="spoken">—</span> <span class="muted" data-i18n="voice.calls">calls</span></div>
      <div class="muted" id="lastCall">—</div>
    </div>
    <canvas id="callCanvas" width="420" height="72"></canvas>
    <div class="muted" id="callNotes">—</div>
    <table id="callTable" style="margin-top:8px">
      <tr><th data-i18n="voice.when">when</th><th data-i18n="voice.call">call</th>
          <th data-i18n="body.fatigue">fatigue</th><th data-i18n="body.boredom">boredom</th></tr>
    </table>
    <div class="muted" id="queueLine" style="margin-top:6px">—</div>
  </div>

  <div class="card span6">
    <h2 data-i18n="memory">memory</h2>
    <table>
      <tr><th data-i18n="mem.recorded">memorised</th><td id="recorded">—</td>
          <th data-i18n="mem.dropped">dropped (awake)</th><td id="dropped">—</td></tr>
      <tr><th data-i18n="mem.asleep">dropped (asleep)</th><td id="droppedAsleep">—</td>
          <th data-i18n="mem.recent">recent / capacity</th><td id="recent">—</td></tr>
      <tr><th data-i18n="mem.focus">focus</th><td id="focus">—</td>
          <th data-i18n="mem.episodes">episodes</th><td id="episodes">—</td></tr>
      <tr><th data-i18n="mem.events">events since sleep</th><td id="events">—</td>
          <th data-i18n="mem.sleeps">sleeps so far</th><td id="sleepCount">—</td></tr>
      <tr><th data-i18n="mem.load">load</th><td id="load">—</td>
          <th></th><td></td></tr>
    </table>
  </div>

  <div class="card span6">
    <h2 data-i18n="learn">learning &amp; senses</h2>
    <table>
      <tr><th data-i18n="learn.cats">categories seen</th><td id="categories">—</td>
          <th data-i18n="learn.patterns">patterns</th><td id="patterns">—</td></tr>
      <tr><th data-i18n="learn.sounds">sound categories</th><td id="sounds">—</td>
          <th data-i18n="learn.uplink">uplink received / rejected</th><td id="uplink">—</td></tr>
      <tr><th data-i18n="learn.words">word units</th><td id="wordUnits">—</td>
          <th data-i18n="learn.pairs">word links</th><td id="wordPairs">—</td></tr>
      <tr><th data-i18n="learn.key">key</th><td id="keyV">—</td>
          <th data-i18n="learn.streams">streams, this act</th><td id="streams">—</td></tr>
      <tr><th data-i18n="learn.awareness">awareness</th><td id="awareness">—</td>
          <th data-i18n="learn.load">sensory load</th><td id="senseLoad">—</td></tr>
    </table>
  </div>

  <div class="card span12">
    <h2 data-i18n="sleep">sleep ledger</h2>
    <table id="sleepTable">
      <tr><th data-i18n="voice.when">started</th><th data-i18n="sleep.reason">reason</th>
          <th data-i18n="sleep.state">state</th><th data-i18n="sleep.pressure">pressure</th>
          <th data-i18n="sleep.replayed">replayed</th><th data-i18n="sleep.promoted">promoted</th>
          <th data-i18n="sleep.forgotten">forgotten</th></tr>
    </table>
  </div>

  <div class="card span12">
    <h2 data-i18n="knobs">knobs - live</h2>
    <div class="knobs">
      <div class="knobrow"><span class="kname" data-i18n="knob.interval">capture interval</span>
        <input class="knob" data-name="capture_interval_ms" type="range"
               min="100" max="2000" step="50">
        <span class="kval" id="v_capture_interval_ms">—</span><span class="kunit">ms</span></div>
      <div class="knobrow"><span class="kname" data-i18n="knob.audio">audio idle</span>
        <input class="knob" data-name="audio_idle_ms" type="range"
               min="0" max="10000" step="250">
        <span class="kval" id="v_audio_idle_ms">—</span><span class="kunit">ms</span></div>
      <div class="knobrow"><span class="kname" data-i18n="knob.salience">min salience</span>
        <input class="knob" data-name="min_salience" type="range"
               min="0.05" max="0.9" step="0.01">
        <span class="kval" id="v_min_salience">—</span><span class="kunit"></span></div>
      <div class="knobrow"><span class="kname" data-i18n="knob.fatigue">fatigue gate</span>
        <input class="knob" data-name="fatigue_gate" type="range"
               min="0" max="0.6" step="0.01">
        <span class="kval" id="v_fatigue_gate">—</span><span class="kunit"></span></div>
      <div class="knobrow"><span class="kname" data-i18n="knob.tired">tired at</span>
        <input class="knob" data-name="voice_fatigue" type="range"
               min="0.1" max="0.9" step="0.01">
        <span class="kval" id="v_voice_fatigue">—</span><span class="kunit"></span></div>
      <div class="knobrow"><span class="kname" data-i18n="knob.recent">recent capacity</span>
        <input class="knob" data-name="recent_capacity" type="range"
               min="10" max="200" step="5">
        <span class="kval" id="v_recent_capacity">—</span><span class="kunit"></span></div>
    </div>
    <div class="muted" style="margin-top:8px" data-i18n="knobs.hint">
      host knobs apply on the next observation; device knobs are forwarded
      to the phone and apply on its next poll (frame size needs a restart).
    </div>
    <div class="muted" id="knobNote">—</div>
  </div>

  <div class="card span4" id="hostCard">
    <h2 data-i18n="host">host</h2>
    <div class="row"><span data-i18n="host.cpu">cpu</span><span id="cpuV">—</span></div>
    <div class="bar" id="cpuBar"><i></i></div>
    <div class="row"><span data-i18n="host.proc">this process</span><span id="procCpuV">—</span></div>
    <div class="bar" id="procCpuBar"><i></i></div>
    <div class="row"><span data-i18n="host.mem">memory</span><span id="memV">—</span></div>
    <div class="bar warm" id="memBar"><i></i></div>
    <div class="row"><span data-i18n="host.disk">disk</span><span id="diskV">—</span></div>
    <div class="bar" id="diskBar"><i></i></div>
    <div class="row"><span data-i18n="host.gpu">gpu</span><span id="gpuV">—</span></div>
    <div class="bar" id="gpuBar"><i></i></div>
    <div class="row"><span data-i18n="host.vram">vram</span><span id="vramV">—</span></div>
    <div class="bar warm" id="vramBar"><i></i></div>
    <div class="muted" id="gpuExtra">—</div>
    <div class="muted" id="hostExtra">—</div>
  </div>

  <div class="card span12">
    <h2 data-i18n="mic">microphone</h2>
    <div class="row" style="align-items:center;gap:12px;flex-wrap:wrap">
      <button id="micBtn" onclick="toggleMic()" data-i18n="mic.start">Start listening</button>
      <div class="bar" style="flex:1;min-width:180px"><i id="micLevel"></i></div>
      <span class="muted" id="micNote">—</span>
    </div>
    <div class="muted" style="margin-top:8px" data-i18n="mic.hint">
      The panel's microphone feeds the same ear as the phone: room tone is
      heard like everything else, and the memory gate decides what is kept.
      One second of sound per request.
    </div>
  </div>

  <div class="card span12">
    <h2 data-i18n="actions">actions</h2>
    <button onclick="act('/api/wake','wake')" data-i18n="btn.wake">Wake</button>
    <button onclick="act('/api/restart','restart')" data-i18n="btn.restart">Restart</button>
    <button class="warn" onclick="shutdown()" data-i18n="btn.stop">Stop</button>
    <span class="muted" id="actionNote"></span>
  </div>

  <div class="card span12">
    <details>
      <summary class="muted" data-i18n="raw">raw status</summary>
      <pre id="raw">no reading yet</pre>
    </details>
  </div>

</div>

<footer class="foot">
  <img src="/assets/team-daydream.png" alt="Team Daydream">
  <span>Team Daydream</span>
  <span class="spacer"></span>
  <span>project logo in design</span>
</footer>

<script>
const KEY = "animaculum.control.token";
const LANG_KEY = "animaculum.lang";
const $ = id => document.getElementById(id);
const history = [];
// The host's boot identity and uptime at the previous poll.  If the boot id
// changes (or, for an older host, uptime goes backwards) the process
// restarted and this tab holds a page from before it did - which is how a
// deploy left the panel showing the old project name (found 2026-10-31).
let bootId = null;
let upAt = null;

const I18N = {
  zh: {
    "subtitle": "操作面板",
    "rhythm": "节律", "rhythm.hint": "最近几分钟的睡压",
    "body": "身体", "body.fatigue": "疲劳", "body.boredom": "无聊",
    "body.arousal": "唤醒", "body.valence": "效价",
    "body.emotion": "情绪",
    "emotion.neutral": "平静", "emotion.joy": "喜悦", "emotion.anger": "愤怒",
    "emotion.fear": "恐惧", "emotion.sadness": "悲伤",
    "emotion.tenderness": "温柔", "emotion.surprise": "惊讶",
    "voice": "声音", "voice.calls": "次", "voice.when": "时间",
    "voice.call": "叫声", "voice.never": "还没说过话",
    "voice.waiting": "等待手机取走的命令：",
    "call.startle": "被吓到", "call.tired": "累了", "call.bored": "无聊",
    "why.startle": "刚才那下太快了", "why.tired": "累了",
    "why.bored": "没什么可看的",
    "memory": "记忆", "mem.recorded": "已记住", "mem.dropped": "丢弃（醒着）",
    "mem.asleep": "丢弃（睡着）", "mem.recent": "近期缓存 / 容量",
    "mem.focus": "焦点", "mem.episodes": "长期情节",
    "mem.events": "距上次整理的事件", "mem.sleeps": "整理次数",
    "mem.load": "负载",
    "learn": "学习与感官", "learn.cats": "见过的类别", "learn.patterns": "模式",
    "learn.sounds": "声音类别", "learn.uplink": "上行 收到 / 拒绝",
    "learn.words": "词单元", "learn.pairs": "词配对",
    "learn.key": "调性", "learn.streams": "本次声流",
    "mode.major": "大调", "mode.minor": "小调",
    "learn.awareness": "警觉", "learn.load": "感官负荷",
    "sleep": "睡眠账本", "sleep.reason": "原因", "sleep.state": "当时状态",
    "sleep.pressure": "睡压", "sleep.replayed": "重放",
    "sleep.promoted": "转存", "sleep.forgotten": "遗忘",
    "knobs": "参数 - 实时", "knob.interval": "采样间隔",
    "knob.audio": "音频间隔", "knob.salience": "显著度闸门",
    "knob.fatigue": "疲劳影响", "knob.tired": "何时叫累",
    "knob.recent": "近期容量",
    "knobs.hint": "主机参数下一次观测即生效；设备参数会转发给手机，下次轮询生效（分辨率需重新 Start）。",
    "host": "主机", "host.cpu": "CPU", "host.proc": "本进程",
    "host.mem": "内存", "host.disk": "磁盘", "host.cores": "核数 ",
    "host.gpu": "GPU", "host.vram": "显存", "host.gpu.none": "未检测到 GPU",
    "team": "Team Daydream",
    "host.up": "已开机 ",
    "mic": "麦克风", "mic.start": "开始收音", "mic.stop": "停止（静音）",
    "mic.on": "正在收音 · ", "mic.off": "已静音",
    "mic.denied": "麦克风被拒绝：",
    "mic.insecure": "这个页面不是安全上下文，浏览器禁止开麦。用 tailscale serve 开 HTTPS，或从 localhost 打开。",
    "mic.kept": "这一秒被记住了", "mic.silence": "安静，没到门槛",
    "mic.dull": "收到了，但没值得记的", "mic.failed": "发送失败：",
    "mic.hint": "面板的麦克风接进同一只耳朵：底噪也照样被听见，是否留下由记忆闸门决定，每秒一段。",
    "actions": "操作", "btn.wake": "唤醒", "btn.restart": "重启", "btn.stop": "停止",
    "raw": "原始状态", "token.ph": "控制令牌",
    "token.save": "记住",
    "state.awake": "清醒", "state.asleep": "睡着",
    "hint.awake": "清醒 —— 已持续 ", "hint.asleep": "睡眠中 —— 感官在跑，不记忆",
    "body.work": "工作量 ", "body.engaged": "投入 ",
    "up": "已运行 ", "live": "在线", "refused": "令牌被拒绝",
    "needtoken": "先粘贴控制令牌并点“记住”",
    "nohost": "主机没有响应：", "remembered": "令牌已记住",
    "applied": "已生效 ", "forwarded": "已发给设备 ",
    "refuse": "被拒绝：", "nochange": "无变化",
    "confirm": "让它存盘并退出？"
  },
  en: {
    "subtitle": "operator panel",
    "rhythm": "rhythm", "rhythm.hint": "pressure over the last few minutes",
    "body": "body", "body.fatigue": "fatigue", "body.boredom": "boredom",
    "body.arousal": "arousal", "body.valence": "valence",
    "body.emotion": "emotion",
    "emotion.neutral": "calm", "emotion.joy": "joy", "emotion.anger": "anger",
    "emotion.fear": "fear", "emotion.sadness": "sadness",
    "emotion.tenderness": "tenderness", "emotion.surprise": "surprise",
    "voice": "voice", "voice.calls": "calls", "voice.when": "when",
    "voice.call": "call", "voice.never": "never spoken",
    "voice.waiting": "commands waiting for the phone: ",
    "call.startle": "startle", "call.tired": "tired", "call.bored": "bored",
    "why.startle": "something moved faster than expected",
    "why.tired": "spent", "why.bored": "nothing worth looking at",
    "memory": "memory", "mem.recorded": "memorised",
    "mem.dropped": "dropped (awake)", "mem.asleep": "dropped (asleep)",
    "mem.recent": "recent / capacity", "mem.focus": "focus",
    "mem.episodes": "episodes", "mem.events": "events since sleep",
    "mem.sleeps": "sleeps so far",
    "mem.load": "load",
    "learn": "learning & senses", "learn.cats": "categories seen",
    "learn.patterns": "patterns", "learn.sounds": "sound categories",
    "learn.uplink": "uplink received / rejected",
    "learn.words": "word units", "learn.pairs": "word links",
    "learn.key": "key", "learn.streams": "streams, this act",
    "mode.major": "major", "mode.minor": "minor",
    "learn.awareness": "awareness", "learn.load": "sensory load",
    "sleep": "sleep ledger", "sleep.reason": "reason", "sleep.state": "state",
    "sleep.pressure": "pressure", "sleep.replayed": "replayed",
    "sleep.promoted": "promoted", "sleep.forgotten": "forgotten",
    "knobs": "knobs - live", "knob.interval": "capture interval",
    "knob.audio": "audio idle", "knob.salience": "min salience",
    "knob.fatigue": "fatigue gate", "knob.tired": "tired at",
    "knob.recent": "recent capacity",
    "knobs.hint": "host knobs apply on the next observation; device knobs are forwarded to the phone and apply on its next poll (frame size needs a restart).",
    "host": "host", "host.cpu": "cpu", "host.proc": "this process",
    "host.mem": "memory", "host.disk": "disk", "host.cores": "cores ",
    "host.gpu": "gpu", "host.vram": "vram", "host.gpu.none": "no GPU detected",
    "team": "Team Daydream",
    "host.up": "up ",
    "mic": "microphone", "mic.start": "Start listening",
    "mic.stop": "Stop (mute)", "mic.on": "listening at ", "mic.off": "muted",
    "mic.denied": "microphone refused: ",
    "mic.insecure": "Not a secure context: the browser will not open the microphone over plain HTTP. Use tailscale serve for HTTPS, or open the panel from localhost.",
    "mic.kept": "that second was kept", "mic.silence": "quiet, below the floor",
    "mic.dull": "heard, nothing worth keeping", "mic.failed": "send failed: ",
    "mic.hint": "The panel's microphone feeds the same ear as the phone: room tone is heard like everything else, and the memory gate decides what is kept. One second of sound per request.",
    "actions": "actions", "btn.wake": "Wake", "btn.restart": "Restart", "btn.stop": "Stop",
    "raw": "raw status", "token.ph": "control token",
    "token.save": "Remember",
    "state.awake": "awake", "state.asleep": "asleep",
    "hint.awake": "awake - ", "hint.asleep": "sleeping it off - senses on, nothing memorised",
    "body.work": "work ", "body.engaged": "engaged ",
    "up": "up ", "live": "live", "refused": "token refused",
    "needtoken": "paste the control token and press Remember",
    "nohost": "host not answering: ", "remembered": "token remembered",
    "applied": "applied ", "forwarded": "sent to device ",
    "refuse": "refused: ", "nochange": "no change",
    "confirm": "Let the bot save and exit?"
  }
};

let lang = localStorage.getItem(LANG_KEY) || "zh";
function t(key) {
  const table = I18N[lang] || I18N.en;
  return table[key] !== undefined ? table[key] : key;
}
function applyLang() {
  document.querySelectorAll("[data-i18n]").forEach(el => {
    el.textContent = t(el.dataset.i18n);
  });
  document.querySelectorAll("[data-i18n-ph]").forEach(el => {
    el.placeholder = t(el.dataset.i18nPh);
  });
  $("langBtn").textContent = lang === "zh" ? "EN" : "中文";
  document.documentElement.lang = lang === "zh" ? "zh" : "en";
}
function toggleLang() {
  lang = lang === "zh" ? "en" : "zh";
  localStorage.setItem(LANG_KEY, lang);
  applyLang();
  tick();
}

function token() { return localStorage.getItem(KEY) || ""; }
function saveToken() {
  localStorage.setItem(KEY, $("token").value.trim());
  $("note").textContent = t("remembered");
  tick();
}
function note(text) { $("note").textContent = text; }
function pct(x) { return Math.max(0, Math.min(1, x)) * 100; }
function setBar(id, value) { $(id).firstElementChild.style.width = pct(value) + "%"; }

function hum(seconds) {
  if (!isFinite(seconds)) return "—";
  if (seconds < 90) return Math.round(seconds) + "s";
  if (seconds < 5400) return Math.round(seconds / 60) + "m";
  return (seconds / 3600).toFixed(1) + "h";
}

function drawSpark() {
  const c = $("spark"), ctx = c.getContext("2d");
  const w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  if (history.length < 2) return;
  ctx.strokeStyle = "#2b2f37"; ctx.lineWidth = 1;
  for (const v of [0.25, 0.5, 0.75]) {
    ctx.beginPath(); ctx.moveTo(0, h - v * h); ctx.lineTo(w, h - v * h); ctx.stroke();
  }
  ctx.strokeStyle = "#7fd1c1"; ctx.lineWidth = 2;
  ctx.beginPath();
  history.forEach((v, i) => {
    const x = (i / (history.length - 1)) * w;
    const y = h - Math.max(0, Math.min(1, v)) * h;
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
}

function drawCall(notes) {
  // A vowel is two resonances, not a stack of partials (Fant 1960): F1 low
  // and F2 higher, drawn on a log frequency axis.  The pair is what the ear
  // that learned the sound listens for.
  const c = $("callCanvas"), ctx = c.getContext("2d");
  const w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  if (!notes || !notes.f1) return;
  const low = 80, high = 3600;
  [["f1", "rgba(127,209,193,"], ["f2", "rgba(209,193,127,"]].forEach(
    ([key, tone]) => {
      const hz = notes[key] || 0;
      if (hz <= 0) return;
      const y = h - (Math.log(hz / low) / Math.log(high / low)) * (h - 8) - 4;
      ctx.fillStyle = tone + "1)";
      ctx.fillRect(0, y, w, 4);
      ctx.fillStyle = tone + ".18)";
      ctx.fillRect(0, y, w, h - y);
    });
}

function fill(j) {
  $("state").textContent = t("state." + j.state);
  $("state").className = "pill " + j.state;
  $("uptime").textContent = t("up") + hum(j.uptime_s);
  $("pressure").textContent = (j.pressure ?? 0).toFixed(3);
  $("thresholds").textContent = "≥" + j.thresholds[0].toFixed(3) + " / ≤" +
    j.thresholds[1].toFixed(3);
  setBar("pressureBar", j.pressure);
  const bar = $("pressureBar");
  bar.querySelector('[data-side="hi"]').style.left = pct(j.thresholds[0]) + "%";
  bar.querySelector('[data-side="lo"]').style.left = pct(j.thresholds[1]) + "%";
  $("pressureHint").textContent = j.state === "asleep"
    ? t("hint.asleep")
    : t("hint.awake") + hum(j.state_duration_s ?? j.awake_seconds);

  const b = j.body || {};
  $("fatigueV").textContent = (b.fatigue ?? 0).toFixed(2);
  $("boredomV").textContent = (b.boredom ?? 0).toFixed(2);
  $("arousalV").textContent = (b.arousal ?? 0).toFixed(2);
  $("valenceV").textContent = (b.valence ?? 0.5).toFixed(2);
  $("emotionV").textContent = b.emotion
    ? t("emotion." + b.emotion) +
      (typeof b.emotion_confidence === "number"
        ? " (" + b.emotion_confidence.toFixed(2) + ")" : "")
    : "—";
  setBar("fatigueBar", b.fatigue ?? 0);
  setBar("boredomBar", b.boredom ?? 0);
  setBar("arousalBar", b.arousal ?? 0);
  setBar("valenceBar", b.valence ?? 0.5);
  $("bodyExtra").textContent = t("body.work") + (b.work_units ?? 0) +
    " · " + t("body.engaged") + (b.engaged_count ?? 0);

  const v = j.voice || {};
  $("spoken").textContent = v.spoken ?? 0;
  $("lastCall").textContent = v.last
    ? t("call." + v.last) + " · " + new Date(v.at * 1000).toLocaleTimeString()
    : t("voice.never");
  $("queueLine").textContent = t("voice.waiting") + (j.commands_pending ?? 0);

  const calls = (v.log || []).slice().reverse();
  drawCall(calls.length ? calls[0].notes : null);
  $("callNotes").textContent = calls.length
    ? t("why." + calls[0].call) + " · " + (calls[0].fatigue ?? 0) +
      " · " + (calls[0].boredom ?? 0)
    : t("voice.never");
  const ct = $("callTable");
  while (ct.rows.length > 1) ct.deleteRow(1);
  calls.slice(0, 5).forEach(c => {
    const row = ct.insertRow();
    [new Date(c.t * 1000).toLocaleTimeString(), t("call." + c.call),
     c.fatigue?.toFixed(2), c.boredom?.toFixed(2)].forEach(x => {
      row.insertCell().textContent = (x === undefined) ? "—" : x;
    });
  });

  $("recorded").textContent = j.total_recorded;
  $("dropped").textContent = j.total_dropped;
  $("droppedAsleep").textContent = j.total_dropped_asleep;
  $("recent").textContent = j.recent + " / " + j.recent_capacity;
  const load = j.recent / Math.max(1, j.recent_capacity);
  $("load").textContent = load.toFixed(1) + "×  (effective age ×" +
    (1 + load).toFixed(1) + ")";
  $("focus").textContent = j.consciousness + " / " + j.conscious_capacity;
  $("episodes").textContent = j.episodes;
  $("events").textContent = j.events_since_sleep;
  $("sleepCount").textContent = j.sleep_count;

  $("categories").textContent = j.senses?.seeing?.unique_objects ?? "—";
  $("patterns").textContent = j.learning?.patterns_learned ?? "—";
  $("sounds").textContent = j.senses?.hearing?.sound_categories ?? "—";
  $("wordUnits").textContent = j.words?.units ?? "—";
  $("wordPairs").textContent = j.words?.associations ?? "—";
  const hearing = j.senses?.hearing || {};
  $("keyV").textContent = (hearing.mode && hearing.key)
    ? t("mode." + hearing.mode) + " " + hearing.key
    : "—";
  $("streams").textContent = hearing.streams_this_act ?? "—";
  $("uplink").textContent = j.uplink
    ? j.uplink.received + " / " + j.uplink.rejected
    : "off";
  $("awareness").textContent = (j.senses?.awareness_level ?? 0).toFixed(2);
  $("senseLoad").textContent = (j.senses?.sensory_load ?? 0).toFixed(2);

  const table = $("sleepTable");
  while (table.rows.length > 1) table.deleteRow(1);
  (j.sleep_recent || []).slice().reverse().forEach(r => {
    const row = table.insertRow();
    [r.started?.replace("T", " "), r.reason,
     r.state ? t("state." + r.state) : "—",
     r.pressure?.toFixed(3), r.replayed, r.promoted,
     r.dropped_below_threshold].forEach(v2 => {
      const cell = row.insertCell();
      cell.textContent = (v2 === undefined || v2 === null) ? "—" : v2;
    });
  });

  $("raw").textContent = JSON.stringify(j, null, 2);

  const h = j.hardware;
  if (!h || !h.available) {
    $("hostCard").style.display = "none";
  } else {
    $("hostCard").style.display = "";
    const cpu = h.cpu_percent ?? 0;
    $("cpuV").textContent = cpu.toFixed(1) + "%";
    setBar("cpuBar", cpu / 100);
    const p = h.process || {};
    $("procCpuV").textContent = (p.cpu_percent ?? 0).toFixed(1) + "%";
    setBar("procCpuBar", (p.cpu_percent ?? 0) / 100);
    const m = h.memory || {};
    $("memV").textContent = (m.used_gb ?? 0) + " / " + (m.total_gb ?? 0) + " GB";
    setBar("memBar", (m.percent ?? 0) / 100);
    const d = h.disk || {};
    $("diskV").textContent = (d.free_gb ?? 0) + " GB free";
    setBar("diskBar", (d.percent ?? 0) / 100);
    const g = j.gpu || {};
    if (g.available) {
      $("gpuV").textContent = g.name + "  " + (g.util_percent ?? 0).toFixed(0) + "%";
      setBar("gpuBar", (g.util_percent ?? 0) / 100);
      const used = (g.memory_used_mb ?? 0) / 1024;
      const total = (g.memory_total_mb ?? 0) / 1024;
      $("vramV").textContent = used.toFixed(1) + " / " + total.toFixed(1) + " GB";
      setBar("vramBar", (g.memory_percent ?? 0) / 100);
      const bits = [];
      if (g.temperature_c != null) bits.push(g.temperature_c + " °C");
      if (g.power_w != null) bits.push(g.power_w + " W");
      $("gpuExtra").textContent = bits.join(" · ");
    } else {
      $("gpuV").textContent = t("host.gpu.none");
      $("vramV").textContent = "—";
      setBar("gpuBar", 0);
      setBar("vramBar", 0);
      $("gpuExtra").textContent = "";
    }
    $("hostExtra").textContent =
      "proc " + (p.rss_mb ?? 0) + " MB · " + (p.threads ?? 0) + " threads · " +
      t("host.cores") + (h.cpu_count ?? "?") + " · " + t("host.up") +
      hum(h.host_uptime_s ?? 0);
  }

  syncKnobs(j.params);
}

async function tick() {
  if (!token()) { note(t("needtoken")); return; }
  try {
    const r = await fetch("/api/status", { headers: { Authorization: "Bearer " + token() } });
    if (r.status === 401) { note(t("refused")); return; }
    const j = await r.json();
    // A restarted host serves a new page; an open tab keeps the old one until
    // it is reloaded, so the panel would show the previous deploy's name and
    // controls.  boot_id is the direct signal; uptime going backwards is the
    // fallback for a host from before 2026-10-31.  Five seconds of slack so
    // two polls cannot fight each other.
    if (typeof j.boot_id === "string") {
      if (bootId !== null && j.boot_id !== bootId) { location.reload(); return; }
      bootId = j.boot_id;
    }
    if (typeof j.uptime_s === "number") {
      if (upAt !== null && j.uptime_s + 5 < upAt) { location.reload(); return; }
      upAt = j.uptime_s;
    }
    fill(j);
    history.push(j.pressure);
    if (history.length > 180) history.shift();
    drawSpark();
    note(t("live"));
  } catch (e) {
    note(t("nohost") + e);
  }
}

async function setParam(name, value) {
  try {
    const body = {};
    body[name] = Number(value);
    const r = await fetch("/api/params", {
      method: "POST",
      headers: { Authorization: "Bearer " + token(),
                 "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    const answer = await r.json();
    const parts = [];
    if (answer.applied && answer.applied[name] !== undefined)
      parts.push(t("applied") + answer.applied[name]);
    if (answer.forwarded && answer.forwarded[name] !== undefined)
      parts.push(t("forwarded") + answer.forwarded[name]);
    if (answer.rejected && answer.rejected[name])
      parts.push(t("refuse") + answer.rejected[name]);
    $("knobNote").textContent = name + ": " + (parts.join(", ") || t("nochange"));
    localStorage.setItem("knob." + name, value);
  } catch (e) {
    $("knobNote").textContent = name + " ✗ " + e;
  }
}

function syncKnobs(params) {
  if (!params) return;
  document.querySelectorAll(".knob").forEach(el => {
    const name = el.dataset.name;
    if (document.activeElement === el) return;
    const value = params[name];
    if (value === undefined || value === null) return;
    el.value = value;
    const out = $("v_" + name);
    if (out) out.textContent = el.value;
  });
}

document.querySelectorAll(".knob").forEach(el => {
  const name = el.dataset.name;
  const stored = localStorage.getItem("knob." + name);
  if (stored !== null) el.value = stored;
  const out = $("v_" + name);
  if (out) out.textContent = el.value;
  el.addEventListener("input", () => { if (out) out.textContent = el.value; });
  el.addEventListener("change", () => setParam(name, el.value));
});

async function act(path, label) {
  try {
    const r = await fetch(path, { method: "POST",
      headers: { Authorization: "Bearer " + token() } });
    $("actionNote").textContent = label + ": " + JSON.stringify(await r.json());
    setTimeout(tick, 400);
  } catch (e) {
    $("actionNote").textContent = label + " ✗ " + e;
  }
}
function shutdown() {
  if (confirm(t("confirm"))) act("/api/stop", "stop");
}

const mic = { stream: null, ctx: null, node: null, buffer: [], length: 0, rate: 44100 };

async function toggleMic() {
  if (mic.stream) { stopMic(); return; }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    $("micNote").textContent = t("mic.insecure");
    return;
  }
  try {
    mic.stream = await navigator.mediaDevices.getUserMedia({
      audio: { channelCount: 1, echoCancellation: false,
               noiseSuppression: false, autoGainControl: false },
    });
    mic.ctx = new (window.AudioContext || window.webkitAudioContext)();
    mic.rate = mic.ctx.sampleRate;
    const source = mic.ctx.createMediaStreamSource(mic.stream);
    mic.node = mic.ctx.createScriptProcessor(4096, 1, 1);
    mic.buffer = [];
    mic.length = 0;
    mic.node.onaudioprocess = event => {
      const data = event.inputBuffer.getChannelData(0);
      let sum = 0;
      for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
      const rms = Math.sqrt(sum / data.length);
      $("micLevel").style.width = Math.min(100, rms * 400) + "%";
      mic.buffer.push(new Float32Array(data));
      mic.length += data.length;
      if (mic.length >= mic.rate) flushMic();
    };
    source.connect(mic.node);
    mic.node.connect(mic.ctx.destination);
    $("micBtn").textContent = t("mic.stop");
    $("micNote").textContent = t("mic.on") + Math.round(mic.rate) + " Hz";
  } catch (e) {
    $("micNote").textContent = t("mic.denied") + e;
  }
}

function stopMic() {
  if (mic.node) { mic.node.disconnect(); mic.node.onaudioprocess = null; }
  if (mic.stream) mic.stream.getTracks().forEach(track => track.stop());
  if (mic.ctx && mic.ctx.close) mic.ctx.close();
  mic.stream = null; mic.ctx = null; mic.node = null;
  mic.buffer = []; mic.length = 0;
  $("micLevel").style.width = "0%";
  $("micBtn").textContent = t("mic.start");
  $("micNote").textContent = t("mic.off");
}

async function flushMic() {
  const total = mic.length;
  const pcm = new Int16Array(total);
  let offset = 0;
  for (const chunk of mic.buffer) {
    for (let i = 0; i < chunk.length && offset < total; i++) {
      const v = Math.max(-1, Math.min(1, chunk[i]));
      pcm[offset++] = v < 0 ? v * 0x8000 : v * 0x7fff;
    }
  }
  mic.buffer = [];
  mic.length = 0;
  try {
    const r = await fetch("/api/audio", {
      method: "POST",
      headers: { Authorization: "Bearer " + token(),
                 "Content-Type": "audio/pcm",
                 "X-Sample-Rate": String(Math.round(mic.rate)) },
      body: pcm.buffer,
    });
    const answer = await r.json();
    if (answer.recorded) $("micNote").textContent = t("mic.kept");
    else if (answer.silence) $("micNote").textContent = t("mic.silence");
    else $("micNote").textContent = t("mic.dull");
  } catch (e) {
    $("micNote").textContent = t("mic.failed") + e;
  }
}

applyLang();
$("token").value = token();
tick();
setInterval(tick, 2000);
</script>
</body>
</html>
"""


# --- the server ------------------------------------------------------------

class _Handler(BaseHTTPRequestHandler):
    server_version = "AnimaculumControl/1"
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
        if path == TEAM_LOGO:
            try:
                with open(os.path.join(ASSET_ROOT, "team-daydream.png"),
                          "rb") as handle:
                    blob = handle.read()
                self.send_response(200)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Length", str(len(blob)))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                self.wfile.write(blob)
                return
            except OSError:
                return self._send(404, {"ok": False, "error": "not found"})
        return self._send(404, {"ok": False, "error": "not found"})

    # -- POST --------------------------------------------------------------

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        if path not in (WAKE_PATH, STOP_PATH, PARAMS_PATH, RESTART_PATH,
                        AUDIO_PATH):
            return self._send(404, {"ok": False, "error": "not found"})
        if not self._bearer_ok():
            return self._send(401, {"ok": False, "error": "unauthorised"})

        length = int(self.headers.get("Content-Length") or 0)
        if path == AUDIO_PATH and length > AUDIO_MAX_BYTES:
            # Refuse instead of truncating: a client that sends two seconds
            # must not be told the whole thing was heard.
            self.close_connection = True
            return self._send(413, {"ok": False, "error": "audio too large",
                                    "max_bytes": AUDIO_MAX_BYTES,
                                    "received_bytes": length})
        body = b""
        if length:
            body = self.rfile.read(min(length, AUDIO_MAX_BYTES))

        try:
            if path == WAKE_PATH:
                return self._send(200, self.server.control_wake())
            if path == STOP_PATH:
                return self._send(200, self.server.control_stop())
            if path == RESTART_PATH:
                # Same mechanism as Stop: the supervisor (run_host.bat) brings
                # it back in five seconds.  Saying "restart" instead of "stop"
                # is for the operator, not for the process.
                return self._send(200, self.server.control_restart())

            if path == AUDIO_PATH:
                # The panel's microphone, fed into the same ear the phone
                # uses.  It is an observation, not a command: it goes through
                # host ingest, so the silence floor and the memory gate apply
                # exactly as they do to a device.
                if self.server.control_audio is None:
                    return self._send(404, {"ok": False, "error": "no audio"})
                try:
                    rate = int(self.headers.get("X-Sample-Rate") or 44100)
                except ValueError:
                    rate = 44100
                if not body:
                    return self._send(400, {"ok": False, "error": "empty body"})
                if len(body) % 2:
                    return self._send(400, {"ok": False, "error": "odd byte count"})
                return self._send(200, self.server.control_audio(body, rate))

            # CAP-10: the operator changes a parameter while it runs.
            if self.server.control_params is None:
                return self._send(404, {"ok": False, "error": "no parameters"})
            try:
                changes = json.loads(body.decode("utf-8")) if body else {}
            except (ValueError, UnicodeDecodeError):
                return self._send(400, {"ok": False, "error": "bad json"})
            if not isinstance(changes, dict):
                return self._send(400, {"ok": False, "error": "wanted an object"})
            return self._send(200, self.server.control_params(changes))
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

    def __init__(self, status, wake, stop, params=None, restart=None,
                 audio=None, bind="0.0.0.0",
                 port=8766, token=""):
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
        # Optional so that a caller without live parameters (the tests) still
        # works; without it, /api/params answers 404.
        self._params = params
        self._restart = restart or stop
        self._audio = audio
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
        httpd.control_params = self._params
        httpd.control_token = self.token
        httpd.control_wake = self._wake
        httpd.control_stop = self._stop_after_response
        httpd.control_restart = self._restart_after_response
        httpd.control_audio = self._audio
        self._httpd = httpd
        self._thread = threading.Thread(
            target=lambda: httpd.serve_forever(poll_interval=0.05),
            name="control", daemon=True)
        self._thread.start()
        return httpd.server_address[:2]

    def _stop_after_response(self):
        """Answer first, stop second - with enough gap for the answer to arrive."""
        threading.Thread(target=self._leave, args=(self._stop,),
                         name="control-stop", daemon=True).start()
        return {"ok": True, "stopping": True}

    def _restart_after_response(self):
        """
        Answer first, then leave so the supervisor can start a fresh process.

        A restart is not a special power: the process cannot replace itself
        from inside, so it exits and whatever keeps it alive (run_host.bat on
        the server) brings it back.  Saying "restarting" is honest only
        because that supervisor exists.
        """
        threading.Thread(target=self._leave, args=(self._restart,),
                         name="control-restart", daemon=True).start()
        return {"ok": True, "restarting": True}

    @staticmethod
    def _leave(action):
        """
        Wait a moment, then go.

        The reply is written by the handler on its own thread, and closing
        the server socket can cut a body that has not been read yet.  Four
        hundred milliseconds is invisible to a person and enough for a
        browser or curl to finish reading `{"restarting": true}`.
        """
        time.sleep(0.4)
        action()

    def stop(self):
        httpd = self._httpd
        if httpd is None:
            return
        httpd.shutdown()
        httpd.server_close()
        self._httpd = None
        self._thread = None
