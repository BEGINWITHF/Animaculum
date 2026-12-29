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
WORLD_PATH = "/api/world.jpg"
PARAMS_PATH = "/api/params"
VOICE_PATH = "/api/voice"
VOICE_LAB_PATH = "/api/voice-lab"

# The panel's microphone is sent as one request.  One second of s16 mono at
# 48 kHz is 96,000 bytes, and the panel flushes every half second (~48 KB),
# so 128 KiB covers a full second with room to spare.  This is a ceiling on
# a single burst, not on a recording.  Over it the host refuses: it used to
# read the first 64 KB and answer `{"ok": true}` for audio it never heard
# (found 2026-10-31).  It was 64 KiB until 2026-11-01, which is *less* than
# one second at 48 kHz - every full flush was refused with 413 and the panel
# reported that refusal as "nothing worth keeping".
AUDIO_MAX_BYTES = 128 * 1024

# How much of an over-limit body is read and thrown away before answering:
# enough for a normal client to finish writing and read the 413, small enough
# that a hostile one cannot make the host swallow a stream for free.
AUDIO_DRAIN_BYTES = 1024 * 1024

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
<style>:root {
  --bg: #0a0a0a;
  --panel: #141414;
  --panel2: #1a1a1a;
  --line: #2a2a2a;
  --line2: #3d3d3d;
  --ink: #f2f2f2;
  --dim: #a6a6a6;
  --dim2: #707070;
  --accent: #ffffff;
  --accent2: #bfbfbf;
  --warn: #c9c9c9;
  --bad: #e5484d;
  --good: #e8e8e8;
}
* { box-sizing: border-box; }
html, body { height: 100%; }
body {
  margin: 0;
  padding: 0 0 40px;
  background: var(--bg);
  color: var(--ink);
  font: 13px/1.55 -apple-system, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  -webkit-font-smoothing: antialiased;
}
.wrap { max-width: 1560px; margin: 0 auto; padding: 0 26px; }
.top {
  position: sticky; top: 0; z-index: 20;
  display: flex; align-items: center; gap: 14px; flex-wrap: wrap;
  padding: 14px 0 12px; margin-bottom: 18px;
  border-bottom: 2px solid var(--line2);
  background: var(--bg);
}
.brand {
  width: 34px; height: 34px;
  border: 1px solid var(--line2);
  object-fit: cover;
  filter: grayscale(1) contrast(1.05);
}
h1 { font-size: 17px; font-weight: 650; margin: 0; letter-spacing: .2px; }
h1 .sub { display: block; font-size: 10px; font-weight: 500; letter-spacing: .16em;
          text-transform: uppercase; color: var(--dim2); margin-top: 2px; }
.top .spacer { flex: 1; }
.pill {
  display: inline-flex; align-items: center; gap: 7px;
  padding: 4px 10px; border: 1px solid var(--line2);
  font-size: 11px; letter-spacing: .08em; text-transform: uppercase;
  color: var(--dim); background: var(--panel);
}
.pill.awake { color: var(--bg); background: var(--ink); border-color: var(--ink); }
.pill.asleep { color: var(--ink); background: var(--panel2); border-color: var(--line2); }
.pill svg { width: 14px; height: 14px; flex: 0 0 auto;
            stroke: currentColor; fill: none; stroke-width: 1.7;
            stroke-linecap: round; stroke-linejoin: round; }
.pill .ic-asleep { display: none; }
.pill.asleep .ic-awake { display: none; }
.pill.asleep .ic-asleep { display: block; }
.pill.awake .ic-awake { animation: breathe 2.6s ease-in-out infinite; }
.pill.asleep .ic-asleep { animation: breathe 5.5s ease-in-out infinite; }
.grid { display: grid; gap: 16px; grid-template-columns: repeat(12, minmax(0, 1fr)); }
.card {
  position: relative; overflow: hidden;
  background: var(--panel);
  border: 1px solid var(--line);
  padding: 18px 20px;
}
.card::before {
  content: ""; position: absolute; inset: 0 auto 0 0; width: 3px;
  background: var(--ink);
  opacity: .85;
}
.card h2 {
  font-size: 10.5px; letter-spacing: .16em; text-transform: uppercase;
  color: var(--dim2); margin: 0 0 14px; font-weight: 650;
  display: flex; align-items: center; gap: 8px;
}
.card h2 .ico {
  width: 14px; height: 14px; flex: 0 0 auto; color: var(--dim2);
  stroke: currentColor; fill: none; stroke-width: 1.7;
  stroke-linecap: round; stroke-linejoin: round;
}
.card h2 .ico.on, .card h2 .ico.talking, .card h2 .ico.seen { color: var(--ink); }
.card h2::after {
  content: ""; flex: 1; order: 1; height: 1px;
  background: var(--line);
}
/* The line fills the middle, so the section's "i" sits at the far right. */
.card h2 .info {
  order: 2; flex: none; margin: 0 0 0 6px;
  width: 15px; height: 15px; font-size: 10px;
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
  height: 6px; background: var(--line); overflow: hidden;
  position: relative; margin: 7px 0 3px;
}
.bar > i {
  display: block; height: 100%; width: 0;
  background: var(--ink);
  transition: width .25s ease;
}
.bar.warm > i { background: var(--dim); }
.bar.hot > i  { background: var(--accent2); }
.tick { position: absolute; top: -3px; bottom: -3px; width: 1px; background: var(--dim2); }
.row { display: flex; justify-content: space-between; align-items: baseline;
       gap: 10px; padding: 2px 0; }
.row span:first-child { color: var(--dim); font-size: 12px; }
.row span:last-child { font-variant-numeric: tabular-nums; }
canvas { width: 100%; height: 96px; display: block;
         border: 1px solid var(--line); background: var(--panel2); }
canvas.chart { height: 132px; }
canvas.chart.small { height: 104px; }
.trend-grid {
  display: grid; grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 16px 20px;
}
@media (max-width: 1180px) {
  .trend-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 720px) {
  .trend-grid { grid-template-columns: 1fr; }
}
.trend { min-width: 0; }
.legend {
  display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
  margin: 0 0 6px; color: var(--dim2); font-size: 11px;
}
.legend span { white-space: nowrap; }
.legend i {
  display: inline-block; width: 14px; height: 0;
  border-top: 2px solid var(--ink); margin-right: 5px;
  vertical-align: middle;
}
.legend i.dim { border-color: var(--dim); }
.legend i.dash { border-top-style: dashed; }
.legend i.dot { border-top-style: dotted; }
.diag { display: grid; grid-template-columns: 1fr 1fr; gap: 0 26px; }
@media (max-width: 900px) { .diag { grid-template-columns: 1fr; } }
.diag .row span:last-child { text-align: right; }
table { width: 100%; border-collapse: collapse; }
td, th { text-align: left; padding: 6px 7px; border-bottom: 1px solid var(--line);
         font-size: 12px; }
tr:last-child td, tr:last-child th { border-bottom: none; }
th { color: var(--dim2); font-weight: 550; letter-spacing: .04em; }
tbody tr:hover { background: var(--panel2); }
button {
  font: inherit; font-size: 12.5px; padding: 8px 16px;
  cursor: pointer; border: 1px solid var(--line2);
  background: var(--panel2); color: var(--ink);
  transition: border-color .15s, background .15s;
}
button:hover { border-color: var(--ink); background: #202020; }
button:active { background: #282828; }
button.warn { border-color: var(--bad); color: var(--ink); }
button.warn:hover { background: var(--bad); border-color: var(--bad); color: #0a0a0a; }
input {
  font: inherit; padding: 8px 10px; background: var(--bg); color: var(--ink);
  border: 1px solid var(--line2); width: 280px;
}
input:focus { outline: 1px solid var(--ink); outline-offset: 1px;
              border-color: var(--ink); }
details { margin-top: 4px; }
summary { cursor: pointer; }
pre {
  background: var(--bg); border: 1px solid var(--line);
  padding: 12px; overflow: auto; max-height: 340px; color: #d0d0d0;
  font: 11.5px/1.5 ui-monospace, "Cascadia Mono", Consolas, monospace;
}
.dot { display: inline-block; width: 8px; height: 8px; border-radius: 50%;
       background: var(--line2); margin-right: 7px; vertical-align: 1px; }
.dot.live { background: var(--ink); animation: blink 2.2s ease-in-out infinite; }
.dot.dead { background: var(--bad); }
.knobs { display: grid; grid-template-columns: 1fr 1fr; gap: 6px 34px; }
@media (max-width: 900px) { .knobs { grid-template-columns: 1fr; } }
.knobrow { display: flex; align-items: center; gap: 12px; padding: 4px 0; }
.kname { width: 140px; color: var(--dim); font-size: 12px; }
.knobrow input[type=range] {
  flex: 1; height: 4px; -webkit-appearance: none; appearance: none;
  background: var(--line); outline: none;
}
.knobrow input[type=range]::-webkit-slider-thumb {
  -webkit-appearance: none; width: 12px; height: 16px;
  background: var(--ink); cursor: pointer; border: 1px solid var(--bg);
}
.knobrow input[type=range]::-moz-range-thumb {
  width: 12px; height: 16px; background: var(--ink);
  cursor: pointer; border: 1px solid var(--bg);
}
.kval { width: 62px; text-align: right; font-variant-numeric: tabular-nums; }
.kunit { width: 24px; color: var(--dim2); font-size: 11px; }
/* One info button per knob.  The tooltip is a single fixed element, because
   the cards clip their own overflow and a CSS ::after would be cut off. */
.info {
  flex: none; width: 15px; height: 15px; padding: 0; margin-left: -4px;
  border: 1px solid var(--line2); border-radius: 50%;
  background: transparent; color: var(--dim2);
  font: 10px/13px ui-monospace, SFMono-Regular, Consolas, monospace;
  text-align: center; cursor: help;
}
.info:hover, .info:focus {
  color: var(--ink); border-color: var(--ink); outline: none;
}
.tipbox {
  position: fixed; z-index: 60; display: none; max-width: 280px;
  padding: 8px 10px; background: var(--bg); color: var(--ink);
  border: 1px solid var(--ink); font-size: 12px; line-height: 1.45;
  pointer-events: none; white-space: normal;
}
.tipbox.on { display: block; }
.worldimg {
  width: 100%; max-width: 640px; display: block; margin: 0 auto;
  border: 1px solid var(--line); image-rendering: pixelated;
}
.device-line {
  display: flex; align-items: center; gap: 8px;
  margin-top: 10px; color: var(--dim2); font-size: 11px;
}
.device-line .ico {
  width: 14px; height: 14px; flex: 0 0 auto;
  stroke: currentColor; fill: none; stroke-width: 1.7;
  stroke-linecap: round; stroke-linejoin: round;
}
.device-line .ico.seen { color: var(--ink); animation: breathe 2s ease-in-out infinite; }
.foot {
  max-width: 1560px; margin: 26px auto 0; padding: 16px 26px 0;
  border-top: 1px solid var(--line); display: flex; align-items: center;
  gap: 12px; color: var(--dim2); font-size: 11.5px;
}
.foot img { width: 22px; height: 22px; filter: grayscale(1); }
.foot .spacer { flex: 1; }

@keyframes breathe {
  0%, 100% { opacity: 1; }
  50% { opacity: .35; }
}
@keyframes blink {
  0%, 100% { opacity: 1; }
  50% { opacity: .45; }
}
@keyframes dash {
  to { stroke-dashoffset: -20; }
}
@keyframes wave {
  0%, 100% { opacity: .25; }
  50% { opacity: 1; }
}
body.awake .ico-trace {
  stroke-dasharray: 4 4;
  animation: dash 2.2s linear infinite;
}
.ico-voice.talking .wave { animation: wave 1.1s ease-in-out infinite; }
.ico-voice.talking .wave:nth-of-type(2) { animation-delay: .18s; }
.ico-mic.on { animation: breathe 1.4s ease-in-out infinite; }
</style>
</head>
<body>

<div class="top">
  <img class="brand" src="/assets/team-daydream.png" alt="Team Daydream"
       title="Team Daydream">
  <h1>Animaculum <span class="muted" style="font-size:11px;font-weight:400" data-i18n="subtitle">operator panel</span>
    <span class="muted" style="font-size:10px;font-weight:400;display:block" data-i18n="team">Team Daydream</span></h1>
  <span class="pill" id="state">
    <svg class="ic-awake" viewBox="0 0 24 24" aria-hidden="true"><path d="M2.5 12s3.5-6 9.5-6 9.5 6 9.5 6-3.5 6-9.5 6S2.5 12 2.5 12Z"/><circle cx="12" cy="12" r="2.8"/></svg>
    <svg class="ic-asleep" viewBox="0 0 24 24" aria-hidden="true"><path d="M20 14.2A8.2 8.2 0 0 1 9.8 4a8.2 8.2 0 1 0 10.2 10.2Z"/></svg>
    <span id="stateText">—</span>
  </span>
  <span class="muted" id="uptime">—</span>
  <span class="muted" id="note"></span>
  <span style="flex:1"></span>
  <button onclick="toggleLang()" id="langBtn">中文</button>
  <input id="token" type="password" data-i18n-ph="token.ph" placeholder="control token">
  <button onclick="saveToken()" data-i18n="token.save">Remember</button>
</div>

<div class="grid">

  <div class="card span4">
    <h2><svg class="ico ico-trace" viewBox="0 0 24 24" aria-hidden="true"><path d="M2 12h4l2-6 4 12 2-6h8"/></svg><span data-i18n="rhythm">rhythm</span><button class="info cardinfo" type="button" aria-label="?" data-i18n-tip="tip.card.rhythm">i</button></h2>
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
    <h2><svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="7" r="3"/><path d="M5 21v-2a5 5 0 0 1 5-5h4a5 5 0 0 1 5 5v2"/></svg><span data-i18n="body">body</span><button class="info cardinfo" type="button" aria-label="?" data-i18n-tip="tip.card.body">i</button></h2>
    <div class="row"><span data-i18n="body.fatigue">fatigue</span><span id="fatigueV">—</span></div>
    <div class="bar warm" id="fatigueBar"><i></i></div>
    <div class="row"><span data-i18n="body.boredom">boredom</span><span id="boredomV">—</span></div>
    <div class="bar" id="boredomBar"><i></i></div>
    <div class="row"><span data-i18n="body.arousal">arousal</span><span id="arousalV">—</span></div>
    <div class="bar hot" id="arousalBar"><i></i></div>
    <div class="row"><span data-i18n="body.valence">valence</span><span id="valenceV">—</span></div>
    <div class="bar" id="valenceBar"><i></i></div>
    <div class="row"><span data-i18n="body.mood">mood</span><span id="moodV">—</span></div>
    <div class="bar" id="moodBar"><i></i></div>
    <div class="row"><span data-i18n="body.curiosity">curiosity</span><span id="curiosityV">—</span></div>
    <div class="bar" id="curiosityBar"><i></i></div>
    <div class="row"><span data-i18n="body.moodArousal">mood arousal</span><span id="moodArousalV">—</span></div>
    <div class="bar" id="moodArousalBar"><i></i></div>
    <div class="row"><span data-i18n="body.emotion">emotion</span><span id="emotionV">—</span></div>
    <div class="row"><span data-i18n="body.sensorySurprise">sensory surprise</span><span id="sensorySurpriseV">—</span></div>
    <div class="row"><span data-i18n="body.actionSurprise">action surprise</span><span id="actionSurpriseV">—</span></div>
    <div class="muted" id="bodyExtra">—</div>
  </div>

  <div class="card span4">
    <h2><svg class="ico ico-voice" id="voiceIcon" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 9v6h4l5 4V5L8 9H4Z"/><path class="wave" d="M16.5 9.5a4 4 0 0 1 0 5"/><path class="wave" d="M19 7a8 8 0 0 1 0 10"/></svg><span data-i18n="voice">voice</span><button class="info cardinfo" type="button" aria-label="?" data-i18n-tip="tip.card.voice">i</button></h2>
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

  <div class="card span12" id="voiceLabCard" style="display:none">
    <h2><svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 12h3l2-5 3 10 2-5h6"/><path d="M4 20h16"/></svg><span data-i18n="voicelab">voice lab</span><button class="info cardinfo" type="button" aria-label="?" data-i18n-tip="tip.card.voicelab">i</button></h2>
    <div class="row" style="flex-wrap:wrap;gap:8px;align-items:center;justify-content:flex-start">
      <span data-i18n="voicelab.preset">preset</span>
      <select id="vlPreset"></select>
      <span data-i18n="voicelab.vowel">vowel</span>
      <select id="vlVowel"></select>
      <button id="vlPlay" type="button" onclick="vlPlay('vowel')" data-i18n="voicelab.play">Play</button>
      <button id="vlDemo" type="button" onclick="vlPlay('demo')" data-i18n="voicelab.demo">Demo</button>
      <button id="vlAnalyzeBtn" type="button" onclick="vlAnalyze()" data-i18n="voicelab.analyze">Analyze</button>
      <button id="vlSaveBtn" type="button" onclick="vlSave()" data-i18n="voicelab.save">Save</button>
    </div>
    <div class="knobs" id="vlSliders"></div>
    <div class="row"><span data-i18n="voicelab.self">self-hearing</span><span id="vlSummary">—</span></div>
    <table id="vlReport" style="margin-top:6px">
      <tr><th data-i18n="voicelab.vowel">vowel</th><th data-i18n="voicelab.target">target</th>
          <th data-i18n="voicelab.heard">heard</th><th data-i18n="voicelab.error">error</th>
          <th data-i18n="voicelab.ok">ok</th></tr>
    </table>
    <div class="muted" id="vlNote" style="margin-top:6px">—</div>
    <div class="muted" style="margin-top:6px" data-i18n="voicelab.hint">
      Edit the source-filter voice, listen to a vowel, check its self-hearing error, and save the preset.
    </div>
  </div>

  <div class="card span6">
    <h2><svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M12 3 3 8l9 5 9-5-9-5Z"/><path d="m3 13 9 5 9-5"/></svg><span data-i18n="memory">memory</span><button class="info cardinfo" type="button" aria-label="?" data-i18n-tip="tip.card.memory">i</button></h2>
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
    <h2><svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><circle cx="12" cy="12" r="2.4"/><path d="M12 3v3M12 18v3M3 12h3M18 12h3M5.6 5.6l2.1 2.1M16.3 16.3l2.1 2.1M18.4 5.6l-2.1 2.1M7.7 16.3l-2.1 2.1"/></svg><span data-i18n="learn">learning &amp; senses</span><button class="info cardinfo" type="button" aria-label="?" data-i18n-tip="tip.card.learn">i</button></h2>
    <table>
      <tr><th data-i18n="learn.cats">categories seen</th><td id="categories">—</td>
          <th data-i18n="learn.patterns">patterns</th><td id="patterns">—</td></tr>
      <tr><th data-i18n="learn.sounds">sound categories</th><td id="sounds">—</td>
          <th data-i18n="learn.uplink">uplink received / rejected</th><td id="uplink">—</td></tr>
      <tr><th data-i18n="learn.words">word units</th><td id="wordUnits">—</td>
          <th data-i18n="learn.pairs">word links</th><td id="wordPairs">—</td></tr>
      <tr><th data-i18n="learn.auditions">auditions</th><td id="auditions">—</td>
          <th data-i18n="learn.feedback">self-feedback</th><td id="feedback">—</td></tr>
      <tr><th data-i18n="learn.imitation">imitation attempts / close</th><td id="imitation">—</td>
          <th data-i18n="learn.imitationErr">last imitation error</th><td id="imitationErr">—</td></tr>
      <tr><th data-i18n="learn.forms">word forms</th>
          <td id="wordForms" colspan="3">—</td></tr>
      <tr><th data-i18n="learn.key">key</th><td id="keyV">—</td>
          <th data-i18n="learn.streams">streams, this act</th><td id="streams">—</td></tr>
      <tr><th data-i18n="learn.awareness">awareness</th><td id="awareness">—</td>
          <th data-i18n="learn.load">sensory load</th><td id="senseLoad">—</td></tr>
      <tr><th data-i18n="learn.predconf">prediction confidence</th><td id="predConf">—</td>
          <th data-i18n="learn.novelty">novelty</th><td id="predNovelty">—</td></tr>
    </table>
    <div class="device-line">
      <svg class="ico" id="deviceIcon" viewBox="0 0 24 24" aria-hidden="true"><path d="M8 2h8v20H8z"/><path d="M11 18h2"/></svg>
      <span id="deviceNote">—</span>
    </div>
  </div>

  <div class="card span12">
    <h2><svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M3 17l5-6 4 4 6-8 3 4"/></svg><span data-i18n="trends">trends</span><button class="info cardinfo" type="button" aria-label="?" data-i18n-tip="tip.card.trends">i</button></h2>
    <div class="trend-grid">
      <div class="trend">
        <div class="legend"><span><i></i><span data-i18n="body.fatigue">fatigue</span></span><span><i class="dim"></i><span data-i18n="body.boredom">boredom</span></span><span><i class="dash"></i><span data-i18n="body.arousal">arousal</span></span></div>
        <canvas id="bodyChart" class="chart"></canvas>
      </div>
      <div class="trend">
        <div class="legend"><span><i></i><span data-i18n="body.valence">valence</span></span><span><i class="dim"></i><span data-i18n="body.mood">mood</span></span><span><i class="dash"></i><span data-i18n="body.curiosity">curiosity</span></span><span><i class="dot"></i><span data-i18n="body.moodArousal">mood arousal</span></span></div>
        <canvas id="affectChart" class="chart"></canvas>
      </div>
      <div class="trend">
        <div class="legend"><span><i></i><span data-i18n="learn.predconf">prediction confidence</span></span><span><i class="dim"></i><span data-i18n="learn.novelty">novelty</span></span></div>
        <canvas id="predChart" class="chart"></canvas>
      </div>
      <div class="trend">
        <div class="legend"><span><i></i><span>0.25 s</span></span><span><i class="dim"></i><span>2 s</span></span><span><i class="dash"></i><span>10 s</span></span></div>
        <canvas id="predErrChart" class="chart"></canvas>
      </div>
      <div class="trend">
        <div class="legend"><span><i></i><span data-i18n="mem.recentLoad">recent load</span></span><span><i class="dim"></i><span data-i18n="mem.focusLoad">focus load</span></span></div>
        <canvas id="memChart" class="chart"></canvas>
      </div>
      <div class="trend">
        <div class="legend"><span><i></i><span data-i18n="host.cpu">cpu</span></span><span><i class="dim"></i><span data-i18n="host.proc">this process</span></span><span><i class="dash"></i><span data-i18n="host.mem">memory</span></span></div>
        <canvas id="hostChart" class="chart"></canvas>
      </div>
    </div>
  </div>

  <div class="card span12" id="historyCard" style="display:none">
    <h2><svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M3 17l5-6 4 4 6-8 3 4"/></svg><span data-i18n="hist">evaluation history</span><button class="info cardinfo" type="button" aria-label="?" data-i18n-tip="tip.card.hist">i</button></h2>
    <div class="muted" id="histNote">—</div>
    <table id="histTable" style="margin-top:8px">
      <tr><th data-i18n="hist.metric">metric</th><th data-i18n="hist.first">first</th>
          <th data-i18n="hist.last">last</th><th data-i18n="hist.delta">delta</th>
          <th data-i18n="hist.spark">trend</th></tr>
    </table>
  </div>

  <div class="card span12">
    <h2><svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 6h16M4 12h16M4 18h16"/><circle cx="8" cy="6" r="1.5"/><circle cx="15" cy="12" r="1.5"/><circle cx="10" cy="18" r="1.5"/></svg><span data-i18n="diag">diagnostics</span><button class="info cardinfo" type="button" aria-label="?" data-i18n-tip="tip.card.diag">i</button></h2>
    <div class="diag">
      <div class="row"><span data-i18n="diag.focus">attention focus (sight / sound)</span><span id="focusPair">—</span></div>
      <div class="row"><span data-i18n="diag.gain">acuity / sensitivity</span><span id="senseGain">—</span></div>
      <div class="row"><span data-i18n="diag.perrors">prediction error 0.25 / 2 / 10 s</span><span id="predErrors">—</span></div>
      <div class="row"><span data-i18n="diag.clock">clock adjustments</span><span id="clockAdjust">—</span></div>
      <div class="row"><span data-i18n="diag.stale">device stale</span><span id="deviceStale">—</span></div>
      <div class="row"><span data-i18n="diag.sight">sight ledger (objects / things / memory)</span><span id="sightStats">—</span></div>
      <div class="row"><span data-i18n="diag.hearing">hearing (categories / streams)</span><span id="hearStats">—</span></div>
      <div class="row"><span data-i18n="diag.wakes">startles / operator wakes</span><span id="wakeCounts">—</span></div>
      <div class="row"><span data-i18n="diag.camera">camera / sensory fatigue</span><span id="senseFlags">—</span></div>
      <div class="row"><span data-i18n="diag.keyconf">key confidence</span><span id="keyConf">—</span></div>
      <div class="row"><span data-i18n="diag.build">schema / boot</span><span id="buildInfo">—</span></div>
    </div>
  </div>

  <div class="card span12">
    <h2><svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><circle cx="5" cy="12" r="2"/><circle cx="12" cy="6" r="2"/><circle cx="12" cy="18" r="2"/><circle cx="19" cy="12" r="2"/><path d="M7 12h3M14 12h3M12 8v3M12 13v3"/></svg><span data-i18n="wm">world model</span><button class="info cardinfo" type="button" aria-label="?" data-i18n-tip="tip.card.wm">i</button></h2>
    <table id="wmTable">
      <tr><th data-i18n="wm.sense">sense</th><th data-i18n="wm.horizon">horizon</th>
          <th data-i18n="wm.learned">learned error</th><th data-i18n="wm.hand">hand error</th>
          <th data-i18n="wm.samples">samples</th><th data-i18n="wm.better">better?</th></tr>
    </table>
    <div class="muted" id="wmNote" data-i18n="wm.shadow">shadow mode: predicts and learns, does not steer yet</div>
  </div>

  <div class="card span12">
    <h2><svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M20 14.2A8.2 8.2 0 0 1 9.8 4a8.2 8.2 0 1 0 10.2 10.2Z"/></svg><span data-i18n="sleep">sleep ledger</span><button class="info cardinfo" type="button" aria-label="?" data-i18n-tip="tip.card.sleep">i</button></h2>
    <table id="sleepTable">
      <tr><th data-i18n="voice.when">started</th><th data-i18n="sleep.reason">reason</th>
          <th data-i18n="sleep.state">state</th><th data-i18n="sleep.pressure">pressure</th>
          <th data-i18n="sleep.replayed">replayed</th><th data-i18n="sleep.promoted">promoted</th>
          <th data-i18n="sleep.forgotten">forgotten</th></tr>
    </table>
  </div>

  <div class="card span12">
    <h2><svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 7h9M17 7h3M4 12h3M11 12h9M4 17h11M19 17h1"/><circle cx="15" cy="7" r="2"/><circle cx="9" cy="12" r="2"/><circle cx="17" cy="17" r="2"/></svg><span data-i18n="knobs">knobs - live</span><button class="info cardinfo" type="button" aria-label="?" data-i18n-tip="tip.card.knobs">i</button></h2>
    <div class="knobs">
      <div class="knobrow"><span class="kname" data-i18n="knob.interval">capture interval</span>
        <button class="info" type="button" aria-label="?" data-i18n-tip="tip.capture_interval_ms">i</button>
        <input class="knob" data-name="capture_interval_ms" type="range"
               min="100" max="10000" step="50" value="250">
        <span class="kval" id="v_capture_interval_ms">—</span><span class="kunit">ms</span></div>
      <div class="knobrow"><span class="kname" data-i18n="knob.audio">audio idle</span>
        <button class="info" type="button" aria-label="?" data-i18n-tip="tip.audio_idle_ms">i</button>
        <input class="knob" data-name="audio_idle_ms" type="range"
               min="0" max="20000" step="250" value="2000">
        <span class="kval" id="v_audio_idle_ms">—</span><span class="kunit">ms</span></div>
      <div class="knobrow"><span class="kname" data-i18n="knob.frame">frame height</span>
        <button class="info" type="button" aria-label="?" data-i18n-tip="tip.frame_height">i</button>
        <input class="knob" data-name="frame_height" type="range"
               min="240" max="1080" step="20" value="720">
        <span class="kval" id="v_frame_height">—</span><span class="kunit">px</span></div>
      <div class="knobrow"><span class="kname" data-i18n="knob.salience">min salience</span>
        <button class="info" type="button" aria-label="?" data-i18n-tip="tip.min_salience">i</button>
        <input class="knob" data-name="min_salience" type="range"
               min="0.05" max="0.9" step="0.01">
        <span class="kval" id="v_min_salience">—</span><span class="kunit"></span></div>
      <div class="knobrow"><span class="kname" data-i18n="knob.replay">replay salience</span>
        <button class="info" type="button" aria-label="?" data-i18n-tip="tip.replay_salience">i</button>
        <input class="knob" data-name="replay_salience" type="range"
               min="0.30" max="0.95" step="0.01">
        <span class="kval" id="v_replay_salience">—</span><span class="kunit"></span></div>
      <div class="knobrow"><span class="kname" data-i18n="knob.startle">startle salience</span>
        <button class="info" type="button" aria-label="?" data-i18n-tip="tip.startle_salience">i</button>
        <input class="knob" data-name="startle_salience" type="range"
               min="0.50" max="1.00" step="0.01">
        <span class="kval" id="v_startle_salience">—</span><span class="kunit"></span></div>
      <div class="knobrow"><span class="kname" data-i18n="knob.fatigue">fatigue gate</span>
        <button class="info" type="button" aria-label="?" data-i18n-tip="tip.fatigue_gate">i</button>
        <input class="knob" data-name="fatigue_gate" type="range"
               min="0" max="0.6" step="0.01">
        <span class="kval" id="v_fatigue_gate">—</span><span class="kunit"></span></div>
      <div class="knobrow"><span class="kname" data-i18n="knob.boredom">boredom gate</span>
        <button class="info" type="button" aria-label="?" data-i18n-tip="tip.boredom_gate">i</button>
        <input class="knob" data-name="boredom_gate" type="range"
               min="0" max="0.40" step="0.01">
        <span class="kval" id="v_boredom_gate">—</span><span class="kunit"></span></div>
      <div class="knobrow"><span class="kname" data-i18n="knob.tired">tired at</span>
        <button class="info" type="button" aria-label="?" data-i18n-tip="tip.voice_fatigue">i</button>
        <input class="knob" data-name="voice_fatigue" type="range"
               min="0.1" max="0.9" step="0.01">
        <span class="kval" id="v_voice_fatigue">—</span><span class="kunit"></span></div>
      <div class="knobrow"><span class="kname" data-i18n="knob.bored">bored at</span>
        <button class="info" type="button" aria-label="?" data-i18n-tip="tip.voice_boredom">i</button>
        <input class="knob" data-name="voice_boredom" type="range"
               min="0.10" max="0.99" step="0.01">
        <span class="kval" id="v_voice_boredom">—</span><span class="kunit"></span></div>
      <div class="knobrow"><span class="kname" data-i18n="knob.recent">recent capacity</span>
        <button class="info" type="button" aria-label="?" data-i18n-tip="tip.recent_capacity">i</button>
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
    <h2><svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M4 4h16v6H4zM4 14h16v6H4z"/><path d="M7 7h.01M7 17h.01"/></svg><span data-i18n="host">host</span><button class="info cardinfo" type="button" aria-label="?" data-i18n-tip="tip.card.host">i</button></h2>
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
    <h2><svg class="ico ico-mic" id="micIcon" viewBox="0 0 24 24" aria-hidden="true"><path d="M9 5a3 3 0 0 1 6 0v6a3 3 0 0 1-6 0V5Z"/><path d="M5.5 11a6.5 6.5 0 0 0 13 0M12 17.5V21M9 21h6"/></svg><span data-i18n="mic">microphone</span><button class="info cardinfo" type="button" aria-label="?" data-i18n-tip="tip.card.mic">i</button></h2>
    <div class="row" style="align-items:center;gap:12px;flex-wrap:wrap">
      <button id="micBtn" onclick="toggleMic()" data-i18n="mic.start">Start listening</button>
      <div class="bar" style="flex:1;min-width:180px"><i id="micLevel"></i></div>
      <span class="muted" id="micNote">—</span>
    </div>
    <div class="row" style="align-items:center;gap:12px;flex-wrap:wrap;margin-top:8px">
      <button id="voiceBtn" onclick="toggleVoiceLoop()" data-i18n="voice.loop.start">Start voice loop</button>
      <span class="muted" id="voiceNote" data-i18n="voice.loop.off">—</span>
    </div>
    <div class="muted" style="margin-top:8px" data-i18n="mic.hint">
      The panel's microphone feeds the same ear as the phone: room tone is
      heard like everything else, and the memory gate decides what is kept.
      One second of sound per request.
    </div>
  </div>

  <div class="card span12" id="worldCard" style="display:none">
    <h2><svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M3 12h18M12 3v18"/><circle cx="12" cy="12" r="8"/></svg><span data-i18n="world">world</span><button class="info cardinfo" type="button" aria-label="?" data-i18n-tip="tip.card.world">i</button></h2>
    <img id="worldView" class="worldimg" alt="">
    <div class="muted" id="worldNote" style="margin-top:8px">—</div>
    <div class="muted" style="margin-top:8px" data-i18n="world.hint">
      Live operator view of the virtual world. Looking only: it is never
      written to memory and never read back as a sense.
    </div>
  </div>

  <div class="card span12">
    <h2><svg class="ico" viewBox="0 0 24 24" aria-hidden="true"><path d="M13 2 4 14h6l-1 8 9-12h-6l1-8Z"/></svg><span data-i18n="actions">actions</span><button class="info cardinfo" type="button" aria-label="?" data-i18n-tip="tip.card.actions">i</button></h2>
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
const MAX_SAMPLES = 180;
const samples = [];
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
    "body.mood": "心情",
    "body.curiosity": "好奇心",
    "body.moodArousal": "心情唤醒度",    "body.emotion": "情绪",
    "body.sensorySurprise": "感官新奇", "body.actionSurprise": "动作新奇",
    "emotion.neutral": "平静", "emotion.joy": "喜悦", "emotion.anger": "愤怒",
    "emotion.fear": "恐惧", "emotion.sadness": "悲伤",
    "emotion.tenderness": "温柔", "emotion.surprise": "惊讶",
    "voice": "声音", "voice.calls": "次", "voice.when": "时间",
    "voice.call": "叫声", "voice.never": "还没说过话",
    "voice.waiting": "等待手机取走的命令：",
    "call.startle": "被吓到", "call.tired": "累了", "call.bored": "无聊",
    "call.name": "命名", "call.pair": "双词", "call.triple": "三词",
    "why.startle": "刚才那下太快了", "why.tired": "累了",
    "why.bored": "没什么可看的",
    "why.name": "一直和这个一起出现的声音",
    "why.pair": "两个东西一起命名", "why.triple": "三个东西一起命名",
    "trends": "趋势", "diag": "诊断",
    "hist": "评估历史", "hist.metric": "指标", "hist.first": "首",
    "hist.last": "末", "hist.delta": "变化", "hist.spark": "趋势",
    "hist.note": "个快照 · 只读 evaluation_history.jsonl",
    "tip.card.hist": "按 evaluate.py --record 写下的多天快照显示首→末、变化量和迷你趋势；只读，不进记忆。",
    "wm": "世界模型", "wm.sense": "感官", "wm.horizon": "预测跨度",
    "wm.learned": "学习误差", "wm.hand": "手工误差",
    "wm.samples": "样本", "wm.better": "更好？",
    "wm.shadow": "影子模式：只预测/学习，不接管行为",
    "wm.yes": "是", "wm.no": "否",
    "mem.recentLoad": "近期负载", "mem.focusLoad": "焦点负载",
    "diag.focus": "注意焦点（视 / 听）",
    "diag.gain": "视力 / 听力",
    "diag.perrors": "预测误差 0.25 / 2 / 10 秒",
    "diag.clock": "时钟修正",
    "diag.stale": "设备离线阈值",
    "diag.sight": "视觉台账（类别 / 次数 / 记忆）",
    "diag.hearing": "听觉（类别 / 声流）",
    "diag.wakes": "惊醒 / 手动唤醒",
    "diag.camera": "相机 / 感官疲劳",
    "diag.keyconf": "调性置信度",
    "diag.build": "schema / boot",
    "memory": "记忆", "mem.recorded": "已记住", "mem.dropped": "丢弃（醒着）",
    "mem.asleep": "丢弃（睡着）", "mem.recent": "近期缓存 / 容量",
    "mem.focus": "焦点", "mem.episodes": "长期情节",
    "mem.events": "距上次整理的事件", "mem.sleeps": "整理次数",
    "mem.load": "负载",
    "learn": "学习与感官", "learn.cats": "见过的类别", "learn.patterns": "模式",
    "learn.sounds": "声音类别", "learn.uplink": "上行 收到 / 拒绝",
    "learn.words": "词单元", "learn.pairs": "词配对",
    "learn.auditions": "试听次数", "learn.feedback": "自听回灌",
    "learn.imitation": "模仿尝试 / 接近", "learn.imitationErr": "上次模仿误差",
    "learn.forms": "词形（已固定的场景→音节串）",
    "token.cleaned": "令牌里有非 ASCII 字符，已去掉；请重新粘贴纯十六进制令牌",
    "learn.key": "调性", "learn.streams": "本次声流",
    "mode.major": "大调", "mode.minor": "小调",
    "learn.awareness": "警觉", "learn.load": "感官负荷",
    "learn.predconf": "预测置信度", "learn.novelty": "新奇性",
    "sleep": "睡眠账本", "sleep.reason": "原因", "sleep.state": "当时状态",
    "sleep.pressure": "睡压", "sleep.replayed": "重放",
    "sleep.promoted": "转存", "sleep.forgotten": "遗忘",
    "knobs": "参数 - 实时", "knob.interval": "采样间隔",
    "knob.audio": "音频间隔", "knob.frame": "画面高度",
    "knob.salience": "显著度闸门",
    "knob.replay": "回放显著度", "knob.startle": "惊醒显著度",
    "knob.fatigue": "疲劳影响", "knob.boredom": "无聊影响",
    "knob.tired": "何时叫累", "knob.bored": "何时叫无聊",
    "knob.recent": "近期容量",
    "tip.capture_interval_ms": "手机每次取帧之间等多久（毫秒）。100–10000；调小更连续、更费流量，手机下一次取配置时生效。",
    "tip.audio_idle_ms": "手机每次上传音频后额外歇多久（毫秒）。0–20000；调大省流量，但声音会断成一段一段。",
    "tip.frame_height": "上传前把画面缩到多少像素高。240–1080；调大看得更细、更费流量，需要重启手机端。",
    "tip.min_salience": "记忆门槛：显著度低于它的观察不会留下。0.05–0.90，默认 0.25；调低=更愿意记住，调高=更挑剔。",
    "tip.replay_salience": "睡眠回放的门槛：显著度达到它的记忆才会被重放、巩固。0.30–0.95，默认 0.60。",
    "tip.startle_salience": "睡着时，显著度达到它的观察会把它惊醒，而不是被安静地丢掉。0.50–1.00，默认 0.80。",
    "tip.fatigue_gate": "疲劳到满值时把记忆门槛抬高多少。0–0.60，默认 0.052（由 4343 条真实决策拟合）。",
    "tip.boredom_gate": "无聊到满值时把记忆门槛压低多少。0–0.40，默认 0.10；越无聊越愿意接受新鲜事。",
    "tip.voice_fatigue": "疲劳到多少它开始说“累”。0.10–0.90，默认 0.45。",
    "tip.voice_boredom": "无聊到多少它开始说“无聊”。0.10–0.99，默认 0.80。",
    "tip.recent_capacity": "意识焦点下面那一层能留多少条。10–200，默认 65；满了就挤掉最旧的。",
    "tip.card.rhythm": "睡眠节律：睡眠压力 0–1、当前状态与两个阈值（高于上阈值入睡，低于下阈值醒来），下面是最近几分钟的睡压曲线。",
    "tip.card.body": "身体：疲劳、无聊、唤醒、效价、心情、好奇心、心情唤醒度。它们改变记忆门槛和说话的意愿，本身不是记忆。",
    "tip.card.voice": "它最近说了什么、为什么说、累计说了多少次。没有值得说的就不说。",
    "tip.card.memory": "记忆账本：事件数、睡眠次数、意识焦点里的条目、最近写入与丢弃的决策数。",
    "tip.card.learn": "感官与词：看过的类别、听过的声音类别、词单元、词配对、试听次数、自听回灌，以及已经固定下来的词形（同一个场景重复使用的音节串）。",
    "tip.card.trends": "六条实时曲线：身体（疲劳/无聊/唤醒）、情绪（效价/心情/好奇心）、预测置信与新颖度、三个 horizon 的预测误差、记忆负载、主机 CPU/内存。两秒一个点，只保留最近几分钟。",
    "tip.card.diag": "诊断：注意力焦点、感官增益、预测误差、时钟修正、设备是否在线、看/听的统计与构建信息。",
    "tip.card.wm": "世界模型：每个感官、每个 horizon 一张零初始化线性预测器；与手工预测器并排跑影子模式，误差更低才让它接管。",
    "tip.card.sleep": "睡眠账本：每次睡眠的时间、原因、当时状态、睡压，以及重放、转存、遗忘的条数。",
    "tip.card.knobs": "实时参数。主机参数立即生效；设备参数发给手机，下一次取配置时生效（画面高度要重启手机端）。每个参数旁的 i 有单独说明。",
    "tip.card.host": "主机：CPU、内存、线程、进程、GPU 与运行时间。",
    "tip.card.mic": "面板麦克风接进同一只耳朵；是否留下由记忆门槛决定。语音闭环让面板当嘴，并把自己的声音听回来。",
    "tip.card.actions": "操作：叫醒、停止、重启、刷新。停止和重启都会先保存再退出，由守护脚本重新拉起。",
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
    "mic.dull": "听到了，没达到记忆门槛", "mic.failed": "发送失败：",
    "mic.self": "这是自己的声音，不算外界",
    "mic.hint": "面板的麦克风接进同一只耳朵：底噪也照样被听见，是否留下由记忆闸门决定，每秒一段。",
    "world": "世界", "world.steps": "步", "world.touched": "够到",
    "world.tv": "电视", "world.phone": "手机", "world.caregiver": "照护者",
    "world.on": "开", "world.off": "关", "world.teacher": "教师",
    "world.joints": "共同注意",
    "world.hint": "世界模式的实时操作者视图。只是看：从不写进记忆，也不会被当成感官读回。",
    "tip.card.world": "这是 --world 模式的实时画面，给操作者确认它在做什么；它不是记忆，也不是感官输入。",
    "voice.loop.start": "开始语音闭环", "voice.loop.stop": "停止语音闭环",
    "voice.loop.on": "面板麦克风当耳朵，扬声器当嘴",
    "voice.loop.off": "语音闭环已停止",
    "voice.loop.fallback": "麦克风不可用；先点“开始聆听”，再开语音闭环",
    "voice.loop.fail": "语音闭环失败：",
    "tip.card.voicelab": "Voice Lab：调音色的 F0/声门/气声/共振峰参数，试听元音，检查 bot 自己的耳朵能否听回目标 F1/F2，可保存预设。",
    "voicelab": "音色设计", "voicelab.preset": "预设", "voicelab.vowel": "元音",
    "voicelab.play": "试听", "voicelab.demo": "试听全套", "voicelab.analyze": "自听检测", "voicelab.save": "保存预设",
    "voicelab.self": "自听误差", "voicelab.target": "目标", "voicelab.heard": "听到",
    "voicelab.error": "误差", "voicelab.ok": "通过",
    "voicelab.hint": "调声源-滤波器音色；试听元音、检查自听误差、保存预设。",
    "voicelab.playing": "试听中…", "voicelab.analyzing": "检测中…",
    "voicelab.saved": "预设已保存：", "voicelab.failed": "音色设计失败：",
    "actions": "操作", "btn.wake": "唤醒", "btn.restart": "重启", "btn.stop": "停止",
    "raw": "原始状态", "token.ph": "控制令牌",
    "token.save": "记住",
    "state.awake": "清醒", "state.asleep": "睡着",
    "hint.awake": "清醒 —— 已持续 ", "hint.asleep": "睡眠中 —— 感官在跑，不记忆",
    "body.work": "工作量 ", "body.engaged": "投入 ",
    "up": "已运行 ", "live": "在线", "refused": "令牌被拒绝",
    "device.none": "还没有设备上报",
    "device.live": "在线", "device.silent": "静默",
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
    "body.mood": "mood",
    "body.curiosity": "curiosity",
    "body.moodArousal": "mood arousal",
    "body.emotion": "emotion",
    "body.sensorySurprise": "sensory surprise",
    "body.actionSurprise": "action surprise",
    "emotion.neutral": "calm", "emotion.joy": "joy", "emotion.anger": "anger",
    "emotion.fear": "fear", "emotion.sadness": "sadness",
    "emotion.tenderness": "tenderness", "emotion.surprise": "surprise",
    "voice": "voice", "voice.calls": "calls", "voice.when": "when",
    "voice.call": "call", "voice.never": "never spoken",
    "voice.waiting": "commands waiting for the phone: ",
    "call.startle": "startle", "call.tired": "tired", "call.bored": "bored",
    "call.name": "name", "call.pair": "two words", "call.triple": "three words",
    "why.startle": "something moved faster than expected",
    "why.tired": "spent", "why.bored": "nothing worth looking at",
    "why.name": "the sound that keeps arriving with this",
    "why.pair": "two things named together",
    "why.triple": "three things named together",
    "trends": "trends", "diag": "diagnostics",
    "hist": "evaluation history", "hist.metric": "metric",
    "hist.first": "first", "hist.last": "last", "hist.delta": "delta",
    "hist.spark": "trend",
    "hist.note": "snapshots · read-only evaluation_history.jsonl",
    "tip.card.hist": "First -> last, delta and a mini trend from snapshots written by evaluate.py --record; read-only, never memory.",
    "wm": "world model", "wm.sense": "sense", "wm.horizon": "horizon",
    "wm.learned": "learned error", "wm.hand": "hand error",
    "wm.samples": "samples", "wm.better": "better?",
    "wm.shadow": "shadow mode: predicts and learns, does not steer yet",
    "wm.yes": "yes", "wm.no": "no",
    "mem.recentLoad": "recent load", "mem.focusLoad": "focus load",
    "diag.focus": "attention focus (sight / sound)",
    "diag.gain": "acuity / sensitivity",
    "diag.perrors": "prediction error 0.25 / 2 / 10 s",
    "diag.clock": "clock adjustments",
    "diag.stale": "device stale",
    "diag.sight": "sight ledger (objects / things / memory)",
    "diag.hearing": "hearing (categories / streams)",
    "diag.wakes": "startles / operator wakes",
    "diag.camera": "camera / sensory fatigue",
    "diag.keyconf": "key confidence",
    "diag.build": "schema / boot",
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
    "learn.auditions": "auditions", "learn.feedback": "self-feedback",
    "learn.imitation": "imitation attempts / close",
    "learn.imitationErr": "last imitation error",
    "learn.forms": "word forms (settled scene -> syllables)",
    "token.cleaned": "the token held non-ASCII characters; they were removed - paste the plain hex token again",
    "learn.key": "key", "learn.streams": "streams, this act",
    "mode.major": "major", "mode.minor": "minor",
    "learn.awareness": "awareness", "learn.load": "sensory load",
    "learn.predconf": "prediction confidence", "learn.novelty": "novelty",
    "sleep": "sleep ledger", "sleep.reason": "reason", "sleep.state": "state",
    "sleep.pressure": "pressure", "sleep.replayed": "replayed",
    "sleep.promoted": "promoted", "sleep.forgotten": "forgotten",
    "knobs": "knobs - live", "knob.interval": "capture interval",
    "knob.audio": "audio idle", "knob.frame": "frame height",
    "knob.salience": "min salience",
    "knob.replay": "replay salience", "knob.startle": "startle salience",
    "knob.fatigue": "fatigue gate", "knob.boredom": "boredom gate",
    "knob.tired": "tired at", "knob.bored": "bored at",
    "knob.recent": "recent capacity",
    "tip.capture_interval_ms": "How long the phone waits between frames, in ms. 100-10000; smaller is smoother and costs more traffic. Applies when the phone next takes its config.",
    "tip.audio_idle_ms": "How long the phone rests after each audio upload, in ms. 0-20000; larger saves traffic but breaks the sound into pieces.",
    "tip.frame_height": "The height a frame is scaled to before upload, in px. 240-1080; larger sees more detail and costs more traffic. The phone needs a restart.",
    "tip.min_salience": "The memory gate: an observation below this salience is not kept. 0.05-0.90, default 0.25. Lower = remembers more, higher = pickier.",
    "tip.replay_salience": "The replay gate at sleep: only entries at or above this salience are replayed and consolidated. 0.30-0.95, default 0.60.",
    "tip.startle_salience": "While asleep, an observation at or above this salience wakes it instead of being quietly dropped. 0.50-1.00, default 0.80.",
    "tip.fatigue_gate": "How much full fatigue raises the memory gate. 0-0.60, default 0.052 (fitted on 4,343 real decisions).",
    "tip.boredom_gate": "How much full boredom lowers the memory gate. 0-0.40, default 0.10; the more bored, the more it accepts.",
    "tip.voice_fatigue": "The fatigue level at which it starts saying it is tired. 0.10-0.90, default 0.45.",
    "tip.voice_boredom": "The boredom level at which it starts saying it is bored. 0.10-0.99, default 0.80.",
    "tip.recent_capacity": "How many entries the layer below the focus can hold. 10-200, default 65; when full, the oldest is pushed out.",
    "tip.card.rhythm": "Sleep rhythm: sleep pressure 0-1, the current state and its two thresholds (above the upper it sleeps, below the lower it wakes), with the last few minutes of pressure below.",
    "tip.card.body": "The body: fatigue, boredom, arousal, valence, mood, curiosity, mood arousal. They move the memory gate and the wish to speak; they are not memories.",
    "tip.card.voice": "What it said lately, why it said it, and how many calls so far. If nothing is worth saying, it says nothing.",
    "tip.card.memory": "The memory ledger: events, sleep count, entries in the focus, and how many decisions were kept or dropped recently.",
    "tip.card.learn": "Senses and words: categories seen, sound categories, word units, word links, auditions, self-feedback, and the word forms that have settled (one syllable sequence reused for a scene).",
    "tip.card.trends": "Six live curves: body (fatigue/boredom/arousal), affect (valence/mood/curiosity), prediction confidence and novelty, prediction error at three horizons, memory load, and host CPU/memory. One point every two seconds, last few minutes only.",
    "tip.card.diag": "Diagnostics: attention focus, sensory gain, prediction error, clock corrections, whether a device is live, sight and hearing counts, build info.",
    "tip.card.wm": "World model: one zero-initialised linear predictor per sense and horizon, in shadow mode beside the hand-built one; it steers only when its error is lower.",
    "tip.card.sleep": "Sleep ledger: when and why it slept, its state and pressure then, and how many entries were replayed, transferred or forgotten.",
    "tip.card.knobs": "Live parameters. Host knobs apply at once; device knobs go to the phone and apply on its next config poll (frame height needs a restart). Each parameter's own i explains it.",
    "tip.card.host": "The machine: CPU, memory, threads, process, GPU and uptime.",
    "tip.card.mic": "The panel's microphone feeds the same ear; the memory gate decides what stays. The voice loop lets the panel be the mouth and hear its own voice back.",
    "tip.card.actions": "Actions: wake, stop, restart, refresh. Stop and restart save first, then exit, and the supervisor brings it back.",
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
    "mic.dull": "heard, but under the memory gate", "mic.failed": "send failed: ",
    "mic.self": "my own voice, not the room",
    "mic.hint": "The panel's microphone feeds the same ear as the phone: room tone is heard like everything else, and the memory gate decides what is kept. One second of sound per request.",
    "world": "world", "world.steps": "steps", "world.touched": "touched",
    "world.tv": "TV", "world.phone": "phone", "world.caregiver": "caregiver",
    "world.on": "on", "world.off": "off", "world.teacher": "teacher",
    "world.joints": "joint attention",
    "world.hint": "Live operator view of the world mode. Looking only: never written to memory, never read back as a sense.",
    "tip.card.world": "The live --world view, so the operator can see what it is doing; it is not a memory and not a sensory input.",
    "voice.loop.start": "Start voice loop", "voice.loop.stop": "Stop voice loop",
    "voice.loop.on": "panel microphone as ear, speaker as mouth",
    "voice.loop.off": "voice loop stopped",
    "voice.loop.fallback": "microphone unavailable; start listening, then start the voice loop",
    "voice.loop.fail": "voice loop failed: ",
    "tip.card.voicelab": "Voice Lab: edit F0/glottal/breath/formant parameters, preview a vowel, check whether the bot's own ear hears the target F1/F2 back, and save the preset.",
    "voicelab": "voice lab", "voicelab.preset": "preset", "voicelab.vowel": "vowel",
    "voicelab.play": "Play", "voicelab.demo": "Demo", "voicelab.analyze": "Analyze", "voicelab.save": "Save preset",
    "voicelab.self": "self-hearing error", "voicelab.target": "target",
    "voicelab.heard": "heard", "voicelab.error": "error", "voicelab.ok": "ok",
    "voicelab.hint": "Tune the source-filter voice, preview a vowel, check the self-hearing error and save the preset.",
    "voicelab.playing": "playing...", "voicelab.analyzing": "analyzing...",
    "voicelab.saved": "preset saved: ", "voicelab.failed": "Voice Lab failed: ",
    "actions": "actions", "btn.wake": "Wake", "btn.restart": "Restart", "btn.stop": "Stop",
    "raw": "raw status", "token.ph": "control token",
    "token.save": "Remember",
    "state.awake": "awake", "state.asleep": "asleep",
    "hint.awake": "awake - ", "hint.asleep": "sleeping it off - senses on, nothing memorised",
    "body.work": "work ", "body.engaged": "engaged ",
    "up": "up ", "live": "live", "refused": "token refused",
    "device.none": "no device has reported",
    "device.live": "live", "device.silent": "silent",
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
  document.querySelectorAll("[data-i18n-tip]").forEach(el => {
    el.dataset.tip = t(el.dataset.i18nTip);
  });
  const tip = document.getElementById("tipbox");
  if (tip) tip.classList.remove("on");
  $("langBtn").textContent = lang === "zh" ? "EN" : "中文";
  document.documentElement.lang = lang === "zh" ? "zh" : "en";
}
function toggleLang() {
  lang = lang === "zh" ? "en" : "zh";
  localStorage.setItem(LANG_KEY, lang);
  applyLang();
  tick();
}

function cleanToken(value) {
  // HTTP header values are ISO-8859-1.  A pasted token that picked up a
  // full-width character, a zero-width space or a newline makes fetch throw
  // before it even leaves the page, so keep only printable ASCII here.
  return Array.from(String(value || "")).filter(
    ch => ch.charCodeAt(0) >= 33 && ch.charCodeAt(0) <= 126).join("");
}
function token() { return cleanToken(localStorage.getItem(KEY) || ""); }
function saveToken() {
  const raw = $("token").value;
  const clean = cleanToken(raw);
  localStorage.setItem(KEY, clean);
  $("token").value = clean;
  $("note").textContent = clean === raw.trim()
    ? t("remembered") : t("token.cleaned");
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

function sample(j) {
  const b = j.body || {};
  const p = j.prediction || {};
  const h = j.hardware || {};
  const proc = h.process || {};
  const mem = h.memory || {};
  const errs = p.errors || {};
  return {
    pressure: j.pressure ?? 0,
    fatigue: b.fatigue ?? 0,
    boredom: b.boredom ?? 0,
    arousal: b.arousal ?? 0,
    valence: b.valence ?? 0.5,
    mood: b.mood ?? 0.5,
    curiosity: b.curiosity ?? 0,
    moodArousal: b.mood_arousal ?? 0,
    confidence: p.confidence ?? 0,
    novelty: p.novelty ?? 0,
    err025: errs["0.25"] ?? 0,
    err2: errs["2.0"] ?? 0,
    err10: errs["10.0"] ?? 0,
    recentLoad: (j.recent ?? 0) / Math.max(1, j.recent_capacity ?? 1),
    focusLoad: (j.consciousness ?? 0) / Math.max(1, j.conscious_capacity ?? 1),
    cpu: (h.cpu_percent ?? 0) / 100,
    procCpu: (proc.cpu_percent ?? 0) / 100,
    memPct: (mem.percent ?? 0) / 100,
  };
}

function recordSample(j) {
  samples.push(sample(j));
  if (samples.length > MAX_SAMPLES) samples.shift();
}

function drawLineChart(canvas, series, opts = {}) {
  if (!canvas) return;
  const cssW = canvas.clientWidth || canvas.parentElement.clientWidth || 320;
  const cssH = canvas.clientHeight || 132;
  const dpr = window.devicePixelRatio || 1;
  const width = Math.max(1, Math.round(cssW * dpr));
  const height = Math.max(1, Math.round(cssH * dpr));
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, cssW, cssH);

  const pad = 6;
  const plotW = Math.max(1, cssW - pad * 2);
  const plotH = Math.max(1, cssH - pad * 2);

  ctx.lineWidth = 1;
  ctx.strokeStyle = "#2a2a2a";
  for (let i = 0; i <= 4; i++) {
    const y = pad + (plotH * i) / 4;
    ctx.beginPath(); ctx.moveTo(pad, y); ctx.lineTo(pad + plotW, y); ctx.stroke();
  }
  ctx.strokeStyle = "#1f1f1f";
  for (let i = 0; i <= 6; i++) {
    const x = pad + (plotW * i) / 6;
    ctx.beginPath(); ctx.moveTo(x, pad); ctx.lineTo(x, pad + plotH); ctx.stroke();
  }

  const count = Math.max(2, samples.length);
  let top = opts.max ?? 1;
  if (opts.auto) {
    let peak = 0;
    series.forEach(s => s.values.forEach(v => {
      if (isFinite(v)) peak = Math.max(peak, v);
    }));
    top = Math.max(0.05, peak * 1.1);
  }

  series.forEach(s => {
    ctx.beginPath();
    let started = false;
    s.values.forEach((v, i) => {
      if (!isFinite(v)) return;
      const x = pad + (i / (count - 1)) * plotW;
      const y = pad + plotH - Math.max(0, Math.min(1, v / top)) * plotH;
      if (started) ctx.lineTo(x, y); else { ctx.moveTo(x, y); started = true; }
    });
    ctx.strokeStyle = s.color || "#f2f2f2";
    ctx.lineWidth = s.width || 1.5;
    ctx.setLineDash(s.dash || []);
    ctx.stroke();
    ctx.setLineDash([]);
  });
}

function drawCharts() {
  const col = key => samples.map(s => s[key]);
  const ink = "#f2f2f2", dim = "#a6a6a6", dim2 = "#707070";

  drawLineChart($("spark"), [{ values: col("pressure"), width: 2 }]);

  drawLineChart($("bodyChart"), [
    { values: col("fatigue"), color: ink },
    { values: col("boredom"), color: dim },
    { values: col("arousal"), color: ink, dash: [4, 4] },
  ]);

  drawLineChart($("affectChart"), [
    { values: col("valence"), color: ink },
    { values: col("mood"), color: dim },
    { values: col("curiosity"), color: ink, dash: [4, 4] },
    { values: col("moodArousal"), color: dim, dash: [1, 3] },
  ]);

  drawLineChart($("predChart"), [
    { values: col("confidence"), color: ink },
    { values: col("novelty"), color: dim },
  ]);

  drawLineChart($("predErrChart"), [
    { values: col("err025"), color: ink },
    { values: col("err2"), color: dim },
    { values: col("err10"), color: dim2, dash: [4, 4] },
  ], { auto: true });

  drawLineChart($("memChart"), [
    { values: col("recentLoad"), color: ink },
    { values: col("focusLoad"), color: dim },
  ]);

  drawLineChart($("hostChart"), [
    { values: col("cpu"), color: ink },
    { values: col("procCpu"), color: dim },
    { values: col("memPct"), color: dim2, dash: [4, 4] },
  ]);
}

function drawCall(notes) {
  // A vowel is two resonances, not a stack of partials (Fant 1960): F1 low
  // and F2 higher, drawn on a log frequency axis.  The pair is what the ear
  // that learned the sound listens for.  A phrase is a list of syllables
  // (2026-11-02), so draw the last one - the most recent sound.
  if (Array.isArray(notes)) notes = notes[notes.length - 1];
  const c = $("callCanvas"), ctx = c.getContext("2d");
  const w = c.width, h = c.height;
  ctx.clearRect(0, 0, w, h);
  if (!notes || !notes.f1) return;
  const low = 80, high = 3600;
  [["f1", "rgba(242,242,242,"], ["f2", "rgba(166,166,166,"]].forEach(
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

function textSpark(values) {
  const chars = "▁▂▃▄▅▆▇█";
  const pts = (values || []).slice(-16).map(Number).filter(Number.isFinite);
  if (!pts.length) return "";
  const lo = Math.min(...pts), hi = Math.max(...pts);
  if (hi <= lo) return chars[3].repeat(pts.length);
  return pts.map(v => {
    const idx = Math.max(0, Math.min(7,
      Math.round((v - lo) / (hi - lo) * 7)));
    return chars[idx];
  }).join("");
}

function fill(j) {
  $("stateText").textContent = t("state." + j.state);
  $("state").className = "pill " + j.state;
  $("state").title = t("state." + j.state);
  document.body.classList.toggle("awake", j.state === "awake");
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
  $("moodV").textContent = (b.mood ?? 0.5).toFixed(2);
  $("curiosityV").textContent = (b.curiosity ?? 0).toFixed(2);
  $("moodArousalV").textContent = (b.mood_arousal ?? 0).toFixed(2);
  $("sensorySurpriseV").textContent =
    (b.sensory_surprise ?? 0).toFixed(2);
  $("actionSurpriseV").textContent =
    (b.action_surprise ?? 0).toFixed(2);
  $("emotionV").textContent = b.emotion
    ? t("emotion." + b.emotion) +
      (typeof b.emotion_confidence === "number"
        ? " (" + b.emotion_confidence.toFixed(2) + ")" : "")
    : "—";
  setBar("fatigueBar", b.fatigue ?? 0);
  setBar("boredomBar", b.boredom ?? 0);
  setBar("arousalBar", b.arousal ?? 0);
  setBar("valenceBar", b.valence ?? 0.5);
  setBar("moodBar", b.mood ?? 0.5);
  setBar("curiosityBar", b.curiosity ?? 0);
  setBar("moodArousalBar", b.mood_arousal ?? 0);
  $("bodyExtra").textContent = t("body.work") + (b.work_units ?? 0) +
    " · " + t("body.engaged") + (b.engaged_count ?? 0);

  const v = j.voice || {};
  $("voiceIcon").classList.toggle("talking", (j.commands_pending ?? 0) > 0);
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
  $("auditions").textContent = j.words?.auditions ?? "—";
  $("feedback").textContent = j.words?.feedback ?? "—";
  const imitation = j.words?.imitation || {};
  $("imitation").textContent = imitation.attempts == null
    ? "—" : imitation.attempts + " / " + (imitation.successes ?? 0);
  $("imitationErr").textContent = imitation.last?.error == null
    ? "—" : Number(imitation.last.error).toFixed(3);
  $("wordForms").textContent = j.words?.phrases ?? "—";
  const hearing = j.senses?.hearing || {};
  $("keyV").textContent = (hearing.mode && hearing.key)
    ? t("mode." + hearing.mode) + " " + hearing.key
    : "—";
  $("streams").textContent = hearing.streams_this_act ?? "—";
  $("uplink").textContent = j.uplink
    ? j.uplink.received + " / " + j.uplink.rejected
    : "off";
  // One icon per question: is a device actually reporting?  A name that is
  // listed but silent is a different fact from a room with no phone in it.
  const devices = j.uplink?.devices || {};
  const names = Object.keys(devices);
  const nowS = Date.now() / 1000;
  const staleS = j.device_stale_s ?? 90;
  const liveNames = names.filter(
    n => nowS - (devices[n].last_seen || 0) < staleS);
  $("deviceIcon").classList.toggle("seen", liveNames.length > 0);
  $("deviceNote").textContent = names.length
    ? names.map(n => n + " · " + (
        liveNames.includes(n) ? t("device.live") : t("device.silent")
      )).join("  |  ")
    : t("device.none");
  $("awareness").textContent = (j.senses?.awareness_level ?? 0).toFixed(2);
  $("senseLoad").textContent = (j.senses?.sensory_load ?? 0).toFixed(2);
  const pred = j.prediction || {};
  $("predConf").textContent = pred.confidence !== undefined
    ? Number(pred.confidence).toFixed(2) : "—";
  $("predNovelty").textContent = pred.novelty !== undefined
    ? Number(pred.novelty).toFixed(2) : "—";

  const sightNow = j.senses?.seeing || {};
  const soundNow = j.senses?.hearing || {};
  $("focusPair").textContent =
    (sightNow.focus_level ?? 0).toFixed(2) + " / " +
    (soundNow.focus_level ?? 0).toFixed(2);
  $("senseGain").textContent =
    (sightNow.visual_acuity ?? 0).toFixed(2) + " / " +
    (soundNow.hearing_sensitivity ?? 0).toFixed(2);
  const errors = pred.errors || {};
  $("predErrors").textContent = ["0.25", "2.0", "10.0"].map(h =>
    errors[h] !== undefined ? Number(errors[h]).toFixed(3) : "—"
  ).join(" / ");
  $("clockAdjust").textContent = j.clock_adjustments ?? "—";
  $("deviceStale").textContent =
    j.device_stale_s !== undefined ? Number(j.device_stale_s).toFixed(0) + " s" : "—";
  $("sightStats").textContent =
    (sightNow.unique_objects ?? "—") + " / " +
    (sightNow.total_things_seen ?? "—") + " / " +
    (sightNow.visual_memory_size ?? "—");
  $("hearStats").textContent =
    (soundNow.sound_categories ?? "—") + " / " +
    (soundNow.streams_this_act ?? "—");
  $("wakeCounts").textContent =
    (j.startle_count ?? 0) + " / " + (j.operator_wakes ?? 0);
  $("senseFlags").textContent =
    (sightNow.camera_available ? "on" : "off") + " / " +
    (j.senses?.fatigue_level ?? 0).toFixed(2);
  $("keyConf").textContent = (soundNow.mode_confidence ?? 0).toFixed(2);
  $("buildInfo").textContent =
    "v" + (j.schema_version ?? "?") + " · " + (j.boot_id ?? "—");

  const wm = j.world_model || {};
  const wmTable = $("wmTable");
  while (wmTable.rows.length > 1) wmTable.deleteRow(1);
  Object.keys(wm).sort().forEach(kind => {
    const model = (wm[kind] || {}).model || {};
    Object.keys(model).sort((a, b) => Number(a) - Number(b)).forEach(h => {
      const m = model[h] || {};
      const row = wmTable.insertRow();
      [
        kind,
        h + " s",
        m.learned === null || m.learned === undefined
          ? "—" : Number(m.learned).toFixed(4),
        m.hand === null || m.hand === undefined
          ? "—" : Number(m.hand).toFixed(4),
        m.samples ?? 0,
        m.samples ? (m.better ? t("wm.yes") : t("wm.no")) : "—",
      ].forEach(value => {
        row.insertCell().textContent = value;
      });
    });
  });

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

  const hist = j.history || null;
  $("historyCard").style.display =
    (hist && hist.metrics && hist.metrics.length) ? "" : "none";
  if (hist && hist.metrics && hist.metrics.length) {
    $("histNote").textContent = hist.snapshots + " " + t("hist.note");
    const ht = $("histTable");
    while (ht.rows.length > 1) ht.deleteRow(1);
    hist.metrics.slice(0, 12).forEach(m => {
      const row = ht.insertRow();
      [
        m.metric,
        Number(m.first).toFixed(3),
        Number(m.last).toFixed(3),
        (m.delta >= 0 ? "+" : "") + Number(m.delta).toFixed(3),
        textSpark(m.series),
      ].forEach(value => { row.insertCell().textContent = value; });
    });
  }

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

  const world = j.world || null;
  $("worldCard").style.display = world ? "" : "none";
  if (world) {
    const fwd = Object.keys(world.forward || {}).map(
      key => key + " " + (world.forward[key] == null
        ? "—" : Number(world.forward[key]).toFixed(3))).join(" · ");
    const room = [];
    if (world.tv !== undefined) {
      room.push(t("world.tv") + " " + (world.tv ? t("world.on") : t("world.off")));
    }
    if (world.phone !== undefined) {
      room.push(t("world.phone") + " " + (world.phone ? t("world.on") : t("world.off")));
    }
    if (world.teacher) {
      room.push(t("world.teacher") + " " + (world.teacher.backend || "?"));
    }
    const strict = [
      ["reach", world.reach_successes, world.reach_attempts],
      ["move", world.move_successes, world.move_attempts],
      ["turn", world.turn_successes, world.turn_attempts],
    ].filter(row => (row[2] ?? 0) > 0).map(row =>
      row[0] + " " + (row[1] ?? 0) + "/" + row[2]).join(" · ");
    $("worldNote").textContent =
      (world.run || "world") + " · " + hum(world.age_s ?? 0) + " · " +
      (world.steps ?? 0) + " " + t("world.steps") + " · " +
      (room.length ? room.join(" · ") + " · " : "") +
      t("world.touched") + " " + ((world.touched || []).length) +
      " · " + t("world.joints") + " " +
      (world.joint_attention_episodes ?? 0) +
      (strict ? " · " + strict : "") +
      (fwd ? " · " + fwd : "");
    refreshWorld();
  }

  syncKnobs(j.params);
}

const worldView = { url: null, busy: false };
async function refreshWorld() {
  if (worldView.busy || !token()) return;
  worldView.busy = true;
  try {
    const r = await fetch("/api/world.jpg", {
      headers: { Authorization: "Bearer " + token() },
    });
    if (!r.ok) { $("worldCard").style.display = "none"; return; }
    const blob = await r.blob();
    if (worldView.url) URL.revokeObjectURL(worldView.url);
    worldView.url = URL.createObjectURL(blob);
    $("worldView").src = worldView.url;
  } catch (e) {
    // Keep the last view; a missed frame is not a state change.
  } finally {
    worldView.busy = false;
  }
}

async function tick() {
  if (!token()) { note(t("needtoken")); return; }
  if (!voiceLab.loaded) vlLoad();
  try {
    const r = await fetch("/api/status", { headers: { Authorization: "Bearer " + token() } });
    if (r.status === 401) { note(t("refused")); return; }
    if (!r.ok) { note(t("nohost") + await whyFailed(r)); return; }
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
    recordSample(j);
    drawCharts();
    note(t("live"));
  } catch (e) {
    note(t("nohost") + e);
  }
}

// One place for "the host said no": an HTTP failure must never be rendered
// as if it were an answer from the bot (2026-11-01, after a 413 was shown
// as "nothing worth keeping").
async function whyFailed(response) {
  let why = response.status;
  try { why = (await response.json()).error || why; } catch (e) {}
  return why;
}

async function setParam(name, value) {
  try {
    const number = Number(value);
    if (!isFinite(number)) {
      $("knobNote").textContent = name + ": " + t("refuse") + value;
      return;
    }
    const body = {};
    body[name] = number;
    const r = await fetch("/api/params", {
      method: "POST",
      headers: { Authorization: "Bearer " + token(),
                 "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!r.ok) {
      $("knobNote").textContent =
        name + ": " + t("refuse") + await whyFailed(r);
      return;
    }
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

// -- knob help ---------------------------------------------------------
// One fixed tooltip for every "i": the cards clip their overflow, so a CSS
// ::after would be cut off at the card edge.  Hover and keyboard focus both
// open it; a click keeps it open on touch screens.
// The element itself sits after this script, so look it up when needed
// rather than at parse time.
function tipElement() { return document.getElementById("tipbox"); }
let tipOwner = null;

function showTip(owner) {
  const tipbox = tipElement();
  if (!tipbox || !owner.dataset.tip) return;
  tipOwner = owner;
  tipbox.textContent = owner.dataset.tip;
  tipbox.classList.add("on");
  const at = owner.getBoundingClientRect();
  const width = tipbox.offsetWidth;
  const height = tipbox.offsetHeight;
  let left = at.left;
  let top = at.bottom + 6;
  if (left + width > window.innerWidth - 8) {
    left = window.innerWidth - width - 8;
  }
  if (top + height > window.innerHeight - 8) {
    top = at.top - height - 6;
  }
  tipbox.style.left = Math.max(8, left) + "px";
  tipbox.style.top = Math.max(8, top) + "px";
}

function hideTip() {
  const tipbox = tipElement();
  if (tipbox) tipbox.classList.remove("on");
  tipOwner = null;
}

document.querySelectorAll(".info").forEach(owner => {
  owner.addEventListener("mouseenter", () => showTip(owner));
  owner.addEventListener("focus", () => showTip(owner));
  owner.addEventListener("mouseleave", hideTip);
  owner.addEventListener("blur", hideTip);
  owner.addEventListener("click", event => {
    event.preventDefault();
    if (tipOwner === owner) hideTip();
    else showTip(owner);
  });
});
window.addEventListener("scroll", hideTip, true);
// Resize moves the button, so put the tip back under it rather than drop it.
window.addEventListener("resize", () => { if (tipOwner) showTip(tipOwner); });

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

const mic = { stream: null, ctx: null, node: null, buffer: [], length: 0,
              rate: 44100, seen: 0, kept: 0 };
const voiceLoop = { timer: null, ctx: null, busy: false };

async function toggleMic() {
  if (mic.stream) { stopMic(); return; }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
    $("micNote").textContent = t("mic.insecure");
    if (!voiceLoop.timer) $("voiceNote").textContent = t("voice.loop.fallback");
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
    mic.seen = 0;
    mic.kept = 0;
    mic.node.onaudioprocess = event => {
      const data = event.inputBuffer.getChannelData(0);
      let sum = 0;
      for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
      const rms = Math.sqrt(sum / data.length);
      $("micLevel").style.width = Math.min(100, rms * 400) + "%";
      mic.buffer.push(new Float32Array(data));
      mic.length += data.length;
      // Half a second, as the cap comment says: one second at 48 kHz used to
      // fill the whole allowance, so a slightly different device rate made
      // every send too large.
      if (mic.length >= mic.rate / 2) flushMic();
    };
    source.connect(mic.node);
    mic.node.connect(mic.ctx.destination);
    $("micBtn").textContent = t("mic.stop");
    $("micNote").textContent = t("mic.on") + Math.round(mic.rate) + " Hz";
    $("micIcon").classList.add("on");
  } catch (e) {
    $("micNote").textContent = t("mic.denied") + e;
    if (!voiceLoop.timer) $("voiceNote").textContent = t("voice.loop.fallback");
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
  $("micIcon").classList.remove("on");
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
    if (!r.ok) {
      // A refused request is not a judgement by the gate.  Saying "nothing
      // worth keeping" here hid a 413 for a whole session (2026-11-01).
      $("micNote").textContent = t("mic.failed") + await whyFailed(r);
      return;
    }
    const answer = await r.json();
    if (!mic.stream) return;      // stopped while the upload was in flight
    mic.seen += 1;
    if (answer.recorded) mic.kept += 1;
    // The gate's own numbers, so "nothing worth keeping" comes with a reason
    // instead of looking like a broken microphone (2026-11-01).
    const s = Number(answer.salience);
    const g = Number(answer.gate);
    const why = isFinite(s) && isFinite(g)
      ? " · " + s.toFixed(2) + (answer.recorded ? " ≥ " : " < ") +
        g.toFixed(2)
      : "";
    const tally = " · " + mic.kept + "/" + mic.seen;
    if (answer.self) $("micNote").textContent = t("mic.self") + tally;
    else if (answer.recorded) $("micNote").textContent =
      t("mic.kept") + why + tally;
    else if (answer.silence) $("micNote").textContent =
      t("mic.silence") + tally;
    else $("micNote").textContent = t("mic.dull") + why + tally;
  } catch (e) {
    $("micNote").textContent = t("mic.failed") + e;
  }
}

function waitMs(ms) {
  return new Promise(resolve => setTimeout(resolve, ms));
}

function playTone(hz, ms) {
  return new Promise(resolve => {
    const ctx = voiceLoop.ctx;
    if (!ctx || hz <= 0 || ms <= 0) { setTimeout(resolve, Math.max(0, ms)); return; }
    const now = ctx.currentTime;
    const end = now + ms / 1000;
    const fade = Math.min(0.01, ms / 4000);
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "sine";
    osc.frequency.value = hz;
    gain.gain.setValueAtTime(0, now);
    gain.gain.linearRampToValueAtTime(0.25, now + fade);
    gain.gain.setValueAtTime(0.25, Math.max(now + fade, end - fade));
    gain.gain.linearRampToValueAtTime(0, end);
    osc.connect(gain).connect(ctx.destination);
    osc.start(now);
    osc.stop(end + 0.02);
    setTimeout(resolve, ms);
  });
}

function resonate(input, rate, hz, bandwidth) {
  const r = Math.exp(-Math.PI * bandwidth / rate);
  const theta = 2.0 * Math.PI * hz / rate;
  const a1 = 2.0 * r * Math.cos(theta);
  const a2 = -r * r;
  const out = new Float64Array(input.length);
  for (let n = 0; n < input.length; n++) {
    const previous = n > 0 ? out[n - 1] : 0;
    const before = n > 1 ? out[n - 2] : 0;
    out[n] = input[n] + a1 * previous + a2 * before;
  }
  return out;
}

function glideResonate(input, rate, startHz, endHz, bandwidth, transition) {
  // Time-varying centre frequency for the first `transition` samples:
  // coarticulation from the previous syllable (Dorman et al. 1977).
  const count = Math.max(0, Math.min(input.length, transition || 0));
  if (!count || Math.abs(startHz - endHz) < 1e-9) {
    return resonate(input, rate, endHz, bandwidth);
  }
  const r = Math.exp(-Math.PI * bandwidth / rate);
  const out = new Float64Array(input.length);
  let previous = 0.0;
  let before = 0.0;
  for (let n = 0; n < input.length; n++) {
    const fraction = n < count ? n / count : 1.0;
    const hz = startHz + (endHz - startHz) * fraction;
    const theta = 2.0 * Math.PI * hz / rate;
    const a1 = 2.0 * r * Math.cos(theta);
    const a2 = -r * r;
    const value = input[n] + a1 * previous + a2 * before;
    out[n] = value;
    before = previous;
    previous = value;
  }
  return out;
}

function makeVowelPcm(f1, f2, ms, burstHz, fromF1, fromF2, transitionMs) {
  // A canonical syllable is CV, so a stop can be prepended: 30 ms of
  // closure, then a 10 ms release burst whose centre is the vowel's own F2
  // locus, then the vowel (Stevens & Blumstein 1978; Dorman et al. 1977).
  // Optional fromF1/fromF2 + transitionMs glide the vowel body from the
  // preceding syllable's formants to this target.
  const rate = 44100;
  const count = Math.max(1, Math.floor(rate * ms / 1000));
  const closure = burstHz ? Math.floor(rate * 0.030) : 0;
  const burst = burstHz ? Math.floor(rate * 0.010) : 0;
  const lead = closure + burst;
  const source = new Float64Array(count);
  const period = Math.max(1, Math.floor(rate / 120.0));
  for (let i = 0; i < count; i += period) source[i] = 1.0;
  const hasGlide = fromF1 && fromF2 && transitionMs > 0;
  const transition = hasGlide
    ? Math.min(count, Math.floor(rate * transitionMs / 1000)) : 0;
  const shaped = glideResonate(source, rate,
                               hasGlide ? fromF1 : f1, f1, 90.0,
                               transition);
  const shaped2 = glideResonate(shaped, rate,
                                hasGlide ? fromF2 : f2, f2, 110.0,
                                transition);
  let peak = 0.0;
  for (const value of shaped2) peak = Math.max(peak, Math.abs(value));
  const pcm = new Int16Array(lead + count);
  if (peak <= 0) return pcm;
  const fade = Math.min(count / 4, Math.floor(rate / 100));
  for (let i = 0; i < count; i++) {
    let envelope = 1.0;
    if (i < fade) envelope = i / fade;
    else if (i > count - fade) envelope = (count - i) / fade;
    const value = shaped2[i] / peak * 9000.0 * 0.8 * envelope;
    pcm[lead + i] = Math.max(-32768, Math.min(32767, Math.round(value)));
  }
  if (burstHz) {
    // Deterministic noise, decaying over the burst, centred on burstHz.
    let seed = 20261102;
    for (let i = 0; i < burst; i++) {
      seed = (seed * 1103515245 + 12345) & 0x7fffffff;
      const noise = (seed / 0x7fffffff) * 2 - 1;
      const envelope = 1.0 - i / burst;
      const value = Math.sin(2 * Math.PI * burstHz * i / rate) * noise *
                    9000.0 * 0.35 * envelope;
      pcm[closure + i] = Math.max(-32768, Math.min(32767, Math.round(value)));
    }
  }
  return pcm;
}

function playPcm(pcm, ms) {
  return new Promise(resolve => {
    const ctx = voiceLoop.ctx;
    if (!ctx || !pcm.length) { setTimeout(resolve, Math.max(0, ms)); return; }
    const buffer = ctx.createBuffer(1, pcm.length, 44100);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < pcm.length; i++) data[i] = pcm[i] / 32768.0;
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);
    source.start();
    setTimeout(resolve, ms);
  });
}

function sayPcm(command) {
  const f1 = Number(command.f1) || 0;
  const f2 = Number(command.f2) || 0;
  const ms = Number(command.ms) || 250;
  const burstHz = command.onset === "stop"
    ? (Number(command.burst_hz) || 0) : 0;
  const fromF1 = Number(command.from_f1) || 0;
  const fromF2 = Number(command.from_f2) || 0;
  const transitionMs = Number(command.transition_ms) || 0;
  return { pcm: makeVowelPcm(f1, f2, ms, burstHz,
                             fromF1, fromF2, transitionMs),
           played: ms + (burstHz ? 40 : 0) };
}

async function playPhrase(commands) {
  // One utterance: play each syllable in order, keep the gaps.  Hearing the
  // result is the microphone's job; nothing is sent back through a private
  // channel (2026-11-02, the camera/microphone boundary).
  for (const command of commands) {
    if (command.cmd === "say") {
      const { pcm, played } = sayPcm(command);
      await playPcm(pcm, played);
      continue;
    }
    for (const note of command.notes || []) {
      const hz = Number(note[0]) || 0;
      const ms = Number(note[1]) || 0;
      if (hz > 0) {
        await playTone(hz, ms);
      } else {
        await waitMs(ms);
      }
    }
  }
}

async function playVoice(command) {
  if (command.cmd === "say") {
    await playPhrase([command]);
    return;
  }
  for (const note of command.notes || []) {
    const hz = Number(note[0]) || 0;
    const ms = Number(note[1]) || 0;
    if (hz > 0) await playTone(hz, ms);
    else await waitMs(ms);
  }
}

async function pollVoice() {
  if (voiceLoop.busy || !token()) return;
  try {
    const r = await fetch("/api/voice", {
      headers: { Authorization: "Bearer " + token() },
    });
    if (r.status === 401) {
      // A rejected token must stop the loop, not leave it spinning silently
      // and looking alive (2026-11-01).
      clearInterval(voiceLoop.timer);
      voiceLoop.timer = null;
      $("voiceBtn").textContent = t("voice.loop.start");
      $("voiceNote").textContent = t("refused");
      return;
    }
    if (!r.ok) {
      $("voiceNote").textContent = t("voice.loop.fail") + await whyFailed(r);
      return;
    }
    const j = await r.json();
    const commands = (j.commands || []).filter(
      c => c.cmd === "say" || c.cmd === "tone");
    if (!commands.length) return;
    voiceLoop.busy = true;
    if (commands.some(command => command.cmd === "say")) {
      await playPhrase(commands);
    } else {
      for (const command of commands) await playVoice(command);
    }
  } catch (e) {
    $("voiceNote").textContent = t("voice.loop.fail") + e;
  } finally {
    voiceLoop.busy = false;
  }
}

async function toggleVoiceLoop() {
  if (voiceLoop.timer) {
    clearInterval(voiceLoop.timer);
    voiceLoop.timer = null;
    $("voiceBtn").textContent = t("voice.loop.start");
    $("voiceNote").textContent = t("voice.loop.off");
    return;
  }
  if (!token()) { $("voiceNote").textContent = t("needtoken"); return; }
  if (!mic.stream) await toggleMic();
  if (!mic.stream) {
    // No microphone means no mouth either: the voice loop hears the speaker
    // only through the room, and a private loopback is not a sense organ
    // (2026-11-02).
    $("voiceNote").textContent = t("voice.loop.fallback");
    return;
  }
  $("voiceNote").textContent = t("voice.loop.on");
  voiceLoop.ctx = voiceLoop.ctx ||
    new (window.AudioContext || window.webkitAudioContext)();
  if (voiceLoop.ctx.state === "suspended") await voiceLoop.ctx.resume();
  $("voiceBtn").textContent = t("voice.loop.stop");
  voiceLoop.timer = setInterval(pollVoice, 2000);
  pollVoice();
}

// -- Voice Lab ---------------------------------------------------------
// Parameters are sent to the local host; the host renders the authoritative
// WAV with core/voice_identity.py.  Nothing here touches the bot's memory
// or senses: it is an operator output-design tool.
const voiceLab = { loaded: false, busy: false, schema: null, sliders: {} };
const VL_SIMPLE = ["f0", "oq", "sq", "jitter", "shimmer", "breath",
                   "bw1", "bw2"];
const VL_UPPER = ["upper_f3", "upper_f4", "upper_f5"];
const VL_UPBW = ["upper_bw3", "upper_bw4", "upper_bw5"];
const VL_LABELS = {
  f0: "F0 Hz", oq: "OQ", sq: "SQ", jitter: "jitter", shimmer: "shimmer",
  breath: "breath", bw1: "BW F1", bw2: "BW F2",
  upper_f3: "F3 Hz", upper_f4: "F4 Hz", upper_f5: "F5 Hz",
  upper_bw3: "BW3", upper_bw4: "BW4", upper_bw5: "BW5", seed: "seed"
};

function vlFormat(key, value, step) {
  if (key === "seed") return String(Math.round(Number(value)));
  if (step >= 1) return Number(value).toFixed(0);
  if (step >= 0.01) return Number(value).toFixed(2);
  if (step >= 0.001) return Number(value).toFixed(3);
  return Number(value).toFixed(4);
}

function vlBuild(schema) {
  const ps = $("vlPreset");
  ps.innerHTML = "";
  Object.keys(schema.presets || {}).forEach(name => {
    const opt = document.createElement("option");
    opt.value = name; opt.textContent = name; ps.appendChild(opt);
  });
  const custom = document.createElement("option");
  custom.value = "__custom__"; custom.textContent = "custom";
  ps.appendChild(custom);

  const vs = $("vlVowel");
  vs.innerHTML = "";
  (schema.vowels || []).forEach(row => {
    const opt = document.createElement("option");
    opt.value = JSON.stringify([row.f1, row.f2]);
    opt.textContent = row.label + " (" + row.f1 + "/" + row.f2 + ")";
    vs.appendChild(opt);
  });

  const holder = $("vlSliders");
  holder.innerHTML = "";
  const order = [...VL_SIMPLE, ...VL_UPPER, ...VL_UPBW, "seed"];
  order.forEach(key => {
    const range = (schema.ranges || {})[key];
    if (!range) return;
    const row = document.createElement("div");
    row.className = "knobrow";
    const label = document.createElement("span");
    label.className = "kname";
    label.textContent = VL_LABELS[key] || key;
    const input = document.createElement("input");
    input.className = "knob";
    input.type = key === "seed" ? "number" : "range";
    input.min = range.min; input.max = range.max;
    input.step = range.step;
    const out = document.createElement("span");
    out.className = "kval";
    out.id = "vlv_" + key;
    input.addEventListener("input", () => {
      out.textContent = vlFormat(key, input.value, range.step);
      if (ps.value !== "__custom__") ps.value = "__custom__";
    });
    row.appendChild(label); row.appendChild(input); row.appendChild(out);
    holder.appendChild(row);
    voiceLab.sliders[key] = input;
  });
  ps.addEventListener("change", () => {
    const picked = (schema.presets || {})[ps.value];
    if (picked) vlSetPreset(picked);
  });
}

function vlSetPreset(preset) {
  const set = (key, value, step) => {
    const input = voiceLab.sliders[key];
    if (!input || value === undefined || value === null) return;
    input.value = value;
    const out = $("vlv_" + key);
    if (out) out.textContent = vlFormat(key, value, step || 0.01);
  };
  VL_SIMPLE.forEach(key => set(key, preset[key]));
  VL_UPPER.forEach((key, i) => set(key, (preset.upper || [])[i]));
  VL_UPBW.forEach((key, i) => set(key, (preset.upper_bw || [])[i]));
  set("seed", preset.seed, 1);
}

function vlCurrentPreset() {
  const name = $("vlPreset").value;
  const value = key => {
    const input = voiceLab.sliders[key];
    return input ? Number(input.value) : 0;
  };
  return {
    name: name === "__custom__" ? "custom" : name,
    mode: name === "baseline" ? "impulse" : "glottal",
    f0: value("f0"), oq: value("oq"), sq: value("sq"),
    jitter: value("jitter"), shimmer: value("shimmer"),
    breath: value("breath"), bw1: value("bw1"), bw2: value("bw2"),
    upper: [value("upper_f3"), value("upper_f4"), value("upper_f5")],
    upper_bw: [value("upper_bw3"), value("upper_bw4"),
               value("upper_bw5")],
    seed: Math.round(value("seed"))
  };
}

async function vlPost(payload) {
  const r = await fetch("/api/voice-lab", {
    method: "POST",
    headers: { Authorization: "Bearer " + token(),
               "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (!r.ok) throw new Error(await whyFailed(r));
  return await r.json();
}

async function vlLoad() {
  if (!token()) return;
  try {
    const r = await fetch("/api/voice-lab", {
      headers: { Authorization: "Bearer " + token() },
    });
    if (r.status === 401) return;
    if (!r.ok) {
      voiceLab.loaded = true;
      $("voiceLabCard").style.display = "none";
      return;
    }
    const j = await r.json();
    if (!j.ok || !j.schema) return;
    voiceLab.schema = j.schema;
    voiceLab.loaded = true;
    $("voiceLabCard").style.display = "";
    vlBuild(j.schema);
    const current = j.current || j.schema.presets.baseline;
    const known = (j.schema.presets || {})[current.name] ? current.name
      : "__custom__";
    $("vlPreset").value = known;
    vlSetPreset(current);
    $("vlNote").textContent = t("live");
  } catch (e) {
    $("vlNote").textContent = t("voicelab.failed") + e;
  }
}

async function vlPlay(kind) {
  if (!token() || voiceLab.busy) return;
  const mode = kind === "demo" ? "demo" : "vowel";
  let payload = {
    action: "preview", kind: mode, preset: vlCurrentPreset(),
  };
  if (mode === "vowel") {
    const opt = $("vlVowel").selectedOptions[0];
    if (!opt) return;
    const pair = JSON.parse(opt.value);
    payload.f1 = pair[0]; payload.f2 = pair[1];
    payload.ms = 250; payload.burst = true;
  }
  voiceLab.busy = true;
  $("vlNote").textContent = t("voicelab.playing");
  try {
    const j = await vlPost(payload);
    if (!j.ok) throw new Error(j.error || "preview failed");
    const raw = atob(j.wav_base64 || "");
    const bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    const url = URL.createObjectURL(new Blob([bytes], { type: "audio/wav" }));
    const audio = new Audio(url);
    audio.onended = () => URL.revokeObjectURL(url);
    await audio.play();
    $("vlNote").textContent = t("live");
  } catch (e) {
    $("vlNote").textContent = t("voicelab.failed") + e;
  } finally {
    voiceLab.busy = false;
  }
}

async function vlAnalyze() {
  if (!token() || voiceLab.busy) return;
  voiceLab.busy = true;
  $("vlNote").textContent = t("voicelab.analyzing");
  try {
    const j = await vlPost({ action: "analyze", preset: vlCurrentPreset() });
    if (!j.ok) throw new Error(j.error || "analyze failed");
    const report = j.report || {};
    $("vlSummary").textContent = "max " + Number(report.max_error || 0).toFixed(3)
      + " · mean " + Number(report.mean_error || 0).toFixed(3)
      + " · " + (report.ok ? "✓" : "✗") + " (" +
      (report.failures || 0) + ")";
    const table = $("vlReport");
    while (table.rows.length > 1) table.deleteRow(1);
    (report.vowels || []).forEach(row => {
      const tr = table.insertRow();
      tr.insertCell().textContent = row.label;
      tr.insertCell().textContent = (row.target || []).join(" / ");
      tr.insertCell().textContent = (row.heard || []).join(" / ") || "—";
      tr.insertCell().textContent = Number(row.error || 0).toFixed(3);
      tr.insertCell().textContent = row.ok ? "✓" : "✗";
    });
    $("vlNote").textContent = t("live");
  } catch (e) {
    $("vlNote").textContent = t("voicelab.failed") + e;
  } finally {
    voiceLab.busy = false;
  }
}

async function vlSave() {
  if (!token() || voiceLab.busy) return;
  voiceLab.busy = true;
  try {
    const j = await vlPost({ action: "save", preset: vlCurrentPreset() });
    if (!j.ok) throw new Error(j.error || "save failed");
    $("vlNote").textContent = t("voicelab.saved") + " " + j.preset.name;
  } catch (e) {
    $("vlNote").textContent = t("voicelab.failed") + e;
  } finally {
    voiceLab.busy = false;
  }
}

applyLang();
$("token").value = token();
if (!token() && localStorage.getItem(KEY)) note(t("token.cleaned"));
tick();
setInterval(tick, 2000);
</script>
<div class="tipbox" id="tipbox"></div>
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
        if path == WORLD_PATH:
            # A live operator view of the virtual world, not a memory.  The
            # frame is encoded on request and never written to disk (IO-5).
            if not self._bearer_ok():
                return self._send(
                    401, {"ok": False, "error": "unauthorised"},
                    "application/json")
            getter = getattr(self.server, "control_world", None)
            if not callable(getter):
                return self._send(404, {"ok": False, "error": "no world"})
            try:
                blob = getter()
            except Exception as exc:        # noqa: BLE001
                return self._send(500, {"ok": False, "error": str(exc)})
            if not blob:
                return self._send(404, {"ok": False, "error": "no world"})
            return self._send(200, blob, "image/jpeg")
        if path == VOICE_LAB_PATH:
            if not self._bearer_ok():
                return self._send(
                    401, {"ok": False, "error": "unauthorised"},
                    "application/json")
            lab = getattr(self.server, "control_voice_lab", None)
            if not callable(lab):
                return self._send(404, {"ok": False, "error": "no voice lab"})
            try:
                return self._send(200, lab("state", {}))
            except Exception as exc:        # noqa: BLE001
                return self._send(500, {"ok": False, "error": str(exc)})
        if path == VOICE_PATH:
            if not self._bearer_ok():
                return self._send(
                    401, {"ok": False, "error": "unauthorised"},
                    "application/json")
            take = getattr(self.server, "control_take", None)
            if not callable(take):
                return self._send(404, {"ok": False, "error": "no voice"})
            try:
                return self._send(200, {"ok": True, "commands": take()})
            except Exception as exc:        # noqa: BLE001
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
                        AUDIO_PATH, VOICE_LAB_PATH):
            return self._send(404, {"ok": False, "error": "not found"})
        if not self._bearer_ok():
            return self._send(401, {"ok": False, "error": "unauthorised"})

        length = int(self.headers.get("Content-Length") or 0)
        # No route here takes more than the audio cap.  Checking only the
        # audio routes left the rest of an oversized body in the socket,
        # where the next keep-alive request would read it as its own
        # (found 2026-11-01 while auditing the 413).
        if length > AUDIO_MAX_BYTES:
            # Refuse instead of truncating: a client that sends two seconds
            # must not be told the whole thing was heard.  Drain a bounded
            # amount first, or the answer is lost in a reset and the client
            # only sees a dead connection (found 2026-11-01 with a 128 KiB
            # cap: the socket buffer is smaller than the refused body).
            self.close_connection = True
            remaining = min(length, AUDIO_DRAIN_BYTES)
            while remaining > 0:
                block = self.rfile.read(min(64 * 1024, remaining))
                if not block:
                    break
                remaining -= len(block)
            return self._send(413, {"ok": False, "error": "body too large",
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

            # Voice Lab: design a voice preset, preview it, analyse it and
            # save it.  Output only; no perception or memory is touched.
            if path == VOICE_LAB_PATH:
                lab = getattr(self.server, "control_voice_lab", None)
                if not callable(lab):
                    return self._send(404, {"ok": False, "error": "no voice lab"})
                try:
                    payload = json.loads(body.decode("utf-8")) if body else {}
                except (ValueError, UnicodeDecodeError):
                    return self._send(400, {"ok": False, "error": "bad json"})
                if not isinstance(payload, dict):
                    return self._send(400, {"ok": False, "error": "wanted an object"})
                return self._send(200, lab(payload.get("action"), payload))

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
                 audio=None, take=None, world=None, voice_lab=None,
                 bind="0.0.0.0", port=8766, token=""):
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
        self._take = take
        self._world = world
        self._voice_lab = voice_lab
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
        httpd.control_take = self._take
        httpd.control_world = self._world
        httpd.control_voice_lab = self._voice_lab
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
