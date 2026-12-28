#!/usr/bin/env python3
"""
Standalone self-test for the embodied articulatory voice loop.

Does not start a learning room, open a network socket, or touch Diles/live
state.  It exercises P0-P5 locally through ``core.voice_articulation`` and the
same ``formants.estimate`` ear, then can be hung as an independent periodic
check.

Usage:
    python voice_selftest.py [--json PATH] [--wav PATH]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import wave

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import formants
from core import parameters as P
from core import voice_articulation as A
from core import voice_identity as V
from core.voice import Voice
from core.words import Words, profile


def _self_hearing_check(identity="young", grid=False):
    body = A.ArticulatoryBody(identity)
    targets = list(V.SELF_HEARING_VOWELS)
    if grid:
        targets = [("%s/%s" % (f1, f2), float(f1), float(f2))
                   for f1 in (270, 350, 450, 550, 650, 730)
                   for f2 in (870, 1090, 1300, 1500, 1840, 2200, 2290)]
    rows = []
    failures = 0
    for label, f1, f2 in targets:
        plan = body.motor_plan(f1, f2)
        pcm = body.render_plan(plan, ms=220 if grid else 250)
        est = formants.estimate(pcm, A.SAMPLE_RATE, count=2)
        if len(est) < 2:
            err = 9.0
            heard = []
            failures += 1
        else:
            h1, h2 = float(est[0][0]), float(est[1][0])
            err = abs(h1 - f1) / f1 + abs(h2 - f2) / f2
            heard = [round(h1, 1), round(h2, 1)]
            if err >= 0.30:
                failures += 1
        rows.append({"vowel": label, "target": [f1, f2],
                     "heard": heard, "error": round(err, 4),
                     "ok": err < 0.30})
    return {"identity": identity, "grid": grid, "failures": failures,
            "max_error": round(max(r["error"] for r in rows), 4),
            "rows": rows}


def _loop_check(identity="young"):
    body = A.ArticulatoryBody(identity)
    loop = A.ArticulatoryVoiceLoop(body)
    words = Words()
    plan = loop.speak(300, 2200, ms=250)
    loop.arm_words_self(words, plan, now=100.0)
    vec = profile(plan["pcm"], A.SAMPLE_RATE)
    self_match = bool(vec is not None and words.is_self(vec, now=101.0))
    other = A.ArticulatoryBody("warm", tract_scale=1.12)
    other_pcm = other.render_motor(other.inverse(730, 1090), ms=250)
    other_vec = profile(other_pcm, A.SAMPLE_RATE)
    other_rejected = bool(other_vec is not None
                          and not words.is_self(other_vec, now=101.0))
    return {"identity": identity, "heard_error": plan.get("heard_error"),
            "self_match": self_match, "other_rejected": other_rejected,
            "ok": self_match and other_rejected
            and (plan.get("heard_error") or 9) < 0.30}


def _adapt_check():
    body = A.ArticulatoryBody("warm", inverse_bias=[0.05, -0.05, 0.0])
    loop = A.ArticulatoryVoiceLoop(body, motor_rate=0.7)
    first = loop.speak(300, 2200, ms=250)
    for _ in range(3):
        last = loop.speak(300, 2200, ms=250)
    return {"first_error": first.get("heard_error"),
            "last_error": last.get("heard_error"),
            "ok": (first.get("heard_error") or 9) > 0.12
            and (last.get("heard_error") or 9) < 0.30}


def _state_and_command_check():
    body = A.ArticulatoryBody("warm")
    motor = body.inverse(500, 1500)
    pcm_calm = body.render_motor(motor, ms=150,
                                 body_state={"arousal": 0.2, "fatigue": 0.1})
    pcm_high = body.render_motor(motor, ms=150,
                                 body_state={"arousal": 0.9, "fatigue": 0.0})
    command = {"cmd": "say", "call": "name", "ms": 200,
               "f1": 700.0, "f2": 1200.0, "onset": "stop"}
    cmd_pcm = body.render_command(command)
    call_pcm = body.render_command(
        {"cmd": "tone", "call": "startle",
         "notes": [[500, 90], [0, 40], [600, 90]]})
    seq = body.render_sequence([(700, 1200, 120), (300, 2200, 120)])
    return {"body_state_changes_sound": not np.array_equal(pcm_calm, pcm_high),
            "command_pcm": int(cmd_pcm.size),
            "call_pcm": int(call_pcm.size),
            "sequence_pcm": int(seq.size),
            "finite": bool(np.isfinite(cmd_pcm).all()
                           and np.isfinite(call_pcm).all()
                           and np.isfinite(seq).all())}


def _neural_self_hearing_check(identity="young"):
    """Optional HiFi-Glot self-hearing check with the calibrated neural ear."""
    try:
        from core import voice_neural as NR
        voice = NR.HiFiGlotVoice()
    except Exception as exc:                  # noqa: BLE001 - optional backend
        return {"available": False, "reason": str(exc), "ok": True,
                "failures": 0, "max_error": None}
    rows = []
    failures = 0
    for label, f1, f2 in V.SELF_HEARING_VOWELS:
        pcm = voice.render_vowel(f1, f2, ms=260.0, identity=identity)
        est = NR.neural_formants(pcm, NR.ARTIC_SR, count=2)
        if len(est) < 2:
            err = 9.0
            heard = []
            failures += 1
        else:
            h1, h2 = float(est[0][0]), float(est[1][0])
            err = abs(h1 - f1) / f1 + abs(h2 - f2) / f2
            heard = [round(h1, 1), round(h2, 1)]
            if err >= 0.30:
                failures += 1
        rows.append({"vowel": label, "target": [f1, f2],
                     "heard": heard, "error": round(err, 4),
                     "ok": err < 0.30})
    return {"available": True, "identity": identity,
            "failures": failures,
            "max_error": round(max(r["error"] for r in rows), 4),
            "rows": rows, "ok": failures == 0}


def _neural_closed_loop_check(identity="young"):
    """Optional neural forward model + closed-loop adaptation check."""
    try:
        from core import voice_neural as NR
        voice = NR.HiFiGlotVoice()
    except Exception as exc:                  # noqa: BLE001 - optional backend
        return {"available": False, "reason": str(exc), "ok": True,
                "failures": 0, "rows": []}
    targets = [("a", 730.0, 1090.0), ("ball", 700.0, 1200.0),
               ("outside", 300.0, 2200.0)]
    rows = []
    failures = 0
    for label, f1, f2 in targets:
        loop = NR.NeuralVoiceLoop(voice)
        trace = []
        for _ in range(6):
            plan = loop.speak(f1, f2, ms=260.0, identity=identity)
            trace.append(plan)
        first, last = trace[0], trace[-1]
        if "heard_error" not in first or "heard_error" not in last:
            failures += 1
            rows.append({"vowel": label, "target": [f1, f2],
                         "ok": False, "reason": "no_hearing"})
            continue
        forward_first = first.get("forward_error", 9.0)
        forward_last = last.get("forward_error", 9.0)
        ok = (last["heard_error"] < 0.30
              and last["heard_error"] < first["heard_error"]
              and forward_last <= forward_first + 1e-9)
        if not ok:
            failures += 1
        rows.append({
            "vowel": label, "target": [f1, f2],
            "first_error": round(first["heard_error"], 4),
            "last_error": round(last["heard_error"], 4),
            "forward_first": round(forward_first, 4),
            "forward_last": round(forward_last, 4),
            "inverse_bias": [round(v, 2) for v in loop.inverse_bias],
            "forward_bias": [round(v, 2) for v in loop.forward.bias],
            "ok": ok,
        })
    return {"available": True, "identity": identity,
            "failures": failures, "rows": rows, "ok": failures == 0}


def _write_demo(body, path):
    words = [(700, 1200), (700, 1200), (300, 2200), (300, 2200),
             (730, 1090), (700, 1200), (300, 870)]
    plan = []
    for index, (f1, f2) in enumerate(words):
        plan.extend([
            {"kind": "closure", "ms": 26},
            {"kind": "burst", "ms": 16, "f1": f1, "f2": f2,
             "amplitude": 0.30},
            {"kind": "aspirate", "ms": 24, "f1": f1, "f2": f2,
             "amplitude": 0.13},
            {"kind": "vowel", "f1": f1, "f2": f2, "ms": 185,
             "stress": 1.0 if index % 2 == 0 else 0.7},
            {"kind": "pause", "ms": 42 if index < len(words) - 1 else 0},
        ])
    seq = body.render_utterance(plan)
    peak = float(np.max(np.abs(seq))) or 1.0
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with wave.open(path, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(A.SAMPLE_RATE)
        handle.writeframes(
            (np.clip(seq / peak * 0.8, -1.0, 1.0) * 32767).astype("<i2").tobytes())
    return {"path": path, "seconds": round(float(seq.size) / A.SAMPLE_RATE, 3)}


def run_selftest(wav_path=None):
    started = time.time()
    results = {
        "self_hearing": _self_hearing_check("young"),
        "self_hearing_young": _self_hearing_check("young", grid=True),
        "self_hearing_warm_benchmark": _self_hearing_check("warm"),
        "loop": _loop_check("young"),
        "adaptation": _adapt_check(),
        "state_and_commands": _state_and_command_check(),
        "neural_self_hearing": _neural_self_hearing_check("young"),
        "neural_closed_loop": _neural_closed_loop_check("young"),
    }
    if wav_path:
        results["demo"] = _write_demo(A.ArticulatoryBody("young"), wav_path)
    checks = {
        "self_hearing": results["self_hearing"]["failures"] == 0,
        "self_hearing_young": results["self_hearing_young"]["failures"] == 0,
        "self_hearing_warm_benchmark": results["self_hearing_warm_benchmark"]["failures"] == 0,
        "loop": results["loop"]["ok"],
        "adaptation": results["adaptation"]["ok"],
        "state_and_commands": (
            results["state_and_commands"]["body_state_changes_sound"]
            and results["state_and_commands"]["finite"]
            and results["state_and_commands"]["command_pcm"] > 0
            and results["state_and_commands"]["call_pcm"] > 0
            and results["state_and_commands"]["sequence_pcm"] > 0),
        "neural_self_hearing": results["neural_self_hearing"]["ok"],
        "neural_closed_loop": results["neural_closed_loop"]["ok"],
    }
    results["checks"] = checks
    results["ok"] = all(checks.values())
    results["elapsed_s"] = round(time.time() - started, 2)
    return results


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", help="write full results as JSON")
    parser.add_argument("--wav", help="write demo WAV")
    args = parser.parse_args(argv)
    results = run_selftest(wav_path=args.wav)
    if args.json:
        os.makedirs(os.path.dirname(os.path.abspath(args.json)),
                    exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2, ensure_ascii=False)
    print(json.dumps({
        "ok": results["ok"],
        "checks": results["checks"],
        "self_hearing_max": results["self_hearing"]["max_error"],
        "self_hearing_young_max": results["self_hearing_young"]["max_error"],
        "neural_self_hearing": results["neural_self_hearing"]["available"],
        "neural_self_hearing_max": results["neural_self_hearing"].get("max_error"),
        "neural_self_hearing_failures": results["neural_self_hearing"]["failures"],
        "neural_closed_loop": results["neural_closed_loop"]["available"],
        "neural_closed_loop_failures": results["neural_closed_loop"]["failures"],
        "adaptation": results["adaptation"],
        "elapsed_s": results["elapsed_s"],
    }, indent=2, ensure_ascii=False))
    return 0 if results["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
