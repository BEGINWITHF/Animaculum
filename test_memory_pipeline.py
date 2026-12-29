"""
Tests for the memory pipeline: WHEN to memorize and WHEN to forget.

Design clauses: STEP-1 (self improving sleeping system), PIPE-2 (memory
pipeline controls when to memorize / forget), COG-3 (sleep sorts memories).

Run:
    python -m pytest test_memory_pipeline.py -v
"""

import json
import os
import sys
import time
from datetime import datetime

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core.memory_pipeline import (
    MemoryPipeline,
    _fingerprint,
    audio_salience,
    visual_salience,
)
from core.parameters import accessibility
from core import parameters as P
from core.body import Body
from core.episodes import LongTermEpisodes
from core.hearing import HearingSystem
from core.seeing import SeeingSystem
from core.pure_learning import PureLearningSystem
from core.sensory import SensorySystem


def local_epoch(hour, minute=0):
    """
    An epoch whose *local* wall clock reads hour:minute.

    `mktime` takes a local-time tuple, which is what a chronotype is stated
    in; `hour * 3600` would be UTC and would quietly test a different hour
    on every machine east or west of Greenwich.
    """
    stamp = time.mktime((2026, 6, 1, hour, minute, 0, 0, 0, -1))
    return stamp


def new_pipeline(tmp_path, **policy):
    return MemoryPipeline(data_dir=str(tmp_path / "mem"), policy=policy or None)


# ---------------------------------------------------------------------------
# When to memorize
# ---------------------------------------------------------------------------

def test_unimportant_events_are_never_memorized(tmp_path):
    """IO/PIPE-2: not everything that happens deserves to be remembered."""
    p = new_pipeline(tmp_path, min_salience=0.25)

    assert p.record("hearing", {"volume_band": 1}, salience=0.10) is None
    assert p.record("hearing", {"volume_band": 2}, salience=0.24) is None

    assert len(p.consciousness) == 0
    assert len(p.recent) == 0
    assert p.total_dropped == 2
    assert p.total_recorded == 0


def test_important_events_are_memorized(tmp_path):
    p = new_pipeline(tmp_path)

    entry = p.record("seeing", {"objects": ["cup"]}, salience=0.7)

    assert entry is not None
    assert len(p.consciousness) == 1
    assert p.total_recorded == 1
    # nothing is stored that could go stale: the clocks are the memory
    assert entry["when_first"] <= entry["when_last_rehearsed"]
    assert accessibility(0.0) == 1.0


def test_repeats_reinforce_instead_of_duplicating(tmp_path):
    """Meeting the same thing twice must not create two memories."""
    p = new_pipeline(tmp_path)

    first = p.record("seeing", {"objects": ["cup"]}, salience=0.5, now=100.0)
    second = p.record("seeing", {"objects": ["cup"]}, salience=0.9, now=120.0)

    assert len(p.consciousness) == 1
    assert second is first
    assert second["hits"] == 2
    assert second["salience"] == 0.9
    # a repeat is a rehearsal: the clock moves forward, it does not decay
    assert second["when_last_rehearsed"] == 120.0


def test_fingerprint_is_stable_and_kind_scoped():
    a = _fingerprint("seeing", {"objects": ["cup"]})
    b = _fingerprint("seeing", {"objects": ["cup"]})
    c = _fingerprint("hearing", {"objects": ["cup"]})

    assert a == b
    assert a != c


def test_focus_overflow_sinks_instead_of_deleting(tmp_path):
    """OPEN-15 D: a full focus moves the stalest entry down, never drops it."""
    p = new_pipeline(tmp_path, conscious_capacity=3, window_s=30.0)

    # one entry per event, and events are 31 s apart so each is a new one
    for i in range(5):
        p.record("seeing", {"objects": [f"o{i}"]},
                 salience=0.5, now=1000.0 + i * 31.0)

    assert len(p.consciousness) == 3
    assert len(p.recent) == 2          # sunk, not deleted
    assert p.total_dropped == 0        # nothing was thrown away
    # the least recently rehearsed are the ones that moved down
    assert p.consciousness[-1]["payload"] == {"objects": ["o4"]}
    assert [e["payload"] for e in p.recent] == [
        {"objects": ["o0"]}, {"objects": ["o1"]}]


def test_soft_capacity_makes_crowding_age_faster(tmp_path):
    """OPEN-15 D: crowding changes the decay, not the membership."""
    assert accessibility(3600.0, load=0.0) > \
        accessibility(3600.0, load=3.0)
    # ...but a memory nobody has ever crowded still survives its 112 days
    assert accessibility(10 * 86400.0, load=0.0) >= 0.08


def test_accessibility_follows_the_published_fit(tmp_path):
    """OPEN-13/DATA-6: the curve is a citation, not a magic number."""
    # Murre & Dros (2015) Table 5, Ebbinghaus column, normalised to 1 at t=0
    assert accessibility(0.0) == 1.0
    assert accessibility(600) == pytest.approx(0.905, abs=0.002)     # 10 min
    assert accessibility(3600) == pytest.approx(0.627, abs=0.005)    # 1 h
    assert accessibility(86400) == pytest.approx(0.448, abs=0.005)   # 1 day

    # with the documented floor of 0.08 and nobody rehearsing: ~112 days
    assert accessibility(111 * 86400) > 0.08 > accessibility(114 * 86400)


# ---------------------------------------------------------------------------
# OPEN-16 (decided: G) - window gives the default cut, shock may cut early
# ---------------------------------------------------------------------------

def test_window_expires_and_the_next_observation_starts_a_new_event(tmp_path):
    p = new_pipeline(tmp_path, window_s=30.0)

    a = p.record("seeing", {"objects": ["cup"]}, salience=0.5, now=1000.0)
    same = p.record("seeing", {"objects": ["cup"]}, salience=0.5, now=1010.0)
    later = p.record("seeing", {"objects": ["cup"]}, salience=0.5, now=1040.0)

    assert same is a              # inside the window: one event
    assert later is not a         # window expired: new event
    assert len(p.consciousness) == 2


def test_content_shock_cuts_early(tmp_path):
    """G's exception: a prediction error spikes above this event's own baseline."""
    p = new_pipeline(tmp_path, window_s=30.0)

    steady = {"what": [[0.10, 0.10, 0.10]]}
    a = p.record("seeing", steady, salience=0.5, now=1000.0)
    for step in range(1, 15):       # let the model settle on that situation
        p.record("seeing", steady, salience=0.5, now=1000.0 + step)

    # The situation replaces itself: every dimension moves at once.
    b = p.record("seeing", {"what": [[0.90, 0.90, 0.90]]},
                 salience=0.5, now=1015.0)

    assert b is not a and a["key"] != b["key"]


def test_a_slow_drift_never_cuts_early(tmp_path):
    """
    The half of OPEN-21 point B that a frozen first frame could not do.

    A model that integrates the recent past follows a drift, so the error
    against it stays near its own baseline however far the input has walked
    from where the event began.  Compared against the event's first frame -
    the rule this replaced - this very same walk would have cut on frame two.
    """
    p = new_pipeline(tmp_path, window_s=30.0)

    entries = []
    for step in range(30):
        level = 0.015 * step                      # 0.00 -> 0.425, one way
        entry = p.record("seeing", {"what": [[level, level, level]]},
                         salience=0.5, now=1000.0 + step)
        entries.append(entry)

    assert all(entry is entries[0] for entry in entries)
    assert entries[-1]["payload"]["what"] == [[0.0, 0.0, 0.0]]   # first kept


def test_frame_to_frame_noise_does_not_cut_early(tmp_path):
    """
    The other half: an error that is always around the same size is that
    event's baseline, not a transient increase over it (Kurby & Zacks
    2008:163).
    """
    p = new_pipeline(tmp_path, window_s=30.0)

    entries = []
    for step in range(25):
        jitter = 0.04 if step % 2 else 0.00       # small, constant, noisy
        entry = p.record("seeing", {"what": [[jitter, jitter, jitter]]},
                         salience=0.5, now=1000.0 + step)
        entries.append(entry)

    assert all(entry is entries[0] for entry in entries)


def test_a_shock_cannot_cut_twice_in_the_same_window(tmp_path):
    """Otherwise G degenerates back into E (a new entry per frame)."""
    p = new_pipeline(tmp_path, window_s=30.0)

    steady = {"what": [[0.10, 0.10, 0.10]]}
    first = p.record("seeing", steady, salience=0.5, now=1000.0)
    for step in range(1, 15):
        p.record("seeing", steady, salience=0.5, now=1000.0 + step)

    second = p.record("seeing", {"what": [[0.90, 0.90, 0.90]]},
                      salience=0.5, now=1015.0)
    third = p.record("seeing", {"what": [[0.00, 0.50, 1.00]]},
                     salience=0.5, now=1017.0)

    assert second["key"] != first["key"]    # the one allowed early cut
    assert third["key"] == second["key"]    # second shock in the slot: refused


def test_scalar_readings_are_not_a_situation_change(tmp_path):
    """volume_band is a degree, not a new event (Zacks 2010 dimensions)."""
    p = new_pipeline(tmp_path, window_s=30.0)

    a = p.record("hearing", {"volume_band": 3}, salience=0.5, now=1000.0)
    b = p.record("hearing", {"volume_band": 17}, salience=0.5, now=1002.0)

    assert b is a


# ---------------------------------------------------------------------------
# When to sleep
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# When to sleep - OPEN-12: the two-process model, not a schedule
# ---------------------------------------------------------------------------

def test_pressure_accumulates_slowly_and_recovers_fast(tmp_path):
    """The asymmetry the whole idea rests on: chi_w = 18.2 h, chi_s = 4.2 h."""
    import math
    # one time constant: 63.2% of the way there, in both directions
    woke = P.advance_pressure(P.H_SLEEP, P.TAU_WAKE_S, asleep=False)
    assert woke == pytest.approx(1 - (1 - P.H_SLEEP) * math.exp(-1))
    slept = P.advance_pressure(0.67, P.TAU_SLEEP_S, asleep=True)
    assert slept == pytest.approx(0.67 * math.exp(-1))
    # recovery is ~4.3x faster than accumulation -> one night restores most
    assert P.TAU_WAKE_S / P.TAU_SLEEP_S == pytest.approx(4.3, abs=0.05)
    # a backwards clock changes nothing (and does not blow up)
    assert P.advance_pressure(0.5, -100, asleep=False) == 0.5


def test_thresholds_follow_the_circadian_rhythm(tmp_path):
    """H+(t) = H0+ + a*C(t), H-(t) = H0- + a*C(t) - Skeldon 2025 eq. 7/8."""
    # The trough is at 06:00 *local*, so the epoch is built from the wall
    # clock, not written as 6*3600 (which is 06:00 UTC - 14:00 in UTC+8).
    trough_at = local_epoch(6)
    peak_at = local_epoch(18)
    trough = P.thresholds(trough_at)
    peak = P.thresholds(peak_at)
    assert P.circadian_signal(trough_at) == pytest.approx(-1.0, abs=1e-9)
    assert P.circadian_signal(peak_at) == pytest.approx(1.0, abs=1e-9)
    assert trough[0] == pytest.approx(P.H_WAKE - P.CIRCADIAN_AMPLITUDE)
    assert peak[0] == pytest.approx(P.H_WAKE + P.CIRCADIAN_AMPLITUDE)
    # the gap never closes: that is what makes "startled awake" possible
    assert all(up > lo for up, lo in (trough, peak))


def test_the_trough_is_at_six_in_the_morning_here_not_in_utc():
    """
    The chronotype is a local-time statement (2026-10-29).

    Reading the phase straight off the epoch made the trough 06:00 UTC; on
    this machine that is 14:00, so the bot's biological night landed in the
    working day and it stayed up until breakfast.  Nothing measured it until
    somebody looked at the clock and asked why it was awake at midnight.
    """
    assert P.circadian_signal(local_epoch(6)) == pytest.approx(-1.0, abs=1e-9)
    assert P.circadian_signal(local_epoch(14)) != pytest.approx(-1.0, abs=0.1)


def test_sleep_pressure_is_charged_per_event_not_per_observation(tmp_path):
    """
    Found 2026-10-31.  `record()` runs for every passing frame, and pressure
    was charged on all of them, so it followed the device's frame rate rather
    than the day: one frame a second of ever-changing film put the bot to
    sleep in 5.5 minutes, and the live ledger shows four sleeps and two
    startle-wakes in the two hours it was fed.
    """
    p = new_pipeline(tmp_path)
    p.body = Body(now=0.0)
    p.pressure = 0.2
    p.pressure_ts = 0.0

    before = p.pressure
    for second in range(10):          # ten observations, one 30 s window
        p.record("hearing", {"what": [[0.1] * 11]}, salience=1.0,
                 now=float(second))
    one_event = p.pressure - before
    assert one_event == pytest.approx(P.PRESSURE_PER_EVENT * 1.5, rel=0.02)

    # crossing the window opens a second event, and that one is charged
    p.record("hearing", {"what": [[0.2] * 11]}, salience=1.0, now=31.0)
    assert p.pressure - before == pytest.approx(
        2 * P.PRESSURE_PER_EVENT * 1.5, rel=0.02)


def test_a_busy_four_hours_do_not_halve_the_day(tmp_path):
    """
    Two new events a minute (the 30 s window), every one of them novel, for
    four hours: pressure must stay in nudge territory rather than saturate.
    """
    p = new_pipeline(tmp_path)
    p.body = Body(now=0.0)
    p.pressure = P.H_SLEEP
    p.pressure_ts = 0.0
    p.last_sleep_ts = 0.0
    p.state_since = 0.0

    slept = None
    for event in range(4 * 60 * 2):
        now = event * 30.0 + 1.0
        p.record("hearing", {"what": [[0.001 * (event + 1)] * 11]},
                 salience=1.0, now=now)
        if p.transition(now) == "fell_asleep":
            slept = now
            break

    assert slept is None
    assert p.pressure < P.H_WAKE


def test_it_falls_asleep_when_pressure_passes_the_upper_threshold(tmp_path):
    """No time-of-day schedule anywhere - only pressure against a threshold."""
    p = new_pipeline(tmp_path)
    now = 1000.0
    p.asleep = False
    p.pressure_ts = now

    p.pressure = P.H_SLEEP            # 0.17: under every upper threshold
    assert p.due(now) is False

    p.pressure = 1.0                  # 1.0: over every upper threshold
    assert p.due(now) is True


def test_it_wakes_when_pressure_reaches_the_lower_threshold(tmp_path):
    p = new_pipeline(tmp_path)
    now = 1000.0
    p.asleep = True
    p.pressure_ts = now
    p.last_sleep_ts = now             # no sleep cycle has elapsed yet

    p.pressure = 1.0                  # still far above every lower threshold
    assert p.due(now) is False

    p.pressure = 0.0                  # under every lower threshold
    assert p.due(now) is True


def test_a_sleep_period_sorts_once_per_cycle(tmp_path):
    """OPEN-18a: the author chose one pass per 90-minute sleep cycle."""
    p = new_pipeline(tmp_path, sleep_cycle=90 * 60)
    now = 1000.0
    p.asleep = True
    p.pressure = 0.5
    p.pressure_ts = now
    p.last_sleep_ts = now

    assert p.due(now + 89 * 60) is False    # not yet a full cycle
    assert p.due(now + 91 * 60) is True     # next cycle is due


def test_sleep_pass_reports_which_transition_it_took(tmp_path):
    """Onset, then a mid-sleep cycle, then waking - three passes, one night."""
    p = new_pipeline(tmp_path, sleep_cycle=90 * 60)
    now = 1000.0
    p.asleep = False
    p.pressure = 1.0
    p.pressure_ts = now

    onset = p.sleep(now=now, reason="scheduled")
    assert onset["transition"] == "fell_asleep"
    assert onset["state"] == "asleep"
    assert p.asleep is True

    mid = p.sleep(now=now + 91 * 60, reason="scheduled")
    assert mid["transition"] == "cycle"
    assert p.asleep is True              # a cycle pass is still asleep

    p.pressure = 0.0                     # pressure spent itself overnight
    wake = p.sleep(now=now + 180 * 60, reason="scheduled")
    assert wake["transition"] == "woke"
    assert wake["state"] == "awake"
    assert p.asleep is False


def _simulate_rhythm(days=14, dt=60.0, start_pressure=None, asleep=False, t0=0.0):
    """Integrate Process S against Process C for `days`, returning the
    steady-state transitions.  Uses only the shipped constants."""
    pressure = P.H_SLEEP if start_pressure is None else start_pressure
    asleep, t = asleep, t0
    switches, awake_s, sleep_s = [], 0.0, 0.0
    for _ in range(int(days * 24 * 3600 / dt)):
        t += dt
        upper, lower = P.thresholds(t)
        pressure = P.advance_pressure(pressure, dt, asleep)
        if not asleep and pressure >= upper:
            asleep = True
            switches.append(("SLEEP", t))
        elif asleep and pressure <= lower:
            asleep = False
            switches.append(("WAKE", t))
        if asleep:
            sleep_s += dt
        else:
            awake_s += dt
    steady = [s for s in switches if s[1] > 3 * 24 * 3600]   # drop the first days
    onsets = [t2 for kind, t2 in steady if kind == "SLEEP"]
    offsets = [t2 for kind, t2 in steady if kind == "WAKE"]
    pairs = []
    for i in range(len(steady) - 1):
        kind, t1 = steady[i]
        nxt, t2 = steady[i + 1]
        if (kind, nxt) == ("SLEEP", "WAKE"):
            pairs.append(("sleep", (t2 - t1) / 3600))
        elif (kind, nxt) == ("WAKE", "SLEEP"):
            pairs.append(("wake", (t2 - t1) / 3600))
    mean = {k: sum(d for kk, d in pairs if kk == k) /
             max(1, sum(1 for kk, _ in pairs if kk == k)) for k in ("sleep", "wake")}
    return onsets, offsets, mean


def test_the_rhythm_entrains_to_one_24_hour_day(tmp_path):
    """
    OPEN-12's payoff: 16 h awake / 8 h asleep, one cycle a day.

    Nothing in this test sets a schedule - it integrates Process S against
    Process C using only the shipped constants.  parameter-values section 2
    predicts T_wake = 16.8 h and T_sleep = 5.8 h from the free-running model;
    with a = 0.12 the circadian forcing entrains that 22.6 h oscillator to
    exactly 24 h (Skeldon 2025, "Entrainment of the sleep-wake oscillator").
    If a swap of TAU_*/H_*/CIRCADIAN_* breaks the day, this says so.
    """
    onsets, offsets, mean = _simulate_rhythm()

    assert len(onsets) == len(offsets)
    assert 9 <= len(onsets) <= 13              # monophasic: one a day

    assert mean["sleep"] == pytest.approx(7.9, abs=0.6)
    assert mean["wake"] == pytest.approx(16.1, abs=0.6)
    assert mean["sleep"] + mean["wake"] == pytest.approx(24.0, abs=0.2)
    # phase-locked, not drifting: every night starts within the same 10 min
    # (compared modulo one day, since they are 24 h apart by construction)
    onset_clock = [t2 % 86400 for t2 in onsets]
    offset_clock = [t2 % 86400 for t2 in offsets]
    assert max(onset_clock) - min(onset_clock) < 600.0
    assert max(offset_clock) - min(offset_clock) < 600.0
    # documented consequence of CIRCADIAN_MIN_PHASE = 06:00: it sleeps
    # 01:27-09:24.  The numbers are not asserted, the *stability* above is -
    # changing the chronotype moves them, it does not break the rhythm.


def test_the_chronotype_is_the_only_thing_that_moves_the_schedule(tmp_path,
                                                                   monkeypatch):
    """CIRCADIAN_MIN_PHASE_S is the swap point (OPEN-13): moving the trough
    3 h earlier moves the whole day 3 h earlier, unchanged in length."""
    onsets1, offsets1, mean1 = _simulate_rhythm()
    monkeypatch.setattr(P, "CIRCADIAN_MIN_PHASE_S", 3 * 3600)
    onsets2, offsets2, mean2 = _simulate_rhythm()

    shift = (onsets2[0] - onsets1[0]) % 86400
    assert shift == pytest.approx(86400 - 3 * 3600, abs=600)   # 3 h earlier
    shift_off = (offsets2[0] - offsets1[0]) % 86400
    assert shift_off == pytest.approx(86400 - 3 * 3600, abs=600)
    # the length of the day is a property of TAU_*/H_*, not of the chronotype
    assert mean2["sleep"] == pytest.approx(mean1["sleep"], abs=0.2)
    assert mean2["wake"] == pytest.approx(mean1["wake"], abs=0.2)


def test_a_sleep_pass_is_one_pass_and_never_blocks(tmp_path):
    """PIPE-4: sleep() runs once and returns; the senses keep running."""
    p = new_pipeline(tmp_path)
    p.record("seeing", {"n": 0}, salience=0.5, now=1000.0)

    report = p.sleep(now=1000.0, reason="test")

    assert p.events_since_sleep == 0
    assert p.last_sleep_ts == 1000.0
    assert report["reason"] == "test"
    assert p.due(now=1000.0) is False


# ---------------------------------------------------------------------------
# OPEN-18b: asleep, the senses still run but the world is not memorised
# ---------------------------------------------------------------------------

def test_while_asleep_routine_observations_are_not_memorised(tmp_path):
    """PIPE-4 keeps the senses on; OPEN-18b keeps the memories off
    ("常规事情感知不到")."""
    p = new_pipeline(tmp_path)
    p.asleep = True
    p.pressure = 0.5
    p.pressure_ts = 21600.0

    assert p.record("hearing", {"volume_band": 3},
                    salience=0.4, now=21610.0) is None
    assert p.record("seeing", {"objects": ["cup"]},
                    salience=0.7, now=21611.0) is None   # passes the gate, not this one

    assert p.total_recorded == 0
    assert p.total_dropped_asleep == 2
    assert p.asleep is True            # ordinary noise does not wake it


def test_a_severe_observation_startles_the_bot_awake(tmp_path):
    """OPEN-18b: "受到剧烈情况惊醒" - and it is remembered, because it is
    the reason the bot is awake."""
    # 06:00 is the circadian trough: the upper threshold sits at its lowest
    # (0.55), so a pressure of 0.6 would send it straight back to sleep.
    p = new_pipeline(tmp_path)          # shipped AROUSAL_S, not a test value
    p.asleep = True
    p.pressure = 0.6
    at = local_epoch(6)                 # 06:00 local, not 06:00 UTC
    p.pressure_ts = at
    p.last_sleep_ts = at - 100

    entry = p.record("seeing", {"objects": ["intruder"]},
                     salience=0.95, now=at)

    assert entry is not None
    assert p.asleep is False
    assert p.startle_count == 1
    assert p.aroused_until == at + P.AROUSAL_S      # 10 min, author's call

    # Skeldon's "wake effort": pressure still says sleep, the arousal holds it
    assert p.due(at + 30) is False
    # ...and once that expires the model decides again
    assert p.due(at + P.AROUSAL_S + 1.0) is True


def test_startle_wake_effort_can_expire(tmp_path):
    at = local_epoch(6)
    p = new_pipeline(tmp_path, arousal_s=0.0)
    p.asleep = True
    p.pressure = 1.0
    p.pressure_ts = at

    p.record("seeing", {"objects": ["fire"]}, salience=0.95, now=at)
    assert p.asleep is False
    # no wake effort -> the two-process model puts it back to sleep at once
    assert p.due(at + 1.0) is True


# ---------------------------------------------------------------------------
# What sleep does
# ---------------------------------------------------------------------------

def test_sleep_forgets_what_decayed_below_threshold(tmp_path):
    """OPEN-14: nobody rehearsed it, the curve took it away."""
    p = new_pipeline(tmp_path, replay_salience=1.1)   # nothing is replayed
    p.record("hearing", {"volume_band": 3}, salience=0.5, now=1000.0)

    # 200 days later the MCM curve is far under the floor
    report = p.sleep(now=1000.0 + 200 * 86400)

    assert report["dropped_below_threshold"] == 1
    assert p.recent == []
    assert p.consciousness == []


def test_sleep_keeps_what_was_rehearsed(tmp_path):
    """The other half of OPEN-14: replay refreshes the clock, it survives."""
    p = new_pipeline(tmp_path, replay_salience=0.6)
    p.record("hearing", {"volume_band": 3}, salience=0.9, now=1000.0)

    report = p.sleep(now=1000.0 + 200 * 86400)

    assert report["replayed"] == 1
    assert report["dropped_below_threshold"] == 0


def test_sleep_transfers_replayed_and_old_enough_entries(tmp_path):
    """OPEN-15: sleep decides, and it is selective (replay + >= 1 day)."""
    p = new_pipeline(tmp_path, replay_salience=0.6, promote_min_age=86400.0)
    p.record("seeing", {"objects": ["cup"]}, salience=0.9, now=1000.0)

    report = p.sleep(now=1000.0 + 2 * 86400)

    assert report["promoted"] == ["seeing"]
    assert p.recent == []
    assert p.episodes.count() == 1


def test_wake_never_reaches_long_term(tmp_path):
    """OPEN-15 A (narrow): the wake period only writes the short layers."""
    p = new_pipeline(tmp_path)
    for i in range(6):
        p.record("seeing", {"objects": [f"o{i}"]},
                 salience=0.9, now=1000.0 + i * 40.0)

    assert p.episodes.count() == 0
    assert len(p.consciousness) + len(p.recent) == 6


def test_long_term_stores_only_the_five_episode_fields(tmp_path):
    """OPEN-17 / DATA-5: no times_seen, no strength, no salience."""
    p = new_pipeline(tmp_path)
    p.record("seeing", {"objects": ["cup"], "where": "desk"},
             salience=0.9, now=1000.0)
    p.episodes.promote(p.consciousness[0], now=5000.0)

    ep = p.episodes.find("seeing", {"objects": ["cup"], "where": "desk"})
    assert ep is not None
    assert set(ep) == {"when_first", "when_last_rehearsed",
                       "where", "what", "kind", "summary", "bound"}
    assert ep["where"] == "desk"
    assert ep["when_first"] == 1000.0


def test_long_term_refreshes_instead_of_duplicating(tmp_path):
    """Meeting it again buys it time rather than making a second copy."""
    store = LongTermEpisodes(str(tmp_path / "mem"), budget=500)
    entry = {"kind": "seeing", "payload": {"objects": ["cup"]},
             "when_first": 100.0}

    assert store.promote(entry, now=200.0) is True
    assert store.promote(entry, now=900.0) is True
    assert store.count() == 1
    assert store.find("seeing", {"objects": ["cup"]})["when_last_rehearsed"] == 900.0


def test_long_term_is_written_once_per_pass_not_once_per_entry(tmp_path):
    """
    Promotion used to rewrite episodes.json for every entry it took: a sleep
    pass that transferred 300 entries wrote 22 MB and spent 3.1 s holding the
    lock the senses need (measured 2026-10-31).
    """
    store = LongTermEpisodes(str(tmp_path / "mem"), budget=500)
    for i in range(20):
        store.promote({"kind": "seeing", "payload": {"n": i},
                       "when_first": 100.0}, now=200.0)
    assert store.count() == 20

    # nothing is on disk until the pass says so
    assert not (tmp_path / "mem" / "episodes.json").exists()
    store.save()
    assert (tmp_path / "mem" / "episodes.json").exists()

    reloaded = LongTermEpisodes(str(tmp_path / "mem"), budget=500)
    assert reloaded.count() == 20
    # a second save with no changes is not a write
    before = (tmp_path / "mem" / "episodes.json").stat().st_mtime_ns
    store.save()
    assert (tmp_path / "mem" / "episodes.json").stat().st_mtime_ns == before


def test_an_event_keeps_the_first_frame_and_a_gist(tmp_path):
    """
    2026-10-31 / OPEN-17 amendment: `what` is the verbatim trace (the frame
    the event opened on) and `summary` is the gist (the event model).  A
    person keeps both, independently (Reyna 2016) - so one must not replace
    the other.
    """
    p = new_pipeline(tmp_path, min_salience=0.0)
    first = [0.0] * 11
    # A small change stays inside the event: 0.05 is under SHOCK_FLOOR, so no
    # early cut reopens it (the baseline starts at zero, so anything at or
    # above the floor cuts).
    second = [0.05] * 11

    p.record("hearing", {"what": [first]}, salience=0.9, now=0.0)
    p.record("hearing", {"what": [second]}, salience=0.9, now=10.0)

    entry = p.consciousness[0]
    assert entry["payload"]["what"] == [first]          # verbatim: unchanged
    assert 0.0 < entry["summary"][0] < 0.1              # gist: moved a little


def test_the_gist_is_finalised_when_the_event_closes(tmp_path):
    p = new_pipeline(tmp_path, min_salience=0.0)
    p.record("hearing", {"what": [[0.0] * 11]}, salience=0.9, now=0.0)
    p.record("hearing", {"what": [[0.05] * 11]}, salience=0.9, now=10.0)
    gist = list(p.consciousness[0]["summary"])
    assert 0.0 < gist[0] < 0.1

    p.record("hearing", {"what": [[0.5] * 11]}, salience=0.9, now=31.0)
    assert p.consciousness[0]["summary"] == gist        # closed: frozen
    assert p.consciousness[-1]["summary"] == [0.5] * 11  # new event's gist


def test_the_episode_carries_both_traces(tmp_path):
    p = new_pipeline(tmp_path, min_salience=0.0,
                     promote_min_age=0.0, replay_salience=0.0)
    p.record("hearing", {"what": [[0.0] * 11]}, salience=0.9, now=0.0)
    p.record("hearing", {"what": [[0.05] * 11]}, salience=0.9, now=10.0)
    p.sleep(now=20.0, reason="test")

    episode = p.episodes.episodes[0]
    assert episode["what"] == {"what": [[0.0] * 11]}
    assert episode["summary"][0] > 0.0
    assert "summary" in episode


def test_an_old_episode_loads_with_no_summary(tmp_path):
    root = tmp_path / "mem"
    root.mkdir()
    (root / "episodes.json").write_text(json.dumps({"episodes": [{
        "when_first": 1.0, "when_last_rehearsed": 2.0, "where": None,
        "what": {"what": [[0.0] * 11]}, "kind": "hearing",
    }]}), encoding="utf-8")

    store = LongTermEpisodes(str(root), budget=500)
    assert store.episodes[0]["summary"] is None      # not fabricated


def test_a_cue_finds_a_similar_episode_without_an_exact_key(tmp_path):
    """
    OPEN-25: retrieval is cue-dependent, not a byte lookup.  A cue near an
    episode's content must find it even though `find()` returns None; the
    exact key is what storage uses, not what recall uses.
    """
    store = LongTermEpisodes(str(tmp_path / "mem"), budget=100)
    episode = {
        "kind": "hearing", "payload": {"what": [[0.0] * 11]},
        "when_first": 1000.0, "summary": None,
    }
    store.promote(episode, now=1000.0, context=[0.0] * 11)

    cue = {"what": [[0.1] * 11]}
    assert store.find("hearing", cue) is None
    hits = store.retrieve("hearing", cue, context=[0.0] * 11, now=1000.0)
    assert hits
    assert hits[0]["episode"] is store.episodes[0]
    assert hits[0]["content"] == pytest.approx(0.9)


def test_context_decides_between_two_similar_episodes(tmp_path):
    """Godden & Baddeley 1975: the same cue lands differently in another place."""
    store = LongTermEpisodes(str(tmp_path / "mem"), budget=100)
    store.promote({"kind": "seeing", "payload": {"what": [[0.00] * 19]},
                   "when_first": 1000.0, "summary": None},
                  now=1000.0, context=[0.0] * 19)
    store.promote({"kind": "seeing", "payload": {"what": [[0.05] * 19]},
                   "when_first": 1000.0, "summary": None},
                  now=1000.0, context=[1.0] * 19)

    cue = {"what": [[0.02] * 19]}
    same_place = store.retrieve("seeing", cue, context=[0.0] * 19, now=1000.0)
    other_place = store.retrieve("seeing", cue, context=[1.0] * 19, now=1000.0)

    assert same_place[0]["episode"]["what"]["what"] == [[0.0] * 19]
    assert other_place[0]["episode"]["what"]["what"] == [[0.05] * 19]


def test_an_episode_without_a_context_is_still_reachable(tmp_path):
    """Old episodes predate the index; no context is not a mismatch."""
    store = LongTermEpisodes(str(tmp_path / "mem"), budget=100)
    store.promote({"kind": "hearing", "payload": {"what": [[0.0] * 11]},
                   "when_first": 1000.0, "summary": None}, now=1000.0)

    hits = store.retrieve("hearing", {"what": [[0.1] * 11]},
                          context=[1.0] * 11, now=1000.0)
    assert hits and hits[0]["context"] == 1.0


def test_a_retrieved_episode_is_rehearsed(tmp_path):
    """Roediger & Karpicke 2006: a successful retrieval changes what survives."""
    store = LongTermEpisodes(str(tmp_path / "mem"), budget=100)
    store.promote({"kind": "hearing", "payload": {"what": [[0.0] * 11]},
                   "when_first": 1000.0, "summary": None},
                  now=1000.0, context=[0.0] * 11)
    episode = store.episodes[0]
    assert episode["when_last_rehearsed"] == 1000.0

    store.rehearse(episode, now=2000.0)
    assert episode["when_last_rehearsed"] == 2000.0


def test_the_context_index_survives_a_restart(tmp_path):
    root = str(tmp_path / "mem")
    store = LongTermEpisodes(root, budget=100)
    store.promote({"kind": "hearing", "payload": {"what": [[0.0] * 11]},
                   "when_first": 1000.0, "summary": None},
                  now=1000.0, context=[0.25] * 11)
    store.save()

    again = LongTermEpisodes(root, budget=100)
    hits = again.retrieve("hearing", {"what": [[0.1] * 11]},
                          context=[0.25] * 11, now=1000.0)
    assert hits and hits[0]["context"] == pytest.approx(1.0)


def test_a_new_event_retrieves_and_rehearses_an_old_episode(tmp_path):
    """The retrieval process is wired into recording, not left as an API."""
    p = new_pipeline(tmp_path, min_salience=0.0)
    p.episodes.promote({"kind": "hearing", "payload": {"what": [[0.0] * 11]},
                        "when_first": 0.0, "summary": None},
                       now=0.0, context=[0.0] * 11)

    p.record("hearing", {"what": [[0.1] * 11]}, salience=0.9, now=10.0)

    assert p.episodes.episodes[0]["when_last_rehearsed"] == 10.0


def test_a_retrieved_winner_suppresses_its_close_rival(tmp_path):
    """Anderson, Bjork & Bjork 1994: remembering one member hurts the others."""
    store = LongTermEpisodes(str(tmp_path / "mem"), budget=100)
    store.promote({"kind": "hearing", "payload": {"what": [[0.0] * 11]},
                   "when_first": 1000.0, "summary": None},
                  now=1000.0, context=[0.0] * 11)
    store.promote({"kind": "hearing", "payload": {"what": [[0.10] * 11]},
                   "when_first": 1000.0, "summary": None},
                  now=1000.0, context=[0.0] * 11)

    cue = {"what": [[0.02] * 11]}
    hits = store.retrieve("hearing", cue, context=[0.0] * 11, now=1000.0)
    assert len(hits) == 2
    winner_key, loser_key = hits[0]["key"], hits[1]["key"]

    store.suppress_competitors(hits, now=1000.0)
    assert store.suppression_of(winner_key, 1000.0) == 0.0
    assert store.suppression_of(loser_key, 1000.0) == pytest.approx(0.25)

    again = store.retrieve("hearing", cue, context=[0.0] * 11, now=1000.0)
    assert again[0]["key"] == winner_key
    assert again[1]["score"] < hits[1]["score"]


def test_retrieval_suppression_recovers_and_never_touches_the_episode(tmp_path):
    store = LongTermEpisodes(str(tmp_path / "mem"), budget=100)
    store.promote({"kind": "hearing", "payload": {"what": [[0.0] * 11]},
                   "when_first": 1000.0, "summary": None},
                  now=1000.0, context=[0.0] * 11)
    store.promote({"kind": "hearing", "payload": {"what": [[0.10] * 11]},
                   "when_first": 1000.0, "summary": None},
                  now=1000.0, context=[0.0] * 11)
    cue = {"what": [[0.02] * 11]}
    hits = store.retrieve("hearing", cue, context=[0.0] * 11, now=1000.0)
    loser_key = hits[1]["key"]
    before = dict(hits[1]["episode"])

    store.suppress_competitors(hits, now=1000.0)
    later = store.suppression_of(loser_key, 1000.0 + 600.0)
    gone = store.suppression_of(loser_key, 1000.0 + 6000.0)
    assert 0.0 < later < 0.25
    assert gone < 0.001
    assert hits[1]["episode"] == before      # suppression is an index, not a field


def test_prediction_is_kept_on_several_horizons(tmp_path):
    """OPEN-28: the next quarter-second and the next ten seconds are not one window."""
    p = new_pipeline(tmp_path, min_salience=0.0)
    for step in range(4):
        p.record("hearing", {"what": [[0.0] * 11]}, salience=0.9,
                 now=float(step))

    assert set(p.last_prediction) == set(P.PREDICTION_HORIZONS_S)
    assert p.last_confidence > 0.9          # a perfectly steady stream
    assert p.last_novelty == pytest.approx(0.0)


def test_a_prediction_failure_lowers_confidence_and_raises_novelty(tmp_path):
    p = new_pipeline(tmp_path, min_salience=0.0)
    for step in range(6):
        p.record("hearing", {"what": [[0.0] * 11]}, salience=0.9,
                 now=float(step))
    steady = p.last_confidence
    p.record("hearing", {"what": [[1.0] * 11]}, salience=0.9, now=6.0)

    assert p.last_confidence < steady
    assert p.last_novelty > 0.0


def test_prediction_state_survives_a_restart(tmp_path):
    p = new_pipeline(tmp_path, min_salience=0.0)
    for step in range(3):
        p.record("hearing", {"what": [[0.2] * 11]}, salience=0.9,
                 now=float(step))
    p.save()

    again = new_pipeline(tmp_path, min_salience=0.0)
    assert again.predictors
    assert set(again.predictors["hearing"]) == {
        str(h) for h in P.PREDICTION_HORIZONS_S}


def test_a_sight_and_a_sound_that_coincide_get_a_small_lift(tmp_path):
    """OPEN-32: a coincident pair is weighted more than either alone."""
    both = new_pipeline(tmp_path / "both", min_salience=0.0)
    both.record("seeing", {"what": [[0.0] * 11]}, salience=0.10, now=0.0)
    entry = both.record("hearing", {"what": [[1.0] * 11]},
                        salience=0.10, now=0.0, duration_s=1.0)

    alone = new_pipeline(tmp_path / "alone", min_salience=0.0)
    solo = alone.record("hearing", {"what": [[1.0] * 11]},
                        salience=0.10, now=0.0, duration_s=1.0)

    assert entry["salience"] == pytest.approx(
        solo["salience"] + P.MULTISENSORY_SALIENCE_BOOST)


def test_a_sight_and_a_sound_far_apart_get_no_lift(tmp_path):
    p = new_pipeline(tmp_path, min_salience=0.0)
    p.record("seeing", {"what": [[0.0] * 11]}, salience=0.10, now=0.0)
    entry = p.record("hearing", {"what": [[1.0] * 11]},
                     salience=0.10, now=5.0, duration_s=1.0)

    assert entry["salience"] == pytest.approx(0.10)


def test_a_sound_block_covers_a_sight_that_arrives_during_it(tmp_path):
    p = new_pipeline(tmp_path, min_salience=0.0)
    p.record("hearing", {"what": [[1.0] * 11]}, salience=0.10,
             now=0.0, duration_s=1.0)
    entry = p.record("seeing", {"what": [[0.0] * 11]},
                     salience=0.10, now=0.50)

    assert entry["salience"] == pytest.approx(
        0.10 + P.MULTISENSORY_SALIENCE_BOOST)


def test_a_partial_temporal_gap_gets_a_partial_binding(tmp_path):
    """OPEN-32's posterior is graded, not a binary bound/unbound."""
    p = new_pipeline(tmp_path, min_salience=0.0)
    p.record("seeing", {"what": [[0.0] * 11]}, salience=0.10, now=0.0)
    entry = p.record("hearing", {"what": [[1.0] * 11]},
                     salience=0.10, now=0.10, duration_s=0.0)

    assert 0.10 < entry["salience"] < 0.10 + P.MULTISENSORY_SALIENCE_BOOST


def test_a_retrieved_episode_brings_its_other_modality_with_it(tmp_path):
    """OPEN-35: temporal binding at recall, without merging the episodes."""
    store = LongTermEpisodes(str(tmp_path / "mem"), budget=100)
    store.promote({"kind": "seeing", "payload": {"what": [[0.0] * 19]},
                   "when_first": 1000.0, "summary": None},
                  now=1000.0, context=[0.0] * 19)
    store.promote({"kind": "hearing", "payload": {"what": [[0.0] * 11]},
                   "when_first": 1000.10, "summary": None},
                  now=1000.0, context=[0.0] * 11)

    hits = store.retrieve("seeing", {"what": [[0.01] * 19]},
                          context=[0.0] * 19, now=1000.0)
    assert hits
    assert [e["kind"] for e in hits[0]["bound"]] == ["hearing"]


def test_a_sound_far_from_the_sight_is_not_bound(tmp_path):
    store = LongTermEpisodes(str(tmp_path / "mem"), budget=100)
    store.promote({"kind": "seeing", "payload": {"what": [[0.0] * 19]},
                   "when_first": 1000.0, "summary": None},
                  now=1000.0, context=[0.0] * 19)
    store.promote({"kind": "hearing", "payload": {"what": [[0.0] * 11]},
                   "when_first": 1005.0, "summary": None},
                  now=1000.0, context=[0.0] * 11)

    hits = store.retrieve("seeing", {"what": [[0.01] * 19]},
                          context=[0.0] * 19, now=1000.0)
    assert hits[0]["bound"] == []


def test_cross_modal_binding_is_persisted_on_both_episodes(tmp_path):
    """OPEN-37: the link is durable, not only computed at recall time."""
    root = str(tmp_path / "mem")
    store = LongTermEpisodes(root, budget=100)
    store.promote({"kind": "seeing", "payload": {"what": [[0.0] * 19]},
                   "when_first": 1000.0, "summary": None},
                  now=1000.0, context=[0.0] * 19)
    store.promote({"kind": "hearing", "payload": {"what": [[0.0] * 11]},
                   "when_first": 1000.10, "summary": None},
                  now=1000.0, context=[0.0] * 11)

    seeing = store.find("seeing", {"what": [[0.0] * 19]})
    hearing = store.find("hearing", {"what": [[0.0] * 11]})
    assert len(seeing["bound"]) == 1
    assert len(hearing["bound"]) == 1
    store.save()

    again = LongTermEpisodes(root, budget=100)
    seeing = again.find("seeing", {"what": [[0.0] * 19]})
    hearing = again.find("hearing", {"what": [[0.0] * 11]})
    assert len(seeing["bound"]) == 1
    assert len(hearing["bound"]) == 1


def test_a_corrupt_episode_store_is_quarantined(tmp_path):
    root = tmp_path / "mem"
    root.mkdir()
    (root / "episodes.json").write_text('{"episodes": [', encoding="utf-8")

    store = LongTermEpisodes(str(root), budget=500)
    assert store.count() == 0
    assert len(list(root.glob("episodes.json.corrupt-*"))) == 1


def test_a_corrupt_hearing_ledger_is_quarantined(tmp_path):
    """The three sensory ledgers used to swallow a parse error silently."""
    root = tmp_path / "hearing"
    root.mkdir()
    (root / "hearing_state.json").write_text("{", encoding="utf-8")

    hearing = HearingSystem(str(root))
    assert hearing.get_stats()["sound_categories"] == 0
    assert len(list(root.glob("hearing_state.json.corrupt-*"))) == 1


def test_a_corrupt_seeing_ledger_is_quarantined(tmp_path):
    root = tmp_path / "seeing"
    root.mkdir()
    (root / "seeing_state.json").write_text('{"known_objects": ', encoding="utf-8")

    seeing = SeeingSystem(str(root))
    assert seeing.get_stats()["unique_objects"] == 0
    assert len(list(root.glob("seeing_state.json.corrupt-*"))) == 1


def test_a_corrupt_learning_ledger_is_quarantined(tmp_path):
    root = tmp_path / "brain"
    root.mkdir()
    (root / "learning_state.json").write_text("[", encoding="utf-8")

    brain = PureLearningSystem(str(root))
    assert brain.get_stats()["patterns_learned"] == 0
    assert len(list(root.glob("learning_state.json.corrupt-*"))) == 1


def test_long_term_forgets_by_the_curve_and_respects_budget(tmp_path):
    store = LongTermEpisodes(str(tmp_path / "mem"), budget=3)
    for i in range(5):
        store.promote({"kind": "seeing", "payload": {"n": i},
                       "when_first": 100.0}, now=200.0 + i)

    # fresh: nothing is under the curve floor, but the budget is a ceiling
    assert store.forget_pass(now=300.0) == 2
    assert store.count() == 3
    # the least recently rehearsed were the ones dropped
    assert store.find("seeing", {"n": 0}) is None
    assert store.find("seeing", {"n": 4}) is not None


def test_long_term_forgets_only_when_sleep_runs(tmp_path):
    store = LongTermEpisodes(str(tmp_path / "mem"), budget=500)
    store.promote({"kind": "seeing", "payload": {"objects": ["cup"]},
                   "when_first": 0.0}, now=1000.0)

    # nothing happens by merely waiting: the pass is what forgets (OPEN-14)
    assert store.count() == 1
    assert store.forget_pass(now=1000.0 + 400 * 86400) == 1
    assert store.count() == 0


def test_broken_store_cannot_ruin_the_whole_sleep(tmp_path):
    def boom():
        raise RuntimeError("store is broken")

    p = new_pipeline(tmp_path)
    p.register("broken", consolidate=boom)
    p.record("seeing", {"n": 1}, salience=0.5)

    report = p.sleep(now=1000.0)

    assert report["stores"]["broken"]["error"].startswith("RuntimeError")
    assert p.last_sleep_ts == 1000.0
    assert p.events_since_sleep == 0


def test_a_rehearsed_entry_comes_back_into_focus(tmp_path):
    """Rehearsal during wake brings an entry up from `recent` (A, narrow)."""
    p = new_pipeline(tmp_path, conscious_capacity=1, window_s=30.0)

    seen = p.record("seeing", {"objects": ["cup"]}, salience=0.5, now=1000.0)
    p.record("hearing", {"volume_band": 3}, salience=0.5, now=1000.5)
    assert seen in p.recent             # the focus held only the sound

    again = p.record("seeing", {"objects": ["cup"]}, salience=0.5, now=1001.0)
    assert again is seen                # same event: reinforced, not copied
    assert seen in p.consciousness      # brought back up
    assert seen not in p.recent
    assert seen["when_last_rehearsed"] == 1001.0
    # ...and the sound was the one that sank to make room
    assert p.consciousness[0] is seen
    assert len(p.recent) == 1 and p.recent[0]["kind"] == "hearing"


def test_ledger_survives_a_restart(tmp_path):
    p = new_pipeline(tmp_path, window_s=30.0)
    for i in range(3):                      # 31 s apart -> 3 separate events
        p.record("seeing", {"n": i}, salience=0.5, now=1000.0 + i * 31.0)
    p.sleep(now=1100.0)

    again = new_pipeline(tmp_path)

    assert len(again.sleep_reports) == 1
    assert again.total_recorded == 3
    assert again.last_report()["reason"] == "scheduled"
    # the long term store is its own file and comes back too
    assert again.episodes.count() == 0


# ---------------------------------------------------------------------------
# Subsystem forgetting - these must really delete
# ---------------------------------------------------------------------------

def test_hearing_forget_pass_really_deletes(tmp_path):
    h = HearingSystem(str(tmp_path))
    for index in range(600):
        h.auditory_ledger[str(index)] = {
            "first_seen": "2026-10-29T00:00:00",
            "times_seen": index + 1,
            "simulation": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6],
        }

    report = h.forget_pass(max_auditory=10)

    assert len(h.auditory_ledger) == 10
    assert report["auditory_ledger"] == 590
    # What survives is what was met most often: forgetting here is a row
    # gone, not a score lowered - a store which only lowers strength never
    # forgets anything (register_stores).
    assert "599" in h.auditory_ledger
    assert "0" not in h.auditory_ledger

    # and it is written to disk, otherwise sleep was theatre
    reloaded = HearingSystem(str(tmp_path))
    assert len(reloaded.auditory_ledger) == 10


def test_seeing_forget_pass_really_deletes(tmp_path):
    s = SeeingSystem(str(tmp_path))
    for index in range(600):
        s.known_objects[str(index)] = {
            "first_seen": "2026-10-29T00:00:00",
            "times_seen": index + 1,
            "simulation": [0.1] * 19,
        }
    s.things_seen = [{"n": i} for i in range(1000)]

    report = s.forget_pass(max_objects=10, max_things=50)

    # A budget, kept by how often a category was met - familiarity, which is
    # what a person has (DATA-5), and the same shape hearing already uses.
    assert len(s.known_objects) == 10
    assert report["known_objects"] == 590
    assert "599" in s.known_objects
    assert "0" not in s.known_objects

    assert len(s.things_seen) == 50
    assert report["things_seen"] == 950

    # and it is written to disk, otherwise sleep was theatre
    reloaded = SeeingSystem(str(tmp_path))
    assert len(reloaded.known_objects) == 10
    # DATA-5: even a file written before the field was removed comes back
    # without it, because it is stripped on the way in.
    assert "memory_strength" not in next(iter(reloaded.known_objects.values()))


def test_pure_learning_forgets_by_the_curve_not_by_a_score(tmp_path):
    """DATA-5 + OPEN-19: no `strength` anywhere; MCM(now - learned_at) decides."""
    ai = PureLearningSystem(str(tmp_path))
    now = datetime.now()
    fresh = now.isoformat()
    long_ago = datetime.fromtimestamp(now.timestamp() - 400 * 86400).isoformat()

    ai.patterns = (
        [{"from": f"a{i}", "to": f"b{i}", "learned_at": fresh} for i in range(10)]
        + [{"from": f"c{i}", "to": f"d{i}", "learned_at": long_ago} for i in range(40)]
    )

    report = ai.forget_pass(max_patterns=5)

    # 40 patterns never rehearsed in 400 days are past the floor (112 days)
    assert all("strength" not in p for p in ai.patterns)
    assert len(ai.patterns) == 5
    assert all(p["learned_at"] == fresh for p in ai.patterns)

    assert report["patterns"] == 45
    # the second pass is gone with `concepts`: there is nothing left for a
    # word-frequency ranking to speak for (DATA-7 read A)
    assert set(report) == {"patterns"}


def test_rehearsing_a_pattern_only_moves_its_clock(tmp_path):
    """Repetition is a rehearsal, not a score the entry carries around."""
    ai = PureLearningSystem(str(tmp_path))

    ai.learn_pattern(["r7", "r2", "r9"])
    assert set(ai.patterns[0]) == {"from", "to", "learned_at"}
    assert len(ai.patterns) == 2          # (r7,r2) and (r2,r9)

    before = ai.patterns[0]["learned_at"]
    ai.learn_pattern(["r7", "r2"])        # that pair already exists
    assert len(ai.patterns) == 2
    assert set(ai.patterns[1]) == {"from", "to", "learned_at"}

    # meeting the same pair again must not duplicate it and must not score
    # it - it only pushes that pair's own clock forward
    ai.learn_pattern(["r7", "r2"])
    assert len(ai.patterns) == 2
    assert ai.patterns[0]["learned_at"] >= before
    assert set(ai.patterns[0]) == {"from", "to", "learned_at"}


def test_a_legacy_table_is_dropped_and_its_vocabulary_is_not_written_back(
        tmp_path):
    """
    A file written before DATA-7 carries words; one written before format 2
    carries rows that do not say which sense they came from.  Neither can be
    kept: the first was ruled out by DATA-7 read A, and the second cannot be
    attributed to the eye or the ear because the information is not in it.
    What must still hold is that the vocabulary is read past and never
    written back.
    """
    ai = PureLearningSystem(str(tmp_path))
    state_file = os.path.join(str(tmp_path), "learning_state.json")
    with open(state_file, "w", encoding="utf-8") as fh:
        json.dump({
            "word_to_index": {"<UNK>": 0}, "index_to_word": {"0": "<UNK>"},
            "word_frequency": {}, "vocabulary_size": 4,
            "patterns": [{"from": "a", "to": "b", "strength": 7,
                          "learned_at": datetime.now().isoformat()}],
            "concepts": {},
        }, fh)

    reloaded = PureLearningSystem(str(tmp_path))

    assert reloaded.patterns == []

    # the vocabulary is read past, never assigned - and the next save is what
    # actually erases it from the file (DATA-7 read A)
    reloaded._save_state()
    with open(state_file, "r", encoding="utf-8") as fh:
        saved = json.load(fh)
    for banned in ("word_to_index", "index_to_word", "word_frequency",
                   "vocabulary_size", "concepts"):
        assert banned not in saved, f"{banned} was written back"


def test_a_score_is_still_stripped_from_a_current_table(tmp_path):
    """DATA-5 did not go away with the format change: no row carries a score."""
    state_file = os.path.join(str(tmp_path), "learning_state.json")
    with open(state_file, "w", encoding="utf-8") as fh:
        json.dump({
            "format": 2,
            "patterns": [{"from": "seeing:1", "to": "seeing:2",
                          "strength": 7,
                          "learned_at": datetime.now().isoformat()}],
        }, fh)

    reloaded = PureLearningSystem(str(tmp_path))

    assert set(reloaded.patterns[0]) == {"from", "to", "learned_at"}


def test_pruning_only_ever_touches_patterns(tmp_path):
    """There is no vocabulary left for a pass to spare from deletion."""
    ai = PureLearningSystem(str(tmp_path))

    report = ai.forget_pass(max_patterns=0)

    assert ai.patterns == []
    assert set(report) == {"patterns"}


def test_sleep_resets_the_body(tmp_path):
    """
    The `sensory_history` buffer is gone with IO-6 (its only writer took a
    text payload); what sleep still owes the body is the reset, and it has
    to reach the disk or the night was theatre.
    """
    s = SensorySystem(str(tmp_path))
    s.sensory_load = 0.9
    s.fatigue_level = 0.8

    s.forget_pass()

    assert s.sensory_load == 0.0
    assert s.fatigue_level == pytest.approx(0.3)
    assert SensorySystem(str(tmp_path)).sensory_load == 0.0


def test_an_old_payload_loses_its_vocabulary_on_the_way_in(tmp_path):
    """
    DATA-7: entries written before that clause came in carry a payload field
    per vocabulary dimension - `concepts`, `word_to_index` and the rest.
    The name is as forbidden as the word would have been, and nothing will
    ever rewrite an old observation by itself, so it is dropped on the way
    in and the next save comes out clean.

    Found by pointing a real run at the state a 2026-09-30 brain left
    behind: nine of its observations still held a `concepts` field.
    """
    data = str(tmp_path)
    now = datetime.now().timestamp()
    pipeline = MemoryPipeline(data_dir=data, policy={"min_salience": 0.0})
    pipeline.consciousness = [{
        "key": "legacy",
        "kind": "seeing",
        "payload": {"what": [[0.1, 0.2]], "concepts": 0,
                    "word_to_index": 3, "vocabulary_size": 40},
        "salience": 0.9,
        "when_first": now,
        "when_last_rehearsed": now,
        "hits": 1,
    }]
    pipeline._save()

    reloaded = MemoryPipeline(data_dir=data, policy={"min_salience": 0.0})

    assert sorted(reloaded.consciousness[0]["payload"]) == ["what"]


# ---------------------------------------------------------------------------
# CAP-7: the host computes salience from raw observations
# ---------------------------------------------------------------------------

def test_a_frame_with_nothing_new_is_not_memorised(tmp_path):
    """The whole reason the gate exists: boring frames never reach memory."""
    p = new_pipeline(tmp_path)

    salience = visual_salience([])
    assert salience < p.policy["min_salience"]
    assert p.record("seeing", {"objects": []}, salience=salience) is None


def test_a_fresh_object_is_more_salient_than_a_familiar_one():
    known = {"cup": {"times_seen": 1}, "plate": {"times_seen": 50}}

    assert visual_salience(["cup"], known) > visual_salience(["plate"], known)
    assert visual_salience(["cup", "plate", "bowl"], known) > \
        visual_salience(["cup"], known)


def test_visual_salience_is_bounded():
    assert visual_salience([]) == 0.2
    assert 0.0 <= visual_salience(["x"]) <= 1.0
    assert visual_salience([f"o{i}" for i in range(100)]) == 1.0


def test_quiet_sound_is_not_memorised(tmp_path):
    p = new_pipeline(tmp_path)

    assert audio_salience(0.02) < p.policy["min_salience"]
    assert p.record("hearing", {"volume_band": 0},
                    salience=audio_salience(0.02)) is None


def test_the_gate_leaves_the_two_numbers_the_panel_shows(tmp_path):
    """The panel explains a refusal; that explanation is not a memory field."""
    p = new_pipeline(tmp_path)
    assert p.last_gate == {}

    assert p.record("hearing", {"volume_band": 0}, salience=0.10,
                    now=1000.0) is None
    assert p.last_gate["passed"] is False
    assert p.last_gate["salience"] == pytest.approx(0.10, abs=1e-3)
    assert p.last_gate["gate"] > p.last_gate["salience"]

    assert p.record("hearing", {"volume_band": 1}, salience=0.90,
                    now=1001.0) is not None
    assert p.last_gate["passed"] is True


def test_loud_sound_is_memorised_and_louder_is_stronger(tmp_path):
    p = new_pipeline(tmp_path)

    quiet, loud = audio_salience(0.05), audio_salience(0.6)
    assert quiet < loud
    assert p.record("hearing", {"volume_band": 1}, salience=quiet) is None
    assert p.record("hearing", {"volume_band": 12}, salience=loud) is not None
    assert audio_salience(9.0) == 1.0
    assert audio_salience(-1.0) == 0.0


# ---------------------------------------------------------------------------
# D4 second half - attention over what breaks an event (Sussman 2017 L43/L46)
# ---------------------------------------------------------------------------

_FIRST = {"what": [[0.1, 0.2, 0.3, 0.4]]}
_JUMP = {"what": [[0.9, 0.9, 0.9, 0.9]]}


def test_an_unattended_change_does_not_break_the_event(tmp_path):
    """
    Sussman 2017 L43: with the sounds ignored, "the second deviant did not
    elicit MMN" - the change happened and was not registered as an event of
    its own.  Attended, it was.
    """
    ignored = new_pipeline(tmp_path / "ignored")
    heard = new_pipeline(tmp_path / "heard")

    quiet_from = ignored.record("hearing", _FIRST, salience=0.5, now=1000.0,
                                attention=0.0)["key"]
    quiet_to = ignored.record("hearing", _JUMP, salience=0.5, now=1001.0,
                              attention=0.0)["key"]
    assert quiet_to == quiet_from

    loud_from = heard.record("hearing", _FIRST, salience=0.5, now=1000.0,
                             attention=1.0)["key"]
    loud_to = heard.record("hearing", _JUMP, salience=0.5, now=1001.0,
                           attention=1.0)["key"]
    assert loud_to != loud_from


def test_attention_decides_the_break_and_never_what_was_learned(tmp_path):
    """
    Attention gates the cut, not the learning: the model absorbs the real
    error either way.  L46 is about what is registered as an event, not
    about what the system took in - an ignored sound is still heard.
    """
    p = new_pipeline(tmp_path)
    p.record("hearing", _FIRST, salience=0.5, now=1000.0, attention=0.0)
    model_before = list(p.segments["hearing"]["model"])

    p.record("hearing", _JUMP, salience=0.5, now=1001.0, attention=0.0)

    assert p.segments["hearing"]["model"] != model_before
    assert p.segments["hearing"]["baseline"] > 0.0


def test_the_window_still_turns_over_with_nobody_attending(tmp_path):
    """The clock is a clock - attention weighs the early cut and nothing else."""
    p = new_pipeline(tmp_path)
    first = p.record("hearing", _FIRST, salience=0.5, now=1000.0,
                     attention=0.0)
    later = p.record("hearing", _FIRST, salience=0.5, now=1031.0,
                     attention=0.0)

    assert later["key"] != first["key"]


def test_default_focus_capacity_matches_cowan_four_chunks(tmp_path):
    """Cowan (2001): focus holds about 4 chunks; 2026-12-28 review aligned it."""
    p = new_pipeline(tmp_path)
    assert P.CONSCIOUS_CAPACITY == 4
    assert p.policy["conscious_capacity"] == 4
