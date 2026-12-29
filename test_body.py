"""
The body: fatigue, boredom, arousal (OPEN-23, 2026-10-30).

The author's reason for the clause, verbatim: "人会注意力涣散，会累。干活久了
不能保持一开始的记忆水平。"  So the tests are about *work costing something*:

    tired      -> the gate rises, so less is taken in
    bored      -> the gate falls a little, so an unengaged mind takes more
    surprised  -> arousal, which loosens the replay floor at the next sleep
    improving  -> curiosity, which is the only thing that raises salience
    repeated   -> habituation, which is the response decrement, not adaptation

Run:
    python -m pytest test_body.py -v
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pytest

from core import parameters as P
from core.body import Body
from core.memory_pipeline import MemoryPipeline
from core.pure_learning import PureLearningSystem


def new_pipeline(tmp_path, **policy):
    return MemoryPipeline(data_dir=str(tmp_path / "mem"), policy=policy or None)


def test_the_body_survives_a_restart_with_its_clocks():
    """
    A restart used to be a free night's sleep: sleep pressure and the memory
    survived, but fatigue, boredom and valence did not (found 2026-10-31).
    What crosses the boundary is the value *and its timestamp*, so the curves
    catch up with the downtime instead of freezing it.
    """
    was = Body(now=1000.0)
    was.work(now=1010.0, amount=10.0)
    was.engaged(now=1010.0)
    was.heard([0.5] * 11, now=1010.0, tonality=(1.0, 1.0, 0))
    state = was.state()

    later = Body(now=1000.0 + 3600.0)
    later.load(state)

    # the fatigue is the old value decayed over the hour, not restored as-is
    assert 0.0 < later.fatigue(now=1000.0 + 3600.0) < was.fatigue(now=1010.0)
    assert later.work_units == pytest.approx(was.work_units)
    assert later.engaged_count == 1
    assert later.emotion()["label"] == was.emotion()["label"]


def tire(body, seconds=600.0, step=1.0, amount=2.0, start=0.0):
    """Work the body for a while.  Fatigue is per second now, not per call."""
    t = start
    end = start + seconds
    while t < end:
        t += step
        body.work(t, amount=amount)
    return body


# ---------------------------------------------------------------------------
# Fatigue
# ---------------------------------------------------------------------------

def test_work_makes_it_tired():
    body = Body(now=0.0)
    assert body.fatigue(0.0) == 0.0

    for step in range(1, 61):
        body.work(float(step), amount=2.0)

    assert body.fatigue(60.0) > 0.03
    assert body.fatigue(60.0) < 0.12


def test_tiredness_does_not_depend_on_the_frame_rate():
    """
    The same minute of watching must cost the same whether it arrives at
    5 fps or at the phone's 0.1 fps.  Found the hard way: the first version
    charged per observation, so a video feed tired the bot fifty times faster
    than a phone did for the same wall-clock time (2026-10-30).
    """
    fast = Body(now=0.0)
    slow = Body(now=0.0)
    for i in range(1, 301):          # 5 fps for a minute
        fast.work(i * 0.2, amount=2.0)
    for i in range(1, 7):            # one every ten seconds
        slow.work(i * 10.0, amount=2.0)

    assert fast.fatigue(60.0) == pytest.approx(slow.fatigue(60.0), rel=0.35)


def test_a_long_gap_is_rest_not_work():
    body = tire(Body(now=0.0), seconds=300.0)
    before = body.fatigue(300.0)
    assert before > 0.0
    body.work(3600.0, amount=2.0)     # an hour later
    assert body.fatigue(3600.0) <= before


def test_rest_gives_capacity_back():
    """Helton & Russell 2015: a break restores sensitivity."""
    body = tire(Body(now=0.0), seconds=300.0)
    tired = body.fatigue(300.0)
    assert tired > 0.1

    later = body.fatigue(300.0 + P.TAU_FATIGUE_REST_S)

    assert later == pytest.approx(tired / 2.718281828, rel=1e-6)


def test_fatigue_never_exceeds_one():
    body = tire(Body(now=0.0), seconds=20000.0, step=5.0, amount=50.0)
    assert body.fatigue(20000.0) <= 1.0


def test_more_work_is_more_fatigue():
    light = tire(Body(now=0.0), seconds=120.0, amount=1.0)
    heavy = tire(Body(now=0.0), seconds=120.0, amount=4.0)
    assert heavy.fatigue(120.0) > light.fatigue(120.0)


# ---------------------------------------------------------------------------
# Boredom
# ---------------------------------------------------------------------------

def test_doing_nothing_gets_boring():
    body = Body(now=0.0)
    assert body.boredom(0.0) == 0.0
    assert body.boredom(P.BOREDOM_RISE_S) == pytest.approx(0.632, abs=0.01)


def test_engaging_ends_boredom():
    body = Body(now=0.0)
    assert body.boredom(3 * P.BOREDOM_RISE_S) > 0.9

    body.engaged(3 * P.BOREDOM_RISE_S)

    assert body.boredom(3 * P.BOREDOM_RISE_S) == 0.0


# ---------------------------------------------------------------------------
# The gate
# ---------------------------------------------------------------------------

def test_a_tired_bot_is_pickier():
    body = Body(now=0.0)
    rested = body.gate(0.25, 0.0)
    tire(body, seconds=300.0)
    body.engaged(300.0)          # isolate fatigue: boredom would pull the other way
    tired = body.gate(0.25, 300.0)
    assert tired > rested


def test_a_bored_bot_is_less_picky():
    body = Body(now=0.0)
    fresh = body.gate(0.25, 0.0)
    bored = body.gate(0.25, 5 * P.BOREDOM_RISE_S)
    assert bored < fresh


def test_the_gate_never_closes_or_opens_wildly():
    body = Body(now=0.0)
    body.work(0.0, amount=100000.0)
    assert 0.05 <= body.gate(0.25, 0.0) <= 0.95

    other = Body(now=0.0)
    assert 0.05 <= other.gate(1.0, 100000.0) <= 0.95


def test_boredom_cannot_let_nothing_through():
    """
    An empty frame scores exactly 0.2 (visual_salience, no regions).  A bored
    bot lowers the bar, and it must not lower it past that: "I am bored" is
    not a reason to remember that nothing was there.
    """
    body = Body(now=0.0)
    most_bored = body.gate(0.25, 20 * P.BOREDOM_RISE_S)
    assert most_bored > 0.2


# ---------------------------------------------------------------------------
# Curiosity: learning progress, not a hand-drawn U
# ---------------------------------------------------------------------------

def test_the_first_error_earns_nothing():
    body = Body(now=0.0)
    assert body.surprise(0.2, 0.0) == 0.0


def test_error_falling_pays():
    body = Body(now=0.0)
    for _ in range(4):
        body.surprise(0.20, 0.0)
    bonus = body.surprise(0.05, 0.0)
    assert bonus > 0.5


def test_action_errors_have_their_own_history():
    """Action progress feeds curiosity without touching the sensory stream."""
    body = Body(now=0.0)
    assert body.action_surprise(0.20, 0.0) == 0.0
    for _ in range(3):
        body.action_surprise(0.20, 0.0)
    bonus = body.action_surprise(0.05, 0.0)

    assert bonus > 0.5
    assert list(body._errors) == []
    assert body.curiosity(0.0) > 0.0


def test_sensory_and_action_surprise_read_out_separately():
    """OPEN-51: the two learning-progress channels get separate panel values."""
    body = Body(now=0.0)
    assert body.last_sensory_surprise == 0.0
    assert body.last_action_surprise == 0.0

    body.surprise(0.20, 0.0)
    sensory_bonus = body.surprise(0.05, 0.0)
    assert body.last_sensory_surprise == pytest.approx(sensory_bonus)
    assert body.last_action_surprise == 0.0

    body.action_surprise(0.20, 0.0)
    action_bonus = body.action_surprise(0.05, 0.0)
    assert body.last_action_surprise == pytest.approx(action_bonus)
    assert body.last_sensory_surprise == pytest.approx(sensory_bonus)


def test_social_signal_lifts_valence():
    """M5: contingent social feedback is a body state, not a memory field."""
    body = Body(now=0.0)
    before = body.valence(0.0)
    after = body.social_signal(positive=True, now=0.0)
    assert after == pytest.approx(before + P.SOCIAL_VALENCE_GAIN)
    assert body.valence(0.0) > before


def test_error_staying_high_pays_nothing():
    """Unlearnable input is not interesting (Gottlieb & Oudeyer 2018)."""
    body = Body(now=0.0)
    for _ in range(5):
        body.surprise(0.30, 0.0)
    assert body.surprise(0.30, 0.0) == pytest.approx(0.0)


def test_nothing_happening_pays_nothing():
    """Perfectly predicted input is not interesting either."""
    body = Body(now=0.0)
    for _ in range(5):
        body.surprise(0.0, 0.0)
    assert body.surprise(0.0, 0.0) == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# Arousal
# ---------------------------------------------------------------------------

def test_a_big_error_arouses():
    body = Body(now=0.0)
    body.surprise(3 * P.AROUSAL_ERROR_REF, 0.0)
    assert body.arousal(0.0) == pytest.approx(1.0)


def test_a_fast_loud_sound_arouses_without_being_surprising():
    """
    OPEN-24: rhythm and spectral flux drive arousal (Gu et al. 2026), so a
    sound can move the body even when the memory gate found nothing new in
    it.  Descriptor index 6 is flux, 7 is onset rate.
    """
    body = Body(now=0.0)
    descriptor = [0.0] * 11
    descriptor[6] = 1.0
    descriptor[7] = 1.0

    body.heard(descriptor, 0.0)

    assert body.arousal(0.0) == pytest.approx(1.0)


def test_a_still_sound_does_not_calm_it_down():
    """Only decay calms it; a quiet passage is not a sedative."""
    body = Body(now=0.0)
    body.surprise(3 * P.AROUSAL_ERROR_REF, 0.0)
    before = body.arousal(0.0)

    body.heard([0.0] * 11, 0.0)

    assert body.arousal(0.0) == pytest.approx(before)


def test_mood_outlasts_the_sound_that_moved_it():
    """OPEN-31: valence is the act; mood is what survives it."""
    body = Body(now=0.0)
    descriptor = [0.5] * 11
    descriptor[8] = 1.0
    for second in range(4):
        body.heard(descriptor, float(second))

    high_mood = body.mood(4.0)
    assert high_mood > 0.5
    assert body.mood(4.0 + P.TAU_VALENCE_S) > 0.5
    assert body.mood(4.0 + 10 * P.MOOD_TAU_S) == pytest.approx(0.5, abs=0.02)


def test_a_low_mood_narrows_the_gate():
    body = Body(now=0.0)
    neutral = body.gate(0.25, 0.0)
    body._mood = 0.1
    body._mood_ts = 0.0
    low = body.gate(0.25, 0.0)
    assert low > neutral


def test_curiosity_outlasts_the_event_that_raised_it():
    """OPEN-33: the per-event bonus is a spark; the state is the flame."""
    body = Body(now=0.0)
    body.surprise(0.20, 0.0)
    body.surprise(0.05, 1.0)

    assert body.curiosity(1.0) > 0.0
    assert body.curiosity(1.0 + P.CURIOSITY_DECAY_TAU_S) < body.curiosity(1.0)
    assert body.curiosity(1.0 + 10 * P.CURIOSITY_DECAY_TAU_S) < 0.01


def test_sustained_curiosity_widens_the_gate_slightly():
    body = Body(now=0.0)
    neutral = body.gate(0.25, 0.0)
    body._curiosity = 0.8
    body._curiosity_ts = 0.0
    curious = body.gate(0.25, 0.0)
    assert curious < neutral


def test_slow_arousal_outlasts_the_fast_axis():
    """OPEN-34: mood arousal is slower than TAU_AROUSAL_S, not a second copy."""
    body = Body(now=0.0)
    body._arousal = 1.0
    body._arousal_ts = 0.0
    body._mood_arousal = 1.0
    body._mood_arousal_ts = 0.0

    assert body.mood_arousal(600.0) > body.arousal(600.0)
    assert body.felt_arousal(600.0) > body.arousal(600.0)


def test_consonant_sound_moves_valence_up_and_rough_sound_down():
    """
    OPEN-24: consonant intervals read as positive, dissonant ones as sad and
    tragic (Pillay et al. 2026; Di Stefano et al. 2026).  Harmonicity is the
    stand-in, and the window is the measured four seconds.
    """
    consonant = Body(now=0.0)
    rough = Body(now=0.0)
    descriptor = [0.0] * 11
    descriptor[8] = 1.0

    for second in range(20):
        consonant.heard(descriptor, float(second))
    descriptor[8] = 0.0
    for second in range(20):
        rough.heard(descriptor, float(second))

    assert consonant.valence(19.0) > 0.9
    assert rough.valence(19.0) < 0.1


def test_valence_returns_to_neutral_when_the_sound_stops():
    body = Body(now=0.0)
    descriptor = [0.0] * 11
    descriptor[8] = 1.0
    for second in range(12):
        body.heard(descriptor, float(second))
    high = body.valence(12.0)

    assert body.valence(12.0 + P.TAU_VALENCE_S) < high
    assert body.valence(12.0 + 30 * P.TAU_VALENCE_S) == pytest.approx(0.5,
                                                                     abs=1e-3)


def test_a_major_key_lifts_valence_more_than_a_minor_one():
    """
    OPEN-24 / Færøvik & Specht 2026: "Major modes typically convey a sense of
    happiness, while minor modes are linked to feelings of sadness."  Same
    consonance, only the mode differs.
    """
    descriptor = [0.0] * 11
    descriptor[8] = 0.5
    major = Body(now=0.0)
    minor = Body(now=0.0)

    for second in range(20):
        major.heard(descriptor, float(second), tonality=(1.0, 1.0))
        minor.heard(descriptor, float(second), tonality=(0.0, 1.0))

    assert major.valence(19.0) > minor.valence(19.0) + 0.2


def test_arousal_fades():
    body = Body(now=0.0)
    body.surprise(3 * P.AROUSAL_ERROR_REF, 0.0)
    assert body.arousal(P.TAU_AROUSAL_S) == pytest.approx(1 / 2.718281828,
                                                          rel=1e-6)


def test_arousal_loosens_the_replay_floor():
    body = Body(now=0.0)
    calm = body.replay_floor(0.6, 0.0)
    body.surprise(3 * P.AROUSAL_ERROR_REF, 0.0)
    excited = body.replay_floor(0.6, 0.0)
    assert excited < calm


# ---------------------------------------------------------------------------
# Wired into the pipeline
# ---------------------------------------------------------------------------

def test_without_a_body_the_gate_is_what_it_was(tmp_path):
    """Every test written before OPEN-23 keeps asserting the old policy."""
    pipeline = new_pipeline(tmp_path)
    assert pipeline.body is None
    assert pipeline.record("seeing", {"what": [[0.1, 0.2]]},
                           salience=0.24, now=1000.0) is None
    assert pipeline.record("seeing", {"what": [[0.1, 0.2]]},
                           salience=0.26, now=1001.0) is not None


def test_a_tired_bot_rejects_what_a_rested_one_accepts(tmp_path):
    rested = new_pipeline(tmp_path)
    rested.body = Body(now=1000.0)

    tired = new_pipeline(tmp_path / "t")
    tired.body = Body(now=1000.0)
    tire(tired.body, seconds=600.0, step=2.0, amount=6.0, start=1000.0)

    frame = {"what": [[0.1, 0.2]]}
    assert rested.record("seeing", frame, salience=0.30, now=1000.0) is not None
    assert tired.record("seeing", frame, salience=0.30, now=1000.0) is None


def test_being_engaged_ends_boredom_in_the_pipeline(tmp_path):
    pipeline = new_pipeline(tmp_path)
    pipeline.body = Body(now=0.0)
    assert pipeline.body.boredom(5 * P.BOREDOM_RISE_S) > 0.9

    pipeline.record("seeing", {"what": [[0.9, 0.9]]}, salience=0.9,
                    now=5 * P.BOREDOM_RISE_S)

    assert pipeline.body.boredom(5 * P.BOREDOM_RISE_S) == 0.0


def test_encoding_adds_to_sleep_pressure(tmp_path):
    """
    Sleep need tracks waking plasticity, not only wall time (Tononi &
    Cirelli).  The amount is an ASSUMPTION; the direction is the point.
    """
    with_body = new_pipeline(tmp_path / "with")
    with_body.body = Body(now=1000.0)

    without = new_pipeline(tmp_path / "without")

    for i in range(5):
        frame = {"what": [[i / 10.0, 0.5]]}
        with_body.record("seeing", frame, salience=0.9, now=1000.0 + i)
        without.record("seeing", frame, salience=0.9, now=1000.0 + i)

    assert with_body.pressure > without.pressure


def test_repetition_habituates(tmp_path):
    """
    Rankin 2009: repeated stimulation decrements the response.  Here the
    response is salience, and the discriminating test is that the *same*
    frame stops getting through while a *novel* one at the same salience
    still does - even though the novel one arrives with more fatigue behind
    it, which makes the gate higher, not lower.
    """
    pipeline = new_pipeline(tmp_path)
    pipeline.body = Body(now=1000.0)
    frame = {"what": [[0.5, 0.5]]}

    assert pipeline.record("seeing", frame, salience=0.30, now=1000.0) is not None

    for i in range(6):
        pipeline.record("seeing", frame, salience=0.30, now=1000.0 + 40 * (i + 1))

    dropped = pipeline.total_dropped
    assert dropped >= 1

    novel = pipeline.record("seeing", {"what": [[0.51, 0.5]]},
                            salience=0.30, now=1000.0 + 400)
    assert novel is not None


def test_sleep_puts_the_body_back(tmp_path):
    pipeline = new_pipeline(tmp_path)
    body = Body(now=1000.0)
    pipeline.body = body
    tire(body, seconds=600.0, start=1000.0)
    assert body.fatigue(1600.0) > 0.1

    pipeline.sleep(now=1600.0, reason="test")

    assert body.fatigue(1600.0) == 0.0


def test_an_exciting_period_replays_more_at_sleep(tmp_path):
    """
    Arousal lowers the replay floor (Tyng 2017; Walker 2009).  Same entry,
    same salience: calm nights replay less than excited ones.
    """
    def replayed_after(arouse):
        pipeline = new_pipeline(tmp_path / ("a" if arouse else "b"))
        pipeline.body = Body(now=1000.0)
        if arouse:
            pipeline.body.surprise(3 * P.AROUSAL_ERROR_REF, 1000.0)
        pipeline.record("seeing", {"what": [[0.1, 0.2]]},
                        salience=0.58, now=1000.0)
        report = pipeline.sleep(now=1100.0, reason="test")
        return report["replayed"]

    assert replayed_after(True) == 1
    assert replayed_after(False) == 0


# ---------------------------------------------------------------------------
# Reward prediction error gates learning
# ---------------------------------------------------------------------------

def test_a_fully_predicted_transition_teaches_nothing(tmp_path):
    """Schultz, Dayan & Montague 1997: delta = 0 updates nothing."""
    brain = PureLearningSystem(str(tmp_path / "pure"))

    brain.learn_from({"kind": "seeing"}, ["0", "1"], surprise=0.0)

    assert brain.patterns == []


def test_a_surprising_transition_teaches(tmp_path):
    brain = PureLearningSystem(str(tmp_path / "pure"))

    brain.learn_from({"kind": "seeing"}, ["0", "1"], surprise=0.5)

    assert len(brain.patterns) == 1


def test_a_caller_without_surprise_keeps_the_old_behaviour(tmp_path):
    brain = PureLearningSystem(str(tmp_path / "pure"))
    brain.learn_from({"kind": "seeing"}, ["0", "1"])
    assert len(brain.patterns) == 1
