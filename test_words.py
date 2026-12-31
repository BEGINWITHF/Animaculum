"""
CAP-11, stage one: cutting speech into units, and counting what they arrive
with.

What is being tested is the two mechanisms, not a vocabulary:

    the envelope finds syllable-sized bursts without knowing any words
    the same sound twice is one unit; a different sound is another
    a unit that keeps arriving with one scene ranks above one that does not
    a unit that arrives with everything ranks nowhere

Run:
    python -m pytest test_words.py -v
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from core import parameters as P
from core.words import (CATEGORY_CEILING, CATEGORY_SIGMAS, Words, profile,
                        similarity, units_in)

RATE = 16000


def word(hz, ms=150, rate=RATE):
    t = np.arange(int(rate * ms / 1000)) / float(rate)
    return (np.sin(2 * np.pi * hz * t) * 12000).astype(np.int16)


def silence(ms=120, rate=RATE):
    return np.zeros(int(rate * ms / 1000), dtype=np.int16)


def utterance(*parts):
    return np.concatenate(parts)


def test_the_envelope_finds_the_bursts():
    audio = utterance(word(440), silence(), word(440), silence(), word(440))
    assert len(units_in(audio, RATE)) == 3


def test_silence_has_no_units():
    assert units_in(silence(500), RATE) == []


def test_a_long_continuous_run_is_cut_at_its_valleys():
    # Three 300 ms nuclei with 100 ms dips to 40% between them: 1100 ms of
    # sound whose energy never leaves the top quarter of the chunk's peak, so
    # the first pass sees one run.  The two valleys are at 40% of the peaks on
    # both sides, so the second pass cuts there and three syllables come out.
    tone = word(440, 300)
    dip = (word(440, 100) * 0.4).astype(np.int16)
    pieces = units_in(utterance(tone, dip, tone, dip, tone), RATE)
    assert len(pieces) == 3


def test_a_shallow_wobble_does_not_cut_a_unit_in_two():
    # A 10% wobble through 900 ms is not a syllable boundary: no dip reaches
    # half of its neighbours, so the run stays one - and one is too long.
    tone = word(440, 420)
    dip = (word(440, 60) * 0.9).astype(np.int16)
    assert units_in(utterance(tone, dip, tone), RATE) == []


def test_a_dip_is_judged_against_the_nuclei_on_both_sides():
    # Quiet syllable, a dip, then a loud one.  The dip is 1.2 dB below the
    # quiet nucleus - under the 2 dB the literature asks for, and far under
    # the loud nucleus - so it is not a boundary.  Judging it against the
    # run's loudest point instead of the left nucleus would cut here.
    quiet = (word(440, 300) * 0.30).astype(np.int16)
    dip = (word(440, 80) * 0.26).astype(np.int16)
    loud = word(440, 300)
    assert units_in(utterance(quiet, dip, loud), RATE) == []


def test_the_same_sound_is_one_unit_and_a_different_one_is_two():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    words.observe(vowel(500, 1500), RATE, "cup")
    assert len(words.templates) == 1

    words.observe(vowel(300, 800), RATE, "cup")
    assert len(words.templates) == 2


def test_profiles_of_the_same_word_are_close():
    a = profile(word(440))
    b = profile(word(440))
    assert similarity(a, b) > 0.99


def test_a_word_learns_which_scene_it_belongs_to():
    """
    The infant result: many ambiguous moments, then the pairing that keeps
    co-occurring wins (Yu & Smith 2007).
    """
    words = Words()
    for _ in range(6):
        words.observe(vowel(500, 1500), RATE, "scene-A")
        words.observe(vowel(300, 800), RATE, "scene-B")

    first = words.guess("scene-A")
    assert first, "nothing learned"
    assert first[0][1] == 0          # the 440 Hz unit
    assert words.guess("scene-B")[0][1] == 1


def test_a_sound_that_happens_everywhere_explains_nothing():
    words = Words()
    for _ in range(6):
        words.observe(word(440), RATE, "scene-A")
        words.observe(word(440), RATE, "scene-B")

    # the same unit in both scenes: its lift should be about one, not large
    for scene in ("scene-A", "scene-B"):
        ranked = words.guess(scene)
        assert not ranked or ranked[0][0] < 1.5


def test_render_gives_the_two_resonances():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    assert words.templates

    got = words.render(0)

    assert got is not None
    assert got["f1"] > 100 and got["f2"] > got["f1"]


def test_nothing_is_said_before_anything_is_learned():
    from core.voice import Voice
    words = Words()
    assert Voice().name(words, "cup", 100.0) == []


def test_it_says_the_sound_that_kept_arriving_with_this():
    """
    Stage two of route A: not a word of ours - the template it heard, given
    back by a mouth made of sines.  IO-6 constrains storage, not output.
    Since 2026-11-02 a name is a two-syllable phrase.
    """
    from core.voice import Voice
    words = Words()
    for _ in range(6):
        words.observe(vowel(500, 1500), RATE, "cup")
        words.observe(vowel(300, 800), RATE, "table")

    calls = Voice().name(words, "cup", 100.0)

    assert calls
    syllables = [c for c in calls if c["cmd"] == "say"]
    assert len(syllables) == 2
    assert syllables[0]["call"] == "name"
    assert syllables[0]["f1"] > 0 and syllables[0]["f2"] > syllables[0]["f1"]
    # say, gap, say, longer gap: both gaps are tone commands the mouths
    # already read as silence.
    assert [c["cmd"] for c in calls] == ["say", "tone", "say", "tone"]
    assert calls[1]["notes"] == [[0, 90]]
    assert calls[3]["notes"] == [[0, 250]]


def test_a_spoken_name_looks_like_a_call():
    """
    Same shape, because main prints and queues any command the same way.
    A missing key here crashed the host mid-session on 2026-10-30.
    """
    words = Words()
    for _ in range(6):
        words.observe(vowel(500, 1500), RATE, "cup")
        words.observe(vowel(300, 800), RATE, "table")

    from core.voice import Voice
    calls = Voice().name(words, "cup", 100.0)

    assert calls
    for call in calls:
        assert "why" in call and call["why"]
        assert "call" in call and call["call"]


def test_a_sound_the_gate_rejected_teaches_no_words(tmp_path):
    """
    PIPE-4, one layer up: a sleeping bot must not grow a vocabulary.  Word
    observation used to run before the gate, so nights quietly taught it.
    """
    from core.host_ingest import HostIngest
    from core.memory_pipeline import MemoryPipeline
    from core.sensory import SensorySystem

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"))
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)
    pipeline.asleep = True

    pcm, rate = _pcm(440, amp=8000)
    ingest("sound", pcm, {"device": "mic", "sample_rate": rate})

    assert senses.words.seen == 0
    assert not senses.words.templates


def test_a_sound_that_was_memorised_teaches_a_word(tmp_path):
    from core.host_ingest import HostIngest
    from core.memory_pipeline import MemoryPipeline
    from core.sensory import SensorySystem

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"))
    senses = SensorySystem(str(tmp_path / "senses"))
    ingest = HostIngest(senses, pipeline)

    pcm, rate = _pcm(440)
    answer = ingest("sound", pcm, {"device": "mic", "sample_rate": rate})

    assert answer["recorded"] is True
    assert senses.words.seen == 1


def _pcm(hz, ms=400, rate=16000, amp=16000):
    t = np.arange(int(rate * ms / 1000)) / float(rate)
    return ((np.sin(2 * np.pi * hz * t) * amp).astype("<i2").tobytes()), rate


def test_the_vocabulary_survives_a_restart():
    """A vocabulary that vanishes on every deploy is not a vocabulary."""
    words = Words()
    for _ in range(6):
        words.observe(vowel(500, 1500), RATE, "cup")
        words.observe(vowel(300, 800), RATE, "table")

    import json as _json
    blob = _json.loads(_json.dumps(words.state()))
    restored = Words()
    restored.load(blob)

    assert len(restored.templates) == len(words.templates)
    assert restored.scenes == words.scenes
    assert restored.guess("cup") == words.guess("cup")
    assert restored.seen == words.seen


def test_a_word_not_heard_for_months_is_forgotten():
    """
    2026-10-31: a vocabulary that only grows is not a person's.  The curve is
    the memory pipeline's own (Murre & Dros, FORGET_THRESHOLD 0.08, ~112 days
    at no load); hearing it again rehearses it.
    """
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup", now=0.0)
    words.observe(vowel(300, 800), RATE, "table", now=200 * 86400.0)

    dropped = words.forget_pass(now=200 * 86400.0)

    assert dropped == 1
    assert len(words.templates) == 1
    # The survivor is reindexed, and its association came with it.
    assert words.pairs[(0, "table")] == 1


def test_hearing_it_again_starts_the_clock_over():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup", now=0.0)
    words.observe(vowel(500, 1500), RATE, "cup", now=100 * 86400.0)

    assert words.forget_pass(now=150 * 86400.0) == 0
    assert len(words.templates) == 1


def test_hearing_my_own_voice_calibrates_the_template():
    """
    CAP-11 stage 3: the feedback half of DIVA.  The bot says a unit, the room
    gives it back slightly different, and the template drifts toward what
    actually came out - without that sound becoming an observation.
    """
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    before = words.templates[0].copy()
    words.expect_self(500, 1500, now=0.0)

    units = words.observe(vowel(540, 1620), RATE, "cup", now=1.0)

    assert units == []                      # my voice is not news
    assert words.feedback_count == 1
    assert not np.allclose(words.templates[0], before)


def test_a_phrase_arms_one_target_per_syllable():
    """
    2026-11-02: a name is two syllables and the device takes both commands in
    one poll.  One expected window would leave the first syllable
    unrecognised.
    """
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    words.expect_self(500, 1500, now=0.0)
    words.expect_self(510, 1490, now=0.3)

    assert len(words._expected) == 2
    words.observe(vowel(500, 1500), RATE, "cup", now=1.0)
    assert words.feedback_count == 1
    assert len(words._expected) == 1
    words.observe(vowel(510, 1490), RATE, "cup", now=2.0)
    assert words.feedback_count == 2
    assert words._expected == []


def test_an_expired_target_is_dropped():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    words.expect_self(500, 1500, now=0.0, window=2.0)

    assert words.expected_self(now=1.0) is not None
    assert words.expected_self(now=3.0) is None


def test_a_foreign_sound_does_not_count_as_my_voice():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    before = words.templates[0].copy()
    words.expect_self(500, 1500, now=0.0)

    units = words.observe(vowel(300, 800), RATE, "cup", now=1.0)

    assert units
    assert words.feedback_count == 0
    assert np.allclose(words.templates[0], before)


def test_a_vocabulary_from_before_the_formant_change_is_dropped(capsys):
    """
    Format 1 stored F1/F2 as ratios of 8000 Hz; format 2 stores them on the
    ERB scale.  A row of the same length with a different meaning is worse
    than no row, so it is dropped out loud.
    """
    words = Words()
    words.load({
        "templates": [[0.1] * 10],
        "pairs": [[0, "cup", 3]],
        "scenes": {"cup": 3},
        "units": {"0": 3},
        "seen": 3,
    })

    assert words.templates == []
    assert words.seen == 0
    assert "dropping 1 template" in capsys.readouterr().out


def vowel(f1, f2, rate=16000, ms=250, f0=120.0):
    """A source-filter vowel: a glottal pulse train through two resonators."""
    from core.formants import resonator
    t = np.arange(int(rate * ms / 1000)) / float(rate)
    pulses = np.zeros(len(t))
    period = int(rate / f0)
    pulses[::period] = 1.0
    voiced = resonator(pulses, rate, f1, 90.0)
    return resonator(voiced, rate, f2, 110.0)


def phrase(*pairs, gap_ms=90, rate=RATE):
    """
    A spoken sequence: vowels with the same gap the mouth uses.

    Each vowel is peak-normalised, because the panel's mouth does that; a
    raw resonator makes a low-F1 vowel much quieter than a high-F1 one, and
    the ear's 25% relative floor then drops it (found by this test).
    """
    gap = np.zeros(int(rate * gap_ms / 1000))
    parts = []
    for f1, f2 in pairs:
        sound = vowel(f1, f2, rate=rate)
        peak = float(np.abs(sound).max()) or 1.0
        parts.extend([sound / peak * 9000.0, gap])
    return np.concatenate(parts)


def test_it_can_hear_back_the_form_it_said():
    """
    M3a, 2026-11-02: the other half of the loop.  It does not only produce a
    sequence for a scene; when that sequence comes back through the ear it
    names the scene again.
    """
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    words.observe(vowel(300, 800), RATE, "cup")
    assert len(words.templates) == 2
    words.bind_phrase("cup", [0, 1])
    words.bind_phrase("table", [1, 0])

    heard = words.listen(phrase((500, 1500), (300, 800)), RATE,
                         candidates=["cup", "table"])

    assert heard["units"] == [0, 1]
    assert heard["scenes"][0][1] == "cup"
    assert heard["scenes"][0][0] == 1.0
    assert heard["scenes"][1][1] == "table"


def test_a_known_form_resolves_to_its_scene():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    words.observe(vowel(300, 800), RATE, "cup")
    words.bind_phrase("cup", [0, 1])

    answer = words.resolve([0, 1], candidates=["cup"])

    assert answer["novel"] is False
    assert answer["best"] == (1.0, "cup")


def test_a_heard_form_is_learned_after_two_situations():
    """
    Cross-situational learning (Smith & Yu 2008; Yu & Smith 2007): one
    hearing is a candidate, two are enough to bind the form.
    """
    words = Words()
    assert words.learn_phrase("cup", [0, 1]) is False
    assert words.phrase_for("cup", minimum=1) is None
    assert words.learn_phrase("cup", [0, 1]) is True
    assert words.phrase_for("cup", minimum=1) == [0, 1]
    assert not words.phrase_votes


def test_a_named_scene_is_not_renamed():
    """Mutual exclusivity applies to learning too (Markman & Wachtel 1988)."""
    words = Words()
    words.learn_phrase("cup", [0, 1])
    words.learn_phrase("cup", [0, 1])
    assert words.learn_phrase("cup", [2, 3]) is False
    assert words.phrase_for("cup", minimum=1) == [0, 1]


def test_phrase_votes_survive_a_restart():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    words.observe(vowel(300, 800), RATE, "cup")
    words.learn_phrase("cup", [0, 1])

    other = Words()
    other.load(words.state())

    assert other.phrase_votes[("cup", (0, 1))] == 1
    assert other.learn_phrase("cup", [0, 1]) is True


def test_a_new_word_prefers_the_unnamed_scene():
    """
    Mutual exclusivity, read as inference rather than a switch (Markman &
    Wachtel 1988; Frank et al. 2009; Lewis et al. 2020).
    """
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    words.observe(vowel(300, 800), RATE, "cup")
    words.bind_phrase("cup", [0, 1])
    words.observe(vowel(700, 1100), RATE, "table")    # unit 2, no form yet

    answer = words.resolve([2, 2], candidates=["cup", "table"])

    assert answer["novel"] is True
    assert answer["best"][1] == "table"
    assert answer["best"][0] == pytest.approx(P.WORD_NAMING_PRIOR)


def test_a_partial_match_is_novel_but_named_scenes_still_compete():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    words.observe(vowel(300, 800), RATE, "cup")
    words.bind_phrase("cup", [0, 1])
    words.observe(vowel(700, 1100), RATE, "table")

    answer = words.resolve([1, 0], candidates=["cup"])   # reversed, no unnamed

    assert answer["novel"] is True
    assert answer["best"][1] == "cup"
    assert 0.0 < answer["best"][0] < P.WORD_NOVELTY


def test_it_can_hear_a_three_syllable_form():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    words.observe(vowel(300, 800), RATE, "cup")
    words.observe(vowel(700, 1100), RATE, "cup")
    words.bind_phrase("cup", [0, 1, 2])

    heard = words.listen(
        phrase((500, 1500), (300, 800), (700, 1100)), RATE)

    assert heard["units"] == [0, 1, 2]
    assert heard["scenes"][0][1] == "cup"


def test_two_heard_forms_name_two_scenes():
    """
    M4's first step: one sequence, two referents.  Word order is not used
    yet; the split whose two halves resolve best wins.
    """
    words = Words()
    words.observe(vowel(500, 1500), RATE, "red")
    words.observe(vowel(300, 800), RATE, "cup")
    words.observe(vowel(700, 1100), RATE, "cup")
    assert len(words.templates) == 3
    words.bind_phrase("red", [0])
    words.bind_phrase("cup", [1, 2])

    heard = words.listen_pair(
        phrase((500, 1500), (300, 800), (700, 1100)), RATE,
        candidates=["red", "cup"])

    assert heard["units"] == [0, 1, 2]
    assert heard["split"] == 1
    assert heard["pair"][0][1] == "red"
    assert heard["pair"][1][1] == "cup"
    assert heard["learned"] is True
    assert words.order[("red", "cup")] == 1


def test_order_is_learned_from_use():
    """Usage, not a rule: the order that keeps being heard wins."""
    words = Words()
    words.learn_order("red", "cup")
    words.learn_order("red", "cup")

    assert words.order_score("red", "cup") > 0.9
    assert words.order_score("cup", "red") < 0.1


def test_order_survives_a_restart():
    words = Words()
    words.learn_order("red", "cup", count=3)

    other = Words()
    other.load(words.state())

    assert other.order[("red", "cup")] == 3


def test_best_pair_prefers_a_formed_pair_and_its_order():
    words = Words()
    words.bind_phrase("cup", [1])
    words.bind_phrase("red", [0])

    assert words.best_pair(["cup", "red"]) == ("cup", "red")
    assert words.best_pair(["cup"]) is None

    words.learn_order("red", "cup")
    assert words.best_pair(["cup", "red"]) == ("red", "cup")


def test_learned_order_breaks_ties_between_candidate_pairs():
    """M4: usage order participates in pair comprehension, not only in split ties."""
    words = Words()
    words.observe(vowel(500, 1500), RATE, "zebra")
    words.observe(vowel(300, 800), RATE, "yellow")
    assert len(words.templates) == 2
    for scene, units in (("zebra", [0]), ("apple", [0]),
                         ("yellow", [1]), ("blue", [1])):
        # Ambiguous homophone scenes: acoustic meanings tie at 1.0.
        words.scenes[scene] += 1
        words.bind_phrase(scene, units)
    words.learn_order("apple", "blue", count=10)   # strong usage order

    heard = words.listen_pair(phrase((500, 1500), (300, 800)), RATE,
                              candidates=["zebra", "apple", "yellow", "blue"])

    assert heard["pair"][0][1] == "apple"
    assert heard["pair"][1][1] == "blue"
    assert heard["order"] > 0.9
    assert heard["learned"] is False    # ambiguous candidates still teach nothing


def test_position_habits_generalize_order_to_unseen_pairs():
    """M4: constructions generalise by position without a grammatical rule."""
    words = Words()
    for _ in range(5):
        words.learn_order("red", "cup")
        words.learn_order("blue", "cup")

    # red/blue have mostly come first, cup mostly second.
    assert words.order_score("red", "plate") > 0.5
    assert words.order_score("plate", "red") < 0.5
    assert words.order_score("cup", "plate") < 0.5
    assert words.order_score("plate", "plate") == 0.5

    words.bind_phrase("red", [0])
    words.bind_phrase("plate", [1])
    assert words.best_pair(["plate", "red"]) == ("red", "plate")


def test_two_forms_compose_with_a_boundary():
    words = Words()
    words.bind_phrase("red", [0])
    words.bind_phrase("cup", [1, 2])

    composed = words.compose("red", "cup")

    assert composed == {"units": [0, 1, 2], "boundary": 1}
    assert words.compose("red", "plate") is None


def test_one_syllable_is_not_a_pair():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "red")
    words.bind_phrase("red", [0])

    heard = words.listen_pair(phrase((500, 1500)), RATE,
                              candidates=["red"])

    assert heard["pair"] is None


def test_listening_does_not_learn():
    """Hearing is not remembering (PIPE-4): recognition must not add words."""
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    words.observe(vowel(300, 800), RATE, "cup")
    words.bind_phrase("cup", [0, 1])
    before = (len(words.templates), len(words.pairs), words.seen)

    words.listen(phrase((500, 1500), (300, 800)), RATE)

    assert (len(words.templates), len(words.pairs), words.seen) == before


def test_a_vocabulary_does_not_swallow_everything_into_one_category():
    # The failure of 2026-10-31: a category that has heard variation keeps
    # admitting tokens farther away, so on four minutes of film one category
    # ended up holding the whole clip.  A token as far from the prototype as
    # two different vowels are from each other must start its own category
    # instead - the ceiling is that measured distance, not a new number.
    def token(**shift):
        vector = np.full(10, 0.05)
        vector[8], vector[9] = 0.5, 0.6
        for key, amount in shift.items():
            vector[int(key[1:])] += amount
        return vector

    base = token()
    far = token(f8=0.4)

    store = Words()
    store._unit_for(base)
    # Ten tokens each side of the prototype: the prototype stays put and the
    # spread widens to what a varied category really has, so the old rule's
    # tolerance is already past the ceiling.
    for _ in range(10):
        store._unit_for(token(f8=0.10))
        store._unit_for(token(f8=-0.10))
    assert store.spreads[0] > CATEGORY_CEILING / CATEGORY_SIGMAS

    assert 1.0 - similarity(far, base) > CATEGORY_CEILING
    store._unit_for(far)
    assert len(store.templates) == 2


def test_the_formants_of_a_synthetic_vowel_are_found():
    from core import formants
    signal = vowel(300, 2200)

    found = formants.estimate(signal, RATE, count=2)

    assert len(found) == 2
    low, high = found[0][0], found[1][0]
    assert abs(low - 300) < 90
    assert abs(high - 2200) < 300


def test_low_formant_vowel_keeps_formants_under_room_noise():
    from core import formants
    from core.habitat import _vowel
    clean = (np.clip(_vowel(130.0, 560.0, 300), -1.0, 1.0)
             * 32767.0).astype("<i2")
    noisy = (clean.astype(float)
             + np.random.default_rng(0).normal(0.0, 0.006 * 32767.0,
                                               len(clean))).astype("<i2")
    found = formants.estimate(noisy, RATE, count=2)
    assert len(found) == 2
    low, high = found[0][0], found[1][0]
    assert 120.0 < low < 240.0
    assert 500.0 < high < 630.0


def test_two_vowels_with_the_same_brightness_are_told_apart():
    """
    The failure that started this: /u/-like and /a/-like merged.  Their band
    energies overlap; their formants do not.
    """
    from core.words import profile, similarity
    u = profile(vowel(300, 800), RATE)
    a = profile(vowel(800, 1200), RATE)

    assert u is not None and a is not None
    assert len(u) == 10                    # 8 bands + F1 + F2
    assert similarity(u, a) < 0.95


def test_a_vowel_is_still_itself_on_repeat():
    from core.words import profile, similarity
    first = profile(vowel(400, 1500), RATE)
    second = profile(vowel(400, 1500), RATE)
    assert similarity(first, second) > 0.99


def test_four_vowels_stay_four_units():
    """
    The whole point of D7's revision: four words, four units.  Before the
    formants there were three, because /a/ and /e/ shared a centroid.

    Each vowel is heard twice in different voices - a woman-ish 105 Hz for
    220 ms and a man-ish 120 Hz for 250 ms.  Whole-word identity is not
    pitch, so the same vowel must still be the same unit, and two vowels
    must not be.
    """
    words = Words()
    corners = [(730, 1090), (270, 2290), (300, 870), (530, 1840)]

    for f1, f2 in corners:
        words.observe(vowel(f1, f2, ms=250, f0=120.0), RATE, "cup")
    for f1, f2 in corners:
        words.observe(vowel(f1, f2, ms=220, f0=105.0), RATE, "cup")

    assert len(words.templates) == 4
    assert len(words.units) == 4


def test_a_continuum_flips_between_two_categories_and_never_lands_between():
    """
    Categorical perception (Liberman et al. 1957; Pisoni 1973): between two
    neighbouring categories the answer changes once, at a boundary, and a
    token in between is heard as one or the other - not as a third sound.
    Under a single global threshold every middle token opened a category.

    The continuum is /e/-/i/, which are neighbours: across a *wide* gap the
    middle really is another vowel, and a third category there is correct.
    """
    words = Words()
    for step in range(4):
        words.observe(vowel(530, 1840, ms=240 + 10 * step,
                            f0=120 + 5 * step), RATE, "cup")
        words.observe(vowel(270, 2290, ms=240 + 10 * step,
                            f0=120 + 5 * step), RATE, "cup")

    labels = []
    for step in range(9):
        t = step / 8.0
        labels += words.observe(
            vowel(530 + (270 - 530) * t, 1840 + (2290 - 1840) * t),
            RATE, "cup")

    assert set(labels) == {0, 1}          # never a third sound in between
    assert labels == sorted(labels)       # one flip, not flapping
    assert len(words.templates) == 2


def test_a_category_widens_as_it_hears_variation():
    """
    The perceptual magnet (Kuhl 1991; Feldman et al. 2009): once a category
    has heard variation, a shifted token is still that category.  A category
    that has only ever heard one rendering is narrower.
    """
    fresh = Words()
    fresh.observe(vowel(500, 1500), RATE, "cup")
    assert fresh.observe(vowel(650, 1950), RATE, "cup") == [1]

    heard = Words()
    for f1, f2 in [(500, 1500), (530, 1600)] * 4:
        heard.observe(vowel(f1, f2), RATE, "cup")
    assert len(heard.templates) == 1, "small variation is still one vowel"
    assert heard.observe(vowel(650, 1950), RATE, "cup") == [0]


def test_a_sound_outside_the_known_ones_is_a_new_category():
    """Novelty: a vowel far from both is a category of its own."""
    words = Words()
    words.observe(vowel(730, 1090), RATE, "cup")
    words.observe(vowel(270, 2290), RATE, "cup")

    units = words.observe(vowel(900, 2600), RATE, "cup")

    assert units == [2]
    assert len(words.templates) == 3


def test_a_sound_above_the_human_first_formant_is_not_a_word():
    """
    OPEN-24: F1 above any human vocal tract (Peterson & Barney 1952) is a
    score or a violin, not a vowel.  On the film clip one cluster at F1
    1693 Hz held 92 windows.
    """
    words = Words()
    t = np.arange(int(RATE * 0.3)) / float(RATE)
    signal = (np.sin(2 * np.pi * 1600 * t) + np.sin(2 * np.pi * 2500 * t))
    signal = (signal / np.abs(signal).max() * 12000).astype("<i2")

    units = words.observe(signal, RATE, "cup")

    assert units == []
    assert not words.templates


def test_a_sound_without_a_second_formant_is_not_a_word():
    """
    OPEN-24: F1/F2 exist only where a vocal tract does.  A pure tone has no
    second resonance, so the word learner must leave it alone - the ear still
    describes it (harmonicity, pitch, flux), it is just not a word.
    """
    words = Words()
    words.observe(vowel(730, 1090), RATE, "cup")

    units = words.observe(word(3000), RATE, "cup")

    assert units == []
    assert len(words.templates) == 1


def test_stats_report_what_it_heard():
    words = Words()
    words.observe(word(440), RATE, "cup")
    stats = words.stats()
    assert stats["units"] == 1
    assert stats["associations"] >= 1
    assert stats["auditions"] == 1
    assert stats["feedback"] == 0
    assert stats["phrases"] == 0


def test_a_word_form_settles_after_it_is_used_twice():
    """
    2026-11-02: a scene keeps one syllable sequence.  One use is a shape,
    two is a habit (the same stability de Boer 2000 gets from imitation).
    """
    words = Words()
    words.bind_phrase("cup", [3, 1])

    assert words.phrase_for("cup", minimum=1) == [3, 1]
    assert words.phrase_for("cup", minimum=2) is None
    assert words.stats()["phrases"] == 0

    words.bind_phrase("cup", [3, 1])
    assert words.phrase_for("cup", minimum=2) == [3, 1]
    assert words.stats()["phrases"] == 1


def test_word_forms_survive_a_restart():
    words = Words()
    words.observe(vowel(300, 800), RATE, "cup")
    words.observe(vowel(500, 1500), RATE, "cup")
    assert len(words.templates) == 2
    words.bind_phrase("cup", [0, 1])
    words.bind_phrase("cup", [0, 1])

    other = Words()
    other.load(words.state())

    assert other.phrase_for("cup", minimum=2) == [0, 1]


def test_a_format_two_file_keeps_its_units_but_drops_form_counts():
    """Format-2 counts came from the per-cycle bug and mean nothing."""
    words = Words()
    words.observe(vowel(300, 800), RATE, "cup")
    state = words.state()
    state["format"] = 2
    state["phrases"] = [["cup", [0], 64]]

    other = Words()
    other.load(state)

    assert len(other.templates) == 1
    assert not other.phrases
    assert other.phrase_for("cup", minimum=1) is None


def test_a_word_form_pointing_past_the_vocabulary_is_dropped():
    """A form whose units no longer exist must not silence its scene."""
    words = Words()
    words.load({"format": 2, "templates": [],
                "phrases": [["cup", [0, 1], 2]]})
    assert not words.phrases
    assert words.phrase_for("cup", minimum=1) is None


def test_stats_count_hearing_my_own_voice():
    """The panel shows self-feedback, so stats() has to carry it (2026-11-01)."""
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    words.expect_self(500, 1500, now=0.0)
    words.observe(vowel(520, 1560), RATE, "cup", now=1.0)

    assert words.stats()["feedback"] == 1


def test_self_hearing_count_survives_a_restart():
    """The panel's self-feedback reading must not reset to zero on reload."""
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    words.expect_self(500, 1500, now=0.0)
    words.observe(vowel(520, 1560), RATE, "cup", now=1.0)
    assert words.feedback_count == 1

    restored = Words()
    restored.load(words.state())

    assert restored.stats()["feedback"] == 1
    # A file written before the field existed loads as zero, not an error.
    legacy = words.state()
    legacy.pop("feedback")
    old = Words()
    old.load(legacy)
    assert old.feedback_count == 0


def test_a_contingent_repetition_confirms_the_word_form():
    """M5: the caregiver repeating our form counts as understanding."""
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    words.bind_phrase("cup", [0])
    words.expect_understanding("cup", [0], now=10.0)
    assert words.phrase_for("cup", minimum=2) is None

    assert words.acknowledge_hearing("cup", now=11.0) is True

    assert words.phrase_for("cup", minimum=2) == [0]
    assert words.social_confirmed == 1
    # One reply confirms once, not once per chunk/request.
    assert words.acknowledge_hearing("cup", now=11.1) is False


def test_understanding_needs_the_same_scene_and_a_fresh_window():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    words.bind_phrase("cup", [0])

    words.expect_understanding("cup", [0], now=10.0)
    assert words.acknowledge_hearing("table", now=11.0) is False
    assert words.acknowledge_hearing(
        "cup", now=10.0 + P.SOCIAL_CONTINGENCY_WINDOW_S + 0.1) is False
    assert words.social_confirmed == 0


def test_social_confirmations_survive_a_restart():
    words = Words()
    words.social_confirmed = 2
    restored = Words()
    restored.load(words.state())
    assert restored.social_confirmed == 2


def test_a_contingent_reply_from_the_room_lifts_valence(tmp_path):
    """HostIngest detects the answer from PCM, then confirms and feels it."""
    import time

    from core.body import Body
    from core.host_ingest import HostIngest
    from core.memory_pipeline import MemoryPipeline
    from core.sensory import SensorySystem

    pipeline = MemoryPipeline(data_dir=str(tmp_path / "mem"),
                              policy={"min_salience": 0.0})
    body = Body(now=time.time())
    body.heard = lambda *args, **kwargs: None       # isolate the social lift
    pipeline.body = body
    senses = SensorySystem(str(tmp_path / "senses"))
    senses.words.scenes["0"] = 1
    senses.words.bind_phrase("0", [0])
    senses.words.expect_understanding("0", [0], now=time.time())
    senses.words.recognize = lambda samples, rate: [(0, 1.0)]
    senses.words.observe = lambda samples, rate, scene: [0]
    before = body.valence()

    ingest = HostIngest(senses, pipeline)
    pcm, rate = _pcm(440)
    answer = ingest("sound", pcm, {"device": "mic", "sample_rate": rate})

    assert answer["recorded"] is True
    assert senses.words.social_confirmed == 1
    assert senses.words.phrase_for("0", minimum=2) == [0]
    assert body.valence() > before
    assert body.valence() == pytest.approx(
        before + P.SOCIAL_VALENCE_GAIN, abs=0.01)


def test_one_hearing_fast_maps_a_word_temporarily():
    """
    Bion, Borovsky & Fernald 2013: one encounter can map a new word to the
    referent present, but that fast map is not yet a settled form and fades
    if nothing confirms it.
    """
    words = Words()
    assert words.learn_phrase("cup", [0, 1], now=100.0) is False
    assert words.phrase_for("cup", minimum=1) is None
    assert words.comprehend([0, 1], candidates=["cup"], now=110.0) == [
        (1.0, "cup")]
    answer = words.resolve([0, 1], candidates=["cup"], now=110.0)
    assert answer["novel"] is False
    assert answer["best"] == (1.0, "cup")

    expired = 100.0 + P.FAST_MAP_WINDOW_S + 1.0
    assert words.fast_map_for("cup", now=expired) is None
    assert words.comprehend([0, 1], candidates=["cup"], now=expired) == []


def test_a_second_hearing_settles_the_fast_map():
    words = Words()
    assert words.learn_phrase("cup", [0, 1], now=100.0) is False
    assert words.learn_phrase("cup", [0, 1], now=120.0) is True
    assert words.phrase_for("cup", minimum=1) == [0, 1]
    assert not words.fast_maps
    late = 120.0 + P.FAST_MAP_WINDOW_S + 1.0
    assert words.comprehend([0, 1], candidates=["cup"], now=late) == [
        (1.0, "cup")]


def test_fast_maps_survive_a_restart_and_keep_a_timestamp():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    words.observe(vowel(300, 800), RATE, "cup")
    words.learn_phrase("cup", [0, 1], now=100.0)

    other = Words()
    other.load(words.state())

    assert other.fast_map_for("cup", now=110.0) == [0, 1]
    assert other.comprehend([0, 1], candidates=["cup"], now=110.0) == [
        (1.0, "cup")]
    assert other.fast_map_for("cup", now=100.0 + P.FAST_MAP_WINDOW_S + 1) is None


def test_a_productive_frame_opens_a_slot_for_a_new_filler():
    """
    Tomasello 2003: a scene heard in one slot with a second distinct filler
    becomes a productive frame, so a new scene can fill the open slot even
    when raw first/second counts lean the other way.
    """
    words = Words()
    for filler in ("red", "blue", "big", "small", "hot", "cold"):
        words.learn_order(filler, "cup")
    for _ in range(10):
        words.learn_order("cup", "plate")

    frames = words.construction_frames()
    assert any(frame["anchor"] == "cup" and frame["position"] == "second"
               for frame in frames)
    assert not any(frame["anchor"] == "cup" and frame["position"] == "first"
                   for frame in frames)
    assert words._position_bias("cup") > 0      # raw counts lean cup first
    assert words.order_score("green", "cup") > 0.7
    assert words.order_score("cup", "green") < 0.3


def test_a_two_word_repeat_confirms_both_forms_once():
    words = Words()
    words.bind_phrase("red", [0], count=1)
    words.bind_phrase("cup", [1, 2], count=1)
    words.expect_pair_understanding("red", "cup", [0, 1, 2], 1, now=10.0)

    # A partial or reordered repeat is not the same answer.
    assert words.acknowledge_hearing(None, now=11.0, units=[0, 2, 1]) is False
    assert words.social_confirmed == 0
    # The pending pair is still open for the exact contingent answer.
    assert words.acknowledge_hearing(None, now=11.5, units=[0, 1, 2]) is True
    assert words.phrases[("red", (0,))] == 2
    assert words.phrases[("cup", (1, 2))] == 2
    assert words.social_confirmed == 1
    # One reply confirms once.
    assert words.acknowledge_hearing(None, now=11.6, units=[0, 1, 2]) is False


def test_a_two_word_repeat_must_arrive_inside_the_window():
    words = Words()
    words.expect_pair_understanding("red", "cup", [0, 1, 2], 1, now=10.0)
    late = 10.0 + P.SOCIAL_CONTINGENCY_WINDOW_S + 0.1
    assert words.acknowledge_hearing(None, now=late, units=[0, 1, 2]) is False
    assert words.social_confirmed == 0


def test_motor_offsets_survive_a_restart_with_the_vocabulary():
    """
    2026-12-20: the end-to-end room stopped and restarted after imitation
    corrected a motor offset; the saved motor row has three numbers
    [unit, f1, f2] and load used to expect two, raising and wiping the
    templates and forms.  A restart must keep both the motor and the words.
    """
    words = Words()
    words.observe(vowel(300, 800), RATE, "cup")
    words.observe(vowel(500, 1500), RATE, "cup")
    words.bind_phrase("cup", [0, 1])
    words.bind_phrase("cup", [0, 1])
    words.motor[0] = [12.0, -34.0]

    other = Words()
    other.load(words.state())

    assert len(other.templates) == 2
    assert other.phrase_for("cup", minimum=2) == [0, 1]
    assert other.motor[0] == [12.0, -34.0]
    assert other.scenes == words.scenes


def test_a_corrupt_vocabulary_file_leaves_no_stale_scenes():
    words = Words()
    words.load({"format": 3, "templates": [[0.0] * 19],
                "scenes": {"cup": 4}, "units": {"0": 4},
                "seen": 9, "motor": [[0, "not-a-number", 0]]})

    assert words.templates == []
    assert not words.scenes
    assert not words.units
    assert words.seen == 0


def test_a_noisy_two_word_repeat_tolerates_one_syllable_edit():
    words = Words()
    words.bind_phrase("red", [0], count=1)
    words.bind_phrase("cup", [1, 2], count=1)
    words.expect_pair_understanding("red", "cup", [0, 1, 2], 1, now=10.0)
    assert words.acknowledge_hearing(None, now=11.0, units=[0, 1, 3]) is True
    assert words.phrases[("red", (0,))] == 2
    assert words.phrases[("cup", (1, 2))] == 2

    # A deletion still matches when the whole phrase has at least three units.
    words.expect_pair_understanding("red", "cup", [0, 1, 2], 1, now=12.0)
    assert words.acknowledge_hearing(None, now=13.0, units=[0, 1]) is True
    assert words.phrases[("cup", (1, 2))] == 3

    # Two edits are not a repetition.
    words.expect_pair_understanding("red", "cup", [0, 1, 2], 1, now=14.0)
    assert words.acknowledge_hearing(None, now=15.0, units=[0, 2, 1]) is False
    assert words.social_confirmed == 2

    # A short phrase keeps the exact-match requirement.
    words.bind_phrase("red", [6], count=1)
    words.bind_phrase("cup", [7], count=1)
    words.expect_pair_understanding("red", "cup", [6, 7], 1, now=16.0)
    assert words.acknowledge_hearing(None, now=17.0, units=[6, 8]) is False
    assert words.acknowledge_hearing(None, now=18.0, units=[6, 7]) is True


def test_a_different_contingent_form_is_corrective_feedback():
    words = Words()
    words.bind_phrase("cup", [0], count=2)
    words.bind_phrase("table", [1], count=1)
    words.expect_understanding("cup", [0], now=10.0)

    # Same scene is not a correction and leaves the pending form open.
    assert words.acknowledge_correction("cup", now=11.0) is False
    # A different known form inside the window consumes the pending form
    # and removes one use of the produced form.
    assert words.acknowledge_correction("table", now=11.5) is True
    assert words.phrases[("cup", (0,))] == 1
    assert words.social_mismatches == 1
    assert words.acknowledge_correction("table", now=11.6) is False

    # Unknown scenes and expired windows do not correct.
    words.expect_understanding("cup", [0], now=20.0)
    assert words.acknowledge_correction("unknown", now=21.0) is False
    assert words.acknowledge_correction(
        "table", now=20.0 + P.SOCIAL_CONTINGENCY_WINDOW_S + 0.1) is False
    assert words.social_mismatches == 1


def test_corrective_signals_survive_a_restart():
    words = Words()
    words.social_mismatches = 3
    restored = Words()
    restored.load(words.state())
    assert restored.social_mismatches == 3


def test_a_settled_form_is_not_learned_as_a_second_word():
    words = Words()
    words.learn_phrase("cup", [0, 1], now=100.0)
    words.learn_phrase("cup", [0, 1], now=101.0)
    assert words.form_owner([0, 1]) == "cup"

    assert words.learn_phrase("table", [0, 1], now=102.0) is False
    assert words.learn_phrase("table", [0, 1], now=103.0) is False
    assert words.phrase_for("table", minimum=1) is None
    assert not [key for key in words.phrase_votes if key[0] == "table"]
    assert not [key for key in words.fast_maps if key[0] == "table"]


def test_a_settling_form_clears_another_scenes_tentative_claim():
    words = Words()
    assert words.learn_phrase("table", [0, 1], now=100.0) is False
    assert words.fast_map_for("table", now=101.0) == [0, 1]
    assert words.learn_phrase("cup", [0, 1], now=102.0) is False
    assert words.learn_phrase("cup", [0, 1], now=103.0) is True
    assert words.form_owner([0, 1]) == "cup"
    assert words.fast_map_for("table", now=104.0) is None
    assert not [key for key in words.phrase_votes if key[0] == "table"]


def test_three_forms_compose_with_two_word_boundaries():
    words = Words()
    words.bind_phrase("red", [0])
    words.bind_phrase("cup", [1, 2])
    words.bind_phrase("plate", [3])

    seq = words.compose_sequence(["red", "cup", "plate"])
    assert seq == {"units": [0, 1, 2, 3], "boundaries": [1, 3]}
    assert words.compose_sequence(["red", "cup", "missing"]) is None
    assert words.best_triple(["plate", "red", "cup"]) in {
        ("red", "cup", "plate"), ("cup", "plate", "red"),
        ("plate", "red", "cup")}


def test_three_heard_forms_name_three_scenes_and_teach_order():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "red")
    words.observe(vowel(300, 800), RATE, "cup")
    words.observe(vowel(700, 1100), RATE, "plate")
    words.bind_phrase("red", [0])
    words.bind_phrase("cup", [1])
    words.bind_phrase("plate", [2])

    heard = words.listen_triple(
        phrase((500, 1500), (300, 800), (700, 1100)), RATE,
        candidates=["red", "cup", "plate"])

    assert heard["units"] == [0, 1, 2]
    assert heard["splits"] == (1, 2)
    assert [item[1] for item in heard["triple"]] == ["red", "cup", "plate"]
    assert heard["learned"] is True
    assert words.order[("red", "cup")] == 1
    assert words.order[("cup", "plate")] == 1


def test_a_three_word_repeat_confirms_all_three_forms():
    words = Words()
    words.bind_phrase("red", [0], count=1)
    words.bind_phrase("cup", [1, 2], count=1)
    words.bind_phrase("plate", [3], count=1)
    words.expect_sequence_understanding(
        ["red", "cup", "plate"], [0, 1, 2, 3], [1, 3], now=10.0)

    assert words.acknowledge_hearing(None, now=11.0, units=[0, 1, 2, 3]) is True
    assert words.phrases[("red", (0,))] == 2
    assert words.phrases[("cup", (1, 2))] == 2
    assert words.phrases[("plate", (3,))] == 2
    assert words.social_confirmed == 1
    assert words.acknowledge_hearing(
        None, now=11.1, units=[0, 1, 2, 3]) is False


def test_naming_bias_strengthens_with_vocabulary_experience():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    words.observe(vowel(300, 800), RATE, "cup")
    words.bind_phrase("cup", [0, 1])
    for index in range(4):
        words.bind_phrase("scene-%d" % index, [0])
    words.observe(vowel(700, 1100), RATE, "new")
    assert words.naming_prior() > P.WORD_NAMING_PRIOR
    assert words.naming_prior() == pytest.approx(P.WORD_NAMING_PRIOR_MAX)

    answer = words.resolve([2, 2], candidates=["cup", "new"])

    assert answer["novel"] is True
    assert answer["best"][1] == "new"
    assert answer["best"][0] == pytest.approx(words.naming_prior())


def test_a_single_word_repeat_confirms_one_component_of_a_pair():
    words = Words()
    words.bind_phrase("red", [0], count=1)
    words.bind_phrase("cup", [1, 2], count=1)
    words.expect_pair_understanding("red", "cup", [0, 1, 2], 1, now=10.0)

    # The teacher asked for the cup and repeated that single word, while the
    # learner's answer was the pair: only the named component is confirmed.
    assert words.acknowledge_hearing("cup", now=11.0, units=[1, 2]) is True
    assert words.phrases[("red", (0,))] == 1
    assert words.phrases[("cup", (1, 2))] == 2
    assert words.social_confirmed == 1
    # The pending phrase is consumed; another repeat cannot confirm again.
    assert words.acknowledge_hearing("red", now=11.2, units=[0]) is False
    assert words.social_confirmed == 1


def test_a_single_word_repeat_confirms_one_component_of_a_triple():
    words = Words()
    words.bind_phrase("red", [0], count=1)
    words.bind_phrase("cup", [1, 2], count=1)
    words.bind_phrase("plate", [3], count=1)
    words.expect_sequence_understanding(
        ["red", "cup", "plate"], [0, 1, 2, 3], [1, 3], now=10.0)

    assert words.acknowledge_hearing("cup", now=11.0, units=[1, 2]) is True
    assert words.phrases[("red", (0,))] == 1
    assert words.phrases[("cup", (1, 2))] == 2
    assert words.phrases[("plate", (3,))] == 1
    assert words.social_confirmed == 1


def test_component_confirmation_requires_a_matching_scene_and_window():
    words = Words()
    words.bind_phrase("red", [0], count=1)
    words.bind_phrase("cup", [1, 2], count=1)
    words.expect_pair_understanding("red", "cup", [0, 1, 2], 1, now=10.0)

    late = 10.0 + P.SOCIAL_CONTINGENCY_WINDOW_S + 0.1
    assert words.acknowledge_hearing("cup", now=late, units=[1, 2]) is False
    assert words.social_confirmed == 0

    words.expect_pair_understanding("red", "cup", [0, 1, 2], 1, now=20.0)
    # A word that is not one of the pair's components is not a confirmation.
    assert words.acknowledge_hearing("plate", now=21.0, units=[3]) is False
    assert words.social_confirmed == 0
    # A complete sequence repeat still confirms both components.
    assert words.acknowledge_hearing(
        "red", now=21.5, units=[0, 1, 2]) is True
    assert words.phrases[("red", (0,))] == 2
    assert words.phrases[("cup", (1, 2))] == 2
    assert words.social_confirmed == 1


def test_a_contingent_repeat_survives_the_next_teacher_turn_delay():
    words = Words()
    words.bind_phrase("cup", [0])
    words.expect_understanding("cup", [0], now=10.0)
    # Teacher turns are 3 s apart, the caregiver waits for the learner's
    # utterance to end, then loop/ingest latency follows: a repeat on the
    # next turn must still fall inside the window.
    assert words.acknowledge_hearing("cup", now=17.0) is True
    assert words.social_confirmed == 1


def test_a_homophone_tie_confirms_the_scene_we_named():
    words = Words()
    words.bind_phrase("aa_phone", [7, 7], count=1)
    words.bind_phrase("zz_tv", [7], count=1)
    words.scenes["aa_phone"] = 2
    words.scenes["zz_tv"] = 2
    words.expect_understanding("aa_phone", [7, 7], now=10.0)

    # The top comprehension pick is zz_tv, but the heard units are equally
    # consistent with the form we produced: this is a homophone tie.
    top = words.comprehend([7, 1])[0][1] if words.comprehend([7, 1]) else None
    assert top == "zz_tv"
    assert words.acknowledge_hearing("zz_tv", now=11.0, units=[7, 1]) is True
    assert words.phrases[("aa_phone", (7, 7))] == 2
    assert words.phrases[("zz_tv", (7,))] == 1
    assert words.social_confirmed == 1


def test_a_heard_form_without_a_scene_can_confirm_by_units():
    words = Words()
    words.bind_phrase("cup", [0, 1], count=1)
    words.expect_understanding("cup", [0, 1], now=10.0)
    assert words.acknowledge_hearing(None, now=11.0, units=[0, 1]) is True
    assert words.phrases[("cup", (0, 1))] == 2
    assert words.social_confirmed == 1


def test_a_different_form_does_not_confirm_by_units():
    words = Words()
    words.bind_phrase("cup", [0, 1], count=1)
    words.bind_phrase("plate", [2, 3], count=1)
    words.scenes["cup"] = 2
    words.scenes["plate"] = 2
    words.expect_understanding("cup", [0, 1], now=10.0)
    assert words.acknowledge_hearing("plate", now=11.0, units=[2, 3]) is False
    assert words.social_confirmed == 0


def test_a_component_slice_confirms_without_a_heard_scene():
    words = Words()
    words.bind_phrase("red", [0], count=1)
    words.bind_phrase("cup", [1, 2], count=1)
    words.expect_pair_understanding("red", "cup", [0, 1, 2], 1, now=10.0)
    assert words.acknowledge_hearing(None, now=11.0, units=[1, 2]) is True
    assert words.phrases[("red", (0,))] == 1
    assert words.phrases[("cup", (1, 2))] == 2
    assert words.social_confirmed == 1


def test_a_homophone_scene_confirms_the_matching_component_of_a_pair():
    words = Words()
    words.bind_phrase("tv_moon", [7, 7], count=1)
    words.bind_phrase("other", [3], count=1)
    words.bind_phrase("phone_moon", [7], count=1)
    words.scenes["tv_moon"] = 2
    words.scenes["other"] = 2
    words.scenes["phone_moon"] = 2
    words.expect_pair_understanding("tv_moon", "other", [7, 7, 3], 2,
                                    now=10.0)
    # Heard scene ranks the homophone phone_moon, but the heard units are a
    # homophone tie with the tv_moon component, so that component confirms.
    assert words.acknowledge_hearing("phone_moon", now=11.0,
                                     units=[7, 1]) is True
    assert words.phrases[("tv_moon", (7, 7))] == 2
    assert words.phrases[("other", (3,))] == 1
    assert words.social_confirmed == 1


def test_drifted_duplicate_units_confirm_a_two_word_repeat():
    words = Words()
    base = np.full(19, 0.1, dtype=float)
    near = base + 0.002
    far = np.full(19, 0.8, dtype=float)
    words.templates = [base, np.full(19, 0.5, dtype=float), near, far]
    words.spreads = [0.0, 0.0, 0.0, 0.0]
    words.bind_phrase("red", [0, 0], count=1)
    words.bind_phrase("cup", [1], count=1)
    words.expect_pair_understanding("red", "cup", [0, 0, 1], 2, now=10.0)
    # Hearing used a drifted duplicate prototype (unit 2) for the same
    # sound form as unit 0; the full pair still confirms both components.
    assert words.acknowledge_hearing(None, now=11.0,
                                     units=[2, 2, 1]) is True
    assert words.phrases[("red", (0, 0))] == 2
    assert words.phrases[("cup", (1,))] == 2
    assert words.social_confirmed == 1


def test_unrelated_units_do_not_confirm_a_pair():
    words = Words()
    far_a = np.full(19, 0.1, dtype=float)
    far_b = np.full(19, 0.9, dtype=float)
    words.templates = [far_a, far_b]
    words.spreads = [0.0, 0.0]
    words.bind_phrase("red", [0, 0], count=1)
    words.bind_phrase("cup", [1], count=1)
    words.expect_pair_understanding("red", "cup", [0, 0, 1], 2, now=10.0)
    assert words.acknowledge_hearing(None, now=11.0,
                                     units=[1, 1, 1]) is False
    assert words.social_confirmed == 0


def test_self_match_reads_formants_from_a_hearing_descriptor():
    from core import formants

    words = Words()
    words.expect_self(700.0, 1200.0, now=10.0, window=5.0)
    descriptor = [
        0.5, 0.1, 0.5, 0.2,
        formants.erb_fraction(715.0), formants.erb_fraction(1185.0),
        0.0, 0.0, 0.98, 0.33, 1.0,
    ]
    assert words.is_self(descriptor, now=11.0) is True
    # Indices 8/9 are harmonicity and pitch, not formants: changing them
    # must not change the self-formant match.
    same = list(descriptor)
    same[8], same[9] = 0.10, 0.90
    assert words.is_self(same, now=11.0) is True
    other = list(descriptor)
    other[4] = formants.erb_fraction(300.0)
    other[5] = formants.erb_fraction(2200.0)
    assert words.is_self(other, now=11.0) is False


def test_consume_self_target_removes_one_target_and_keeps_template():
    from core import formants

    words = Words()
    words.observe(vowel(700, 1200), RATE, "cup")
    unit = 0
    template_before = words.templates[unit].copy()
    words.expect_self(700.0, 1200.0, now=10.0, window=5.0)
    words.expect_self(700.0, 1200.0, now=10.0, window=5.0)
    profile_vector = list(words.templates[unit])
    assert words.consume_self_target(profile_vector, now=11.0) is True
    assert len(words._expected) == 1
    assert words.feedback_count == 1
    assert np.array_equal(words.templates[unit], template_before)
    assert words.consume_self_target(profile_vector, now=11.1) is True
    assert words._expected == []
    assert words.consume_self_target(profile_vector, now=11.2) is False


def test_partial_same_form_repeat_confirms_and_is_not_a_correction():
    words = Words()
    words.scenes["red"] = 2
    words.scenes["blue"] = 2
    words.bind_phrase("red", [0, 0], count=1)
    words.bind_phrase("blue", [1, 1], count=1)
    words.expect_understanding("red", [0, 0], now=10.0)
    # A single-syllable caregiver repeat of the reduplicated learner form
    # confirms even if the heard scene is the homophone tie; it must not be
    # treated as corrective feedback.
    assert words.acknowledge_correction("blue", now=11.0, units=[0]) is False
    assert words.acknowledge_hearing("blue", now=11.0, units=[0]) is True
    assert words.social_confirmed == 1
    assert words.social_mismatches == 0

    # A genuinely different form still corrects and does not confirm.
    words.expect_understanding("red", [0, 0], now=12.0)
    assert words.acknowledge_hearing("blue", now=13.0, units=[1]) is False
    assert words.acknowledge_correction("blue", now=13.0, units=[1]) is True
    assert words.social_mismatches == 1


def test_short_self_voice_tail_is_ignored_but_full_repeat_is_external():
    from core.habitat import _vowel

    words = Words()
    ball = (np.clip(_vowel(700.0, 1200.0, 300), -1.0, 1.0)
            * 32767).astype("<i2")
    words.observe(ball, RATE, "tv")
    unit = 0
    words.scenes["tv"] += 10
    words.units[unit] += 10
    words.pairs[(unit, "tv")] += 10
    words.bind_phrase("tv", [unit, unit], count=2)
    part = words.render(unit)

    def spoken(ms):
        return (np.clip(_vowel(part["f1"], part["f2"], ms), -1.0, 1.0)
                * 32767).astype("<i2")

    own = np.concatenate([
        spoken(250),
        np.zeros(int(RATE * 0.09), dtype=np.int16),
        spoken(250),
        np.zeros(int(RATE * 0.25), dtype=np.int16),
    ])
    now = 10.0
    words.expect_self(part["f1"], part["f2"], now=now, window=5.0)
    words.expect_self(part["f1"], part["f2"], now=now, window=5.0)
    words.expect_understanding("tv", [unit, unit], now=now)
    chunk0 = own[:RATE // 2]
    chunk1 = np.pad(own[RATE // 2:RATE], (0, RATE // 2))
    assert words.consume_self_audio(chunk0, RATE, now=now + 0.5) == 2
    assert words._expected == []
    # The residual tail in the next chunk is still self, but does not consume
    # the pending understanding.
    assert words.consume_self_audio(chunk1, RATE, now=now + 1.0) >= 1
    assert words._expected == []
    assert words._expected_understanding is not None
    # A full teacher repetition is longer than the residual threshold and is
    # therefore external: confirmation path sees it.
    teacher = np.pad(ball, (0, RATE // 2 - len(ball)))
    assert words.consume_self_audio(teacher, RATE, now=now + 1.5) == 0
    assert words.acknowledge_hearing("tv", now=now + 1.5, units=[unit]) is True
    assert words.social_confirmed == 1
    assert words.social_mismatches == 0


def test_pathological_motor_offsets_are_repaired_on_load():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    words.observe(vowel(300, 800), RATE, "cup")
    words.bind_phrase("cup", [0, 1])
    words.motor[0] = [-2000.0, -3000.0]      # runaway drift
    words.motor[1] = [10.0, -20.0]           # small healthy correction

    restored = Words()
    restored.load(words.state())

    assert len(restored.templates) == 2
    assert restored.phrase_for("cup", minimum=1) == [0, 1]
    assert 0 not in restored.motor
    assert restored.motor[1] == [10.0, -20.0]
    rendered = restored.render(0)
    assert rendered is not None
    assert 100.0 <= rendered["f1"] <= 1200.0
    assert 200.0 <= rendered["f2"] <= 3600.0


def test_imitation_adaptation_is_bounded_and_render_stays_audible():
    from core import formants

    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    unit = 0
    target_f1, target_f2 = words.target_formants(unit)
    heard_f1, heard_f2 = target_f1 - 500.0, target_f2 - 500.0
    for _ in range(100):
        words.expect_imitation(unit, target_f1, target_f2, now=100.0)
        words.expect_self(heard_f1, heard_f2, now=100.0)
        vector = list(words.templates[unit])
        vector[8] = formants.erb_fraction(heard_f1)
        vector[9] = formants.erb_fraction(heard_f2)
        words._self_heard(np.array(vector, dtype=np.float64), 101.0)
    offset = words.motor[unit]
    assert abs(offset[0]) <= 0.35 * target_f1 + 1e-6
    assert abs(offset[1]) <= 0.35 * target_f2 + 1e-6
    rendered = words.render(unit)
    assert rendered is not None
    assert 100.0 <= rendered["f1"] <= 1200.0
    assert 200.0 <= rendered["f2"] <= 3600.0


def test_drift_report_is_a_read_only_repair_signal():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "cup")
    words.observe(vowel(300, 800), RATE, "cup")
    words.bind_phrase("cup", [0, 1])
    words.templates.append(words.templates[0].copy())
    words.spreads.append(0.0)
    words.motor[0] = [-9000.0, -9000.0]
    before = words.state()
    report = words.drift_report()
    assert report["units"] == 3
    assert report["phrases"] == 1
    assert (0, 2, 1.0) in [tuple(row) for row in report["near_duplicates"]]
    assert report["invalid_motor"] == [0]
    assert report["unrenderable_units"] == []
    assert report["neural_self"]["units"] == 3
    assert report["neural_self"]["supported"] + len(
        report["neural_self"]["unsupported"]) == 3
    assert words.state() == before
    repaired = words.repair_drift()
    assert repaired == 1
    assert words.drift_report()["invalid_motor"] == []


def test_repeated_corrections_rebind_a_drifted_phrase_to_the_heard_form():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "seed")
    words.observe(vowel(300, 800), RATE, "seed")
    words.bind_phrase("cup", [0, 0], count=200)
    words.bind_phrase("table", [1, 1], count=10)
    words.expect_understanding("cup", [0, 0], now=10.0)
    assert words.acknowledge_correction("table", now=11.0, units=[1]) is True
    assert words.phrase_for("cup") == [0, 0]
    words.expect_understanding("cup", [0, 0], now=12.0)
    assert words.acknowledge_correction("table", now=13.0, units=[1]) is True
    assert words.phrase_for("cup") == [1]
    assert words.drift_rebinds == 1
    assert words.social_mismatches == 2
    # The new bound form now confirms the teacher's same repetition.
    words.expect_understanding("cup", [1], now=14.0)
    assert words.acknowledge_hearing("table", now=15.0, units=[1]) is True
    assert words.social_confirmed == 1
    assert words.social_mismatches == 2


def test_a_single_or_stale_correction_does_not_rename_a_word():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "seed")
    words.observe(vowel(300, 800), RATE, "seed")
    words.bind_phrase("cup", [0, 0], count=20)
    words.bind_phrase("table", [1, 1], count=5)
    words.expect_understanding("cup", [0, 0], now=10.0)
    assert words.acknowledge_correction("table", now=11.0, units=[1]) is True
    assert words.phrase_for("cup") == [0, 0]
    # Different heard form does not share the vote.
    words.expect_understanding("cup", [0, 0], now=12.0)
    assert words.acknowledge_correction("table", now=13.0, units=[1, 1]) is True
    assert words.phrase_for("cup") == [0, 0]
    assert words.drift_rebinds == 0
    # A confirmation clears stale corrective evidence.
    words.expect_understanding("cup", [0, 0], now=14.0)
    assert words.acknowledge_hearing("cup", now=15.0, units=[0]) is True
    words.expect_understanding("cup", [0, 0], now=16.0)
    assert words.acknowledge_correction("table", now=17.0, units=[1]) is True
    assert words.phrase_for("cup") == [0, 0]
    # Evidence older than the window no longer counts.
    words.expect_understanding("cup", [0, 0], now=1.0)
    assert words.acknowledge_correction(
        "table", now=1.0 + 400.0, units=[1]) is False  # expired pending
    words._correction_evidence[("cup", (1,))] = [1.0]
    words.expect_understanding("cup", [0, 0], now=400.0)
    assert words.acknowledge_correction(
        "table", now=401.0, units=[1]) is True
    assert words.phrase_for("cup") == [0, 0]


def test_unknown_scene_corrections_rebind_after_three_consistent_replies():
    words = Words()
    words.observe(vowel(500, 1500), RATE, "seed")
    words.observe(vowel(300, 800), RATE, "seed")
    words.bind_phrase("cup", [0, 0], count=200)
    for index in range(2):
        words.expect_understanding("cup", [0, 0], now=10.0 + 2 * index)
        assert words.acknowledge_correction(
            None, now=11.0 + 2 * index, units=[1]) is True
        assert words.phrase_for("cup") == [0, 0]
    words.expect_understanding("cup", [0, 0], now=14.0)
    assert words.acknowledge_correction(None, now=15.0, units=[1]) is True
    assert words.phrase_for("cup") == [1]
    assert words.drift_rebinds == 1
    # Confirmation now works for the new heard form.
    words.expect_understanding("cup", [1], now=16.0)
    assert words.acknowledge_hearing("any", now=17.0, units=[1]) is True
    assert words.social_confirmed == 1


def test_neural_self_ear_targets_are_isolated_and_keep_templates():
    words = Words()
    words.observe(vowel(700, 1200), RATE, "cup")
    unit = 0
    template_before = words.templates[unit].copy()
    vector = list(words.templates[unit])
    pcm = (np.clip(vowel(700, 1200), -1.0, 1.0) * 32767).astype("<i2")
    words.expect_self(700.0, 1200.0, now=10.0, window=5.0, ear="default")
    words.expect_self(700.0, 1200.0, now=10.0, window=5.0, ear="neural")
    assert words._expected_ears == ["default", "neural"]
    # Explicit neural mode consumes only the neural target; the default
    # target stays armed for the default ear.
    words.neural_profile = lambda samples, rate: vector
    assert words.consume_self_audio(pcm, RATE, now=11.0, ear="neural") == 1
    assert words._expected_ears == ["default"]
    assert np.array_equal(words.templates[unit], template_before)
    # Default ear does not match the neural tail or the neural target mode.
    assert words._matches_recent_self(vector, 0.10, 11.1, ear="neural") is True
    assert words._matches_recent_self(vector, 0.10, 11.1, ear="default") is False
    assert words.consume_self_audio(pcm, RATE, now=11.2, ear="default") == 1
    assert words._expected == [] and words._expected_ears == []
    assert np.array_equal(words.templates[unit], template_before)
    # Even the direct neural self-heard path must not drift templates.
    words.expect_self(700.0, 1200.0, now=12.0, window=5.0, ear="neural")
    assert words._self_heard(vector, 12.1, ear="neural") is True
    assert np.array_equal(words.templates[unit], template_before)


def test_auto_self_audio_routes_neural_targets_and_default_unchanged():
    words = Words()
    words.observe(vowel(700, 1200), RATE, "cup")
    unit = 0
    vector = list(words.templates[unit])
    template_before = words.templates[unit].copy()
    pcm = (np.clip(vowel(700, 1200), -1.0, 1.0) * 32767).astype("<i2")
    words.expect_self(700.0, 1200.0, now=10.0, window=5.0, ear="neural")
    words.neural_profile = lambda samples, rate: vector
    assert words.consume_self_audio_auto(pcm, RATE, now=10.5) == 1
    assert words._expected == []
    assert np.array_equal(words.templates[unit], template_before)
    # Default-only state still takes the original source-filter path.
    words.expect_self(700.0, 1200.0, now=11.0, window=5.0)
    assert words.consume_self_audio_auto(pcm, RATE, now=11.5) == 1
    assert words._expected == []


def test_neural_guard_report_and_default_ear_fallback_for_drifted_target():
    from core import formants

    words = Words()
    words.observe(vowel(700, 1200), RATE, "cup")
    unit = 0
    template_before = words.templates[unit].copy()
    pcm = (np.clip(vowel(1050.6, 1196.2), -1.0, 1.0)
           * 32767).astype("<i2")
    default_vector = profile(pcm, RATE)
    drifted_f1 = formants.hz_from_fraction(default_vector[8])
    drifted_f2 = formants.hz_from_fraction(default_vector[9])
    # Drift the template far outside the calibrated neural-ear envelope.
    words.templates[unit][8] = default_vector[8]
    words.templates[unit][9] = default_vector[9]
    template_before = words.templates[unit].copy()
    guard = words.neural_self_guard()
    assert guard["units"] == 1
    assert guard["supported"] == 0
    assert guard["unsupported"][0]["unit"] == unit
    assert words.drift_report()["neural_self"] == guard
    assert not words._neural_supported(drifted_f1, drifted_f2)
    assert words._neural_supported(700.0, 1200.0)
    # Neural profile misses the out-of-envelope target; fallback to the
    # default ear still consumes it and leaves the template unchanged.
    wrong = [0.1] * 8 + [formants.erb_fraction(1036.7),
                         formants.erb_fraction(2426.5)]
    words.neural_profile = lambda samples, rate: wrong
    words.expect_self(drifted_f1, drifted_f2, now=10.0, window=5.0,
                      ear="neural")
    assert words.consume_self_audio(pcm, RATE, now=10.5, ear="neural") == 1
    assert words._expected == []
    assert np.array_equal(words.templates[unit], template_before)
    # Supported neural targets never use the default-ear fallback.
    words.observe(vowel(300, 2200), RATE, "table")
    words.expect_self(700.0, 1200.0, now=20.0, window=5.0, ear="neural")
    pcm_supported = (np.clip(vowel(700, 1200), -1.0, 1.0)
                     * 32767).astype("<i2")
    assert words.consume_self_audio(pcm_supported, RATE, now=20.5,
                                    ear="neural") == 0
    assert len(words._expected) == 1
