"""
Six emotions, read off the numbers the ear already produces.

Why six, and why these six
----------------------------
The ear measures pitch, level, onset rate, spectral shape, harmonicity, mode,
and the body already has arousal and valence.  What the literature maps onto
those is a small set of categories that recur across voice and music:

    joy / happiness   high pitch, loud, fast, positive valence, major
    anger             high pitch, loud, fast, rough, negative valence
    fear              high pitch, rough, bright, negative valence, aroused
    sadness           low pitch, quiet, slow, negative, minor, calm
    tenderness        low pitch, quiet, slow, positive, major, consonant
    surprise          low pitch, loud, consonant, wide spectrum, few onsets

The directions are sourced rather than invented:

- Juslin & Laukka 2003 (via Del Valle 2026, PMC13449287): a low F0 goes with
  sadness; high-arousal emotions raise F0; joy and anger are the high-SPL,
  fast-tempo pair, and anger adds spectral energy around F3-F4 while joy
  spreads it over a wider, more variable pitch.
- Kamiloğlu, Fischer & Sauter 2020 (PMC7093353): happy voices are loud, high
  and variable in pitch, with high F1/F2; joy sits above contentment on both
  pitch and intensity.
- Li et al. 2026 (PMC13079751): sadness - lower F0 maximum, higher HNR;
  fear - higher F0, wider spectral spread, lower HNR; anger - higher F0 and
  more jitter.
- Færøvik & Specht 2026: major modes convey happiness, minor ones sadness.
- Li et al. 2026 also gives surprise: longer duration, *lower* F0 mean,
  higher HNR and RMS, wider spectral spread.  Under the author's relaxed
  rule of 2026-10-31 (voice evidence is enough; no musical counterpart
  required) it is included.  Two of its five cues are proxies: flatness
  stands in for spectral spread, and fewer onsets for the longer event,
  because an act here is one second long.  Both are marked below.

What is ours is the arithmetic: every cue is used as evidence in 0..1, each
emotion averages its cues, and the winner has to clear a floor.  Those are
marked below.  No claim is made that a person would name the same emotion
from the same audio - this is the best a five-cue reader can do, and the
scores are kept so the panel can show how sure it is.
"""

# # ASSUMPTION: the label needs this much evidence before it is said out
#               loud.  Below it the answer is "neutral", because a weak
#               winner is not a feeling.  This compares the winner with an
#               absolute line; it says nothing about the runner-up, which is
#               why the read-out also carries the lead (see assess()).
#               Measured 2026-10-31 on four minutes of film: the winner
#               cleared this line in 201 of 241 acts while the median lead
#               over the runner-up was 0.05 - so the floor is not what makes
#               a label earned, and no published threshold exists for either
#               question.
LABEL_FLOOR = 0.55

# The author's extension rule, 2026-10-31, superseding the earlier "same
# direction in voice AND music": voice evidence is enough on its own, and a
# category may be added without a musical counterpart when the literature has
# none.  Recorded in design-map OPEN-24.  Disgust still does not qualify even
# under this rule - its only vocal correlate in Li et al. 2026 is lower local
# shimmer, a feature this ear does not measure, and its recognition rate there
# was 50.7%, near chance among seven categories.
EMOTIONS = ("joy", "anger", "fear", "sadness", "tenderness", "surprise")


def _clip(value):
    return max(0.0, min(1.0, float(value)))


def cues(descriptor, valence, arousal, tonality=None):
    """
    Turn the descriptor + body state into the cues the five emotions share.

    Descriptor order (OPEN-24): centroid, flatness, level, attack, F1, F2,
    flux, onset rate, harmonicity, F0, voiced.
    """
    descriptor = list(descriptor or [])
    while len(descriptor) < 11:
        descriptor.append(0.0)

    if tonality:
        mode, confidence = tonality[0], tonality[1]
    else:
        mode, confidence = 0.5, 0.0
    # A key with no confidence contributes nothing either way.
    major = 0.5 + (float(mode) - 0.5) * _clip(confidence)

    return {
        "pitch": _clip(descriptor[9]),
        "energy": _clip(descriptor[2]),
        "speed": _clip(descriptor[7]),
        "rough": 1.0 - _clip(descriptor[8]),
        "bright": _clip(descriptor[0]),
        # Spectral spread has no descriptor of its own; flatness is the
        # closest thing this ear measures (a flat spectrum is a wide one).
        "spread": _clip(descriptor[1]),
        "positive": _clip(valence),
        "major": _clip(major),
        "arousal": _clip(arousal),
    }


def assess(descriptor, valence, arousal, tonality=None):
    """
    Scores for the six emotions, and the label the strongest one earns.

    Returns {"label": str, "scores": {emotion: 0..1}, "score": 0..1,
    "confidence": 0..1}.  `score` is the winner's own evidence; `confidence`
    is how far it leads the runner-up, which is what makes the label safe to
    say.  A strong but closely contested reading has a high score and a low
    confidence, and that is the honest report.
    """
    cue = cues(descriptor, valence, arousal, tonality)

    scores = {
        "joy": sum((cue["pitch"], cue["energy"], cue["speed"],
                    cue["positive"], cue["major"])) / 5.0,
        "anger": sum((cue["pitch"], cue["energy"], cue["speed"],
                      cue["rough"], 1.0 - cue["positive"])) / 5.0,
        "fear": sum((cue["pitch"], cue["rough"], cue["bright"],
                     1.0 - cue["positive"], cue["arousal"])) / 5.0,
        "sadness": sum((1.0 - cue["pitch"], 1.0 - cue["energy"],
                        1.0 - cue["speed"], 1.0 - cue["positive"],
                        1.0 - cue["major"], 1.0 - cue["arousal"])) / 6.0,
        "tenderness": sum((1.0 - cue["pitch"], 1.0 - cue["energy"],
                           1.0 - cue["speed"], cue["positive"],
                           cue["major"], 1.0 - cue["arousal"])) / 6.0,
        # Surprise, from Li et al. 2026: longer duration, *lower* F0 mean,
        # higher HNR, higher RMS and wider spectral spread.  Duration is not
        # a descriptor here - an act is one second - so fewer onsets stands
        # in for "one long event rather than many short ones", marked below.
        # # ASSUMPTION: onset rate as the duration proxy.
        "surprise": sum((1.0 - cue["pitch"], 1.0 - cue["rough"],
                         cue["energy"], cue["spread"],
                         1.0 - cue["speed"])) / 5.0,
    }

    label = max(scores, key=scores.get)
    top = scores[label]
    runner_up = max(value for name, value in scores.items() if name != label)
    if top < LABEL_FLOOR:
        label = "neutral"
    # `score` is how strong the evidence is; `confidence` is how safe the
    # *choice* is.  They are not the same number, and until 2026-10-31 this
    # reported the first as if it were the second: on four minutes of film the
    # winner scored 0.60 (median) while leading its runner-up by 0.05, so the
    # panel said "surprise" with confidence 0.60 on what was close to a tie.
    # The lead is the honest answer, and it needs no new threshold - it is read
    # off the scores that were already computed.
    return {"label": label, "scores": scores,
            "score": round(top, 3),
            "confidence": round(top - runner_up, 3)}
