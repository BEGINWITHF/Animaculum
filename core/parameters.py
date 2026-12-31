"""
Every number the memory system uses, in one file.  (Clause OPEN-13)

Why this module exists
-----------------------
OPEN-13: each value carries its provenance next to it, so a whole source can
be swapped in one place instead of hunting through the code.  The three-part
record required by OPEN-13 is:

    value   -> the constant below
    source  -> "# SOURCE:" line, plus Diary/articles/2026-09-29-
               parameter-values-with-sources.md section number
    swap    -> "# SWAP:" line: what to change if the source is replaced

Anything with no literature behind it is marked "# ASSUMPTION:" instead of
being dressed up as a citation (DATA-6 / OPEN-13).

Clause DATA-6: where psychology measured something, the value comes from that
measurement.  Nothing here is stored *inside* a memory entry (DATA-4/5) -
these are the rules about memories, not memories.
"""

import math
import time

# ---------------------------------------------------------------------------
# Forgetting curve - OPEN-14 / OPEN-15  (parameter-values section 3)
# ---------------------------------------------------------------------------
# Two-component ("MCM") fit to Ebbinghaus' savings data.
#
# SOURCE: Murre & Dros (2015), "Replication and Analysis of Ebbinghaus'
#         Forgetting Curve", PLoS ONE 10(5):e0120644, Table 5 ("MCM, Ebbinghaus")
#         local copy: Diary/articles/papers/2015-Murre-Dros-...txt
#         table image Diary/articles/papers/Murre2015-Table5-MCM-fits.png)
#         time unit = seconds - verified 2026-10-31 against the Table 5
#         caption itself: "The parameters are fitted for time expressed in
#         seconds."  (Table 4 in the same paper is the one in minutes, and it
#         holds only the two Ebbinghaus equations, no MCM row.)  So A1, A2 are
#         per second exactly as used below and no conversion is applied.
# SWAP:   replace A1/MU2/A2 with any other published fit of the same shape;
#         accessibility() is the only function that reads them, so the rest
#         of the system does not change.
#
# Paper:   Q(t) = mu1*e^(-a1 t) + mu1*mu2/(a1-a2) * (e^(-a2 t) - e^(-a1 t))
# Ours:    that divided by mu1, i.e.
# Q(t) = e^(-a1 t) + [mu2/(a1-a2)] * (e^(-a2 t) - e^(-a1 t))
# normalised so that accessibility(0) == 1 (the paper's Q(0) = mu1 = 0.704,
# which cancels out when we divide by it - see parameter-values section 3).
#
# # ASSUMPTION: the *shape* is sourced (Murre & Dros), the *level* is
#               calibrated so that accessibility(0) = 1.  Savings != recall,
#               so 1.0 here means "fully available", not "100% recall
#               accuracy" - parameter-values section 6 warns about this.
A1 = 0.000319      # fast component, per second   (SOURCE: Murre 2015 T5)
MU2 = 0.000145     # slow component weight        (SOURCE: Murre 2015 T5)
A2 = 1.79e-7       # slow component, per second   (SOURCE: Murre 2015 T5)

# Points of the curve worth knowing when reading a report
# (computed from the constants above, kept as comments for eyeballing):
#   10 min -> 0.905    1 h -> 0.627    6 h -> 0.454    1 day -> 0.448
#   forget_threshold 0.08 with no load -> ~112 days


def accessibility(elapsed_seconds, load=0.0):
    """
    How available a memory still is, 0..1.

    `elapsed_seconds` is time since its last rehearsal; `load` is how crowded
    the layer it lives in is (entries / capacity).  Soft capacity (OPEN-15 D,
    from Bays et al. 2009's shared-resource model): a crowded layer makes
    every memory *effectively older*, instead of kicking one entry out.

        t_eff = elapsed * (1 + load)

    # ASSUMPTION: Bays measured precision allocation at a single moment;
    #             applying it to the decay rate is an extrapolation.
    #             Marked here so it can be found and removed later.
    """
    t = max(0.0, float(elapsed_seconds)) * (1.0 + max(0.0, float(load)))
    if t <= 0.0:
        return 1.0
    e1 = math.exp(-A1 * t)
    e2 = math.exp(-A2 * t)
    value = e1 + (MU2 / (A1 - A2)) * (e2 - e1)
    return max(0.0, min(1.0, value))


# ---------------------------------------------------------------------------
# Layers - OPEN-14 / OPEN-15 (B: focus / recent / long term)
# ---------------------------------------------------------------------------

# SOURCE: Cowan (2001), "The magical number 4 in short-term memory...",
#         Behavioral and Brain Sciences 24:87-185 - the activated focus
#         holds about 4 chunks (3-5), not Miller's 7.
# NOTE:   OPEN-14 (author's answer 2026-09-29) had rounded slightly above
#         the human estimate to 6 ("slightly more than human").  The
#         2026-12-28 literature review flagged that 6 is above Cowan's
#         central ~4-chunk estimate; the value is now set to 4 to align
#         the focus slot count with the cited source (Cowan 2001).
# SWAP:   any better estimate of focus capacity; the layer is only read here.
CONSCIOUS_CAPACITY = 4

# # ASSUMPTION: no literature gives a single number for the layer below the
#              focus.  The author approved starting with 65 on 2026-09-29
#              ("first use 65, mark # ASSUMPTION:").  Direction is sourced:
#              far above Cowan's 4-6, far below unlimited.  See
#              parameter-values section 4.
# SWAP:     change this one number here; nothing else hard-codes it.
RECENT_CAPACITY = 65

# Budget for the long-term episode store.  It used to be 500, matching the
# other stores; that was a disk budget pretending to be a psychological one.
# A person has no slot limit - what limits long-term memory is encoding and
# the forgetting curve, not a shelf.  So the number is now large enough that
# the curve, not the cap, decides what survives.
# # ASSUMPTION: the cap is still engineering (disk); 20k episodes is a few
#         megabytes, so it can be large without being unbounded.
LONG_TERM_BUDGET = 20000


# ---------------------------------------------------------------------------
# Forgetting thresholds - OPEN-14 / OPEN-15
# ---------------------------------------------------------------------------

# SOURCE: OPEN-13 answer - "use the most authoritative data you can find and
#         record the source so it can be swapped".  Chosen so that a memory
#         that is never rehearsed survives ~112 days (no load) on the MCM
#         curve above; see parameter-values section 3.
# SWAP:   any published recall-accuracy floor; only sleep() reads it.
FORGET_THRESHOLD = 0.08
# How many word units the vocabulary is sized for.  Not a hard cap: it only
# enters the same soft-capacity load term as every other layer, so a large
# vocabulary ages its words faster instead of refusing new ones.  20,000 is
# the low end of an adult receptive vocabulary, which is the nearest thing to
# a measured number a lexicon has.
# # ASSUMPTION: 20,000 as the load denominator; the curve itself is sourced.
WORD_CAPACITY = 20000
# Salience needed for sleep to replay an entry.
# SOURCE: OPEN-15 evidence - Rasch & Born (2013) require consolidation to be
#         selective (otherwise "system overflow"); the numeric cut is ours.
# # ASSUMPTION: the 0.6 cut-off itself has no measurement behind it.
# SWAP:   any salience quantile you like; replay() and transfer both read it.
REPLAY_SALIENCE = 0.6

# An entry must be at least this old before sleep transfers it to long term.
# SOURCE: Cepeda et al. (2006) meta-analysis of distributed practice -
#         spacing of at least ~1 day is where the benefit of a second
#         exposure becomes robust; parameter-values section 3.
# Revised 2026-10-31 after the first literature review: this is the *shortest
# candidate age*, not the moment consolidation happens.  Murre & Dros (2015)
# measured retention at one day but did not show a switch at 24 h, and system
# consolidation is a process, not a threshold.  The name is kept because the
# pipeline reads it, the meaning is corrected here.
# SWAP:   any other published optimal spacing; sleep() reads it once.
PROMOTE_MIN_AGE_S = 86400.0    # 1 day, shortest candidate


# ---------------------------------------------------------------------------
# Cue-dependent retrieval - OPEN-25 (2026-11-01)
# ---------------------------------------------------------------------------
# A person does not find a memory by looking up the exact bytes of the event.
# A cue - what is here now, plus the situation it is here in - activates a set
# of candidates, and the best match is what comes to mind.
#
# SOURCE: Tulving & Thomson (1973), "Encoding specificity and retrieval
#         processes in episodic memory", Psychological Review 80:352-373,
#         doi:10.1037/h0020071 - retrieval depends on the cue being
#         compatible with what was encoded; a cue that worked at study can
#         fail at test and vice versa.
# SOURCE: Tulving & Pearlstone (1966), "Availability versus accessibility of
#         information in memory for words", J Verbal Learning & Verbal
#         Behavior 5:381-391 - what is stored and what can be reached are
#         different questions, so retrieval needs a gate, not a lookup.
# SOURCE: Godden & Baddeley (1975), "Context-dependent memory in two natural
#         environments: on land and underwater", British Journal of
#         Psychology 66:325-331, doi:10.1111/j.2044-8295.1975.tb01468.x -
#         recall improves when the retrieval context matches encoding.
# SOURCE: Smith & Vela (2001), "Environmental context-dependent memory: a
#         review and meta-analysis", Psychonomic Bulletin & Review 8:203-220,
#         doi:10.3758/bf03196157 - context effects are reliable but small;
#         this is why the weight below is a quarter and not a half.
# SOURCE: Howard & Kahana (2002), "A distributed representation of temporal
#         context", Journal of Mathematical Psychology 46:269-299,
#         doi:10.1006/jmps.2001.1388 - context drifts slowly across events
#         rather than being a timestamp.
# SOURCE: Roediger & Karpicke (2006), "Test-enhanced learning: taking memory
#         tests improves long-term retention", Psychological Science
#         17:249-255, doi:10.1111/j.1467-9280.2006.01693.x - a successful
#         retrieval is itself a rehearsal, which is why the retrieved episode
#         gets its existing rehearsal clock moved, not a new strength field.
#
# # ASSUMPTION: the three magnitudes.  The papers give the mechanism and the
#             direction, not a value for a 19-number visual descriptor or an
#             11-number auditory one.  30 s is the same order as the event
#             window; 0.25 is a small context weight; 0.35 is a retrieval
#             floor low enough to let a graded cue work.
CONTEXT_TAU_S = 30.0
CONTEXT_WEIGHT = 0.25
RETRIEVAL_THRESHOLD = 0.35
# How many candidates a cue may bring back.  Engineering budget, like the
# panel's history length; it bounds the work one act of recall may do.
RETRIEVAL_CANDIDATES = 8

# Retrieval-induced forgetting (OPEN-27).  When one candidate wins, close
# competitors are temporarily harder to reach.  This is suppression, not a
# second forgetting curve: it recovers, and it never touches the episode.
#
# SOURCE: Anderson, Bjork & Bjork (1994), "Remembering can cause forgetting:
#         retrieval dynamics in long-term memory", JEP: Learning, Memory, and
#         Cognition 20:1063-1087, doi:10.1037/0278-7393.20.5.1063 - retrieving
#         some members of a category impairs later recall of the others.
# SOURCE: Storm & Levy (2012), "A progress report on the inhibitory account of
#         retrieval-induced forgetting", Memory & Cognition 40:827-843,
#         doi:10.3758/s13421-012-0211-7 - the impairment is inhibitory and
#         cue-independent, not merely associative interference.
# SOURCE: Anderson & Neely (1996), "Interference and inhibition in memory
#         retrieval", in Memory, pp.237-313, doi:10.1016/b978-012102570-0/50010-0
#         - competition at retrieval is part of the account, not a bolt-on.
#
# # ASSUMPTION: the three magnitudes.  The papers establish the mechanism and
#             its temporary, cue-independent character; they do not give a
#             suppression constant for a 19-number descriptor.  0.25 per win,
#             capped at 0.6, recovering in ten minutes is ours.
INTERFERENCE_GAIN = 0.25
INTERFERENCE_MAX = 0.60
INTERFERENCE_RECOVERY_TAU_S = 600.0
# How many losing candidates one win may suppress.  Engineering budget.
INTERFERENCE_COMPETITORS = 3


# ---------------------------------------------------------------------------
# Multi-scale prediction - OPEN-28 (2026-11-01)
# ---------------------------------------------------------------------------
# The event model has one time constant (`EVENT_MODEL_TAU_S = 5 s`), which is
# the right shape for "what is this event", but not for "what happens next".
# A person predicts on several horizons at once: the next fixation, the next
# phrase, the next few seconds of a scene.
#
# SOURCE: Rao & Ballard (1999), "Predictive coding in the visual cortex: a
#         functional interpretation of some extra-classical receptive-field
#         effects", Nature Neuroscience 2:79-87, doi:10.1038/4580 - top-down
#         predictions and bottom-up prediction errors.
# SOURCE: Kiebel, Daunizeau & Friston (2008), "A hierarchy of time-scales and
#         the brain", PLoS Computational Biology 4:e1000209,
#         doi:10.1371/journal.pcbi.1000209 - the hierarchy is over temporal
#         scales, not over one window.
# SOURCE: Hasson, Chen & Honey (2015), "Hierarchical process memory: memory as
#         an integral component of information processing", Trends in
#         Cognitive Sciences 19:304-313, doi:10.1016/j.tics.2015.04.006 -
#         processing windows of different lengths coexist.
# SOURCE: Hodson, Mehta & Smith (2024), "The empirical status of predictive
#         coding and active inference", Neuroscience & Biobehavioral Reviews
#         157:105473, doi:10.1016/j.neubiorev.2023.105473 - the framework is
#         not a settled measurement; this is why the numbers below are
#         assumptions and the old event model is left in place.
#
# # ASSUMPTION: the three horizons and the velocity cap.  No paper in this
#             project measures a visual/auditory prediction window for this
#             agent.  0.25 s is the phone's frame interval, 2 s is a phrase,
#             10 s is a short scene; that is an ordering, not a measurement.
PREDICTION_HORIZONS_S = (0.25, 2.0, 10.0)
PREDICTION_CONFIDENCE_WINDOW = 16   # engineering: error history length
PREDICTION_CONFIDENCE_FLOOR = 0.25  # do not let a cold start switch learning off
PREDICTION_VELOCITY_MAX = 2.0       # descriptors per second, a stability cap


# ---------------------------------------------------------------------------
# Developmental plasticity - OPEN-29 (2026-11-01)
# ---------------------------------------------------------------------------
# A category that has been met a hundred times should not be dragged around by
# its hundred-and-first instance as easily as a category met once.  This is the
# category-learning version of perceptual narrowing: experience makes a
# discrimination sharper and a prototype more stable, but it must not make the
# category unable to change at all - over-stability is rigidity, not maturity.
#
# SOURCE: Maurer & Werker (2014), "Perceptual narrowing during infancy: a
#         comparison of language and faces", Developmental Psychobiology
#         56:154-178, doi:10.1002/dev.21177 - experience narrows discrimination
#         rather than only adding information.
# SOURCE: Smith & Minda (2002), "Distinguishing prototype-based and
#         exemplar-based processes in dot-pattern category learning", JEP:
#         Learning, Memory, and Cognition 28:800-811,
#         doi:10.1037/0278-7393.28.4.800 - prototypes abstract over instances.
#
# # ASSUMPTION: the half-life and the floor.  Neither paper gives a step-size
#             for this agent's 19-number descriptor.  Twenty meetings is where
#             the drift rate halves; a quarter of the original rate is the
#             floor, so an old category can still be moved by strong evidence.
CATEGORY_PLASTICITY_HALF_LIFE = 20.0
CATEGORY_PLASTICITY_FLOOR = 0.25


# ---------------------------------------------------------------------------
# Attention switching - OPEN-30 (2026-11-01)
# ---------------------------------------------------------------------------
# Moving attention is not free.  A person who switches to a new place or a new
# sound has to rebuild the hold; the old hold does not continue through the
# switch.  This is a transient cost, not a delay and not a second focus.
#
# SOURCE: Monsell (2003), "Task switching", Trends in Cognitive Sciences
#         7:134-140, doi:10.1016/s1364-6613(03)00028-7 - switching has a
#         measurable cost; the task-set account is the general shape.
# SOURCE: Klein (2000), "Inhibition of return", Trends in Cognitive Sciences
#         4:138-147, doi:10.1016/s1364-6613(00)01452-2 - returning to a place
#         that was just attended is slower; spatial attention has a history,
#         not a memoryless peak.
# SOURCE: Posner & Cohen (1984), "Components of visual orienting", in
#         Attention and Performance X - the original cue-back cost.
#
# # ASSUMPTION: the cost and the recovery.  The papers give the existence and
#             direction; none maps a task-switch cost onto a 0..1 focus value.
#             0.35 is a third of the hold, recovering in 1.2 s.
ATTENTION_SWITCH_COST = 0.35
ATTENTION_SWITCH_RECOVERY_S = 1.2


# ---------------------------------------------------------------------------
# Multisensory binding - OPEN-32 (2026-11-01)
# ---------------------------------------------------------------------------
# A sight and a sound that land together are more likely to be one event than
# two, and the brain gives the pair more weight than either alone.  This is a
# salience first step, not a joint episode: the visual and auditory streams
# still segment separately, because merging their event models would change
# OPEN-16 and needs its own evidence.
#
# SOURCE: Spence & Squire (2003), "Multisensory integration: maintaining the
#         perception of synchrony", Current Biology 13:R519-R521,
#         doi:10.1016/s0960-9822(03)00445-7 - the binding window exists and is
#         not one fixed number across senses.
# SOURCE: Stein & Stanford (2008), "Multisensory integration: current issues
#         from the perspective of the single neuron", Nature Reviews
#         Neuroscience 9:255-266, doi:10.1038/nrn2331 - a coincident pair can
#         produce a response larger than either input alone.
#
# # ASSUMPTION: the window and the boost.  The frame interval is 0.25 s and
#             the audio block is 1 s, so a sub-100 ms window is not measurable
#             with this hardware; 0.25 s is the honest width of the frame
#             clock, and 0.10 is a small salience lift.
MULTISENSORY_BINDING_WINDOW_S = 0.25
MULTISENSORY_SALIENCE_BOOST = 0.10
# A prior that a sight and a sound close in time share a cause.  The posterior
# is graded, not a binary "bound / not bound": the closer the overlap, the
# more likely the pair is one event.
#
# SOURCE: Körding et al. (2007), "Causal inference in multisensory
#         perception", PLoS ONE 2:e943, doi:10.1371/journal.pone.0000943 -
#         observers infer a common cause from the statistics of the cues.
# SOURCE: Shams & Beierholm (2010), "Causal inference in perception",
#         Trends in Cognitive Sciences 14:425-432,
#         doi:10.1016/j.tics.2010.07.001 - the prior and the likelihood are
#         separate; the posterior is what drives integration.
# # ASSUMPTION: 0.5 is a neutral prior, not a measured one; the likelihood
#             is only the temporal gap because there is no spatial channel.
MULTISENSORY_COMMON_CAUSE_PRIOR = 0.5


# ---------------------------------------------------------------------------
# A learned world model, trained only on the bot's own stream - OPEN-38
# ---------------------------------------------------------------------------
# The hand-built predictor in `_predict` uses one model + velocity per horizon.
# This is the first learned alternative: a small linear map from the situation
# at t-h (plus its context) to the situation at t, updated online.  It is a
# shadow model first: it predicts and reports its error, but does not change
# behaviour until it beats the hand-built predictor on held-out online errors.
#
# SOURCE: Sutton (1988), "Learning to predict by the methods of temporal
#         differences", Machine Learning 3:9-44, doi:10.1007/bf00115009 -
#         prediction can be learned from the stream itself, without labels.
# SOURCE: Rao & Ballard (1999), doi:10.1038/4580 - prediction error is the
#         teaching signal for a predictive model.
#
# # ASSUMPTION: the learning rate and history length.  No paper gives an
#             online step size for a 19-number descriptor; these are a
#             baseline, not a measurement.
WORLD_MODEL_LEARNING_RATE = 0.05
WORLD_MODEL_HISTORY_S = 12.0
WORLD_MODEL_ERROR_WINDOW = 120


# ---------------------------------------------------------------------------
# What even counts as an observation - the filters before the gate
# ---------------------------------------------------------------------------

# REMOVED 2026-10-31 (author: "杂音也应该是bot所获取的声音的一部分。在真实的
# 环境中它不可能不接收杂音").  SILENCE_FLOOR used to drop anything quieter
# than -40 dBFS before the ear saw it, which made a fixed amplitude cut the
# arbiter of what could be heard.  It no longer exists: only a digitally
# silent buffer is skipped (there is nothing in it to perceive), and whether
# room tone is worth *remembering* is the gate's decision (PIPE-4).  The old
# name is kept here only as a comment so a reader of an old log can find out
# where it went.


# ---------------------------------------------------------------------------
# Event segmentation - OPEN-16 (decided: G = window + content shock)
# ---------------------------------------------------------------------------

# Default length of one event: if nothing has been observed for this long,
# the next observation opens a new event.
#
# # ASSUMPTION: four measured sources converge near 30 s, none of them says
#               "30" - Zacks, Tversky & Iyer (2001) coarse 34.3 s / fine
#               12.8 s; Zacks et al. (2010) coarse 59.4 s / fine 22.9 s;
#               Geerligs et al. (2022) neural states 4.5-27.2 s, keypress
#               boundaries 6.5-93.7 s; Shim et al. (2022) paradigm 22.5-31.5 s;
#               plus Cowan (2001) activation maintenance 2-30 s.
#               The semantic is "default cut on timeout", NOT "an event
#               ends every 30 s" - Gomez et al. (2025) showed duration alone
#               predicts everyday event endings at only 4-5% accuracy.
#               Full three-part record: parameter-values section 8.
# SWAP:       any single measured mean; only segment() reads it.
WINDOW_S = 30.0

# OPEN-21 point B (2026-10-02): an early cut is not a distance from the frame
# an event started on.  It is a prediction error running above its own
# baseline, and both halves of that come straight from Kurby & Zacks (2008):
#
#   "event models ... integrating information over the recent past"        (L162)
#   "When prediction errors transiently increase relative to their
#    current baseline, event models are updated"                          (L163-164)
#
# So what is measured is (a) how far the current input sits from a model that
# keeps following the input, and (b) how far that error now sits above the
# error this very event has been running at.  The old SHOCK_THRESHOLD = 0.6
# was an absolute distance against the first frame frozen at event start,
# which is neither of those - and no person segments events that way.
#
# The shape of that rule is the literature's.  None of the three numbers is,
# and a search on 2026-10-03 found no published value for any of them -
# recorded in parameter-values section 10, with the search left visible.
#
# EVENT_MODEL_TAU_S: how readily the model follows the input.  Short enough
#               that a slow drift is caught up with (and therefore never
#               cuts) and long enough that one noisy frame cannot redefine
#               what is going on.
# SOURCE:       the parameter exists under this exact name.  Zacks (2020),
#               "Event perception and memory", local copy
#               Diary/articles/papers/2020-Zacks-Event-Perception-and-Memory.txt:1103 -
#               "segmentation on different timescales can be achieved by
#               varying the time constant of integration of the prediction
#               error signal: Longer time constants do more smoothing ...
#               and produce less frequent event model updating".  So EST has
#               this dial, and it turns the way the lines below say it does.
# # ASSUMPTION: the 5.0.  Identity sourced, magnitude not.  The one
#               constraint we can honestly impose is that tau sits well
#               under the event window - WINDOW_S = 30 has four sources
#               (parameter-values section 8) - so the model converges
#               inside a single event; 5 s is a sixth of the window, and
#               the one-in-six is ours.
# SWAP:       raise it for a stubborn model, lower it for a skittish one.
EVENT_MODEL_TAU_S = 5.0

# SHOCK_RATIO: how far above its own baseline an error must sit to count as a
#               transient increase rather than this event's usual amount of
#               being wrong.
# # ASSUMPTION: the 2.0.  Searched 2026-10-03 for a published multiple in
#               the event-segmentation modelling literature; those papers
#               write "beyond a threshold" and never say how far beyond.
#               Search trail in parameter-values section 10.
# SWAP:       raise it for coarser events, lower it for finer ones.
SHOCK_RATIO = 2.0

# SHOCK_FLOOR: below this an error is not a signal at all - without it a
#               baseline sitting near zero would make any wobble a shock.
# # ASSUMPTION: the 0.10.  Nothing was found, and this one is the least
#               likely to turn up a source: it is a floor on an error
#               vector, not a perceptual threshold anyone measures.
#               Parameter-values section 10.
# SWAP:       raise it in a noisy room.
SHOCK_FLOOR = 0.10


# ---------------------------------------------------------------------------
# Sleep rhythm - OPEN-12: the two-process model replaces the old placeholder
# ---------------------------------------------------------------------------
#
# SOURCE: Skeldon & Dijk (2025), "The two-process model of sleep regulation:
#         a mathematical perspective", npj Biol Timing Sleep 2:24 - eq. 7/8
#         and Fig. 1b; the model itself is Borbély (1982) / Daan et al. (1984).
#         local copy: Diary/articles/papers/2025-Skeldon-Dijk-...txt
# SWAP:   TAU_*/H_*/CIRCADIAN_* are read only by the three functions at the
#         bottom of this section and by MemoryPipeline.due() - change them
#         there and nothing else in the system knows.
#
# Why these numbers and not a schedule: OPEN-13 forbids a hardcoded routine.
# "Sleep at 23:00, wake at 07:00" has no human mechanism behind it; sleep
# pressure crossing a circadian-modulated threshold does (OPEN-12).
TAU_WAKE_S = 18.2 * 3600     # chi_w: pressure rise during wake   (SOURCE T5/Fig1b)
TAU_SLEEP_S = 4.2 * 3600      # chi_s: pressure decay during sleep (SOURCE Fig1b)
                              # recovery is 4.3x faster than accumulation -
                              # that is why one night restores most of it
S_MAX = 1.0                   # mu: upper asymptote, nondimensionalised (Fig1b)
H_WAKE = 0.67                 # H0+: upper threshold, wake -> sleep (SOURCE Fig1b)
H_SLEEP = 0.17                # H0-: lower threshold, sleep -> wake (SOURCE Fig1b)
CIRCADIAN_AMPLITUDE = 0.12    # a     (SOURCE Fig1b)

# SOURCE: Czeisler et al. (1999), Science 284:2177 - 24 subjects, PCV 0.58%,
#         intrinsic period 24.18 +/- 0.04 h in both young and old.
# The model RUNS at 24.00 h because the light-dark cycle entrains it (Skeldon
# 2025 states T_c is entrained to 24 h); 24.18 h is kept as documentation of
# the free-running tendency, so a future model of drift has the value ready.
CIRCADIAN_PERIOD_S = 24.0 * 3600
CIRCADIAN_FREE_RUN_S = 24.18 * 3600
# SOURCE: Skeldon 2025 quoting young-adult alertness minimum.
# SWAP:   set this to your own chronotype - it is the ONLY thing that moves
#         the whole schedule on the clock.  With 06:00 the bot sleeps
#         01:27-09:24; with 03:00 it sleeps 22:27-06:24 (measured).
CIRCADIAN_MIN_PHASE_S = 6 * 3600


def utc_offset_seconds(epoch_s):
    """
    Seconds this machine's wall clock is ahead of UTC at that instant.

    The chronotype is a statement about *local* time - "the trough is at
    06:00" means six in the morning where the bot lives, not six o'clock
    UTC.  Until 2026-10-29 the phase was computed straight off the epoch,
    which is UTC, so on a UTC+8 machine the trough landed at 14:00 local
    and the bot slept through the afternoon and stayed up all night.  It
    was a one-line mistake with an eight-hour shadow.
    """
    try:
        is_dst = time.localtime(epoch_s).tm_isdst > 0
    except (OverflowError, OSError, ValueError):
        is_dst = False
    west_of_utc = time.altzone if (is_dst and time.daylight) else time.timezone
    return -west_of_utc


def circadian_signal(epoch_s):
    """
    C(t) in [-1, +1]: Skeldon eq. 7/8 use H(t) = H0 + a*C(t) with C(t) = cos(wt).

    +1 at the circadian maximum (MIN_PHASE + 12 h = 18:00 local), -1 at the
    circadian minimum (06:00 local).  C is the circadian drive for
    wakefulness, so both thresholds are highest when the bot is most alert
    and lowest in the biological night.

    The phase is taken on the wall clock, not on the epoch: a chronotype is
    a local-time statement (see `utc_offset_seconds`).
    """
    period = CIRCADIAN_PERIOD_S
    local = epoch_s + utc_offset_seconds(epoch_s)
    phase = (local - CIRCADIAN_MIN_PHASE_S) % period
    return math.cos(2.0 * math.pi * (phase - period / 2.0) / period)


def thresholds(epoch_s):
    """(upper H+, lower H-) at this instant.  H+ > H- always: the gap between
    them is the bistable region in which both sleep and wake can exist
    (Skeldon 2025, Fig. 3) - which is what makes 'startled awake' possible."""
    c = circadian_signal(epoch_s)
    return (H_WAKE + CIRCADIAN_AMPLITUDE * c,
            H_SLEEP + CIRCADIAN_AMPLITUDE * c)


def advance_pressure(pressure, dt, asleep):
    """
    One exact step of Process S (not Euler - the exponential is closed form).

        asleep: dP/dt = -P/tau_s      ->  P * exp(-dt/tau_s)
        awake : dP/dt = (mu - P)/tau_w -> mu + (P - mu) * exp(-dt/tau_w)

    dt <= 0 (clock moved backwards) leaves the pressure alone.
    """
    if dt <= 0:
        return pressure
    if asleep:
        value = pressure * math.exp(-dt / TAU_SLEEP_S)
    else:
        value = S_MAX - (S_MAX - pressure) * math.exp(-dt / TAU_WAKE_S)
    return max(0.0, min(1.0, value))


# ---------------------------------------------------------------------------
# Sleep period behaviour - OPEN-18 (author's answers 2026-09-30)
# ---------------------------------------------------------------------------
# OPEN-18a: how often sleep runs a consolidation pass.  The author chose
# "every 90 minutes", i.e. one pass per sleep cycle rather than one per night.
# This is a *sorting schedule*, not a claim about NREM/REM architecture: the
# bot has no sleep-stage measurement, so a fixed two-stage cycle would be
# invented physiology.  It says how often the existing replay runs, nothing
# more.  The name is kept because the policy and reports read it.
# 2026-12-28 literature-review note: sleep() is a single simplified pass
# (replay / forgetting / selective transfer).  Human SWS and REM have
# complementary roles (Diekelmann & Born 2010; Rasch & Born 2013); this
# model does not split them.  PIPE-4 keeps low-level reflex/CPG availability
# during sleep, with REM atonia and brainstem/cortical arousal gating a
# full behavioural response (wiki/Architecture.md).
# # ASSUMPTION: 90 min is the human NREM/REM cycle length; §二 of
#               parameter-values-with-sources.md lists no such constant
#               because OPEN-12 only ever specified *when* sleep starts and
#               ends, not how often it sorts during it.
# SWAP:       raise it for fewer, bigger passes; 0 disables mid-sleep passes
#             and leaves only the two boundaries (onset and waking).
SLEEP_CYCLE_S = 90 * 60

# OPEN-18b: while asleep the senses keep running (PIPE-4) but routine
# observations are NOT memorised - "常规事情感知不到".  A severe one startles
# the bot awake instead - "受到剧烈情况惊醒".
# # ASSUMPTION: no literature gives a startle threshold; 0.8 sits above the
#               0.6 that sleep spends replays on, so "worth a replay" and
#               "loud enough to wake me" are different questions.
# Reviewed by the author 2026-10-01 and deliberately left as an assumption:
#   "继续挂着" - no citation exists yet, and inventing one would be worse
#   than keeping the marker visible.
# SWAP:       any salience quantile; record() reads it once per observation.
STARTLE_SALIENCE = 0.8

# SOURCE: the author's answer 2026-09-30 ("10分钟就好").  No paper measures how
#         long a startled organism stays alert, but OPEN-13 still wants the
#         provenance - here it is a decision rather than a citation.
# Why it has to exist at all: without it the two-process model would put the
#   bot straight back to sleep.  A startled bot has pressure still above H-,
#   and while that holds, H+ says "sleep".  Skeldon 2025 calls the mechanism
#   that keeps you awake in exactly that situation "wake effort" - the upper
#   threshold is moved so that wake can be maintained.  This window is our
#   stand-in for that shift, and the gap between the thresholds (always 0.5)
#   is what makes the region between them bistable in the first place.
# SWAP: set it to 0 and the bot falls back asleep as soon as the model says
#       so; raise it for a longer alert watch (a fire keeps it up all night).
AROUSAL_S = 10 * 60

# How many sleep reports the ledger keeps.
MAX_SLEEP_REPORTS = 20


# ---------------------------------------------------------------------------
# The body - OPEN-23 (author's instruction 2026-10-30: "我们会累...干活久了不能
# 保持一开始的记忆水平" / "无聊也是需要的").  Implemented in core/body.py.
# ---------------------------------------------------------------------------
# Every constant below is anchored to a published *direction*; none of the
# rates is published for this kind of agent, so every one is marked for what
# it is.  The article is Diary/articles/2026-10-30-fatigue-and-attention.md.

# SOURCE: Haubert et al. 2018 (Front Psychol 9:237) - sensitivity falls about
#         19% over 30 min of watch (d' 3.88 -> 3.13 across three 10-min
#         blocks); the decrement is measurable within 12 min.
# # ASSUMPTION: the rate.  It is per *second of work*, not per observation -
#         a video feed at 5 fps and a phone at 0.1 fps must tire the bot at
#         the same wall-clock rate (found 2026-10-30: the per-observation
#         version made it 45x faster on video).  Calibrated so 30 min of
#         continuous watching reaches about 0.57, i.e. roughly half of full.
# SWAP:   raise for a quick temper, lower for a marathon runner.
FATIGUE_PER_SECOND = 0.001

# # ASSUMPTION: a gap longer than this is rest, not work.  Without a cap a
#         bot left alone for an hour would be charged fatigue for the whole
#         hour the next time it saw anything.
FATIGUE_GAP_CAP_S = 10.0

# SOURCE: Lim & Kwok 2016 (Human Factors 58:472-481) - breaks of 1, 5 and 10
#         min after an hour of work, recovery scaling with break length; 10 min
#         was the longest break tested and the largest recovery observed.
#         Helton & Russell 2015 (Cognition 134:165-173) for the direction:
#         rest restores sensitivity rather than merely halting the decline.
# # ASSUMPTION: reading a break *length* as a decay constant.  The studies
#         measure recovery after a break, not the half-life of fatigue, and no
#         published tau exists for either.
TAU_FATIGUE_REST_S = 10 * 60

# # ASSUMPTION: how much the bar rises at full fatigue.  Boksem & Tops 2008
#         say the cost/benefit ratio drives abandonment, not by how much.
# FITTED 2026-10-30 by fit_params.py on 4343 real decisions: 0.052 is the
#         value that makes acceptance fall 19.4% over thirty minutes of
#         continuous watching - the decrement Haubert et al. 2018 measured
#         (d' 3.88 to 3.13).  90% bootstrap: 0.043..0.053.
# ⚠️ The input was a synthetic video fed through the real pipeline (region
#         proposal, habituation, curiosity), not a phone in a room.  Re-run
#         fit_params.py on a day of phone decisions before trusting 0.052.
# 2026-12-19 calibrate.py scan of the saved 4,480-decision log: 55.7% passed,
#         salience clustered at 0.25, fatigue only reached 0.013, and the
#         closest achievable drop was 35.5% vs the 19.3% target (not
#         identifiable) - 0.052 was kept until the real-server scan below.
# 2026-12-20: read-only copy of the running Server host's real decision logs
#         (accounts kept untouched): latest `decisions.jsonl` (27,638 decisions,
#         251 obs/min, work 4.5, salience median 0.557) fits 0.2003 with 90%
#         bootstrap 0.2000..0.2065 and reaches the 19.3% vigilance target.
#         Adopted 0.2003.  The older rotated log (71,820 decisions, work 2.5)
#         gave 0.0537; input workload changes the identified slope, so this is
#         the fit for the latest real feed rather than a universal constant.
FATIGUE_GATE = 0.2003

# SOURCE: Eastwood et al. 2012 (Perspect Psychol Sci 7:482-495) for the state,
#         Bench & Lench 2013 (Behav Sci 3:459-472) for its output being the
#         search for a new goal.
# # ASSUMPTION: the onset.  No published time constant exists; Wilson et al.
#         2014 (Science 345:75-77) induced aversive boredom with 6-15 min of
#         undemanding solitude, and 10 min sits inside that window.
BOREDOM_RISE_S = 10 * 60

# # ASSUMPTION: how much an unengaged mind lowers the bar.  Direction only.
BOREDOM_GATE = 0.10

# SOURCE: Oudeyer, Gottlieb & Lopes 2016 (Prog Brain Res 229:257-284) - the
#         intrinsic reward is "proportional to the decrease of prediction
#         errors"; Gottlieb & Oudeyer 2018 (Nat Rev Neurosci 19:758-770) -
#         the inverted-U is emergent from that, not computed.
# # ASSUMPTION: the gain and the history length.  Neither is published; the
#         point of the mechanism is the shape, which the tests pin.
CURIOSITY_GAIN = 0.20
CURIOSITY_HISTORY = 8
# # ASSUMPTION: one action is one sample, so its learning progress feeds
#         curiosity at a twentieth of the sensory stream's gain.  The source
#         (Oudeyer et al. 2016) gives the rule, not this weight.
ACTION_CURIOSITY_GAIN = 0.01
# Curiosity as a slow state, not only a per-event bonus (OPEN-33).  The
# immediate bonus still raises salience; this layer keeps the drive alive for
# a few minutes after a run of learning progress, so exploration has
# continuity instead of resetting every event.
#
# SOURCE: Gottlieb, Oudeyer, Lopes & Baranes (2013), "Information-seeking,
#         curiosity, and attention: computational and neural mechanisms",
#         Trends in Cognitive Sciences 17:585-593,
#         doi:10.1016/j.tics.2013.09.001 - curiosity is a sustained
#         information-seeking drive, not a single reward.
# SOURCE: Kidd & Hayden (2015), "The psychology and neuroscience of
#         curiosity", Neuron 88:449-460, doi:10.1016/j.neuron.2015.09.010 -
#         curiosity has state-like dynamics and is not reducible to novelty.
# # ASSUMPTION: the decay and the small gate bias.  No paper gives a time
#             constant for this agent; three minutes and 0.05 are ours.
CURIOSITY_DECAY_TAU_S = 180.0
CURIOSITY_GATE = 0.05

# SOURCE: Tyng et al. 2017 (Front Psychol 8:1454) - arousal modulates
#         consolidation; Walker 2009 (Ann NY Acad Sci 1156:168-197) - the
#         prioritisation happens during sleep.  Tyng does not discuss sleep.
# ⚠️ CONTESTED: Lipinska et al. 2019 (Front Psychol 10:1014) meta-analysed 31
#         studies and found NO overall effect for preferential sleep-dependent
#         consolidation of emotional over neutral material - it appeared only
#         under particular conditions (free recall, initial learning
#         controlled).  The mechanism is kept because the direction is
#         supported by Walker and McGaugh, the size is kept deliberately
#         small, and this note is part of the record rather than a footnote.
# # ASSUMPTION: decay, reference error and replay drop.  No effect size is
#         published in any of the reviews, and the one meta-analysis that
#         quantified it found nothing overall.
TAU_AROUSAL_S = 10 * 60
AROUSAL_ERROR_REF = 0.15
AROUSAL_REPLAY_DROP = 0.10
# SOURCE: Gu, Shao, Li & Fan 2026 (Sci Rep, PMC12859068) - across 1,802 music
#         excerpts, rhythmic regularity and spectral flux were the strong
#         predictors of *arousal* (CCC 0.73).
# # ASSUMPTION: the two gains.  The paper gives which features drive arousal,
#         not how many arousal units one unit of flux is worth.  Equal
#         weights, each term bounded 0..1, sum clamped to 1.
AROUSAL_FLUX_GAIN = 1.0
AROUSAL_ONSET_GAIN = 1.0
# MEASURED 2026-10-30 on four minutes of film dialogue (234 one-second acts):
# harmonicity autocorrelation 0.41 at 1 s, 0.27 at 2 s, 0.20 at 3 s, 0.08 at
# 5 s - so a passage's tonal character decorrelates in roughly four seconds.
# That is the slow window, and it is a measurement rather than a round number.
# Flux decorrelates much more slowly (0.25 at 6 s) and onsets hardly at all
# (0.05 at 1 s): rhythm is fast, harmony is slow, which is exactly the split
# Gu et al. 2026 report between arousal and valence.
TAU_VALENCE_S = 4.0
# The slow layer (OPEN-31).  TAU_VALENCE_S is the integration of one sound or
# one act; mood is what survives across events.  Kuppens, Oravecz & Tuerlinckx
# (2010), "Feelings change: accounting for individual differences in the
# temporal dynamics of affect", J Personality and Social Psychology
# 99:1042-1060, doi:10.1037/a0020962, and Kuppens, Allen & Sheeber (2010),
# "Emotional inertia and psychological maladjustment", Psychological Science
# 21:984-991, doi:10.1177/0956797610372634, support a persisting affective
# state with individual differences in its inertia.
# # ASSUMPTION: 30 min and the small gate bias.  Neither paper gives a
#             half-life for this agent; the sign of the bias is a guess too.
MOOD_TAU_S = 30 * 60
MOOD_GATE = 0.05
# Arousal has a slow layer too (OPEN-34).  The fast axis is TAU_AROUSAL_S=10
# min; mood arousal is the part that survives longer and keeps an emotional
# reading from snapping back the moment the sound stops.
# SOURCE: Kuppens, Oravecz & Tuerlinckx (2010), doi:10.1037/a0020962 - affect
#         has both fast variation and a slower, person-specific baseline.
# # ASSUMPTION: 30 min and a 0.3 weight in the emotion read-out.
MOOD_AROUSAL_TAU_S = 30 * 60
MOOD_AROUSAL_WEIGHT = 0.30
# MEASURED 2026-10-30 on the same four minutes: a key estimate integrated
# over four seconds switched 86 times (mean run 2.3 s), which is a key per
# scene change at best and noise at worst.  At twenty seconds the same clip
# switched 24 times with a mean run of 7.7 s and one run of 80 s.  A key is
# found over a phrase, not over a syllable, so tonality gets the longer
# window; the film really does change key between cues, so some switching is
# signal rather than error.
# # ASSUMPTION: twenty seconds.  The number comes from this clip's stability,
#               not from a paper - the literature on key finding gives the
#               profiles, not a time constant.
TONALITY_TAU_S = 20.0

# SOURCE: Rankin et al. 2009 (Neurobiol Learn Mem 92:135-138) - a response
#         decrement from repeated stimulation, with spontaneous recovery, and
#         explicitly not sensory adaptation.
# # ASSUMPTION: strength and saturation point.  Rankin gives ten
#         characteristics and no numbers.
HABITUATION_STRENGTH = 0.6
HABITUATION_SATURATION = 6.0

# SOURCE: Thompson 2009 (Neurobiol Learn Mem 92:133-134) for one concrete
#         recovery time - the habituated acoustic startle in the intact rat
#         "may recover in 10 minutes".
# # ASSUMPTION: a rat startle is not a human sight.  It is the only recovery
#         time either paper puts a number on, so it is borrowed with the
#         species and modality caveat attached.
TAU_HABITUATION_RECOVERY_S = 10 * 60

# SOURCE: the direction is the synaptic homeostasis account (Tononi & Cirelli):
#         sleep need tracks waking plasticity, not only wall time.
# This is an *additive* experience term on top of the two-process model's
# time-based Process S, not a second rise constant for the same curve.  If it
# were subtracted from or allowed to replace the time term, the same hour
# would be charged twice; the tests pin the additive, rate-independent form.
# # ASSUMPTION: the amount, and the size of an "event".  One event is one
#         segmented episode (WINDOW_S = 30 s in continuous input, so at most
#         ~120 an hour, ~1900 in a 16 h day).  At 0.0001 each, a full day of
#         unbroken, always-new experience advances the night by about three
#         hours (measured 2026-10-31: 12.9 h from H- instead of 16 h), and the
#         contribution is now independent of frame rate - 1, 5 and 30 fps of
#         the same wall-clock hour all leave pressure at 0.2435.  It used to
#         be 0.0008 charged per *observation* instead of per event, which let
#         a 1 fps feed add 2.9 an hour: the bot fell asleep after 5.5 minutes
#         of film.
PRESSURE_PER_EVENT = 0.0001

# SOURCE: Schultz, Dayan & Montague 1997 (Science 275:1593-1599) - learning is
#         driven by changes in expectation; a fully predicted outcome updates
#         nothing (delta = 0).
# # ASSUMPTION: what counts as "fully predicted" for a 19-number descriptor.
RPE_FLOOR = 0.02

# ---------------------------------------------------------------------------
# The voice - CAP-9 (2026-10-30).  Implemented in core/voice.py.
# ---------------------------------------------------------------------------
# There is no literature for a robot's prosody: what a tired machine should
# sound like is not a measured quantity.  Every number below is therefore an
# ASSUMPTION, marked once here rather than pretended into a citation.
#
# The shape is not invented, though - it comes from what speech production
# does: DIVA names feedforward, auditory and somatosensory feedback control
# (Rowe & Guenther 2026), and active inference frames the whole loop as
# minimising sensory prediction error (Bradshaw, Press & Davis 2026).  This
# bot implements the articulatory end only.

# # ASSUMPTION: how long before the same call may repeat.  A creature that
#         says the same thing every second is a smoke alarm, not a voice.
VOICE_REPEAT_S = 5 * 60
VOICE_GAP_S = 5

# # ASSUMPTION (engineering): a name is about something in front of it.  Ten
#         seconds is the window in which the last induction still counts as
#         "here"; without it the bot kept naming the last scene it had seen
#         every five minutes, with nothing there (found 2026-11-02: 23 names
#         queued for a room it had stopped looking at).
VOICE_NAME_MAX_AGE_S = 10.0

# When a heard sequence does not match a known word form well enough, it is a
# new word.  SOURCE: Markman & Wachtel 1988 (Cogn Psychol 20:121-157) and
# Halberda 2003 (Cognition 87:B23-B34) for the disambiguation bias; Frank,
# Goodman & Tenenbaum 2009 (Psychol Sci 20:578-585) for treating reference as
# inference rather than a hard rule; Lewis et al. 2020 (Cognition 198:104191)
# for its strength changing with linguistic experience.
# # ASSUMPTION: the score below which a sequence counts as new, and the flat
#         pull toward an unnamed referent.  Lewis et al. show the bias is not
#         constant across development; these two numbers are placeholders to
#         be fitted on the bot's own decisions, not measurements.
WORD_NOVELTY = 0.6
WORD_NAMING_PRIOR = 0.5
# Lewis et al. (2020) show mutual-exclusivity strength varies with linguistic
# experience rather than being one fixed switch.  The prior pulled toward an
# unnamed referent grows from WORD_NAMING_PRIOR as more scenes have forms,
# up to WORD_NAMING_PRIOR_MAX after WORD_NAMING_EXPERIENCE_WORDS additional
# named scenes.  # ASSUMPTION: gain/cap/window are placeholders to be fitted
# on the bot's own decisions, not measurements from the paper.
WORD_NAMING_PRIOR_EXPERIENCE_GAIN = 0.08
WORD_NAMING_PRIOR_MAX = 0.58
WORD_NAMING_EXPERIENCE_WORDS = 4.0
# M4 composition (2026-12-19): how much a learned two-word order can swing
# which candidate pair a degraded hearing resolves to.  Usage-based order,
# not a grammatical rule (Tomasello 2003, already cited in the IO plan).
# # ASSUMPTION: 0.15 is a small tie-breaking weight; it cannot overturn a
# clear acoustic match, only choose among near-tied candidate pairs.
PAIR_ORDER_WEIGHT = 0.15
# M4 construction generalisation (2026-12-19): when no pair has been heard
# in either direction yet, a scene's own tendency to appear first or second
# borrows part of the order decision.  Tomasello 2003 describes item-based
# constructions generalising by position; no paper gives a weight.
# # ASSUMPTION: half of a scene's position bias is used, scaled by 0.5 into
# the 0..1 order score.
ORDER_PRIOR_GAIN = 0.25
# Fast mapping vs slow retention (2026-12-20): one hearing of a new form
# while a referent is present gives a tentative one-trial mapping that can
# guide comprehension for a short while; only a second hearing binds it as
# the settled form (Bion, Borovsky & Fernald 2013, Cognition 126:39-53).
# # ASSUMPTION: five minutes for the tentative window; the paper contrasts
#         one-trial disambiguation with slow retention, not a stopwatch.
FAST_MAP_WINDOW_S = 300.0
# M4 construction slots (2026-12-20): a scene heard in the same slot with a
# second distinct filler is a productive frame, not just a fixed pair.  When
# such a frame exists, its open slot can place a new filler before/after the
# anchor; raw first/second token counts alone let one lexicalised phrase
# drown out a productive slot (Tomasello 2003, usage-based constructions;
# Goldberg 2006, constructions at work).
# # ASSUMPTION: two distinct fillers is the minimum to call a slot open, and
#         0.3 is the pull of one productive frame on the 0..1 order score.
CONSTRUCTION_MIN_FILLERS = 2
CONSTRUCTION_SLOT_GAIN = 0.3

# # ASSUMPTION: when it becomes worth saying anything at all.
VOICE_FATIGUE_AT = 0.45
VOICE_BOREDOM_AT = 0.8

# A name is no longer one vowel: it is a short canonical phrase, two
# syllables built from the units that keep arriving with the scene.
# SOURCE: MacNeilage & Davis 2000 (Science 288:527-531) - the internal
#         structure of early word forms is the mandibular oscillation frame,
#         so a reduplicated syllable (the same unit twice) is the first
#         canonical shape, not a degenerate one.
# SOURCE: Oller & Eilers 1988 (Child Dev 59:441-449) - canonical babbling
#         depends on hearing, which is why the self-hearing loop is part of
#         this and not decoration.
# # ASSUMPTION: 250 ms per syllable, 90 ms between them, at most two
#         syllables.  The sources describe the shape; the durations are ours.
VOICE_SYLLABLE_MS = 250
VOICE_SYLLABLE_GAP_MS = 90
# SOURCE: Smith, Brown-Sweeney & Stoel-Gammon 1989 (First Language 9:175-189)
#         and Mitchell & Kent 1990 (J Child Lang 17:247-265) - canonical
#         babble runs from one to about four syllables, and variegated
#         (different-syllable) utterances grow alongside reduplicated ones.
# # ASSUMPTION: three is the ceiling here; the sources describe a range, not
#         this cut.
VOICE_SYLLABLES_MAX = 3

# A canonical syllable is CV, not V: the consonant is what makes it one.
# SOURCE: Oller & Eilers 1988 (Child Dev 59:441-449) for canonical babbling
#         as consonant-vowel syllables.
# SOURCE: Stevens & Blumstein 1978 (JASA 64:1358-1368) - a stop release has
#         invariant burst cues for place; Dorman, Studdert-Kennedy & Raphael
#         1977 (Percept Psychophys 22:109-122) - burst and formant transition
#         are functionally equivalent place cues.
# # ASSUMPTION: 30 ms closure, 10 ms burst at 35% of the vowel's amplitude.
#         The papers describe the gesture; the numbers are ours.
VOICE_STOP_CLOSURE_MS = 30
VOICE_STOP_BURST_MS = 10
VOICE_STOP_BURST_GAIN = 0.35
# # ASSUMPTION: a longer pause after a phrase, so two names that were queued
#         at different times do not run into one four-syllable string.
VOICE_PHRASE_GAP_MS = 250
# Coarticulation: a syllable's vowel body starts from the previous syllable's
# formants and glides to its own target instead of jumping between two static
# resonances.  Dorman, Studdert-Kennedy & Raphael 1977 (Percept Psychophys
# 22:109-122) showed formant transitions carry the same place information as
# the release burst; the 40 ms duration is our assumption.
VOICE_TRANSITION_MS = 40

# SOURCE: de Boer 2000 (J Phon 28:441-465) - vowel inventories self-organise
#         from imitation and enough contrast between the sounds.
# # ASSUMPTION: how much higher the top unit's lift must be before the phrase
#         is reduplicated rather than variegated.  1.5 is ours.
VOICE_REDUPLICATION_RATIO = 1.5

# # ASSUMPTION: a command that the device did not collect in time is dropped.
#         A cry from a minute ago is no longer about anything.
VOICE_TTL_S = 60.0

# M5 social feedback: a contingent response from the caregiver (the same word
# coming back while the learner is still attending the referent) is a
# nonverbal social signal.  It lifts valence and counts as one more use of the
# word form, so a form settles sooner when it is understood.
# SOURCE: Kuhl (2004), *Early language acquisition*, Nature Reviews
#         Neuroscience 5:831-843 - social gating; Goldstein & Schwade (2008),
#         Psychol Sci 19:1123-1129 - contingent social feedback changes
#         infant vocal content (already cited for the voice loop).
# # ASSUMPTION: a 10 s contingency window, a +0.08 valence step, and one extra
# phrase use per confirmed hearing.  None is a measured effect size for this
# agent; they are placeholders until its own decisions can be fitted.
# The window must cover the teacher's 3 s turn period, the learner's own
# utterance finishing (the caregiver waits for the learner's turn to end),
# loop alignment and audio-ingest latency.  With 3.0 s the repeat on the next
# teacher turn often arrived after the pending phrase had expired (observed
# 2026-12-26: only 22 confirmations from 350 answered ask turns in 27 min).
SOCIAL_CONTINGENCY_WINDOW_S = 10.0
SOCIAL_VALENCE_GAIN = 0.08
# M5 pair repeated through a noisy microphone (2026-12-20): a two-word phrase
# of at least this many syllables still counts as a contingent repeat when
# the ear drops, adds or substitutes one syllable; shorter phrases require
# an exact match so a two-syllable pair cannot match a different form.
# # ASSUMPTION: one edit and a three-syllable floor are placeholders until
# real microphone repetitions can be measured.
PAIR_REPEAT_MIN_UNITS = 3
PAIR_REPEAT_MAX_EDITS = 1
# Learned sound categories can accumulate slightly drifted duplicate
# prototypes for the same vowel (measured on saved rooms 2026-12-28:
# duplicate prototypes ~0.99 similar, distinct vowels much lower).  Treat
# two unit ids as the same learned form when their profile similarity is
# at least this threshold, so multi-word confirmation does not fail just
# because hearing and speaking used two drifted prototypes.
# # ASSUMPTION (engineering): 0.95 boundary until a larger room sample fits it.
WORD_UNIT_EQUIV_SIMILARITY = 0.95
# A teacher's point is a gesture, not a permanent flag (OPEN-63): if it is
# not refreshed by another point action it fades after six seconds, roughly
# two teacher turns at the 3 s turn rate.
# # ASSUMPTION: no paper measures how long a caregiver holds a point before
# the learner has followed it; 6 s is a placeholder.
TEACHER_POINT_HOLD_S = 6.0
# After a model teacher failure (network/parse/guard) the next turn should
# not hammer the endpoint again immediately; fall back to the scripted
# caregiver for this long before retrying the network (OPEN-69).
# # ASSUMPTION (engineering): 30 s backoff, not a measured teacher trait.
TEACHER_FAILURE_BACKOFF_S = 30.0
# Local model guard misses normally fall back to the scripted caregiver
# without a full network backoff, so one mistaken reply does not cost 30 s.
# A room that keeps triggering the same guard (e.g. a model repeatedly naming
# an OFF screen) wastes slow model calls; after this many consecutive guard
# misses, apply the same 30 s backoff before trying the model again.
# # ASSUMPTION (engineering): 3 consecutive guard misses.
TEACHER_GUARD_STREAK_LIMIT = 3
# Scripts that do not put spaces between words cannot be split by whitespace
# in the teacher guard.  A short token is allowed unchanged; a long run in
# such a script is refused (fallback to the scripted caregiver) instead of
# slipping a whole sentence into one "word" turn.
# # ASSUMPTION (engineering): four code points covers ordinary short words.
TEACHER_MAX_NO_SPACE_CHARS = 4
# The teacher has a turn every ~3 s (TeacherLoop period), while a learner
# utterance should stay audible as "just vocalised" long enough for the next
# turn to answer contingently.  # ASSUMPTION: 3.5 s = one turn period plus a
# small window; not a measured duration.
TEACHER_VOCAL_RECENT_S = 3.5
# A learner who looked away from a screen is no longer looking at it just
# because it was within the old two-second gaze window; keep only a short
# glance-recent allowance so asks and responses are judged on current gaze.
# # ASSUMPTION: 0.6 simulated seconds (~one audio step) for a glance.
TEACHER_LOOK_RECENT_S = 0.6
# Ostensive/pointing cue as an innate social-orienting prior: a warm-tone
# elongated arm region in the frame (Csibra & Gergely 2009; Kuhl 2004/2007).
# Only a transient pre-attentive scalar from pixels, never a word/label in
# memory.  # ASSUMPTION (engineering): BGR colour tolerance and pixel floor
# chosen for the virtual caregiver's rendered arm.
SOCIAL_POINT_CUE_BGR = (198, 158, 126)
SOCIAL_POINT_CUE_TOLERANCE = 12
SOCIAL_POINT_CUE_PIXELS = 60
# When the caregiver is pointing/asking, a single naming response may repeat
# sooner than the ordinary 5-minute habituation gap, because being addressed
# is a social turn (Kuhl/Goldstein/Csibra).
# # ASSUMPTION (engineering): 5 simulated seconds between prompted names.
VOICE_PROMPTED_REPEAT_S = 5.0
# Dialogue turn-taking (2026-12-23): after the teacher has presented a
# scene this many times, and every N teacher turns, point at it in silence
# and wait for the learner's word; repeat when it vocalises (answer), or
# name it after the timeout as a correction.  These are engineering
# assumptions for the first communication task, not measured child data.
# # ASSUMPTION (engineering): 3 exposures, every 5 turns, 25 simulated
# seconds to answer, 12 simulated seconds cooldown between questions.
# 2026-12-26: with 15 s timeout / 20 s cooldown and observed learner voice
# cadence, ~52% of asks timed out (1014 timeouts vs 745 responses over
# 37 min at 21:27-22:04); a longer wait captures more spontaneous naming
# while a shorter cooldown keeps the ask cycle length about the same.
DIALOGUE_ASK_EVERY_TURNS = 5
DIALOGUE_ASK_MIN_EXPOSURES = 3
DIALOGUE_ASK_TIMEOUT_S = 25.0
DIALOGUE_ASK_COOLDOWN_S = 12.0

# Evaluation history is an operator trend file, not a memory (DATA-5).  A
# ten-minute snapshot is ~2 kB, so 2,000 rows is roughly two weeks; the file
# is trimmed back to this many rows once it exceeds twice that, keeping the
# history file bounded without rewriting it on every save.
# # ASSUMPTION (engineering): 2,000 rows is a retention budget, not a
#         measured interval.
EVALUATION_HISTORY_LIMIT = 2000
