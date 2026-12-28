# Memory

## 1. What "memory" means here

Four clauses define the term, and they are the ones everything else answers to.

| Clause | Says |
| --- | --- |
| `DATA-4` | **Memory holds consciousness, not parameters.** — *"memory stores only 'consciousness', so there will be nothing like a parameter."* |
| `DATA-5` | **Field test:** *"absolutely clean, unless that parameter also exists inherently in the human brain."* A field may appear in memory only if the brain has a native counterpart for it. Everything else is dropped. |
| `DATA-6` | **Numbers come from psychology.** Gate thresholds, decay rates, replay quotas may not be invented; they cite a study (`OPEN-13`, `core/parameters.py`). |
| `DATA-7` | **The format of consciousness is produced by the agent itself, at runtime.** — *"we must ensure that the format of all memories (i.e. the format of consciousness) is generated autonomously by the bot as it runs."* |

`DATA-7` is the newest and the sharpest. It strikes externally supplied label
sets (COCO's 80 classes), speech-recognition vocabulary tables, and the token
list in `core/pure_learning.py`. Its follow-up answer made it stronger still:
*"everything is consciousness, so memory must not contain natural language"* —
so no externally supplied natural-language strings or amodal word labels in
memory, which also rules out text ASR output.

**2026-12-28 clarification (literature review):** the ban is on *external
amodal* formats (text strings, fixed label/vocabulary tables, pretrained
semantic detectors), not on the agent growing its own multimodal, embodied
concepts/word forms. Human semantics is distributed across modality-specific
spokes and a transmodal hub (Patterson et al. 2007; Lambon Ralph et al. 2017;
Binder & Desai 2011), categories can emerge from perceptual/motor features
(Tyler et al. 1995), and human memory is a constructive reconstruction rather
than a literal recording (Schacter & Addis 2007; Schacter 2012). Also, the
`DATA-4`/`DATA-5` audit governs the conscious memory record, not architecture
parameters (`core/parameters.py`, body state, motor/synaptic maps), which are
not memory fields.

## 2. The three layers

```
   FOCUS      6 slots          what is in mind right now
      │
      ▼
   RECENT     soft, 65         crowding makes everything inside age faster
      │                         — nothing is ever evicted for being full
      ▼
   EPISODES   20,000 budget    what sleep decided to keep
```

- **focus** — `CONSCIOUS_CAPACITY = 6`. A hard, small number, because a
  person's present-moment consciousness is small.  Cowan (2001, *Behav. Brain
  Sci.* 24:87–114, doi:10.1017/S0140525X01003922) estimates about **4 chunks
  (3–5)**; the author's 2026-09-29 choice of 6 is deliberately slightly above
  that human estimate and is an **engineering/design approximation**, not a
  claim of a precise psychophysical capacity.  It can be swapped to 4 if a
  stricter fit is wanted later.
- **recent** — `RECENT_CAPACITY = 65`, but **soft**: filling it does not throw
  anything out, it makes everything in it decay faster. This is the design
  choice that stopped the system from being a bottleneck amplifier.
- **episodes** — `LONG_TERM_BUDGET = 20,000`, written only by sleep. The number
  is a disk budget, not a psychological one: a person has no shelf limit, so it
  is set high enough that the forgetting curve, not the cap, decides what
  survives.

`availability` (`acc` in `memory_report`) is **recomputed** from the
last-rehearsal clock every time you ask. No strength field is stored *in these
three layers*, because a stored parameter is not part of a memory
(`DATA-4`/`DATA-5`).

> The `SEEING` block in `memory_report` still prints a `strength`: the sensory
> ledgers keep theirs until `IO-6` is applied to them. The `human_like` store,
> which also held `strength` and `importance` outside the senses, had its whole
> memory subsystem removed instead (`OPEN-19`) — and the module itself was
> deleted on 2026-10-31, with what was left of its state living in `core/body.py`.

## 3. The salience gate

**When** something is remembered is `PIPE-2`'s decision — and it *"might be a
non-AI part"*, because a person cannot choose what to remember either.

- Default threshold `min_salience = 0.25`.
- Audio salience is `volume × 3.0`, capped at 1 — room tone is not a memory
  (`SILENCE_FLOOR = 0.01`).
- Visual salience comes from the perception layer.
- A frame that shows nothing new never enters memory.

**The gate lives on the host** (`CAP-7`). A remote device ships raw bytes and
may never decide for itself what is worth keeping; `core/host_ingest.py` runs
the identical gate for remote senses.

## 4. Event segmentation (`OPEN-16`, decided: **G**)

An experience is cut into episodes; the question is where to cut.

**G = the 30-second window gives the default cut, and a content shock may cut
early.**

Why not the alternatives:

| Rejected | Because |
| --- | --- |
| **E** — the content fingerprint *is* the event key | every change opened a new entry → the bottleneck's amplifier |
| **F** — pure window | Gomez et al. (2025): duration alone predicts everyday event endings at **4–5%** accuracy; Güler et al. (2026): working memory is reset *by* boundaries, not generated on a timer |
| content change alone | Shim et al. (2022): boundaries appear even for fully predictable changes |

Relevant constants: `WINDOW_S = 30.0`.

### How the shock half works

People do not compare the current moment to the moment an event started. They
hold a **running event model** — *maintained in a stable state to guide
prediction, **integrating information over the recent past*** (Kurby & Zacks
2008) — and a boundary falls when *prediction errors **transiently increase
relative to their current baseline*** (same source).

Three consequences follow:

| | Behaviour | Why |
| --- | --- | --- |
| **slow drift** | not cut | the model integrates the recent past, so it follows the input |
| **frame-to-frame noise** | not cut | the model is *robust to moment-to-moment fluctuations in the perceptual input* |
| **abrupt jump** | cut | the model cannot keep up; error spikes above its own baseline |

At the cut the model is *reset based on the current sensory and perceptual
information available*, which is why a new episode starts from the frame that
caused the cut.

Shim & Davachi (2022) add that surprise is not required: boundaries appear for
changes that are *entirely predictable*, at *moments at which we stop keeping
track of information about the recent past*.

Between them these explain what both rejected alternatives get wrong. A clock
fails because nothing about the error is spiking (Gomez et al. 2025: duration
alone predicts everyday event endings at **4–5%**). A raw difference fails
because it is accumulated rather than transient — it fires on slow drift and on
noise, neither of which a person cuts at.

> **How this is read in code.** The early cut now is exactly that: an error
> measured against a model that keeps integrating the input, compared against
> the error this event has been running at, with a floor below which an error
> is not a signal at all. The window, and the *at most one early cut per
> window* guard, are unchanged — that guard is what stops a burst of real
> changes from opening an entry per frame.

## 5. Forgetting

Two-stage (`OPEN-11`): *"like a normal human's memory, which is gradually
forgotten."*

- `forget_pass()` decays availability on a curve rather than deleting on age.
- `FORGET_THRESHOLD = 0.08` — below this a memory is gone.
- `REPLAY_SALIENCE = 0.6` — what replay treats as worth keeping.
- `PROMOTE_MIN_AGE_S = 1 day` — nothing is promoted to long-term while it is
  still fresh.

All five stores forget: seeing, hearing, pure learning, the pipeline layers,
and the episodes.

## 6. Sleep

**There is no sleep schedule.** Sleep *pressure* is integrated against two
thresholds, and a circadian signal moves those thresholds up and down;
crossing upward is falling asleep, crossing downward is waking.

| Constant | Value | Source tag |
| --- | --- | --- |
| `TAU_WAKE_S` | 18.2 h — pressure rise while awake | `SOURCE T5/Fig1b` |
| `TAU_SLEEP_S` | 4.2 h — pressure decay while asleep | `SOURCE Fig1b` |
| `H_WAKE` | 0.67 — wake → sleep threshold | `SOURCE Fig1b` |
| `H_SLEEP` | 0.17 — sleep → wake threshold | `SOURCE Fig1b` |
| `CIRCADIAN_AMPLITUDE` | 0.12 | `SOURCE Fig1b` |
| `CIRCADIAN_FREE_RUN_S` | 24.18 h | |
| `CIRCADIAN_MIN_PHASE_S` | 06:00 trough, +1 at 18:00 | |
| `SLEEP_CYCLE_S` | 90 min — the sort cadence while asleep | |

The shipped constants settle into **one 16 h awake / 8 h asleep day**
(7.9 / 16.1 measured — exactly 24 h, phase-locked); a test integrates them for
two weeks to prove it.

While asleep the sensing side stays available and low-level reflex/CPG
circuits continue, but ordinary observations are not memorised; a severe one
(**`STARTLE_SALIENCE = 0.8`**) startles the bot awake — `PIPE-4`: a sleeping
person can still react through the arousal/startle gate.  This model does not
stage REM atonia separately: human sleep has SWS (slow-wave replay and system
consolidation) and REM (synaptic consolidation/reorganisation, with muscle
atonia) with complementary roles (Diekelmann & Born 2010, *Nat. Rev.
Neurosci.* 11:114–126; Rasch & Born 2013, *Physiol. Rev.*/PMC3768102).
`sleep()` is **one simplified SWS-like pass** (replay / forgetting / selective
transfer), repeated each 90-minute sleep cycle, not a two-stage NREM/REM
simulation (2026-12-28 review).

Replay priority includes a body-state term: `Body.replay_floor()` lowers the
replay salience threshold with current arousal (Tyng et al. 2017; Walker 2009;
for the contested effect size see Lipinska et al. 2019, recorded in
`core/parameters.py`).  Per-entry emotional arousal is deliberately not stored
on an episode (`DATA-5`); future-plan/relevance prioritisation (`COG-2`)
remains unimplemented.

Sleep's job is selective transfer into `core/episodes.py` plus real forgetting
across the stores (`OPEN-15`). The bot sleeps once more before exiting so
nothing is lost.

### How a memory is found

Finding is not a lookup. A cue is (what is here now, the situation it is here
in), and it brings back a graded set of candidates; the best match is what
comes to mind (`OPEN-26`). Three things decide the order: how similar the
content is, how similar the current situation is to the situation the episode
was encoded in, and how available the episode still is on the forgetting curve.
The context is a slow average (`CONTEXT_TAU_S = 30 s`), not a timestamp
(Howard & Kahana 2002). The match is deliberately not exact: a cue can find an
episode that `find()` would miss.

A successful retrieval is itself a rehearsal (Roediger & Karpicke 2006), so the
hit's existing `when_last_rehearsed` clock moves forward; no new strength field
is written. The context vector lives in a retrieval index beside the episodes,
not inside an episode (DATA-5), and an episode written before the index simply
has no context and remains reachable by content.

The winner also makes its close rivals temporarily harder to reach: a separate
suppression index, not a second forgetting curve (`OPEN-27`; Anderson, Bjork &
Bjork 1994). It is capped, recovers in minutes, and never touches the episode,
so remembering one thing is not the same as erasing another.

Two episodes from different senses that began within 0.25 s of each other carry
each other's keys in `bound` (`OPEN-37`). That is an association, not a merged
`what`: the sight and the sound remain separately sourced, but retrieving one
brings the other along. A person can recall a room as one occasion without the
two traces becoming one field.

## 7. Where the numbers live

Every constant is in `core/parameters.py`, each next to the paper it came
from and a note on how to swap it (`OPEN-13`). This exists because `DATA-6`
refuses invented values.

## 8. Deliberately not stored

| Clause | Not stored |
| --- | --- |
| `IO-5` | **pictures** — a screenshot is not a memory; what lands in the mind is a representation, not a JPEG |
| `IO-6` | **raw sensor values** — *"the sensory content itself is not stored… perception is a transmission of consciousness, not a hand-off of data"*. What *is* kept is the bot's ability to perceive those body parameters, the way a person feels an injury |
| `DATA-5` | any field without a native counterpart in the brain |
| `DATA-7` | external natural-language strings, externally supplied label sets/vocabulary tables, pretrained semantic detectors (internally self-generated multimodal concepts/word forms are allowed per the 2026-12-28 clarification) |
| `OPEN-19` | `human_like` holds no memories at all — mood and personality only |
