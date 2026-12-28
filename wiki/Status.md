# Status

## Phase

The project is inside `STEP-1` — *an AI bot that keeps improving itself* — on
the memory half of it. Both halves of `STEP-2` are in: the capability part (an
HTTP uplink other devices feed senses through) on 2026-10-01, and the input
part (perception reaching learning) on 2026-10-28. What `STEP-2` still owes is
running for real, long enough for the data to mean anything.

## Done

- **Sensory loop** — see → hear → memorise → sleep when due, one cycle a
  second, persisted across restarts.
- **Three-layer memory** with a soft capacity: focus (6, author-set
  approximation slightly above Cowan's ~4-chunk estimate) / recent (65) /
  long-term episodes (20,000, a disk budget rather than a shelf), availability
  recomputed rather than stored.
- **Cue-dependent recall** (`OPEN-26`) — a cue of content plus the slowly
  drifting situation brings back a graded set, not an exact key; a successful
  retrieval is rehearsal, and the context lives in an index rather than in the
  episode.
- **Prediction on several horizons** (`OPEN-28`) — 0.25 s, 2 s and 10 s models
  run beside the event model; their error histories give a confidence and a
  novelty reading, and curiosity is weighted by precision.
- **A category that settles without freezing** (`OPEN-29`) — a prototype met
  many times drifts less, but a floor keeps it open to strong evidence.
- **Attention with a switching cost** (`OPEN-30`) — moving the focus costs a
  fraction of the hold and recovers; a moving target is not charged every frame.
- **Mood under valence** (`OPEN-31`) — a slow affective layer that outlasts the
  act and biases the gate slightly.
- **A first multisensory weighting** (`OPEN-32`) — a sight and a sound that
  overlap in time lift each other's salience; the two event models still stay
  separate.
- **A graded common-cause prior** (`OPEN-36`) — the lift is not binary: the
  temporal gap gives a likelihood, and a neutral prior turns it into a
  posterior.
- **Cross-modal recall binding** (`OPEN-35`) — retrieving one modality brings
  the near-simultaneous episode from the other along, without merging the two
  episodes.
- **A durable cross-modal link** (`OPEN-37`) — the near-simultaneous pair
  stores each other's keys in `bound`, so the association survives sleep and
  restart; the two traces still keep their own `kind` and `what`.
- **Slow arousal** (`OPEN-34`) — a second affect dimension that outlasts the
  fast arousal and feeds the emotion read-out.
- **Curiosity with a tail** (`OPEN-33`) — the per-event learning-progress
  bonus raises a slow information-seeking state that takes minutes to fade and
  slightly widens the gate; habituation remains a different mechanism.
- **A panel that shows the whole state** — every numeric read-out has a place:
  six live monochrome line charts (body, affect, prediction, prediction error,
  memory load, host load) plus a diagnostics block for attention, sensory
  gains, clock corrections, ledgers and build identity.
- **A world model of its own** (`OPEN-38`) — a zero-initialised linear
  predictor per sense and horizon, trained online only on its own descriptor
  stream; it runs in shadow mode beside the hand-built predictor, and the
  panel shows both errors until it earns the right to steer.
- **A panel mouth and ear** - the panel can take pending `say` commands and
  play the learned vowel, then feed the synthesized sound back through the
  software self-hearing path (`feedback` moves). Without a secure context the
  microphone is unavailable, so this is explicitly a loopback, not a room.
- **First canonical phrases** (`OPEN-39`, `OPEN-40`) - a name is now two or
  three syllables from the units that keep arriving with a scene: reduplicated
  when one dominates, variegated when two or three are close, with a short gap
  between them. Each syllable opens with a stop burst whose centre is the
  vowel's own F2, so the syllable is CV; each one arms its own self-hearing
  target. A scene's first sequence is stored as a word form and reused, and
  the panel shows how many forms have settled. It is babble, not language: no
  meaning, no syntax, and only stop onsets.
- **Formant transitions between syllables** (`OPEN-73`) - after the first
  syllable, each onset glides from the previous syllable's F1/F2 to its own
  target over `VOICE_TRANSITION_MS` (40 ms, assumed) instead of jumping
  between static resonators. The same `glide_resonator` runs in the host's
  `_vowel`/`Habitat.speak` and in the panel's `glideResonate` JavaScript, and
  `Voice.name`/`speak_pair` attach the previous formants to later `say`
  commands; the first syllable has no transition. It carries place across
  the gap and across a word boundary; it is coarticulation, not new syntax.
  The panel script (`glideResonate`, `makeVowelPcm`, `textSpark`) was also
  executed in a real Chromium tab with no console errors.
- **Hearing its own word forms** (`OPEN-41`) - the other direction of the
  vocabulary: a sequence of syllables is cut by energy, matched to learned
  units without learning anything new, and mapped back to the scene whose form
  it is. The panel sends a whole phrase as one sound, so the host can recognise
  two or three syllables rather than one. It is recognition, not understanding
  of a referent yet, and it does not steer any action.
- **Visible teacher cues** (`OPEN-58`, `OPEN-82`) - the caregiver's eyes turn
  toward its gaze target and pointing draws a visible arm toward the
  pointed-at object; both live only in the rendered frame, so the learner
  still receives pixels and PCM and nothing else. An unrefreshed point fades
  after `TEACHER_POINT_HOLD_S` (6 s, assumed) instead of staying forever.
- **Gaze follows the pointing hand** (`OPEN-60`, `OPEN-85`) - the pointing arm
  and hand are sized as a pre-attentive colour cue, so the existing action
  chooser turns or saccades toward the pointed-at screen using only the
  frame; the learner never reads the teacher's state.  The gesture is cleared
  when the teacher looks elsewhere or names a different target (`OPEN-63`),
  and the teacher's structured observation names `joint_attention` when both
  attend the same on screen.
- **Object-level reference** (`OPEN-57`) - a heard or spoken form now binds to
  the ledger key of the region attention is on (`last_attended`), not to the
  set of every category in the frame; the whole-frame key remains only a
  fallback when no attended region exists.
- **Reference with a disambiguation bias** (`OPEN-42`, `OPEN-97`) - a heard
  sequence that does not match a known form is treated as a new word, and an
  unnamed scene is preferred over a named one (`Markman & Wachtel 1988`;
  graded, not a switch: `Frank et al. 2009`, `Lewis et al. 2020`). The
  unnamed-scene prior rises with the number of named scenes up to a cap, so
  the bias strengthens with vocabulary experience; its numbers remain
  assumptions until the bot's own decisions can fit them. Active gaze is
  deliberately deferred: infant gaze is action-coupled (`Franchak et al.
  2011`), so it belongs with the effector work, not before it.
- **Learning a form by hearing it** (`OPEN-43`, `OPEN-90`) - a sequence heard
  twice with the same scene becomes that scene's form (`Smith & Yu 2008`;
  `Yu & Smith 2007`), and a scene that already has a name is not renamed; a
  sequence already settled as another scene's form is not learned again for
  a new scene, and the winner clears competing candidates. The host joins
  syllables across half-second chunks before offering a candidate, so a word
  is not cut in half by the transport.
- **Event segmentation** by a 30-second window plus a content shock
  (`OPEN-16`).
- **Sleep** with selective transfer, real forgetting across all five stores,
  and a **rhythm with no schedule in it** — 16 h awake / 8 h asleep,
  phase-locked, proven by a test that integrates it for two weeks.
- **Sleeping but still sensing**, with a severe observation able to startle the
  agent awake (`PIPE-4`).
- **Parameter provenance** — every number in `core/parameters.py` sits next to
  the paper it came from (`OPEN-13`, `DATA-6`).
- **Capability part** — an HTTP uplink other devices feed vision and hearing
  through (`CAP-1`–`CAP-8`): raw bytes on the wire, perception and the gate on
  the host. Both channels are now travelled end to end by a test that starts at
  the device's `push` and ends in the host's `deliver` — until 2026-10-29 every
  device test either turned the senses off or exercised a failure, so "a device
  feeds the host" was asserted from the host's side only. `CAP-4` (linking
  devices rather than only collecting from them) is not built.
- **Input part** (`STEP-2`, `OPEN-10`) — the loop learns. An observation is
  learned from only when it was memorised, so the one salience gate decides
  both and there is no second threshold anywhere. What is learned is the
  ledger keys the frame's regions joined, in the order they caught the eye;
  a key holds no content (`OPEN-21 C`), so a pattern is "this, then that"
  with a name for neither.
- **Hearing** (`OPEN-22`) — the ear now hears instead of counting loudness.
  PCM is cut into streams by frequency distance, each stream described by
  four bounded numbers, filed by the *same* Barsalou rule vision uses
  (`core/categories.py`, extracted so there is one copy), memorised behind
  the same gate and learned from by the same `learn_from`. Memory is handed
  `{"what": [...]}` rather than a `volume_band` integer, with no name in it.
  Stream segregation follows the cue that needs no cut-off (Calcus 2024 L9),
  and since 2026-10-31 it also follows temporal coherence: bands whose
  envelopes rise and fall together are one stream even when they are far
  apart (Shamma 2011; Teki 2013), with a band too flat to modulate left to the
  frequency rule. Attention then decides two things: what gets in — the
  admission bar drops while the same band keeps catching the ear (Sussman
  2017 L40) — and what counts as an event of its own, because an
  unattended change does not break the event it sits in (Sussman 2017
  L43/L46). Vision passes no attention at all: nobody has measured that
  for sight, and gating vision on an auditory result would be a second
  inference rather than a citation.
- **`IO-6` drawn** — the line between a perceptual state and a signal.
  What may be stored is the category's simulation, the `what` of one act of
  perception, and how often a thing has been met. What may not is anything
  still acting as a signal: cochlear bands, V1/V2/V4 features, brightness,
  raw samples — spent in the hearing of them. The word-keyed hearing
  ledgers went with that line, because they broke this clause and `DATA-7`
  at once, and so did the text path feeding them, a
  `process_sensory_input` whose only writer called a method that no longer
  exists, and `objects_recognized`, which nothing had appended to since the
  detector was removed. Net −392 lines (167 added, 559 removed), plus a
- **`DATA-5` on the ledgers** — what the senses keep as *numbers*.
  `memory_strength` is gone: `episodes.py` had already called it an
  engineering parameter, and `OPEN-19` deleted the same field from patterns
  for the same reason. What replaces it is familiarity, which is what a
  person has and is called `times_seen` — so seeing's ledger now evicts by a
  budget kept exactly the way hearing's does, and the pass whose whole job
  was lowering the number went with it. The body's own state stays
  (`awareness_level`, `sensory_load`, `fatigue_level`, `visual_acuity`,
  `hearing_sensitivity`): that is the half of `IO-6` which asks the bot to be
  able to perceive itself, and it is not a memory.
- **A body of its own** (`OPEN-23`) — fatigue that rises with the time spent
  *working* rather than with the number of observations (a video feed and a
  phone at 0.1 fps must tire it at the same wall-clock rate), boredom when
  nothing is worth looking at, arousal and valence, and six emotions read off
  the numbers the ear already produces. It lives in `core/body.py`.
- **A vocabulary that forgets** — a word template is pruned by the same curve
  and the same floor as an episode, with `last_heard` as its rehearsal clock,
  so a word nobody says stops being a word (about 112 days unloaded, no load).
- **An episode keeps two traces** (`OPEN-17`, amended 2026-10-31) — `what` is
  the frame the event opened on (verbatim) and `summary` is the event model
  that was being integrated while it ran (gist). A person keeps both, encoded
  and stored independently (fuzzy-trace theory), so neither replaces the other;
  an episode written before the change loads with no summary rather than a
  fabricated one.
- **A mouth that hears itself** (`CAP-11`, stage three) — the bot's own call
  comes back through the room; formants close enough to what it emitted drift
  the template instead of being filed as something it met. Since 2026-10-31
  the whole observation is recognised as its own — not written to the auditory
  ledger, not moved through the body, not memorised — and the window opens when
  the device takes the command, because that is when playback starts.
- **The phone** — `android/` is the same dumb sense organ for a handset:
  Camera2 frames and raw PCM, no dependencies at all, and a screen that says
  COLLECTING or IDLE rather than showing what it saw (`CAP-7`). Built and
  signed; not yet run on a real handset.
- **Every number has a level** — the constants that carry `# ASSUMPTION` are
  graded: direct from an algorithm's own default, direct from a measurement,
  measured on this project's own material, indirect, theoretical, engineering,
  or unverified. A paper containing a number is not a paper measuring *this*
  number, and the grading is where that distinction is written down.
- **Licence** — AGPL-3.0 for the repository (`OPEN-20`), which also reserves a
  permissive slot for anything fetched in from outside. The detector that slot
  was written for has been removed; nothing is fetched any more.
- **Test suite with CI.**

## Perception: the rewrite is in

The clause that drove it is `DATA-7` — *the format of consciousness must be
generated by the agent itself, at runtime*. It rules out naming frames with an
externally supplied label set, and it rules out vocabulary structures. `IO-7`
independently requires the senses to stay within the pre-attentive layer.

[Perception](Perception.md) describes it: region proposal by three-source
conjunction, pre-attentive descriptors, and category induction that follows
Barsalou's match-or-construct algorithm — with `what` holding an ordered
sequence of representations rather than labels. That is now what the code
does: there is no detector, no vocabulary anywhere along the path, and the
ledger's keys are internal indices that never enter `what`.

The other half of `DATA-7` has landed with it. `core/pure_learning.py` no
longer holds a word list, a word-to-definition table, or a network whose
input and output are word indices — none of which a person keeps. What is
left in the learning system is what a person has: sequential pattern
learning. (The human-like state that used to sit beside it lives in
`core/body.py` now, and `core/human_like.py` itself is gone.) Two files went with them under
`OPEN-9`: `core/pure_network.py`, which nothing referenced any more, and
`core/baby_brain.py` with its test — a standalone prototype that never
joined the pipeline, the same shape as the first `OPEN-9` deletion.

Event segmentation moved with it. The early cut is no longer a distance from
the frame the event started on — it is a prediction error running above the
running event model's own baseline (Kurby & Zacks 2008). What that buys is
specific: a slow drift is followed instead of cut, frame-to-frame noise sits
in the baseline as much as in the error, and only an abrupt jump lifts the
error above both.

Three background questions shaped it, all settled by reading the literature
rather than by opinion:

- **How human memory stores its content** — which is why integer ids are
  abandoned in favour of perceptual representations.
- **When and how humans record** — gist before detail, which sets the priority
  order inside `what`.
- **How an event is delimited** — a running model and a relative criterion,
  not a frozen snapshot and an absolute number.

A fourth settled how focus affects fidelity: concentrating on one thing raises
its resolution and lowers the threshold at which a weak signal is detected,
which is what allows a noisy image to be remembered at all.

## Next

1. The numbers that are still `UNVERIFIED` after the source hunt — the 0.6
   replay cut-off, the shock ratio that cuts an event, the floor under an
   error vector, the startle threshold, the label floor above which an emotion
   is named, and the arousal decay/effect sizes. Each has a direction in the
   literature and no measurement, and the event-model constants are the same
   story: the shape of the rule is Zacks' (2020), the time constants are ours.
   They are graded rather than guessed at, and the list is kept where the
   numbers are.
2. A day with it, for real. A simulated one now runs in the suite
   (`test_one_day.py`: two hundred observations through both senses, the
   gate, sleep twice, and then every content clause checked against the
   bytes actually on disk). It found one thing worth knowing — the soft
   cache empties by promotion, not by the curve, because the floor takes
   about 112 days to reach. What no test can stand in for is the thing
   itself: a camera, a microphone, and the day `DATA-1` asks for.
3. A human voice, for real. The formant and category work was measured on
   synthetic vowels, which proves the algorithm and not the ear. It has now
   been run on both: a 25.7 s VOCALOID4 / Miku V4 render (four vowel
   categories, F1 500-880 Hz, F2 999-2724 Hz), and then on four minutes of
   Chinese film dialogue from a Bilibili clip fed through the uplink at real
   time. The bot's vocabulary went from 4 to 15 categories and then stopped
   growing for the second half of the clip — the same vowels kept matching
   existing categories instead of opening new ones — while its auditory
   ledger went from 5 to 23. The two things that clip exposed have since been
   fixed: a window with no measurable second formant no longer opens a
   category of its own (19 of 1,093 windows on that clip), and a cluster at
   F1 = 1693 Hz — the film score, not a voice — is now refused by a measured
   ceiling on F1 rather than filed as a vowel.

**Hearing is in.** Speech recognition stays excluded by `DATA-7` — its
output is natural language — and hearing never got near it: the ear takes
samples and leaves categories, with no word anywhere along the path. Since
2026-10-30 it hears vowels by their formants (F1/F2, per stream, on the ERB
scale), decides categories by a boundary between prototypes rather than by a
similarity threshold, can say a learned sound back as a source-filter vowel,
and carries eleven descriptors rather than six so that sound which is *not*
speech has somewhere to live: flux, onset rate, harmonicity, pitch and a
voiced flag. Four taught words come back as four categories; four minutes of
film dialogue grew the vocabulary from 4 to 15 and then stopped; and sixty
seconds of that clip took the body's arousal from 0.0 to 0.996 with no
startle, which is what "feeling the music" means in an agent that stores
shapes and not words.

## Still open

- The three constants the running event model still needs: how long it
  integrates the recent past, how long its error baseline is, and how far the
  error must rise before a cut. The literature gives the shape of the rule and
  the name of the first of them — Zacks (2020) calls it the time constant of
  integration of the prediction error signal — and no value for any of them.
- The same for focus, three of them now: how long attention has to hold
  before it counts as held, how fast it is released, and how far the peak may
  travel and still be the same hold. The literature gives the shape of each
  (sustained against transient, a focus about one degree across) and no value
  for any. How far the lowered threshold drops was settled the same day and
  left this list: 0.33, from the measured 50% contrast gain.
- **Action is not wired into the host yet** (`M2`): `core/world.py` is a
  320x240 first-person world with `turn`, `move` and `reach`. `run_world.py`
  already drives it through the real `SensorySystem.see_frame` and
  `MemoryPipeline.record`, and chooses the next action from attention and how
  much of the middle is filled - not from the world's object list. A forward
  model now predicts the next frame's summary before an action and learns from
  the difference (error 0.019 to 0.0037 over 150 steps). Actions are chosen by
  affordance competition: turning, moving and reaching are scored from
  attention, how much of the middle is filled, and the forward model's
  learning progress (`OPEN-46`), and reaching satiates after use.
  `python main.py --world` now runs this through the real host loop - the same
  gate, memory, body, voice and panel - while the default still uses the
  camera/phone.
- **A window into the world** (`OPEN-48`) - in `--world` mode the panel can
  fetch `/api/world.jpg`: one JPEG of the current view, token-protected and
  encoded on request. It is an operator view, not a memory and not a sense;
  the frame is never written down. The same card shows the run name, its age,
  how many actions it has taken, what it has touched, and each action's recent
  forward-model error (`OPEN-52`).
- **The world's own life** (`OPEN-49`) - `--world-data` gives the world its
  own memory, senses, learning and body, and `--fresh` starts a timestamped
  run instead of inheriting the live host's sleep pressure. A fresh run begins
  awake at p=0.17 rather than asleep at 0.996.
- **A fovea** (`OPEN-50`) - the first-person view is sharp inside 20% of the
  width and blurred 8x outside it, with a smooth transition; turning is the
  gaze, so what it looks at is what it can see clearly. Acuity falls with
  eccentricity (`Strasburger et al. 2011`; `Rosenholtz 2016`). A small
  `saccade` can move the fovea within the view - up to a quarter of the width
  - before the head turns (`Martinez-Conde et al. 2004`). During a fixation a
  seeded ocular drift wanders each step and a bounded microsaccade (random
  direction/amplitude up to 1 px) fires every five steps; reset replays it and
  after a turn or saccade (`OPEN-64`).
- **Action learning feeds curiosity** (`OPEN-51`) - the forward model's
  prediction error goes to `Body.action_surprise` on its own history, so a
  falling error raises curiosity without contaminating the sensory stream.
  The rule is Oudeyer's learning progress; the gain is an assumption.
- **The eye does not bounce back** (`OPEN-54`) - after a saccade the eye
  rests for three steps, and returning to the same side is halved; inhibition
  of return (`Klein 2000`; `Posner & Cohen 1984`).
- **World runs** (`OPEN-55`, `OPEN-95`) - `python main.py --world-list` lists
  the timestamped runs, and `--world-resume NAME` continues one.
  `--world-prune [KEEP]` keeps the newest runs and removes only old `run-*`
  directories. A run is a directory, not a memory.
- **Teacher action guard** (`OPEN-69`, `OPEN-87`, `OPEN-94`, `OPEN-98`) - the
  teacher's proposed action is checked against the room observation before
  it can enter: speech needs an on screen the learner is looking at, a
  repeat needs a vocalisation, pointing needs an on screen, and multi-word
  text is cut to one word; a long unsegmented (CJK/kana/Hangul/Thai/...)
  text is refused instead of slipping a sentence through, a rejected action
  falls back to the scripted caregiver, and a failure (network/parse/guard)
  pauses further network retries for 30 s. The default teacher is now a
  local Ollama Bonsai 27B model (`LocalTeacher`, JSON/thinking off) served on
  the RTX 5080 desktop at `100.116.52.73:11435`; in a 600-step virtual room
  run it made 102 calls (1 failed), said `ball`, repeated after the learner's
  vocalisation, the learner produced a settled word form and
  `social_confirmed` fired once. DeepSeek remains selectable for old configs.
- **Social confirmation** (`OPEN-65`, `OPEN-76`) - when the caregiver
  repeats the form the learner just named and the ear recognises the same
  scene within 3 s, that counts as one more use of the form and lifts
  valence slightly; the signal is detected from PCM, not from a text
  channel or reward button. A two-word phrase left open by `speak_pair()`
  is confirmed when the whole recognised unit sequence is repeated, with
  one syllable of noise tolerated once the phrase has at least three units;
  each half then counts one more use of its own form.  A different known
  form answering a single produced form inside the same window is
  corrective feedback instead: one use of the produced form is removed and
  valence drops slightly.
- **Separate surprise channels on the panel** (`OPEN-62`) - sensory
  prediction progress and action/forward-model progress each keep their own
  latest bonus (`sensory_surprise` / `action_surprise`) and the body card
  shows both, instead of collapsing them into one curiosity number.
- **Long-run history** (`OPEN-71`) - the host appends a compact evaluation
  snapshot to `<data_root>/evaluation_history.jsonl` every ten-minute save;
  `evaluate.py --record PATH` / `--trend PATH` can append and summarize
  first/last/delta across days with a tiny text sparkline; the history file
  trims itself to `EVALUATION_HISTORY_LIMIT` rows once it doubles, and the
  operator panel shows the same compact history table when the file exists.  A three-day virtual soak test covers
  nightly sleep, episode promotion and history persistence; real 24h
  multi-device hardware runs remain an external check.
- **Calibration audit** (`OPEN-70`, `OPEN-72`) - `calibrate.py` scans every
  saved `decisions.jsonl` (including rotated files), reports observed input
  distributions, adopts a `FATIGUE_GATE` fit only when it hits the external
  vigilance target with a non-degenerate bootstrap range, and lists constants
  that are not identifiable from the bot's own log.  Using a read-only copy of
  real Server logs, the latest 27,638-decision distribution fitted
  `FATIGUE_GATE = 0.2003` (90% bootstrap 0.2000..0.2065), adopted; an older
  lower-work log gave 0.0537 and is recorded alongside it.
- **Fast mapping before slow retention** (`OPEN-74`) - the first hearing of
  a candidate form while a scene is present leaves a timestamped `fast_maps`
  entry that `comprehend`/`resolve` may use for `FAST_MAP_WINDOW_S` (300 s,
  assumed) without making it a settled form: production (`phrase_for`,
  `compose`, `best_pair`) still ignores it. A second hearing binds the form
  and clears the tentative entry; fast maps persist across restart and are
  dropped when their units are forgotten.
- **Strict reach success** (`OPEN-79`) - `WorldEye` and `HabitatEye` count
  every `reach` action as an attempt and only a reach that actually found a
  thing/button as a success; `Operator.status()` carries both, and the live
  evaluation reports `action_success_rate` (reach successes / attempts) in
  the report and history trend without adding any memory field; `move` and
  `turn` strict success counts are also reported (`move_success_rate`,
  `turn_success_rate`), and `joint_attention_episodes` counts contiguous
  stretches where learner and teacher attend the same on screen (shown in
  the world card along with reach/move/turn success/try counts).
- **End-to-end room stack** (`OPEN-78`) - one short room session now runs
  through HabitatEye, SensorySystem, MemoryPipeline, PureLearningSystem,
  Body, HostIngest, imitation/voice, ScriptedTeacher and evaluation; a
  restart keeps the vocabulary even after a motor offset was saved, and
  `/api/status` works in world mode with a teacher, so `evaluate.py --live`
  and the operator panel stay up in world runs.
- **M6 evaluation report** (`OPEN-61`, `OPEN-77`) - `evaluate.py` computes
  read-only memory selectivity, naming stability, held-in comprehension,
  held-out-form comprehension (the scene's own form still retrieves it after
  its bound phrase and fast map are temporarily hidden, so only unit
  associations remain) and imitation ratios from a host or world-run state
  directory.  With `--live` it reads
  the same plus action/forward errors and prediction from a running host's
  `/api/status` (`OPEN-66`).  The short habitat and world drivers now
  save the memory ledger, and self-hearing counts survive a restart.
- **Local video on the room's screens** (`OPEN-59`) - `run_habitat.py` and
  `main.py --world` accept `--tv-video` / `--phone-video`; frames are read at
  room time and audio is decoded with optional ffmpeg. Only the rendered
  screen and mixed room audio reach the learner; paths and container metadata
  stay in the environment.
- **Productive construction slots** (`OPEN-75`) - when a scene has been
  heard in one slot with at least `CONSTRUCTION_MIN_FILLERS` distinct
  fillers, `Words.construction_frames()` treats that side as an open slot;
  `order_score()` lets the productive frame place a new filler even when a
  lexicalised fixed phrase makes the raw first/second counts lean the other
  way. With no productive frame it keeps the item-based positional fallback.
- **Two heard forms** (`OPEN-56`) - a sequence is tried at every split point
  and the two halves are resolved separately (`red` + `cup`). Candidate pairs
  are ranked by acoustic meaning plus a small usage-order bonus
  (`PAIR_ORDER_WEIGHT`, `OPEN-67`), so learned order can break near-ties;
  `compose()` returns the two forms' units with the boundary between them.
  A clear, unambiguous hearing teaches the order; scenes also generalise
  their own first/second habits to unseen pairings (`OPEN-68`), and
  `speak_pair()` can say the two forms with a longer gap at the boundary.
  `best_pair()` picks the two scenes that actually have forms instead of the
  first two keys. Three formed scenes can also be composed, heard
  (`listen_triple`), spoken (`speak_triple` with two word boundaries) and
  confirmed as a sequence. It is usage-based order, not grammar, and
  multi-word speech only happens when the referents have forms.

## The longer arc

| Clause | Direction |
| --- | --- |
| `ROAD-1` | near term: just run on **multiple devices** |
| `ROAD-2` | next: act inside a **virtual environment** — the big challenge for the spine |
| `ROAD-3` | form: **spider-like, eight legs** |
| `ROAD-4` | last: **interact with reality** and complete the picture |
| `STEP-3` | only after capability and input are done does the **vertebral pipeline** really begin |
