# Architecture

## 1. Language layering

Decided 2026-09-29.

| Layer | Language | Why |
| --- | --- | --- |
| Orchestration — the main loop, the stores, the gate | **Python** | Most of the system is bookkeeping, not arithmetic |
| Compute core — neural net, signal-processing hot spots | **Rust**, compiled as a Python extension via PyO3/maturin | Pure-Python nested loops are the known slow layer; `import` and it is there |
| Vertebral pipeline (the spine, `PIPE-1`, `STEP-3`) | **Rust, its own process** | Hard real time, no GC jitter, must keep running *while the bot sleeps* — a separate process gives that for free |
| MCU firmware / robot body | **C or embedded Rust** | Decided per chip, when there is a chip |

Nothing in that table is implemented yet beyond Python. The transport was
chosen *because* the language might change: `CAP-5` fixed **HTTP/REST over
TCP** — the most universal option, the easiest for a user to self-deploy, and
unchanged when the language underneath changes. A hand-rolled TCP framing
would break both criteria.

## 2. Pipelines, not a monolith

`GOAL-4`: the whole thing must be **multi-pipelines**. Each pipeline is an
analogue of a real subsystem:

| Clause | Pipeline | Job |
| --- | --- | --- |
| `PIPE-1` | **Vertebral (spine)** | controls motion — human spinal cord |
| `PIPE-2` | **Memory** | decides *when to memorise* and *when to forget*. Explicitly "might be a non-AI part", because a person cannot choose what to remember either |
| `PIPE-3` | **Input** | lets the bot *feel the world*; built together with the capability part |
| `PIPE-4` | — | while asleep the **spine must keep running** — a sleeping person still reacts |
| `PIPE-5` | — | a virtual-environment stage will be the spine's *big challenge* |

Today `PIPE-2` is real, `PIPE-3` is real, and `PIPE-1` does not exist yet —
`STEP-3` says the vertebral pipeline only truly begins after capability and
input are finished.

## 3. The main loop

`main.py`, one cycle: **see → hear → memorise → sleep when due.**

```
  camera ─┐                          ┌─────────────────────────────┐
          ├─ core/sensory.py ───────►│  PIPE-2  core/memory_pipeline │
  mic   ──┘     (front end)          │                              │
                                     │  salience gate               │
                                     │  focus (6 slots)             │
                                     │  recent (soft capacity)      │
                                     │  event segmentation          │
  other machines ── HTTP ──► core/uplink.py ──► core/host_ingest.py ┘
   (device.py)              (CAP-5/CAP-6)       (CAP-7: same gate)
                                     │
                              sleep ─┴─► core/episodes.py
                                         (long-term episodes, OPEN-17)
```

Three properties worth stating explicitly:

- **One gate, one place.** Whether an observation is worth remembering is the
  host's decision (`PIPE-2`), so a device may never decide for itself
  (`CAP-7`). Remote senses land through `core/host_ingest.py` into exactly the
  same `seeing` / `hearing` stores as the bot's own eyes and ears, which is why
  `memory_report.py` does not care where an observation came from.
- **The device is a dumb sense organ** (`CAP-7`): raw bytes on the wire,
  perception on the host. `device.py` analyses nothing.
- **There is no chat model and nothing to configure, and no network file
  either.** `STEP-2` writes one when it has perception to point it at,
  because the model is one this project trains itself (`COG-5`: no existing
  LLM fits this repository).

## 4. Uplink (capability part)

| Clause | What it fixes |
| --- | --- |
| `CAP-1` | many devices **feed one host** their vision and hearing |
| `CAP-2` | the channels are **vision and hearing**, and only those — raw bytes on the wire, with the sample rate and channel count as headers rather than as parsing |
| `CAP-3` | the shape is a **star**: every device points at one host, and only the host has a brain (`GOAL-3`) |
| `CAP-4` | capability is **not one-way collection** — it must one day *link* devices, feeding is only its first ability (`GOAL-1`). Nothing of that exists yet |
| `CAP-5` | transport = **HTTP/REST over TCP**, standard library only on the server |
| `CAP-7` | device = dumb sensor, **gate stays on the host** |
| `CAP-8` | v1 is **one direction, device → host**, `host` **typed by hand** — no broadcasting, no mDNS |
| `OPEN-7` | the token is checked as an RFC 6750 bearer on every request; a placeholder refuses to start, because a default password is worse than none |

Commands back to a device would come later as a WebSocket stacked on top
(`CAP-6`).

An observation carries an identity now: `X-Observation-Id`, generated once per
capture and reused across retries. The host remembers recent ids for ten
minutes, so a lost acknowledgement cannot turn one event into two; a delivery
that fails releases the id so the retry still gets through. More observations
in flight than the host agreed to process at once answer `503 busy` instead of
growing another thread, and an observation larger than 8 MB is refused before
its body is read.

## 5. Code map

Each file owns exactly one thing:

| File | Owns |
| --- | --- |
| `main.py` | the cycle itself |
| `memory_report.py` | **read-only** view of everything the bot holds |
| `clean_memories.py` | wipe all state, blank mind |
| `device.py` | the remote sense organ |
| `uplink_config.py` | host address + shared token (`CAP-8`, `OPEN-7`) |
| `core/memory_pipeline.py` | **the gate**: memorise / forget / sleep (`PIPE-2`) |
| `core/episodes.py` | long-term episode store (`OPEN-17`) |
| `core/parameters.py` | **every number**, its source, how to swap it (`OPEN-13`) |
| `core/sensory.py` | camera + microphone front end, body state |
| `core/seeing.py`, `core/hearing.py` | one store per sense, each with real forgetting |
| `core/uplink.py` | the HTTP server (`CAP-5`) |
| `core/host_ingest.py` | remote observation → perception → gate (`CAP-7`) |
| `core/pure_learning.py` | sequential pattern learning — the word list, the word→definition table and the word networks are gone (`DATA-7`) |
| `core/body.py` | fatigue, boredom, arousal, valence, the six emotions — its own module since 2026-10-31; the old `human_like.py` was deleted (it held no memories after `OPEN-19` and was a second mood next to this one, with no paper behind it) |
| `android/` | the same device, for a phone: Camera2 frames and raw PCM, **no dependencies at all** (`CAP-1`) |

## 6. State

`data/` holds the whole mind and is git-ignored: pictures are not memories
(`IO-5`). Deleting it only resets the bot.

Three storage tiers, described in detail in [Memory](Memory.md):

1. **focus** — six slots, what is in mind right now
2. **recent** — soft capacity: crowding it makes everything inside age faster
   instead of evicting anything
3. **long-term episodes** — what sleep decided to keep
