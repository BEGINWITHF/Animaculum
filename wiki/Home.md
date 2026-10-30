# A_Nice_Bot Wiki

**A_Nice_Bot is an embodied agent that learns the world the way a baby does —
through a camera and a microphone. No text input, no text output, no
pre-trained chat model.**

It senses the room, keeps what is worth keeping, forgets what is not, and
sleeps on a rhythm to consolidate what it learned.

This wiki is the **thematic** documentation: how the system is put together
and why.

> Throughout you will see numbered markers such as `DATA-7`, `IO-7` or
> `OPEN-16`. Those are design decisions recorded during development; each one
> is explained where it is used, so no other document is needed to follow
> along.

## Pages

| Page | Answers |
| --- | --- |
| [Architecture](Architecture.md) | What are the layers, and where does each piece of data travel? |
| [Memory](Memory.md) | What is stored, in what layers, when is something forgotten? |
| [Perception](Perception.md) | What may the senses compute — and what is the agent learning to see? |
| [Principles](Principles.md) | What does this project believe about memory, attention and numbers? |
| [Development](Development.md) | How do I run it, test it, and contribute? |
| [Glossary](Glossary.md) | Short definitions of the recurring terms. |
| [Status](Status.md) | What is done, what is next. |

## Two things that are true of everything here

1. **Everything the agent holds is one stream of consciousness.** A picture is
   not a memory (`IO-5`); raw sensor values do not enter memory, only the
   stream of consciousness (`IO-6`). What a store keeps is what the bot was
   conscious of, not a dump of numbers.

2. **The format of that consciousness is produced by the bot itself, at
   runtime** (`DATA-7`) — not by an external model, not by a label set, not by
   a vocabulary. This is the most consequential rule in the project, and it is
   what shapes the perception layer.

## What the project is aiming at

- `GOAL-1` an agent that **links all your devices**
- `GOAL-2` running **24 hours, always on**, controlling several machines
- `GOAL-3` one server holds everything; **local models**
- `GOAL-4` a **multi-pipeline** architecture, never a monolith

Built in this order:

- `STEP-1` first, an AI bot **that keeps improving itself** (sleeping systems +
  a daily memory pipeline)
- `STEP-2` then, finish the **capability** and **input** parts together — and
  **from that point on, start collecting data**
- `STEP-3` last, only then does the **vertebral pipeline** really begin

See [Status](Status.md) for where the work actually is inside those steps.

## The premise

The design leans on a small set of observations about people:

- `COG-1` memory is lossy — a person cannot recall everything, so a memory
  behaves like a message with noise in it
- `COG-2` recall is **reconstruction, not playback** — wanting a clearer picture
  means regenerating it, not rewinding to it
- `COG-3` sleep is an ordinary, necessary activity, and the natural time to
  **manage and sort** everything learned
- `COG-4` eating means nothing to this agent; a charged, continuously powered
  machine does the job better
- `COG-5` the network is **trained by this project** — no existing large model
  fits it, and nothing borrowed should be pushed into the agent
