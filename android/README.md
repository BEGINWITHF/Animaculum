# The phone, as a sense organ

This is the device half of `CAP-1`, written for a phone instead of a
machine with a camera, because the author's computer cannot stay on all
day and the phone is what is actually with him.

`device.py` at the repository root is the same thing in Python.  `CAP-5`
chose HTTP/REST over a custom protocol precisely so the device could be
written in anything — 最通用 + 用户自部署最方便 + 可能换语言 — and this is
that clause being used.

## What it does

Captures a JPEG and a stretch of raw PCM, and POSTs them to the host:

```
POST /v1/observations
Authorization: Bearer <the shared token>
Content-Type: image/jpeg          (or audio/pcm)
X-Device-Id:     <this phone>
X-Captured-At:   <seconds since epoch, when it was seen>
X-Sample-Rate:   44100            (audio only)
X-Channels:      1                (audio only)
```

While the host is off, observations wait in a bounded queue and ship when
it comes back, in the order they were seen.  `X-Captured-At` is what makes
that correct rather than a lie: the host stamps the memory with when the
observation *happened*, not when it arrived, so a day of a phone's walking
around is a day of events rather than one crowded moment on the host's
clock.  There is a test on the host for exactly that
(`test_a_late_observation_is_stamped_by_when_it_was_seen`).

## What it does not do

**Nothing looks at what it captured** — no preview, no thumbnail, no level
meter, no score, no log of what was seen.  `CAP-7` says the device is a
dumb sense organ: perception, the salience gate and the judgement about
what is worth keeping all belong to the host, and a device that formed an
opinion would be making them twice.  The host answers `{"ok": true}` and
this app does not even read that — it asks only whether the status was
200, so it cannot learn the host's verdict by accident.

There is also no storage permission: nothing is written to the phone.  A
frame becomes a byte array, is handed to the queue, and is gone (`IO-5`).

## Numbers you may want to change

They are in `Collector.kt`'s companion object.  None of them comes from a
paper — they are storage budgets, not psychological quantities — and each
is written down with the arithmetic rather than hidden:

| | | |
|---|---|---|
| `CAPTURE_INTERVAL_MS` | 250 | about four frames a second (Rayner 1998's fixation rate) |
| `AUDIO_SAMPLE_MS` | 1 000 | one second of audio per act |
| `AUDIO_IDLE_MS` | 2 000 | so audio is a sample of the room, not a recording |
| `AUDIO_RATE` | 44 100 Hz | mono PCM |
| `RETRY_MS` | 2 000 | upload retry after a failed POST |
| `FRAME_WIDTH` / `FRAME_HEIGHT` | 960 × 720 | 4:3; the panel's `frame_height` changes the height at the next Start |
| `ObservationQueue.DEFAULT_CAPACITY_BYTES` | 512 MB | where the oldest is dropped |

At four frames a second and roughly 30 KB a JPEG, the phone sends about
430 MB an hour; scene complexity decides the exact bill, which is why the
number is written here rather than discovered on a data plan.

Continuous 44.1 kHz audio would be 2.5 GB over sixteen hours, which no
phone keeps and the host could not have taken either.  One second of sound
every three is a sample of what the room sounded like, which is closer to
what a memory of a sound is than a tape is.

**Drop the oldest, not the newest** — the author settled that on
2026-10-29: 丢最旧 + 明确上限.  A queue that refuses the newest loses the
present, which is the one thing a sense organ is for.

## Building it

```bash
export JAVA_HOME=...        # JDK 17; the Android Gradle Plugin stops at 21
export ANDROID_HOME=...     # platform-tools, platforms;android-34,
                            # build-tools;34.0.0
gradle -p android assembleDebug
```

The APK lands at `android/app/build/outputs/apk/debug/app-debug.apk`
(~800 KB).  Install it with `adb install -r <that file>`.

There are **no dependencies at all** — no AndroidX, no Jetpack, no camera
library.  Camera2, AudioRecord and HttpURLConnection are framework classes.
That is deliberate: a dependency tree is how a device usually starts being
able to analyse things.

## Installed and verified here

Built against `platforms;android-34` with Gradle 8.9 / AGP 8.5.2 /
Kotlin 1.9.24 / JDK 17.  **Compiled and packaged, and not run** — there is
no Android device or emulator in this development environment, so the
runtime behaviour on a phone still needs the author to install it and
watch the host's end (`python memory_report.py`) to see the observations
arriving.
