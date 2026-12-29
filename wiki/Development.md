# Development

## 1. Environment

- Python **3.11** or newer
- `pip install -r requirements.txt` → `numpy`, `opencv-python`, `pyaudio`
- Tests need **only pytest** — `core/` imports nothing outside the standard
  library at module level, so no camera, no microphone, no model weights, no
  writes outside a temp directory
- Not installed here, and not required: PySide6, pynput, mss, Rust

## 2. Running

```bash
python main.py            # see → hear → memorise → sleep when due
python memory_report.py   # read-only view of everything the bot holds
python clean_memories.py  # wipe state, start from a blank mind
python -m pytest -v       # 237 tests, ~17 s
```

`memory_report.py` reads state files only: no camera, no microphone, nothing
written — safe to run while `main.py` is running.

## 3. Tests

```bash
python -m pytest -v
```

**237 tests, about seventeen seconds.** Three properties worth relying on:

- **No I/O, no network.** `conftest.py` takes the network away from every
  test, downloads included, so a green build never depends on github.com
  being up.
- **Perception tests skip rather than fail** when `numpy`/`opencv` are
  missing — `pip install pytest` on its own still passes.
- The same suite runs on every push through GitHub Actions
  (`.github/workflows/tests.yml`).

If you add a test, keep the suite runnable on a bare machine.

## 4. Commit workflow

```bash
# write the message to a file first — see the PowerShell note below
git commit -F <message-file>
git push
```

Message style in this repository is **short and descriptive**, in the shape of
what actually happened:

```text
name what the camera sees instead of guessing it (OPEN-10)
```

### Do not commit

| Path | Why |
| --- | --- |
| `data/` | the bot's whole mind — pictures are not memories (`IO-5`) |
| `models/` | was the detector's weights; nothing is fetched any more, and the directory stays ignored so an old copy cannot be committed by accident |

## 5. Code conventions

- **Comments in English**, always — in every file, without exception.
- **Decisions are cited by clause ID** in comments where they explain the
  code, for example `# OPEN-16: window gives the default cut`.
- **Line endings are mixed and must be preserved.** `core.autocrlf` is `true`,
  so git stores and diffs every file as LF whatever the working tree holds —
  but the working tree itself is genuinely mixed: some files are CRLF, some
  LF, and that is how they were written. Do not normalise a file you did not
  mean to rewrite. Enumerating which is which has already gone stale once;
  this is the durable version of the rule.
- The wiki is written in **English**; a Chinese translation is kept outside
  the repository.

## 6. Reading papers

**PDFs cannot be read directly.** Convert first:

| Source | Tool |
| --- | --- |
| A local PDF with a text layer | `pdf2txt.py` |
| PubMed Central full text | `xml2txt.py` on the XML |
| A PMC article behind efetch | `eutils/…/efetch.fcgi?db=pmc&id=…&retmode=xml` |

Notes from experience:

- Europe PMC's `fullTextXML` endpoint returns 500 → use NCBI efetch.
- A scanned PDF has no text layer → find another source.
- `xml2txt.py` takes only `<body>`.
- If a same-named `.pdf` already exists the fetch **skips it** — **delete the
  old file before switching sources**, or you silently keep the old text.

## 7. PowerShell traps

This repository is developed on Windows PowerShell. The recurring ones:

| Trap | Do this instead |
| --- | --- |
| `git commit -m "long message"` breaks on quoting | write the message to a file, `git commit -F <file>` |
| `git log @{u}..HEAD` fails to parse | `git status -sb` shows ahead/behind |
| Chinese output is mojibake | set `$env:PYTHONIOENCODING="utf-8"` |
| Multi-line Python inlined in PowerShell silently mangles | **write a temp script to a file and run it** |
| `Get-ChildItem -Filter` does not take an array | loop, or use `-Include` |
| Console output mangles UTF-8 from `Get-Content` | read the file with a tool that handles UTF-8 instead |

## 8. Documentation

| Path | Role |
| --- | --- |
| `README.md` | how to run it |
| `wiki/` (this) | how it fits together |

**The wiki is written but not yet committed** — hold it until the author says
to publish it. Whenever the design changes, update the wiki in the same pass;
a stale wiki is worse than no wiki.

Design decisions are numbered and cited by ID throughout — `DATA-7`, `IO-7`,
`OPEN-16` — with each one explained where it appears, so no other document is
needed to follow the reasoning.

The Chinese translation lives outside the repository, on the desktop, and is
never committed.
