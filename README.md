# Bonsai Studio

A local AI workspace for long, multi-step tasks. It plans the work, writes code, builds documents and media, and checks the result before calling it finished. The models run on the user's own PC, so files and sign-ins stay there.

**The problem.** Small open models can do useful work on a laptop, but left alone they lose track of long tasks, claim success too early, and slow to a crawl when they don't fit on the graphics card. Most of Bonsai Studio is the software around the model that deals with this.

```mermaid
flowchart LR
  U[Request] --> R[Work out the task and pick tools]
  R --> A[Agent: plan, act, use tools]
  A --> C{Check the actual result}
  C -- problem found --> A
  C -- passes --> D[Deliver]
  A <--> S[(Saved progress: resume after a stop)]
  M[Local model, checked to fit the GPU] --- A
```

## What I built

- **Agent loop and tools:** file editing, a command line, a real browser, web research, and tool servers over the Model Context Protocol (MCP).
- **Checks before "done":** the app looks at the files, pages and tests that were produced, not at the model's own summary.
- **Long tasks:** progress is saved as it goes, so a stopped job can resume, and a follow-up message is matched to the earlier work it refers to.
- **Running on modest hardware:** it reads the PC's hardware, chooses a model that fits, and swaps in specialist models when needed.
- **Security:** it listens only on the local machine by default, and stored passwords are never shown to the model.

The models are not mine. The main one is a compressed Bonsai model by PrismML, built on Qwen, and they run on llama.cpp. My work is the system around them.

**Status:** in active development, running on my own machines.

## Scripts here

Both need only Python 3.10 or newer.

| File | What it shows |
|---|---|
| `vram_check.py` | Reads a model file's header, works out the GPU memory it needs, and shortens the context until it fits. On Windows an over-full GPU gives no error, only a very slow model. |
| `spec_check.py` | Checks whether the test an agent names for a rule would really exercise that rule. |

```
python vram_check.py --self-test
python spec_check.py
```

These are simplified versions written to run alone. `vram_check.py` has been tested here on a small made-up model file, not on a full model. It assumes every layer uses full attention, so it overestimates for hybrid models.

## About this repository

The full project is private. This repository shows what it does and a few small pieces of it. I can walk through the full system in an interview: [Soinik Ghosh](https://soinikghosh9.github.io/personal-website/).

Copyright Soinik Ghosh. All rights reserved. Shared for reading and evaluation.
