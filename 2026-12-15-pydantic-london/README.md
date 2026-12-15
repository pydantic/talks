# Agent Sandboxes

Pydantic London meetup, 2026-12-15

Why code mode needs a different kind of sandbox, what Agent Sandboxes in Pydantic Logfire provides, then a demo in Python.

See [deck-v1.pdf](deck-v1.pdf) for slides.

## Slides

The deck is in `deck/`, built with [deckx](https://github.com/samuelcolvin/deckx):

```bash
make install  # once
make dev      # live reload
make pdf      # deck-v1.html and deck-v1.pdf
```

The chart on the code mode slide is the one from [pydantic.dev/models/codemode](https://pydantic.dev/models/codemode/).
`make chart` redraws it with the site's own code from a checkout of `model-registry`, and writes
`deck/components/codeModeChartData.ts`.

## Demo

Put a Logfire API key with permission to run agent sandboxes in `.env`:

```bash
echo 'LOGFIRE_API_KEY=your-api-key' > .env
```

Every script declares its own dependencies, so `uv` installs them on the first run.

- `make hello`: `hello_world.py`, one line of Python in a sandbox, calling one function on your machine
- `make gorilla`: `gorilla/live.py`, a cartoon and its soundtrack written as Python that runs in a sandbox, played in a
  browser while the sandbox is still writing it
- `make gorilla-video`: `gorilla/gorilla.py`, the same code rendered to `gorilla/gorilla.mp4` (needs `ffmpeg`)
- `pydantic_ai_example.py`: a Pydantic AI agent in code mode, with Agent Sandboxes as its sandbox

`gorilla/main.py` is the tune without the cartoon, and `gorilla/agent.py` has a model write the tune.
See [gorilla/README.md](gorilla/README.md).
