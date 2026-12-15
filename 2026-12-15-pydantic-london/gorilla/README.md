# The gorilla

A cartoon and its soundtrack, written as Python that runs in a
[Logfire agent sandbox](https://logfire.pydantic.dev/docs/agent-sandboxes/).
Every `kick(...)`, `shape(...)`, `move(...)` or `bar()` in the sandbox code is a call back to a function on your
machine, which synthesises the sound or draws the shape.

- `gorilla.py`: the sandbox code, and the few lines that run it and render `gorilla.mp4`
- `live.py` and `live.html`: the same code, played in a browser while the sandbox is still writing it
- `main.py`: the tune on its own, through your speakers
- `agent.py`: a Pydantic AI agent in code mode that writes a tune of its own
- `play.py`: a tiny synthesiser, a drum kit, pad, guitar and bass made from scratch with numpy
- `animate.py`: the stage, which keeps the shapes and tweens and renders them to video
- `external-calls.png`: how the sandbox calls functions on the host

## Run it

Put a Logfire API key with permission to run agent sandboxes in `../.env`:

```bash
uv run --env-file ../.env live.py
uv run --env-file ../.env gorilla.py
uv run --env-file ../.env main.py
uv run --env-file ../.env agent.py 'a sea shanty'
```

Each script declares its own dependencies, so `uv` installs them on the first run.
`gorilla.py` needs `ffmpeg`. Set `BAND_WAV=out.wav` to have `main.py` write a file instead of playing through your
speakers.

A sandbox gets 50ms of execution per feed, so `gorilla.py` feeds its code in four parts, split at the
`# --- next feed ---` comments.
