# /// script
# requires-python = ">=3.15"
# dependencies = [
#     "logfire[agent-sandboxes]>=6.1.0",
#     "numpy>=2.5.5",
#     "resvg-py>=0.5.0",
#     "scipy>=1.18.1",
#     "sounddevice>=0.5.6",
#     "websockets>=17.4",
# ]
# ///
"""Plays the gorilla cartoon live in a browser, while the sandbox is still writing it.

The sandbox runs in a Logfire agent sandbox exactly as in `gorilla.py`. Here each `shape()` and
`move()` call is forwarded over a websocket to `live.html`, which plays it with GSAP, and each bar of
audio is sent there too, so the picture and the sound run off the browser's audio clock.
"""

import asyncio
import json
import traceback
import webbrowser
from pathlib import Path

import logfire
import numpy as np
from websockets.asyncio.server import ServerConnection, serve
from websockets.http11 import Request, Response

from animate import Stage
from gorilla import PARTS
from play import RATE, STEPS, Band

PORT = 8765
PAGE = Path(__file__).with_name('live.html').read_text()


class LiveStage(Stage):
    """A stage that also sends every shape and tween to the browser, as soon as the sandbox makes it."""

    def __init__(self, send, **kwargs):
        super().__init__(**kwargs)
        self.send = send

    def shape(self, id, svg, parent=None, **props):
        super().shape(id, svg, parent, **props)
        self.send({'type': 'shape', 'id': id, 'svg': svg, 'parent': parent, 'props': props})

    def tween(self, id, start, duration, props, ease, repeat, yoyo):
        super().tween(id, start, duration, props, ease, repeat, yoyo)
        # becomes `timeline.to(shape, vars, at)` in the browser
        vars = {**props, 'duration': duration, 'ease': ease, 'repeat': repeat, 'yoyo': yoyo}
        self.send({'type': 'to', 'id': id, 'at': start, 'vars': vars})


async def perform(ws: ServerConnection, pool) -> None:
    """One run of the sandbox, streamed to one browser tab."""
    loop = asyncio.get_running_loop()
    outbox: asyncio.Queue[str | bytes | None] = asyncio.Queue()

    def send(message: dict | np.ndarray) -> None:
        # host functions may be called off the event loop, so hand everything to it in order
        data = message.tobytes() if isinstance(message, np.ndarray) else json.dumps(message)
        loop.call_soon_threadsafe(outbox.put_nowait, data)

    async def sender() -> None:
        while (data := await outbox.get()) is not None:
            await ws.send(data)

    band = Band(bpm=95, sink=send)
    stage = LiveStage(send, background='#0d0a12')

    async def bar():
        await band.bar()
        stage.advance(band.step * STEPS / RATE)

    functions = {
        'pad': band.pad,
        'guitar': band.guitar,
        'bass': band.bass,
        'kick': band.kick,
        'snare': band.snare,
        'hat': band.hat,
        'tom': band.tom,
        'crash': band.crash,
        'bar': bar,
        'shape': stage.shape,
        'move': stage.move,
    }

    sending = asyncio.create_task(sender())
    send({'type': 'reset', 'width': stage.width, 'height': stage.height, 'background': stage.background})
    send({'type': 'status', 'text': 'starting sandbox…'})
    try:
        async with pool.checkout() as session:
            send({'type': 'status', 'text': ''})
            for part in PARTS:
                await session.feed_run(part, external_lookup=functions)
        await band.finish()
    except Exception as exc:  # noqa: BLE001
        # show the error in the page and the terminal, and let the page play again
        traceback.print_exc()
        send({'type': 'status', 'text': f'{type(exc).__name__}: {exc}'})
    send({'type': 'end'})
    loop.call_soon_threadsafe(outbox.put_nowait, None)
    await sending


async def main() -> None:
    logfire.configure(console=False)

    def page(connection: ServerConnection, request: Request) -> Response | None:
        """Serves `live.html` for any path except `/ws`, which is the websocket."""
        if request.path == '/ws':
            return None
        response = connection.respond(200, PAGE)
        # websockets headers append on assignment, so drop the text/plain one first
        del response.headers['Content-Type']
        response.headers['Content-Type'] = 'text/html; charset=utf-8'
        return response

    async with logfire.agent_sandboxes() as pool:

        async def handler(ws: ServerConnection) -> None:
            # each click of play in the page runs the sandbox again
            async for message in ws:
                if message == 'start':
                    await perform(ws, pool)

        async with serve(handler, '127.0.0.1', PORT, process_request=page, max_size=None):
            url = f'http://127.0.0.1:{PORT}/'
            print(f'open {url}')
            webbrowser.open(url)
            await asyncio.Future()


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
