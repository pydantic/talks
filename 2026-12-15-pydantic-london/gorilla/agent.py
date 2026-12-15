# /// script
# requires-python = ">=3.15"
# dependencies = [
#     "logfire[agent-sandboxes]>=6.1.0",
#     "numpy>=2.5.5",
#     "pydantic-ai-harness[codemode]>=0.77.0",
#     "pydantic-ai-slim[anthropic]>=2.77.0",
#     "scipy>=1.18.1",
#     "sounddevice>=0.5.6",
# ]
# ///
import asyncio
import os
import sys

import logfire
from pydantic_ai import Agent, FunctionToolCallEvent
from pydantic_ai_harness import CodeMode

from play import Band

INSTRUCTIONS = """
You are a composer with a small band: a synth pad, a lead voice, bass, guitar and a drum kit.
When asked for a piece of music, write it and play it, all in one `run_code` call.

A bar is four beats, and each beat is four 16th notes. Every part except `pad` takes `beats`, one bar
written as a string with a space between beats. In drum, bass and guitar patterns `.` is a rest and `x`
a hit, so `kick(beats='x... .... ..x. ....')` is a kick on beat one and on the "and" of beat three.

Write each bar's parts, then `await bar()`, which plays the bar and waits until it is nearly over.
Call `tempo()` once, before the first bar. Await the calls one at a time, in order.
Keep the piece under 10 seconds long. A bar lasts 240 / bpm seconds, so at 120 bpm that is at most
four bars. Write it as a loop over data, such as a list of chords and melody bars, rather than one
long list of calls.

Once it has played, reply with one or two sentences about what you wrote.
"""

logfire.configure(console=False)
logfire.instrument_pydantic_ai()

# the same Logfire API key runs the sandboxes and pays for inference through Pydantic AI Gateway
os.environ.setdefault('PYDANTIC_AI_GATEWAY_API_KEY', os.environ['LOGFIRE_API_KEY'])

band = Band(bpm=95)
agent = Agent(
    'gateway/anthropic:claude-haiku-5-5',
    instructions=INSTRUCTIONS,
    tools=[
        band.tempo,
        band.pad,
        band.lead,
        band.bass,
        band.guitar,
        band.kick,
        band.snare,
        band.hat,
        band.tom,
        band.crash,
        band.bar,
    ],
    capabilities=[
        CodeMode(
            monty_sandbox=logfire.agent_sandboxes,
            # a whole tune is several hundred calls to the band
            max_tool_calls=1000,
            resource_limits={'max_suspensions': 5000},
        )
    ],
)


async def show_code(_ctx, events):
    """Prints each script the model writes, before it runs."""
    async for event in events:
        if isinstance(event, FunctionToolCallEvent) and event.part.tool_name == 'run_code':
            print(event.part.args_as_dict()['code'])


async def main():
    print('composing...')
    result = await agent.run(sys.argv[1], event_stream_handler=show_code)
    await band.finish()
    print(result.output)


asyncio.run(main())
