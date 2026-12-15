# /// script
# requires-python = ">=3.15"
# dependencies = [
#     "logfire[agent-sandboxes]>=6.1.0",
#     "numpy>=2.5.5",
#     "scipy>=1.18.1",
#     "sounddevice>=0.5.6",
# ]
# ///
import asyncio

import logfire

from play import Band

# this is the code that runs in the sandbox
CODE = """
# one chord per bar: the intro, the fill, the drums, and a last chord to finish
chords = 'Dm C Bb C Dm C  Dm C Bb C  Dm'.split()

# every call below is a function on the laptop: the sandbox stops, and waits for it to return
# a pattern is one bar of 16th notes: '.' is a rest, 'x' a hit, 'X' a loud one
for n, chord in enumerate(chords):
    print(f'bar {n + 1:>2}  {chord}')
    # the synth holds the chord for the whole bar
    pad(chord)

    if n < 5:
        # a lonely drum machine
        kick('x... .... ..x. ....')
        snare('.... x... .... x...')
        hat('x.x. x.x. x.x. x.xx')
        if n >= 2:
            # the guitar joins in, one power chord left to ring
            guitar(chord, 'x... .... .... ....')
    elif n == 5:
        # you know the one: toms are numbered, 1 is the highest and 5 the floor tom
        tom('11.2 2.33 .44. 5.5.')
        kick('.... .... .... x.x.')
    elif n < 10:
        # the gorilla
        kick('X... ..X. X.X. ....')
        snare('.... X... .... X...')
        hat('X.x. X.x. X.x. X.x.')
        bass(chord, 'x... ..x. x.x. ....')
        guitar(chord, 'x... .... x... ....')
        if n % 2 == 0:
            crash('x')
        elif n == 7:
            # a short fill into the next bar
            tom('.... .... .... 3.45')
        else:
            # and a long one down the toms, into the last chord
            tom('.... .... 11.2 2.34')
    else:
        # everything at once, then let it ring
        crash('x')
        kick('X')
        guitar('Dm', 'x')
        bass('Dm', 'x')

    # send the bar to the speakers, and wait until it is about to play
    await bar()
"""

logfire.configure(console=False)


async def main():
    band = Band(bpm=95)
    # the only things in the sandbox that can reach the outside world
    functions = {
        'kick': band.kick,
        'snare': band.snare,
        'hat': band.hat,
        'tom': band.tom,
        'crash': band.crash,
        'pad': band.pad,
        'guitar': band.guitar,
        'bass': band.bass,
        'bar': band.bar,
    }
    async with logfire.agent_sandboxes() as pool, pool.checkout() as session:
        await session.feed_run(CODE, external_lookup=functions)
    await band.finish()


asyncio.run(main())
