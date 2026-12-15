# /// script
# requires-python = ">=3.15"
# dependencies = [
#     "logfire[agent-sandboxes]>=6.1.0",
#     "numpy>=2.5.5",
#     "resvg-py>=0.5.0",
#     "scipy>=1.18.1",
#     "sounddevice>=0.5.6",
# ]
# ///
import asyncio
import wave

import logfire

from animate import Stage
from play import RATE, STEPS, Band

# this is the code that runs in the sandbox
CODE = """
import math

step = 60 / 95 / 4
fur, chest, skin, red, gold = '#3a3a42', '#55505a', '#86695a', '#b5162b', '#d9b44a'


def noise(i):
    # a repeatable random number between -0.5 and 0.5
    return (math.sin(i * 12.9898) * 43758.5453) % 1 - 0.5


def shade(colour, brightness, i):
    f = brightness + noise(i) * 0.1
    return '#' + ''.join(f'{max(0, min(255, int(int(colour[k:k + 2], 16) * f))):02x}' for k in (1, 3, 5))


def polygon(points, fill):
    xy = ' '.join(f'{p[0]:.1f},{p[1]:.1f}' for p in points)
    return f'<polygon points="{xy}" fill="{fill}" stroke="{fill}" stroke-width="0.8"/>'


def lit(a, b, c, colour, i):
    # light a facet by the way it faces: the light is above, to the left and in front
    u = [b[k] - a[k] for k in range(3)]
    v = [c[k] - a[k] for k in range(3)]
    n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
    if n[2] < 0:
        n = [-x for x in n]
    facing = max(0, -0.45 * n[0] - 0.6 * n[1] + 0.66 * n[2]) / (math.sqrt(sum(x * x for x in n)) or 1)
    return polygon((a, b, c), shade(colour, 0.4 + 0.85 * facing, i))


def facets(rx, ry, colour, cx=0, cy=0, angle=0, rings=4, seed=0):
    # an ellipse cut into triangles: rings of jittered points, raised into a dome and stitched together
    cos, sin, depth = math.cos(math.radians(angle)), math.sin(math.radians(angle)), min(rx, ry)

    def point(r, theta):
        x, y = rx * r * math.cos(theta), ry * r * math.sin(theta)
        return (cx + x * cos - y * sin, cy + x * sin + y * cos, depth * math.sqrt(max(0, 1 - r * r)))

    circles = []
    for k in range(rings):
        r = 1 - k / rings
        n = max(5, int(math.pi * r * (rx + ry) / 16))
        wobble = 0.1 if k else 0.04
        circles.append([
            point(r * (1 + noise(seed * 101 + k * 37 + j) * wobble), math.tau * (j + 0.4 * noise(seed * 7 + k * 13 + j * 3)) / n)
            for j in range(n)
        ])
    circles.append([(cx, cy, depth)])

    svg, i = '', seed * 1000
    for outer, inner in zip(circles, circles[1:]):
        n, m, a, b = len(outer), len(inner), 0, 0
        while a < n or (b < m and m > 1):
            if b >= m or (a < n and (a + 1) / n <= (b + 1) / m):
                svg += lit(outer[a % n], outer[(a + 1) % n], inner[b % m], colour, i)
                a += 1
            else:
                svg += lit(outer[a % n], inner[b % m], inner[(b + 1) % m], colour, i)
                b += 1
            i += 1
    return svg


def backdrop(cols=14, rows=8):
    # the studio wall and floor, as a jittered grid of triangles, lighter towards the top
    w, h = 1040 / cols, 620 / rows
    grid = [
        [
            (-40 + c * w + (noise(r * 50 + c) * w * 0.8 if 0 < c < cols else 0),
             -40 + r * h + (noise(r * 70 + c * 3) * h * 0.8 if 0 < r < rows else 0))
            for c in range(cols + 1)
        ]
        for r in range(rows + 1)
    ]
    svg = ''
    for r in range(rows):
        for c in range(cols):
            p, q, s, t = grid[r][c], grid[r][c + 1], grid[r + 1][c], grid[r + 1][c + 1]
            for k, tri in enumerate([(p, q, s), (q, t, s)]):
                y = sum(v[1] for v in tri) / 3
                colour, brightness = ('#1c2230', 0.8) if y > 470 else ('#2a3a5c', 1.1 - y / 600)
                svg += polygon(tri, shade(colour, brightness + noise(r * 31 + c * 7 + k) * 0.3, r * 900 + c * 2 + k))
    return svg


# everything hangs from the camera, which starts close on the face, eyes shut
shape('camera', '', x=-576, y=-126, scale=2.2)
shape('backdrop', backdrop(), parent='camera')
shape('light', '<path d="M420 -20 L540 -20 L780 540 L180 540 Z" fill="#fff8e0" opacity="0.1"/>', parent='camera', opacity=0.6)
# --- next feed ---
shape('body', facets(118, 125, fur, seed=1) + facets(72, 78, chest, cy=30, rings=3, seed=2), parent='camera', x=480, y=335)
# the head pivots at the neck
head = facets(17, 17, fur, cx=-58, cy=-55, rings=2, seed=3) + facets(17, 17, fur, cx=58, cy=-55, rings=2, seed=4)
head += facets(60, 58, fur, cy=-58, seed=5) + facets(46, 24, skin, cy=-58, rings=3, seed=6)
head += '<circle cx="-19" cy="-60" r="9" fill="#fff"/><circle cx="19" cy="-60" r="9" fill="#fff"/>'
head += '<circle cx="-17" cy="-59" r="5" fill="#111"/><circle cx="17" cy="-59" r="5" fill="#111"/>'
head += '<path d="M-54 -72 L-22 -88 L0 -80 L22 -88 L54 -72 L48 -64 L0 -77 L-48 -64 Z" fill="#1d1d22"/>'
head += facets(37, 26, skin, cy=-27, rings=3, seed=7)
head += '<path d="M-14 -37 L-5 -39 L-7 -32 Z M14 -37 L5 -39 L7 -32 Z" fill="#2a1f1c"/>'
head += '<path d="M-18 -17 L-6 -13 L6 -13 L18 -17" stroke="#2a1f1c" stroke-width="3" fill="none"/>'
shape('head', head, parent='camera', x=480, y=238)
# eyelids, which open by squashing to nothing
lids = facets(13, 12, skin, cx=-19, rings=2, seed=8) + facets(13, 12, skin, cx=19, rings=2, seed=9)
lids += '<path d="M-28 2 L-19 7 L-10 2 M10 2 L19 7 L28 2" stroke="#2a1f1c" stroke-width="2.5" fill="none"/>'
shape('lids', lids, parent='head', y=-60)

# --- next feed ---
# the kit, with the crash cymbal separate so it can wobble
kit = '<g stroke="#777" stroke-width="4"><path d="M240 350 V470 M330 410 V470 M650 420 V470 M720 270 V470"/></g>'
kit += '<rect x="288" y="384" width="84" height="30" fill="#d0d0d6"/><ellipse cx="330" cy="384" rx="42" ry="10" fill="#f4f4f6"/>'
for x, y, w, h in [(425, 314, 34, 26), (535, 314, 34, 26), (650, 392, 46, 50)]:
    kit += f'<rect x="{x - w}" y="{y}" width="{2 * w}" height="{h}" fill="{red}"/>'
    kit += f'<ellipse cx="{x}" cy="{y}" rx="{w}" ry="{w // 4}" fill="#efe9dc"/>'
kit += facets(46, 6, gold, cx=240, cy=348, rings=2, seed=10) + facets(46, 6, gold, cx=240, cy=340, rings=2, seed=11)
kit += facets(72, 72, red, cx=480, cy=405, rings=2, seed=12) + facets(62, 62, '#efe9dc', cx=480, cy=405, rings=3, seed=13)
shape('kit', kit, parent='camera')
shape('crash', facets(62, 8, gold, rings=2, seed=14) + '<circle r="5" fill="#777"/>', parent='camera', x=720, y=268, rotation=-12)

# the arms rotate at the shoulder to reach a drum, and the sticks at the wrist to hit it
stick = '<path d="M0 0 L{0}48 26" stroke="#d8b26e" stroke-width="7" stroke-linecap="round"/>'
for side, sign, x in [('r', -1, 408), ('l', 1, 552)]:
    arm = facets(72, 26, fur, cx=sign * 30, cy=40, angle=math.degrees(math.atan2(80, sign * 60)), rings=3, seed=16 + sign)
    shape(f'arm_{side}', arm, parent='camera', x=x, y=288)
    shape(f'stick_{side}', stick.format('-' if sign < 0 else ''), parent=f'arm_{side}', x=sign * 60, y=80)
    shape(f'hand_{side}', facets(22, 22, chest, rings=2, seed=19 + sign), parent=f'arm_{side}', x=sign * 60, y=80)

# how far each arm turns to reach each drum: 0 is the snare for the right arm and the floor tom for the left
right = {'x': 0, 'X': 0, '1': -42, '2': -62}
left = {'x': 0, 'X': 0, '3': 62, '4': 18, '5': 0}


def strikes(side, beats, poses, lift):
    # for every hit the arm reaches for the drum while the stick lifts, then both come down on the
    # beat: two keyframes per hit, and one call for the arm and one for the stick for the whole bar
    arm, stick, last = [], [], 0
    for i, c in enumerate(beats.replace(' ', '')):
        if c in poses and i > 0:
            up = lift * (1.6 if c == 'X' else 1)
            rise, fall = (i - last - 0.5) * step, 0.5 * step
            arm.append({'rotation': poses[c] + up * 0.3, 'duration': rise, 'ease': 'power2.out'})
            arm.append({'rotation': poses[c], 'duration': fall, 'ease': 'power3.in'})
            stick.append({'rotation': up, 'duration': rise, 'ease': 'power2.out'})
            stick.append({'rotation': 0, 'duration': fall, 'ease': 'power3.in'})
            last = i
    if arm:
        move(f'arm_{side}', keyframes=arm)
        move(f'stick_{side}', keyframes=stick)


def crash_hit():
    crash('x')
    move('crash', keyframes=[{'rotation': 6, 'duration': 0.03}, {'rotation': -12, 'duration': 1.5, 'ease': 'elastic.out(1, 0.2)'}])


# --- next feed ---
chords = 'Dm C Bb C Dm C  Dm C Bb C  Dm'.split()
for n, chord in enumerate(chords):
    print(f'bar {n + 1:>2}  {chord}')
    pad(chord)

    if n < 5:
        # a lonely drum machine, and a gorilla waiting, eyes shut, breathing and swaying slowly
        kick('x... .... ..x. ....')
        snare('.... x... .... x...')
        hat('x.x. x.x. x.x. x.xx')
        if n >= 2:
            guitar(chord, 'x... .... .... ....')
        move('body', scaleY=1.02, scaleX=0.99, duration=8 * step, ease='sine.inOut', repeat=1, yoyo=True)
        if n == 0:
            # creep in on the face for four bars, keeping it in the middle of the frame
            move('camera', x=-672, y=-162, scale=2.4, duration=64 * step, ease='none')
        if n == 2:
            # a slow roll of the neck: lean one way, then the other
            move('head', keyframes=[{'rotation': -8, 'duration': 6 * step, 'ease': 'sine.inOut'}, {'rotation': 6, 'duration': 10 * step, 'ease': 'sine.inOut'}])
        else:
            # one sway a bar, side to side, never stopping
            move('head', rotation=3 if n % 2 == 0 else -3, duration=16 * step, ease='sine.inOut')
        if n == 4:
            # pull back to show the kit
            move('camera', x=0, y=0, scale=1, duration=16 * step, ease='power2.inOut')
    elif n == 5:
        # you know the one: the eyes open, and the toms go from 1, the highest, to 5, the floor
        fill = '11.2 2.33 .44. 5.5.'
        tom(fill)
        kick('.... .... .... x.x.')
        move('lids', scaleY=0, duration=0.12, ease='power2.in')
        move('head', rotation=0, duration=0.3, ease='back.out(3)')
        strikes('r', fill, right, 50)
        strikes('l', fill, left, -50)
    elif n < 10:
        # the gorilla
        kick('X... ..X. X.X. ....')
        snare('.... X... .... X...')
        hat('X.x. X.x. X.x. X.x.')
        bass(chord, 'x... ..x. x.x. ....')
        guitar(chord, 'x... .... x... ....')
        strikes('r', '.... X... .... X...', right, 50)
        strikes('l', 'X... ..X. X.X. ....', left, -45)
        # head banging, and the body squashing on every beat
        move('head', rotation=7, duration=2 * step, ease='power2.out', repeat=7, yoyo=True)
        move('body', scaleY=0.95, scaleX=1.03, duration=2 * step, ease='power2.out', repeat=7, yoyo=True)
        if n % 2 == 0:
            crash_hit()
        elif n == 7:
            tom('.... .... .... 3.45')
        else:
            tom('.... .... 11.2 2.34')
            strikes('r', '.... .... 11.2 2...', right, 50)
    else:
        # everything at once, arms up, lights up
        crash_hit()
        kick('X')
        guitar('Dm', 'x')
        bass('Dm', 'x')
        move('arm_r', rotation=135, duration=0.5, ease='back.out(2)')
        move('arm_l', rotation=-135, duration=0.5, ease='back.out(2)')
        move('light', opacity=1, duration=0.3)
        move('head', rotation=0, scale=1.1, duration=0.5, ease='elastic.out(1, 0.3)')

    # send the bar to the speakers, and move the cartoon on a bar
    await bar()
"""

# A sandbox gets 50ms of execution per feed, and drawing a gorilla out of triangles takes about that,
# so the code is fed in four parts. The session is a REPL: what one feed defines, the next can use.
PARTS = CODE.split('# --- next feed ---\n')

# the band and the stage: the only things in the sandbox that can reach the outside world
band = Band(bpm=95, wav='gorilla.wav')
stage = Stage(background='#0d0a12')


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

logfire.configure(console=False)


async def main():
    async with logfire.agent_sandboxes() as pool, pool.checkout() as session:
        for part in PARTS:
            await session.feed_run(part, external_lookup=functions)
    await band.finish()
    with wave.open('gorilla.wav') as f:
        duration = f.getnframes() / f.getframerate()
    print('rendering...')
    stage.render('gorilla.mp4', duration, audio='gorilla.wav')
    print('written gorilla.mp4')


if __name__ == '__main__':
    asyncio.run(main())
