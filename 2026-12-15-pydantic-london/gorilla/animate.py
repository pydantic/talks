"""A tiny animation stage: shapes made of SVG, moved with GSAP-style tweens, rendered to video.

Each shape is an SVG fragment drawn around its own origin, which is the point it rotates and scales
about. Shapes can hang from a parent, and are drawn in the order they were added. `move()` works like
GSAP's `gsap.to()`, `advance()` moves the clock on a scene at a time, and `render()` draws every
frame with resvg and encodes them with ffmpeg.
"""

import math
import re
import subprocess
from collections import defaultdict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import resvg_py

# the properties a shape has, and their starting values
PROPS = {'x': 0.0, 'y': 0.0, 'rotation': 0.0, 'scale': 1.0, 'scaleX': 1.0, 'scaleY': 1.0, 'opacity': 1.0}


@dataclass
class Tween:
    start: float
    duration: float
    to: float
    ease: Callable[[float], float]
    repeat: int = 0
    yoyo: bool = False
    # the value when the tween starts, worked out once every tween is known
    begin: float = 0.0

    def at(self, t: float) -> float:
        cycles = self.repeat + 1
        elapsed = (t - self.start) / self.duration if self.duration > 0 else cycles
        cycle, progress = (self.repeat, 1.0) if elapsed >= cycles else divmod(elapsed, 1)
        if self.yoyo and cycle % 2:
            progress = 1 - progress
        return self.begin + (self.to - self.begin) * self.ease(progress)


@dataclass
class Shape:
    svg: str
    parent: str | None
    props: dict[str, float]
    tweens: dict[str, list[Tween]] = field(default_factory=lambda: defaultdict(list))


class Stage:
    def __init__(self, width: int = 960, height: int = 540, background: str = '#000', fps: int = 30):
        self.width, self.height, self.background, self.fps = width, height, background, fps
        self.shapes: dict[str, Shape] = {}
        # the start of the current scene: `at` in `move()` counts from here
        self.time = 0.0

    def shape(self, id: str, svg: str, parent: str | None = None, **props: float) -> None:
        """Adds a shape: `svg` is drawn around (0, 0), which is where it rotates and scales about."""
        if parent is not None and parent not in self.shapes:
            raise ValueError(f'unknown parent {parent!r}')
        self.shapes[id] = Shape(svg, parent, PROPS | check_props(props))

    def move(
        self,
        id: str,
        duration: float = 0.5,
        ease: str = 'power1.inOut',
        at: float = 0,
        repeat: int = 0,
        yoyo: bool = False,
        keyframes: list[dict] | None = None,
        **props: float,
    ) -> None:
        """Tweens a shape's properties to new values, like GSAP's `gsap.to()`.

        `at` is when it starts, in seconds from the start of the scene. `keyframes` is a list of
        steps played one after another, each with its own properties and optional `duration` and `ease`.
        """
        if id not in self.shapes:
            raise ValueError(f'unknown shape {id!r}')
        start = self.time + at
        for frame in keyframes or [{'duration': duration, 'ease': ease, **props}]:
            frame = dict(frame)
            step = float(frame.pop('duration', duration))
            curve = frame.pop('ease', ease)
            self.tween(id, start, step, check_props(frame), curve, repeat, yoyo)
            start += step * (repeat + 1)

    def tween(
        self, id: str, start: float, duration: float, props: dict[str, float], ease: str, repeat: int, yoyo: bool
    ):
        """Adds one tween, starting `start` seconds from the beginning: each keyframe is one of these."""
        curve = parse_ease(ease)
        for name, value in props.items():
            self.shapes[id].tweens[name].append(Tween(start, duration, value, curve, repeat, yoyo))

    def advance(self, seconds: float) -> None:
        """Moves on to the next scene."""
        self.time += seconds

    def render(self, path: str, duration: float, audio: str | None = None) -> None:
        """Draws `duration` seconds of frames and encodes them, with `audio` if given, into `path`."""
        self.prepare()
        cmd = ['ffmpeg', '-y', '-loglevel', 'error', '-f', 'image2pipe', '-framerate', str(self.fps), '-i', '-']
        if audio:
            cmd += ['-i', audio, '-c:a', 'aac']
        cmd += ['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', path]
        times = [i / self.fps for i in range(math.ceil(duration * self.fps))]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as ffmpeg, ThreadPoolExecutor() as pool:
            for png in pool.map(lambda t: resvg_py.svg_to_bytes(svg_string=self.frame(t)), times):
                ffmpeg.stdin.write(png)
            ffmpeg.stdin.close()
        if ffmpeg.returncode:
            raise RuntimeError(f'ffmpeg failed with exit code {ffmpeg.returncode}')

    def prepare(self) -> None:
        """Works out where each tween starts from, once every tween is known."""
        for shape in self.shapes.values():
            for name, tweens in shape.tweens.items():
                tweens.sort(key=lambda tw: tw.start)
                for i, tween in enumerate(tweens):
                    tween.begin = value(shape.props[name], tweens[:i], tween.start)

    def frame(self, t: float) -> str:
        """The whole stage at time `t`, as an SVG document."""
        children = defaultdict(list)
        for id, shape in self.shapes.items():
            children[shape.parent].append(id)

        def draw(id: str) -> str:
            shape = self.shapes[id]
            v = {name: value(base, shape.tweens.get(name, []), t) for name, base in shape.props.items()}
            transform = (
                f'translate({v["x"]:.2f} {v["y"]:.2f}) rotate({v["rotation"]:.2f}) '
                f'scale({v["scale"] * v["scaleX"]:.4f} {v["scale"] * v["scaleY"]:.4f})'
            )
            inner = shape.svg + ''.join(draw(child) for child in children[id])
            return f'<g transform="{transform}" opacity="{min(max(v["opacity"], 0), 1):.3f}">{inner}</g>'

        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{self.width}" height="{self.height}">'
            f'<rect width="100%" height="100%" fill="{self.background}"/>'
            f'{"".join(draw(id) for id in children[None])}</svg>'
        )


def value(base: float, tweens: list[Tween], t: float) -> float:
    """A property's value at `t`: the latest tween to have started wins."""
    for tween in tweens:
        if tween.start > t:
            break
        base = tween.at(t)
    return base


def check_props(props: dict) -> dict[str, float]:
    unknown = set(props) - set(PROPS)
    if unknown:
        raise ValueError(f'unknown properties {sorted(unknown)}, use {list(PROPS)}')
    return {name: float(v) for name, v in props.items()}


def bounce_out(p: float) -> float:
    for edge, centre, top in [(1 / 2.75, 0, 0), (2 / 2.75, 1.5, 0.75), (2.5 / 2.75, 2.25, 0.9375)]:
        if p < edge:
            p -= centre / 2.75
            return 7.5625 * p * p + top
    p -= 2.625 / 2.75
    return 7.5625 * p * p + 0.984375


def elastic_out(p: float, amplitude: float = 1, period: float = 0.3) -> float:
    amplitude = max(amplitude, 1)
    shift = period / math.tau * math.asin(1 / amplitude)
    return amplitude * 2 ** (-10 * p) * math.sin((p - shift) * math.tau / period) + 1


def parse_ease(name: str) -> Callable[[float], float]:
    """A GSAP ease, such as `power2.out`, `back.out(1.7)`, `elastic.out(1, 0.3)`, `bounce.out` or `steps(4)`."""
    match = re.fullmatch(r'(\w+)(?:\.(in|out|inOut))?(?:\(([\d.,\s]*)\))?', name)
    if not match:
        raise ValueError(f'unknown ease {name!r}')
    base, kind, args = match.group(1), match.group(2) or 'out', match.group(3)
    a = [float(x) for x in args.split(',')] if args else []
    curves: dict[str, Callable[[float], float]] = {
        'none': lambda p: p,
        'linear': lambda p: p,
        'power1': lambda p: p**2,
        'power2': lambda p: p**3,
        'power3': lambda p: p**4,
        'power4': lambda p: p**5,
        'sine': lambda p: 1 - math.cos(p * math.pi / 2),
        'expo': lambda p: 0 if p == 0 else 2 ** (10 * (p - 1)),
        'circ': lambda p: 1 - math.sqrt(1 - p * p),
        'back': lambda p: p * p * (((a[0] if a else 1.70158) + 1) * p - (a[0] if a else 1.70158)),
        'elastic': lambda p: 1 - elastic_out(1 - p, *a),
        'bounce': lambda p: 1 - bounce_out(1 - p),
    }
    if base == 'steps':
        n = int(a[0]) if a else 1
        return lambda p: math.floor(p * n) / n if p < 1 else 1
    if base not in curves:
        raise ValueError(f'unknown ease {name!r}, use one of {list(curves)} or steps(n)')
    ease_in = curves[base]
    if kind == 'in':
        return ease_in
    if kind == 'out':
        return lambda p: 1 - ease_in(1 - p)
    return lambda p: ease_in(2 * p) / 2 if p < 0.5 else 1 - ease_in(2 - 2 * p) / 2
