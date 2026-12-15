"""A very small band: drum kit, synth pad, guitar, bass and a lead voice, all synthesised from scratch.

The Python twin of `src/lib.rs`. Parts are written into the current bar as 16-step patterns, then
`Band.bar()` sends the bar to the speakers and waits until the speakers are nearly out of music. The
sandbox calling it is therefore always composing one bar ahead of what the room is hearing, which
hides the latency of each call.

Set `BAND_WAV=out.wav` to write a file instead of playing, which needs no sound card. Pass `sink`
to send each bar's samples somewhere else, such as a browser, at the same pace.
"""

import asyncio
import os
import threading
import time
import wave
from collections.abc import Callable

import numpy as np
import sounddevice as sd
from scipy.signal import lfilter

RATE = 44_100
STEPS = 16
TAU = 2 * np.pi

# the same noise every run
rng = np.random.default_rng(0x2545F491)


class Band:
    def __init__(self, bpm: float, wav: str | None = None, sink: Callable[[np.ndarray], None] | None = None):
        """Plays through the speakers, writes to `wav` (or `$BAND_WAV`), or hands each bar to `sink`."""
        # samples in one 16th note
        self.step = int(RATE * 60 / bpm / 4)
        # the bar being written, plus whatever is still ringing from earlier bars
        self.mix = np.zeros(0)
        # when the first bar reached the speakers, and how many samples have been sent since
        self.started: float | None = None
        self.sent = 0

        self.wav_path = None if sink else wav or os.environ.get('BAND_WAV')
        self.sink = sink
        self.recorded: list[np.ndarray] = []
        # samples waiting for the sound card, which reads them from another thread
        self.queue = np.zeros(0, dtype=np.float32)
        self.lock = threading.Lock()
        # parts can be written from several threads at once, when an agent calls them concurrently
        self.mix_lock = threading.Lock()
        self.stream = None
        if not self.wav_path and not sink:
            self.stream = sd.OutputStream(samplerate=RATE, channels=1, dtype='float32', callback=self._play)
            self.stream.start()

    # `beats` is one bar of 16th notes, four beats of four, with spaces between beats ignored: `.` is
    # a rest, `x` a hit and `X` a loud one. Toms use digits instead, `1` (high) to `5` (floor). A short
    # pattern is filled out with rests.

    def tempo(self, bpm: float) -> None:
        """Sets the tempo in beats per minute. Call it before the first bar."""
        self.step = int(RATE * 60 / bpm / 4)

    def kick(self, beats: str) -> None:
        """Kick drum in the current bar, e.g. `kick(beats='x... .... ..x. ....')`."""
        self.drum('kick', beats)

    def snare(self, beats: str) -> None:
        """Snare in the current bar: `x` a drum-machine snare, `X` a big gated 80s one."""
        self.drum('snare', beats)

    def hat(self, beats: str) -> None:
        """Closed hi-hat in the current bar."""
        self.drum('hat', beats)

    def tom(self, beats: str) -> None:
        """Toms in the current bar: digits `1` (highest) to `5` (floor tom) instead of `x`."""
        self.drum('tom', beats)

    def crash(self, beats: str) -> None:
        """Crash cymbal in the current bar, usually just `crash(beats='x')` on the first beat."""
        self.drum('crash', beats)

    def drum(self, name: str, beats: str) -> None:
        for i, c in steps(beats):
            loud = c.isupper()
            match name, c:
                case _, '.':
                    continue
                case 'kick', _:
                    sound, gain = kick(), 0.9 if loud else 0.8
                case 'snare', _:
                    sound, gain = snare(loud), 0.6 if loud else 0.35
                case 'hat', _:
                    sound, gain = hat(), 0.5 if loud else 0.3
                case 'crash', _:
                    sound, gain = crash(), 0.6
                case 'tom', '1' | '2' | '3' | '4' | '5':
                    sound, gain = tom(int(c) - 1), 0.5
                case _:
                    continue
            self._add(i * self.step, sound, gain)

    def pad(self, chord: str) -> None:
        """Holds a synth chord (`Dm`, `C`, `Bb`...) for the whole bar, fading into the next one."""
        root, third = parse_chord(chord)
        bar = self.step * STEPS
        release = RATE * 8 // 10
        t = np.arange(bar + release) / RATE
        sound = np.zeros_like(t)
        for semitone in [root - 12, root, root + third, root + 7, root + 12]:
            # two saws a few cents apart, which is most of what makes a pad sound like a pad
            for detune in [0.996, 1.004]:
                sound += saw(t * pitch(semitone) * detune)
        sound = lowpass(lowpass(sound, 900), 900)
        i = np.arange(len(sound))
        fade_in = np.minimum(i / (RATE * 0.35), 1)
        fade_out = np.minimum((len(sound) - i) / release, 1)
        self._add(0, sound * fade_in * fade_out, 0.045)

    def guitar(self, chord: str, beats: str) -> None:
        """Plays a power chord on the root of `chord`: `x` lets it ring, `o` is a short muted chug."""
        root, _ = parse_chord(chord)
        for i, c in steps(beats):
            if c in 'xX':
                seconds, damping = 2.2, 0.997
            elif c == 'o':
                seconds, damping = 0.16, 0.96
            else:
                continue
            length = int(seconds * RATE)
            sound = np.zeros(length)
            # root, fifth and octave, strummed a few milliseconds apart
            for string, semitone in enumerate([root - 24, root - 17, root - 12]):
                offset = string * RATE // 150
                sound[offset:] += pluck(pitch(semitone), length - offset, damping)
            # an overdriven amp, then a speaker cabinet that loses the fizz
            sound = lowpass(np.tanh(sound * 6), 3200)
            self._add(i * self.step, fade_out(sound, RATE // 20), 0.13)

    def bass(self, chord: str, beats: str) -> None:
        """Plays the root of `chord` on the bass on every hit."""
        root, _ = parse_chord(chord)
        freq = pitch(root - 24)
        t = seconds(0.45)
        sound = lowpass((saw(t * freq) + np.sin(TAU * freq * t)) * np.exp(-t / 0.3), 500)
        sound = fade_out(sound, RATE // 50)
        for i, c in steps(beats):
            if c != '.':
                self._add(i * self.step, sound, 0.3)

    def lead(self, beats: str) -> None:
        """A soft lead voice for the melody, e.g. `lead(beats='E5 - - -  D5 - C5 -  B4 - - -  . . . .')`.

        `beats` is 16 space-separated 16th notes: a note name (`C4` is middle C, `F#5`, `Bb4`),
        `-` to hold the note before it, or `.` for a rest.
        """
        tokens = (beats.split() + ['.'] * STEPS)[:STEPS]
        for i, token in enumerate(tokens):
            semitone = parse_note(token)
            if semitone is None:
                continue
            held = 1
            while i + held < STEPS and tokens[i + held] == '-':
                held += 1
            self._add(i * self.step, voice(pitch(semitone), held * self.step), 0.16)

    async def bar(self) -> None:
        """Sends the bar to the speakers, then waits until it is about to start playing."""
        bar = self.step * STEPS
        self._send(bar)
        # keep one bar queued: enough to hide a slow call, not so much that the music runs ahead
        await self._wait(bar / RATE)

    async def finish(self) -> None:
        """Lets the last notes ring out, and waits for the speakers to finish."""
        self._send(len(self.mix))
        await self._wait(0)
        if self.stream:
            while len(self.queue):
                await asyncio.sleep(0.05)
            await asyncio.sleep(self.stream.latency)
            self.stream.close()
        elif self.wav_path:
            write_wav(self.wav_path, np.concatenate(self.recorded))

    def _add(self, at: int, sound: np.ndarray, gain: float) -> None:
        with self.mix_lock:
            if len(self.mix) < at + len(sound):
                self.mix = np.pad(self.mix, (0, at + len(sound) - len(self.mix)))
            self.mix[at : at + len(sound)] += sound * gain

    def _send(self, length: int) -> None:
        with self.mix_lock:
            if len(self.mix) < length:
                self.mix = np.pad(self.mix, (0, length - len(self.mix)))
            # tanh is a soft limiter, for the odd peak: the mix itself should stay below full scale
            samples = np.tanh(self.mix[:length] * 0.8).astype(np.float32)
            self.mix = self.mix[length:]
        self.sent += length
        if (self.stream or self.sink) and self.started is None:
            self.started = time.monotonic()
        if self.stream:
            with self.lock:
                self.queue = np.concatenate([self.queue, samples])
        elif self.sink:
            self.sink(samples)
        else:
            self.recorded.append(samples)

    async def _wait(self, keep: float) -> None:
        """Sleeps until only `keep` seconds of music are left in the queue."""
        if self.started is not None:
            queued_until = self.started + self.sent / RATE
            await asyncio.sleep(max(queued_until - time.monotonic() - keep, 0))

    def _play(self, out: np.ndarray, frames: int, _time, _status) -> None:
        """Called by the sound card, on its own thread, whenever it wants more samples."""
        with self.lock:
            chunk, self.queue = self.queue[:frames], self.queue[frames:]
        out[: len(chunk), 0] = chunk
        out[len(chunk) :] = 0


def steps(beats: str) -> list[tuple[int, str]]:
    """The 16 steps of a pattern, with their positions."""
    return list(enumerate([c for c in beats if not c.isspace()][:STEPS]))


def parse_chord(chord: str) -> tuple[int, int]:
    """`Dm` -> (semitones of the root above C4, semitones from root to third)."""
    root = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}.get(chord[:1], 0)
    if chord[1:2] == '#':
        root += 1
    elif chord[1:2] == 'b':
        root -= 1
    # keep everything within a few semitones of C, so Bb sits below D rather than above it
    if root > 6:
        root -= 12
    return root, 3 if chord.endswith('m') else 4


def parse_note(note: str) -> int | None:
    """`F#5` -> semitones above middle C, or `None` for anything that isn't a note."""
    letter, accidental, octave = note[:1], note[1:-1], note[-1:]
    if letter not in 'CDEFGAB' or not letter or accidental not in ('', '#', 'b') or not octave.isdigit():
        return None
    root = {'C': 0, 'D': 2, 'E': 4, 'F': 5, 'G': 7, 'A': 9, 'B': 11}[letter]
    return root + {'': 0, '#': 1, 'b': -1}[accidental] + 12 * (int(octave) - 4)


def pitch(semitone: int) -> float:
    """Frequency of the note `semitone` semitones above middle C."""
    return 261.63 * 2 ** (semitone / 12)


def seconds(length: float) -> np.ndarray:
    """The time of each sample in a sound `length` seconds long."""
    return np.arange(int(length * RATE)) / RATE


def saw(cycles: np.ndarray) -> np.ndarray:
    return 2 * (cycles % 1) - 1


def noise(length: int) -> np.ndarray:
    return rng.uniform(-1, 1, length)


def voice(freq: float, length: int) -> np.ndarray:
    """A pure, breathy tone, somewhere between a flute and a choirboy, held for `length` samples."""
    release = RATE // 4
    t = np.arange(length + release) / RATE
    # a slow vibrato that only starts once the note has settled
    vibrato = 1 + 0.004 * np.sin(TAU * 5 * t) * np.clip((t - 0.2) / 0.3, 0, 1)
    phase = np.cumsum(TAU * freq * vibrato / RATE)
    sound = np.sin(phase) + 0.25 * np.sin(2 * phase) + 0.08 * np.sin(3 * phase)
    sound += lowpass(noise(len(t)), 3000) * 0.05
    attack = np.minimum(t / 0.04, 1)
    decay = np.clip((length + release - np.arange(len(t))) / release, 0, 1) ** 2
    return sound * attack * decay


def kick() -> np.ndarray:
    """A sine that drops from a thump to a rumble, with a click on the front so small speakers hear it."""
    t = seconds(0.4)
    phase = np.cumsum(TAU * (48 + 160 * np.exp(-t / 0.035)) / RATE)
    return np.sin(phase) * np.exp(-t / 0.16) + 0.4 * np.sin(TAU * 1800 * t) * np.exp(-t / 0.004)


def snare(big: bool) -> np.ndarray:
    """The drum-machine snare of the intro: a short tone with a little noise for the wires.

    The `big` one is the 1981 trick: a drum in a huge room, cut off dead by a gate.
    """
    length, gate = (0.4, 0.26) if big else (0.16, 0.14)
    t = seconds(length)
    # the room is noise with the top taken off: a boom, where unfiltered noise would be a hiss
    room = noise(len(t))
    wires = lowpass(room, 4500 if big else 7000)
    room = highpass(lowpass(lowpass(room, 1500), 1500), 250)
    skin = np.sin(TAU * 185 * t) + 0.6 * np.sin(TAU * 330 * t)
    sound = skin * np.exp(-t / 0.07) + wires * np.exp(-t / 0.05)
    if big:
        sound += room * 2.2 * (0.6 * np.exp(-t / 0.12) + 0.4)
    return gated(sound, gate)


def tom(which: int) -> np.ndarray:
    """Concert toms, high (0) to floor (4), with the same gated room as the big snare."""
    freq = [196, 155, 123, 98, 82][which]
    t = seconds(0.45)
    phase = np.cumsum(TAU * freq * (1 + 0.7 * np.exp(-t / 0.03)) / RATE)
    room = lowpass(noise(len(t)), 1400)
    body = np.sin(phase) + 0.35 * np.sin(2 * phase)
    sound = body * (0.55 * np.exp(-t / 0.22) + 0.45) + room * (0.5 * np.exp(-t / 0.1) + 0.5)
    return gated(sound, 0.34)


def hat() -> np.ndarray:
    """A closed hi-hat: a short tick of `metal`, with only a trace of noise."""
    t = seconds(1 / 14)
    return highpass(metal(t, 0.15), 7000) * np.exp(-t / 0.022)


def crash() -> np.ndarray:
    """A crash cymbal: the same metal, lower, noisier and left to ring."""
    t = seconds(2)
    sound = highpass(metal(t, 0.3), 3500) * (0.7 * np.exp(-t / 0.45) + 0.3 * np.exp(-t / 0.05))
    return fade_out(sound, RATE // 10)


def metal(t: np.ndarray, noisiness: float) -> np.ndarray:
    """What a cymbal is made of: six square waves at frequencies that share no harmonics, so they
    clang rather than sing. This is how the drum machines of the time did it. Plain white noise
    has no pitch at all and just sounds like hiss.
    """
    squares = sum(np.where((t * f * 8) % 1 < 0.5, 1.0, -1.0) for f in [205.3, 304.4, 369.6, 522.7, 540.0, 800.0])
    return squares / 6 * (1 - noisiness) + noise(len(t)) * noisiness


def pluck(freq: float, length: int, damping: float) -> np.ndarray:
    """A plucked string by Karplus-Strong: a burst of noise going round a delay line one period long,
    averaged a little on each lap so the high harmonics die first, as they do on a real string.
    """
    lap = lowpass(noise(int(RATE / freq)), 2500)
    laps = [lap]
    for _ in range(length // len(lap)):
        # each sample is the average of the two below it on the previous lap; the last one wraps
        # round to the first sample of this lap
        next_lap = damping * 0.5 * (lap + np.roll(lap, -1))
        next_lap[-1] = damping * 0.5 * (lap[-1] + next_lap[0])
        laps.append(lap := next_lap)
    return np.concatenate(laps)[:length]


def lowpass(sound: np.ndarray, cutoff: float) -> np.ndarray:
    """One-pole low-pass filter."""
    k = 1 - np.exp(-TAU * cutoff / RATE)
    return lfilter([k], [1, k - 1], sound)


def highpass(sound: np.ndarray, cutoff: float) -> np.ndarray:
    """One-pole high-pass filter: whatever the low-pass leaves out."""
    return sound - lowpass(sound, cutoff)


def fade_out(sound: np.ndarray, length: int) -> np.ndarray:
    """Fades out the last `length` samples."""
    length = min(length, len(sound))
    sound[len(sound) - length :] *= 1 - np.arange(length) / length
    return sound


def gated(sound: np.ndarray, seconds: float) -> np.ndarray:
    """A noise gate: full volume until `seconds`, then silence 20ms later."""
    return fade_out(sound[: int(seconds * RATE) + RATE // 50].copy(), RATE // 50)


def write_wav(path: str, samples: np.ndarray) -> None:
    """Writes mono 16-bit PCM."""
    with wave.open(path, 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes((np.clip(samples, -1, 1) * 32767).astype('<i2').tobytes())
