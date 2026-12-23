"""Subtractive synthesizers that follow the voice's pitch and loudness."""

import numpy as np
from scipy.signal import sosfilt

from . import features as ft
from .player import Reverb

HOP, SR = ft.HOP, ft.SR
SUB = 96  # filter settings change every 2 ms

# saws: detune in cents. sub: level of a square one octave down.
# cutoff: base Hz, env: octaves added at each note start, bright: octaves added by singing louder.
PRESETS = {
    "synth-lead": dict(saws=(-7, 7, 0), sub=0.25, octave=0, cutoff=900, env=1.6, bright=2.2, q=1.4, decay=0.35,
                       attack=0.006, release=0.18, glide=0.035, wet=0.14, echo=0.22, median=64),
    "synth-pad": dict(saws=(-14, -9, -4, 0, 5, 9, 13), sub=0.15, octave=0, cutoff=700, env=0.6, bright=1.8, q=0.8,
                      decay=1.2, attack=0.12, release=0.9, glide=0.05, wet=0.3, echo=0.1, median=60),
    "synth-bass": dict(saws=(-4, 4), sub=0.8, octave=0, cutoff=220, env=2.4, bright=1.6, q=1.8, decay=0.22,
                       attack=0.004, release=0.09, glide=0.03, wet=0.03, echo=0.0, median=38),
    "synth-pluck": dict(saws=(-6, 6, 0), sub=0.2, octave=0, cutoff=350, env=3.8, bright=1.2, q=1.2, decay=0.14,
                        attack=0.003, release=0.35, glide=0.0, wet=0.2, echo=0.28, median=64, fade=1.3),
}


def _saw(phase, step):
    """Band-limited sawtooth (PolyBLEP)."""
    y = 2 * phase - 1
    a = phase < step
    t = phase / step
    y = np.where(a, y - (2 * t - t * t - 1), y)
    t = (phase - 1) / step
    return np.where(phase > 1 - step, y - (t * t + 2 * t + 1), y)


def _lowpass(freq, q):
    """Two cascaded resonant low-pass sections."""
    w = 2 * np.pi * min(freq, 0.42 * SR) / SR
    out = []
    for quality in (0.6, q):
        al, c = np.sin(w) / (2 * quality), np.cos(w)
        b = np.array([(1 - c) / 2, 1 - c, (1 - c) / 2])
        out.append(np.r_[b, 1 + al, -2 * c, 1 - al] / (1 + al))
    return np.array(out)


class Synth:
    kind = "notes"

    def __init__(self, preset):
        self.p = PRESETS[preset]
        self.meta = {"midi_median": self.p["median"]}
        rng = np.random.default_rng(3)
        n = len(self.p["saws"])
        self.phase = rng.random(n + 1)
        self.detune = 2 ** (np.array(self.p["saws"]) / 1200)
        spread = np.linspace(-0.8, 0.8, n) if n > 1 else np.zeros(1)
        self.pan = np.stack([np.cos((spread + 1) * np.pi / 4), np.sin((spread + 1) * np.pi / 4)], 1)
        self.zi = np.zeros((2, 2, 2))  # sections, state, channels
        self.key, self.pitch, self.velocity = None, None, 0.7
        self.env, self.filter_env, self.level, self.wanted = 0.0, 0.0, 0.5, 0.5
        self.octaves, self.gain = None, 0.0
        self.room = Reverb(wet=self.p["wet"])
        self.echo = np.zeros((int(0.36 * SR) // HOP, HOP, 2), np.float32)
        self.t = 0

    def on(self, note, velocity):
        if self.key is None and self.env < 0.05:
            self.pitch = float(note)  # no glide out of silence
        self.key, self.velocity, self.filter_env = note, velocity, 1.0
        self.wanted = velocity

    def off(self, note):
        if self.key == note:
            self.key = None

    def render(self, pitch=None, level=None):
        p = self.p
        goal = self.pitch if self.key is None else (self.key if pitch is None else pitch)
        if goal is None:
            goal = 60.0
        start = goal if self.pitch is None else self.pitch
        k = 1.0 if not p["glide"] else 1 - np.exp(-HOP / SR / p["glide"])
        self.pitch = start + (goal - start) * k
        f = ft.midi_to_hz(np.linspace(start, self.pitch, HOP, endpoint=False))[:, None]
        rates = np.concatenate([f * self.detune, f / 2], axis=1) / SR
        phase = self.phase + np.cumsum(rates, axis=0)
        self.phase = phase[-1] % 1
        phase = phase % 1
        n = len(self.detune)
        saws = _saw(phase[:, :n], rates[:, :n]) @ self.pan / np.sqrt(n)
        square = _saw(phase[:, n], rates[:, n]) - _saw((phase[:, n] + 0.5) % 1, rates[:, n])
        dry = saws + p["sub"] * 0.5 * square[:, None]

        if level is not None:  # through consonants, keep the last level
            self.wanted = level
        self.level += (self.wanted - self.level) * 0.15
        out = np.empty((HOP, 2))
        env = np.empty(HOP)
        seconds = SUB / SR
        for i in range(0, HOP, SUB):
            gate = 1.0 if self.key is not None else 0.0
            rate = p["attack"] if gate else p["release"] / 4
            before = self.env
            self.env += (gate - self.env) * (1 - np.exp(-seconds / rate))
            env[i : i + SUB] = np.linspace(before, self.env, SUB)
            self.filter_env *= np.exp(-seconds / p["decay"])
            target = p["env"] * self.filter_env * (0.4 + 0.6 * self.velocity) + p["bright"] * (self.level - 0.4)
            target += ((self.pitch - 60) / 12) * 0.4
            # Gliding the cutoff over a few milliseconds keeps note starts free of clicks.
            self.octaves = target if self.octaves is None else self.octaves + (target - self.octaves) * 0.35
            sos = _lowpass(p["cutoff"] * 2**self.octaves, p["q"])
            out[i : i + SUB], self.zi = sosfilt(sos, dry[i : i + SUB], axis=0, zi=self.zi)
        gain = 0.35 * (0.35 + 0.65 * self.level)
        if p.get("fade"):  # plucks die away even while the note is held
            gain *= p["fade"] * self.filter_env**0.35 + 0.02
        ramp = np.linspace(self.gain, gain, HOP)
        self.gain = gain
        y = np.tanh(out * (env * ramp)[:, None] * 1.6) / 1.3
        if p["echo"]:
            slot = self.t % len(self.echo)
            delayed = self.echo[slot].copy()
            self.echo[slot] = (y + 0.35 * delayed)[:, ::-1]  # ping-pong
            y = y + p["echo"] * delayed
            self.t += 1
        return self.room.process(y.astype(np.float32))
