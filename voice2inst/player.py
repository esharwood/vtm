"""Plays recorded notes (piano, guitar, drums) and adds a little room."""

import io
import json

import numpy as np
import soundfile as sf

from . import features as ft

HOP = ft.HOP


def save_bank(path, notes, meta):
    """notes: dicts with audio (n, 2), pitch, velocity 0..1."""
    data = {}
    for i, n in enumerate(notes):
        buf = io.BytesIO()
        sf.write(buf, np.clip(n["audio"], -1, 1), ft.SR, format="OGG", subtype="VORBIS", compression_level=0.3)
        data[f"audio{i}"] = np.frombuffer(buf.getvalue(), np.uint8)
    index = [{"pitch": n["pitch"], "velocity": n["velocity"]} for n in notes]
    np.savez(path, meta=np.array(json.dumps({**meta, "notes": index})), **data)


def load_bank(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        notes = []
        for i, n in enumerate(meta.pop("notes")):
            audio, _ = sf.read(io.BytesIO(z[f"audio{i}"].tobytes()), dtype="float32", always_2d=True)
            notes.append({**n, "audio": audio})
    return NotePlayer(notes, meta), meta


class Reverb:
    """Streaming stereo convolution with a synthetic room."""

    def __init__(self, seconds=1.4, wet=0.12, seed=1):
        n = int(seconds * 100)
        rng = np.random.default_rng(seed)
        t = np.arange(n * HOP) / ft.SR
        ir = rng.normal(size=(n * HOP, 2)) * np.exp(-6.9 * t / seconds)[:, None]
        # Real rooms lose their highs first and bring little low end back.
        spec = np.fft.rfft(ir, axis=0)
        f = np.fft.rfftfreq(len(ir), 1 / ft.SR)[:, None]
        ir = np.fft.irfft(spec * (f / (f + 250)) / (1 + (f / 4500) ** 2), len(ir), axis=0)
        ir[: int(0.012 * ft.SR)] = 0
        ir *= wet / np.sqrt((ir**2).sum(0))
        self.h = np.fft.rfft(ir.reshape(n, HOP, 2), 2 * HOP, axis=1).astype(np.complex64)
        self.x = np.zeros_like(self.h)
        self.i, self.tail = 0, np.zeros((HOP, 2), np.float32)

    def process(self, y):
        self.x[self.i] = np.fft.rfft(y, 2 * HOP, axis=0)
        order = (self.i - np.arange(len(self.h))) % len(self.h)
        out = np.fft.irfft(np.einsum("nfc,nfc->fc", self.x[order], self.h), 2 * HOP, axis=0)
        self.i = (self.i + 1) % len(self.h)
        wet, self.tail = out[:HOP] + self.tail, out[HOP:]
        return y + wet.astype(np.float32)


class _Playing:
    def __init__(self, audio, rate, gain, key):
        self.audio, self.rate, self.gain, self.key = audio, rate, gain, key
        self.pos, self.level, self.fall = 0.0, 1.0, 1.0


class NotePlayer:
    """on() and off() start and damp notes; render() returns the next block."""

    kind = "notes"

    def __init__(self, notes, meta):
        self.notes, self.meta = notes, meta
        self.pitches = np.array([n["pitch"] for n in notes])
        self.release = meta.get("release", 0.3)
        self.playing = []
        self.room = Reverb(wet=meta.get("wet", 0.12))

    def on(self, note, velocity):
        """velocity 0..1"""
        gap = np.abs(self.pitches - note)
        near = np.flatnonzero(gap <= gap.min() + 0.3)
        pick = self.notes[min(near, key=lambda i: abs(self.notes[i]["velocity"] - velocity))]
        # Recordings are stored at equal peak level, so loudness is set here.
        gain = 10 ** (-(1 - velocity) * self.meta.get("range_db", 18) / 20)
        self.playing.append(_Playing(pick["audio"], 2 ** ((note - pick["pitch"]) / 12), gain, note))

    def off(self, note):
        for p in self.playing:
            if p.key == note and p.fall == 1.0:
                p.fall = 10 ** (-3 * HOP / ft.SR / self.release)

    def render(self, pitch=None, level=None):
        out = np.zeros((HOP, 2), np.float32)
        for p in self.playing:
            positions = p.pos + p.rate * np.arange(HOP)
            i = positions.astype(np.int64)
            keep = i < len(p.audio) - 2
            i, t = i[keep], (positions[keep] - i[keep]).astype(np.float32)[:, None]
            y = p.audio[i] * (1 - t) + p.audio[i + 1] * t
            if p.rate != 1.0 and len(i):
                a, b, c, d = p.audio[np.maximum(i - 1, 0)], p.audio[i], p.audio[i + 1], p.audio[np.minimum(i + 2, len(p.audio) - 1)]
                y = ((0.5 * (d - a) + 1.5 * (b - c)) * t + a - 2.5 * b + 2 * c - 0.5 * d) * t * t + 0.5 * (c - a) * t + b
            env = np.linspace(p.level, p.level * p.fall, HOP, dtype=np.float32)[: len(y), None]
            out[: len(y)] += y * env * p.gain
            p.pos += p.rate * HOP
            p.level *= p.fall
        self.playing = [p for p in self.playing if p.level > 1e-3 and p.pos < len(p.audio) - 2]
        return self.room.process(out)
