"""An instrument that plays real recordings, bent to follow the voice.

Each recorded note is stored with its own pitch and level curves. Playback
divides those out and applies the singer's instead, moving between notes with
phase-aligned crossfades.
"""

import io
import json

import numpy as np
import soundfile as sf

from . import features as ft

MAX_SECONDS = 5.0
PEEK = 1024


def _smooth(x, n):
    n = min(n, len(x))
    pad = np.pad(x, (n // 2, n - 1 - n // 2), mode="edge")
    return np.convolve(pad, np.ones(n) / n, "valid")


def split_notes(midi, voiced):
    """Yield (start, end) frame ranges that each hold one steady note."""
    start, gap = None, 0
    for i in range(len(midi) + 1):
        ok = i < len(midi) and voiced[i]
        if ok and start is not None:
            ref = np.median(midi[max(start, i - 40) : i][voiced[max(start, i - 40) : i]])
            if abs(midi[i] - ref) > 0.8:
                gap += 1
            else:
                gap = 0
        elif start is not None:
            gap += 1
        if start is not None and (gap > 3 or i == len(midi)):
            yield start, i - gap + 1 if i < len(midi) else i
            start, gap = (i if ok else None), 0
        elif start is None and ok:
            start, gap = i, 0


def build(files, per_note=3):
    """Cut recordings into notes. Returns (notes, meta) ready for save()."""
    from .train import prepare_each

    notes = []
    recordings, meta = prepare_each(files)
    for x, midi, loud, voiced in recordings:
        for a, b in split_notes(midi, voiced):
            if b - a < 40:
                continue
            level = float(np.median(loud[a:b]))
            strong = np.flatnonzero(loud[a:b] > level - 10)
            a, b = a + strong[0], a + strong[-1] + 1
            b = min(b, a + int(MAX_SECONDS * ft.SR / ft.HOP))
            if b - a < 40 or level < meta["loud_lo"] - 6:
                continue
            # Frames look back in time, so curves are read about one frame ahead.
            idx = np.clip(np.arange(a, b) + 1, a, b - 1)
            curve = _smooth(midi[idx], 3)
            curve = np.clip(curve, np.median(curve) - 0.8, np.median(curve) + 0.8)
            ref = np.maximum(_smooth(loud[idx], 15), level - 6)
            notes.append(
                dict(audio=x[a * ft.HOP : b * ft.HOP], midi=curve, loud=ref, pitch=float(np.median(curve)), level=level)
            )
    if not notes:
        raise SystemExit("Could not find any steady notes of 0.4 seconds or more in those recordings.")
    kept, groups = [], {}
    for n in notes:
        groups.setdefault(round(n["pitch"]), []).append(n)
    for group in groups.values():
        # Keep the longest notes, spread from quiet to loud.
        group.sort(key=lambda n: n["level"])
        for part in np.array_split(np.arange(len(group)), min(per_note, len(group))):
            kept.append(max((group[i] for i in part), key=lambda n: len(n["audio"])))
    meta["midi_lo"], meta["midi_hi"] = min(n["pitch"] for n in kept), max(n["pitch"] for n in kept)
    return kept, meta


def save(path, notes, meta):
    data = {"meta": np.array(json.dumps({**meta, "count": len(notes)}))}
    for i, n in enumerate(notes):
        buf = io.BytesIO()
        sf.write(buf, np.clip(n["audio"], -1, 1), ft.SR, format="FLAC", subtype="PCM_16")
        data[f"audio{i}"] = np.frombuffer(buf.getvalue(), np.uint8)
        data[f"midi{i}"] = n["midi"].astype(np.float32)
        data[f"loud{i}"] = n["loud"].astype(np.float32)
    np.savez(path, **data)


def load(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        notes = []
        for i in range(meta["count"]):
            audio, _ = sf.read(io.BytesIO(z[f"audio{i}"].tobytes()), dtype="float32")
            midi, loud = z[f"midi{i}"], z[f"loud{i}"]
            notes.append(dict(audio=audio, midi=midi, loud=loud, pitch=float(np.median(midi)), level=float(np.median(loud))))
    return Sampled(notes), meta


class _Voice:
    """One recording being read at a variable speed."""

    def __init__(self, note, pos, fade_in):
        self.n, self.pos = note, float(pos)
        self.fade, self.fade_step = (0.0, 1 / fade_in) if fade_in else (1.0, 0.0)
        self.rate = self.db = None

    def _at(self, curve):
        return float(np.interp(self.pos / ft.HOP, np.arange(len(curve)), curve))

    def rate_for(self, midi, vibrato):
        own = self._at(self.n["midi"])
        # Part of the player's own vibrato is left in, so held notes stay alive.
        return 2 ** ((midi - own + vibrato * (own - self.n["pitch"])) / 12)

    def read(self, positions):
        a = self.n["audio"]
        i = np.clip(positions.astype(np.int64), 1, len(a) - 3)
        t = (positions - i).astype(np.float32)
        y0, y1, y2, y3 = a[i - 1], a[i], a[i + 1], a[i + 2]
        c1, c2 = 0.5 * (y2 - y0), y0 - 2.5 * y1 + 2 * y2 - 0.5 * y3
        return ((0.5 * (y3 - y0) + 1.5 * (y1 - y2)) * t + c2) * t * t + c1 * t + y1

    def block(self, midi, loud, vibrato):
        rate = self.rate_for(midi, vibrato)
        db = float(np.clip(loud - self._at(self.n["loud"]), -40, 12))
        r0, d0 = self.rate or rate, db if self.db is None else self.db
        rates = np.linspace(r0, rate, ft.HOP + 1)[1:]
        positions = self.pos + np.cumsum(rates) - rates[0]
        y = self.read(positions) * 10 ** (np.linspace(d0, db, ft.HOP + 1)[1:] / 20)
        env = np.clip(self.fade + self.fade_step * np.arange(1, ft.HOP + 1), 0, 1)
        self.fade, self.pos = float(env[-1]), float(positions[-1] + rates[-1])
        self.rate, self.db = rate, db
        return y * np.sin(env * np.pi / 2) if self.fade_step else y

    def left(self):
        return len(self.n["audio"]) - self.pos


class Sampled:
    """step() renders one 10 ms block and keeps its own state."""

    CROSSFADE = int(0.05 * ft.SR)

    def __init__(self, notes, vibrato=0.5):
        self.notes, self.vibrato = notes, vibrato
        self.reset()

    def reset(self):
        self.voices, self.current, self.target = [], None, None

    def _choose(self, midi, loud):
        def cost(n):
            c = abs(n["pitch"] - midi) + abs(n["level"] - loud) / 6
            if self.current is not None:
                # Avoid jumping between soft and bright recordings inside a phrase.
                c += abs(n["level"] - self.current.n["level"]) / 6
            return c

        return min(self.notes, key=cost)

    def _switch(self, note, pos, midi, align):
        fade = self.CROSSFADE if align else int(0.008 * ft.SR)
        new = _Voice(note, pos, fade)
        old = self.current
        if align and old is not None and old.left() > PEEK * 2:
            # Slide the start by up to one cycle so both recordings line up.
            r_old, r_new = old.rate or old.rate_for(midi, self.vibrato), new.rate_for(midi, self.vibrato)
            a = old.read(old.pos + r_old * np.arange(PEEK))
            period = int(ft.SR / ft.midi_to_hz(midi)) + 1
            b = new.read(new.pos + r_new * np.arange(PEEK + period))
            corr = np.correlate(b, a, "valid")
            new.pos += r_new * int(np.argmax(corr))
        for v in self.voices:
            v.fade_step = -1 / fade
        self.voices.append(new)
        self.current = new

    def step(self, midi, note, loud, onset):
        """midi: pitch to play. note: the note it belongs to. onset: starts after silence."""
        if self.current is None or onset:
            self._switch(self._choose(note, loud), 0, midi, align=False)
        elif note != self.target and abs(note - self.current.n["pitch"]) > 1.5:
            pick = self._choose(note, loud)
            if pick is not self.current.n:
                self._switch(pick, min(0.15 * ft.SR, len(pick["audio"]) / 4), midi, align=True)
        self.target = note
        if self.current.left() < self.CROSSFADE * 1.5 + PEEK * 2:
            n = self.current.n
            self._switch(n, len(n["audio"]) * np.random.uniform(0.2, 0.4), midi, align=True)
        out = sum(v.block(midi, loud, self.vibrato) for v in self.voices)
        self.voices = [v for v in self.voices if v is self.current or v.fade > 0]
        return out.astype(np.float32)
