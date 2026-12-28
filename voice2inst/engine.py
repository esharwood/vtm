"""The voice-to-instrument path, 10 ms at a time. Used live and for files."""

import numpy as np

from . import features as ft
from .drums import HITS, DrumTracker
from .notes import NoteTracker
from .sampled import Sampled
from .transcribe import Take
from .voice import octave_shift


class Engine:
    """process(480 samples) -> (stereo block or None, MIDI events).

    Three kinds of instrument: held ones that are bent to follow the voice,
    note players (piano, guitar, synths) and drums.
    """

    def __init__(self, profile, instrument=None, transpose=None, midi=False, scale=None, bend_range=0, gain_db=0.0, response="normal", tune=0.6, drums=None, listener=None):
        self.profile = profile
        self.listener = listener  # finds the notes in recordings; without one, rules do
        self.pull, self.sensitivity = 1.0, None  # see transcribe.Take.notes
        self.model, self.meta = instrument or (None, None)
        self.plays_notes = getattr(self.model, "kind", None) == "notes"
        self.is_drums = drums is not None
        self.uses_torch = self.model is not None and not self.plays_notes and not isinstance(self.model, Sampled)
        if transpose is None:
            transpose = octave_shift(profile, self.meta) if self.meta and not self.is_drums else 0
        self.transpose = transpose
        self.tracker = NoteTracker(profile, transpose, scale, bend_range, response)
        self.midi, self.tune, self.scale = midi, tune, scale
        self.drums = DrumTracker(drums or None) if self.is_drums else None
        self.buffer = np.zeros(ft.FRAME, np.float32)
        self.state = None
        self.held = None  # last trusted pitch
        self.history = []
        self.unvoiced = 99
        self.pitch = self.level = None  # smoothed controls for the instrument
        self.note = None
        self.gain, self.out_gain = 0.0, 10 ** (gain_db / 20)

    def warm_up(self):
        """Run everything once so the first live block is not late. Leaves no state."""
        frame = np.random.default_rng(0).normal(0, 0.01, (1, ft.FRAME)).astype(np.float32)
        for _ in range(20):
            ft.pitch(frame)
            ft.loudness(frame)
        if self.plays_notes:
            for _ in range(20):
                self.model.render()
        elif self.model is not None:
            for i in range(20):
                self._render(60.0, 60, self.meta["loud_mean"], i == 0)
            self._reset()

    def process(self, block):
        if self.is_drums:
            return self._process_drums(block)
        self.buffer = np.concatenate([self.buffer[ft.HOP :], block])
        frame = self.buffer[None]
        f0, conf = ft.pitch(frame)
        loud = float(ft.loudness(frame)[0])
        voiced = conf[0] > 0.8 and loud > self.profile["gate"]
        if voiced:
            self.unvoiced = 0
            # A three-frame median removes single-frame octave slips.
            self.history = (self.history + [float(ft.hz_to_midi(f0[0]))])[-3:]
            self.held = float(np.median(self.history))
        else:
            self.unvoiced += 1
            if self.unvoiced > 5:
                self.history = []
        events = self.tracker.step(self.held, voiced, loud)
        if self.plays_notes:
            self._play(events)
            audio = self._limit(self.model.render(*self._expression(self.tracker.note, self.held, loud, voiced)))
        elif self.model is not None:
            audio = np.repeat(self._synth(voiced, loud)[:, None], 2, axis=1)
        else:
            audio = None
        return audio, events if self.midi else []

    def _limit(self, y):
        """Soft limiter: transparent below about half scale."""
        y = y * self.out_gain
        over = np.abs(y) > 0.6
        y[over] = np.sign(y[over]) * (0.6 + 0.38 * np.tanh((np.abs(y[over]) - 0.6) / 0.38))
        return y.astype(np.float32)

    def _play(self, events):
        for e in events:
            if e[0] == "on":
                self.model.on(e[1], (e[2] - 30) / 90 * 0.7 + 0.3)
            elif e[0] == "off":
                self.model.off(e[1])

    def _expression(self, note, midi, loud, voiced):
        """Pitch and level for instruments that can follow the voice inside a note."""
        if note is None or midi is None or not voiced:
            return None, None
        lo, hi = self.profile["loud_lo"], self.profile["loud_hi"]
        bend = float(np.clip(midi + self.transpose - note, -1, 1))
        return note + bend * (1 - self.tune), float(np.clip((loud - lo) / max(hi - lo, 1), 0, 1))

    def _process_drums(self, block):
        events = []
        for name, velocity in self.drums.step(block):
            events += [("on", HITS[name], int(30 + 97 * velocity)), ("off", HITS[name])]
            if self.model is not None:
                self.model.on(HITS[name], velocity)
        audio = self._limit(self.model.render()) if self.model is not None else None
        return audio, events if self.midi else []

    def _synth(self, voiced, loud):
        """Steady the voice's pitch and level, then play the instrument with them."""
        was = self.note
        if self.tracker.note is not None:
            self.note = self.tracker.note
        # Consonants and short breaks are bridged so phrases stay connected.
        sounding = self.note is not None and (self.tracker.note is not None or self.unvoiced <= 12)
        start = self.gain
        self.gain += ((1.0 if sounding else 0.0) - self.gain) * (0.5 if sounding else 0.2)
        if not sounding and self.gain < 1e-3:
            self._reset()
            return np.zeros(ft.HOP, np.float32)

        onset = was is None
        if voiced or self.level is None:
            z = (loud - self.profile["loud_mean"]) / self.profile["loud_std"]
            # Voices swing in level far more than a held instrument note does.
            want = self.meta["loud_mean"] + 0.6 * z * self.meta["loud_std"]
            want = float(np.clip(want, self.meta["loud_lo"], self.meta["loud_hi"]))
            if self.level is None:
                self.level = want
            self.level += (want - self.level) * (0.3 if want > self.level else 0.12)
        else:
            self.level = max(self.level - 0.5, self.meta["loud_lo"])
        bend = float(np.clip(self.held + self.transpose - self.note, -1.5, 1.5))
        goal = self.note + bend * (1 - self.tune)
        self.pitch = goal if self.pitch is None or onset else self.pitch + (goal - self.pitch) * 0.3
        y = self._render(self.pitch, self.note, self.level, onset)
        ramp = np.linspace(start, self.gain, ft.HOP, dtype=np.float32)
        # tanh only touches peaks near full scale, as a safety limiter.
        return np.tanh(y * ramp * self.out_gain).astype(np.float32)

    def _reset(self):
        self.pitch = self.level = self.note = self.state = None
        if isinstance(self.model, Sampled):
            self.model.reset()

    def _render(self, pitch, note, level, onset):
        if isinstance(self.model, Sampled):
            return self.model.step(pitch, note, level, onset)
        import torch

        z = (level - self.meta["loud_mean"]) / self.meta["loud_std"]
        with torch.inference_mode():
            y, self.state = self.model(
                torch.tensor([[pitch]], dtype=torch.float32), torch.tensor([[z]], dtype=torch.float32), self.state
            )
        return y[0].numpy()

    def run(self, x, tail=2.0):
        """Convert a whole recording. Returns (stereo audio or None, timed events)."""
        n = -(-len(x) // ft.HOP)
        x = np.pad(x, (0, n * ft.HOP - len(x))).astype(np.float32)
        if not self.is_drums and (self.plays_notes or self.model is None):
            return self._run_notes(x, tail)
        extra = int(tail * 100) if self.is_drums else 0
        silence, out, events = np.zeros(ft.HOP, np.float32), [], []
        for i in range(n + extra):
            audio, ev = self.process(x[i * ft.HOP : (i + 1) * ft.HOP] if i < n else silence)
            out.append(audio)
            events += [(i, e) for e in ev]
        if self.midi and not self.is_drums:
            events += [(n, e) for e in self.tracker.finish()]
        return (np.concatenate(out) if self.model is not None and out else None), events

    def _run_notes(self, x, tail):
        """With the whole take at hand, find the notes first, then play them."""
        take = Take(x, self.profile, self.listener)
        notes, self.info = take.notes(self._untransposed_scale(), self.pull, self.sensitivity)
        return self.perform(notes, take, self.info["tuning"], tail)

    def perform(self, notes, take, tuning=0.0, tail=2.0):
        """Play notes already found in a take, shaped by how they were sung."""
        n = len(take.f0)
        events = []
        for start, end, note, level in notes:
            note += self.transpose
            events += [(start, 1, ("on", note, int(30 + 90 * level))), (end, 0, ("off", note))]
        events.sort(key=lambda e: e[:2])
        bends = self.tracker.bend_range
        out = []
        if self.model is not None or bends:
            loud, voiced = take.loud, take.active
            midi = ft.hz_to_midi(np.maximum(take.f0, 1)) - tuning
            queue, now, curve = list(events), None, []
            for i in range(n + int(tail * 100)):
                while queue and queue[0][0] <= i:
                    e = queue.pop(0)[2]
                    now = e[1] if e[0] == "on" else (None if now == e[1] else now)
                    if self.model is not None:
                        self._play([e])
                j = min(i + 2, n - 1)
                pitch, level = self._expression(now, midi[j], loud[j], voiced[j] and i < n)
                if self.model is not None:
                    out.append(self._limit(self.model.render(pitch, level)))
                if bends and pitch is not None and i % 2 == 0:
                    offset = midi[j] + self.transpose - now
                    curve.append((i, 2, ("bend", float(np.clip(offset, -bends, bends)))))
            events = sorted(events + curve, key=lambda e: e[:2])
        audio = np.concatenate(out) if out else None
        return audio, [(t, e) for t, _, e in events] if self.midi else []

    def _untransposed_scale(self):
        return None if self.scale is None else {(k - self.transpose) % 12 for k in self.scale}
