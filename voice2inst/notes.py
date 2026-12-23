"""Turn a pitch and loudness stream into notes, pitch bend and expression."""

from collections import deque

import numpy as np

SCALES = {
    "major": (0, 2, 4, 5, 7, 9, 11),
    "minor": (0, 2, 3, 5, 7, 8, 10),
    "pentatonic": (0, 2, 4, 7, 9),
    "minor-pentatonic": (0, 3, 5, 7, 10),
    "blues": (0, 3, 5, 6, 7, 10),
    "dorian": (0, 2, 3, 5, 7, 9, 10),
}
# Frames (10 ms) away from the current note before it changes.
RESPONSE = {"fast": 5, "normal": 8, "smooth": 12}
KEYS = {
    "C": 0, "C#": 1, "Db": 1, "D": 2, "D#": 3, "Eb": 3, "E": 4, "F": 5, "F#": 6,
    "Gb": 6, "G": 7, "G#": 8, "Ab": 8, "A": 9, "A#": 10, "Bb": 10, "B": 11,
}


def parse_scale(text):
    """'A minor' -> allowed pitch classes, or None for chromatic."""
    if not text:
        return None
    if text.strip().lower() == "chromatic":
        return set(range(12))
    key, _, name = text.strip().partition(" ")
    key = key[:1].upper() + key[1:]
    name = name.strip().lower().replace(" ", "-") or "major"
    if key not in KEYS or name not in SCALES:
        raise ValueError(f"Unknown scale '{text}'. Use a key and one of: {', '.join(SCALES)}")
    return {(KEYS[key] + s) % 12 for s in SCALES[name]}


class NoteTracker:
    """Feed one frame (10 ms) at a time; returns MIDI events for that frame.

    Events: ("on", note, velocity), ("off", note), ("bend", semitones),
    ("expression", 0..127).
    """

    ONSET = 3  # frames of steady pitch before a note starts
    RELEASE = 5  # frames of silence before it ends
    REPEAT_DB = 6  # dip and recovery in level that marks a new syllable
    MARGIN = 0.8  # semitones from the note before a change is considered

    def __init__(self, profile, transpose=0, scale=None, bend_range=0, response="normal"):
        self.p, self.transpose, self.scale = profile, transpose, scale
        self.bend_range = bend_range
        self.change = RESPONSE[response]
        self.note = None
        self.quiet = 0
        self.recent = deque(maxlen=self.change)
        self.sent_bend, self.sent_expr = 0.0, -1
        self.age, self.top, self.low = 0, -100.0, None

    def quantize(self, m):
        n = int(round(m))
        if self.scale is None:
            return n
        options = [k for k in range(n - 4, n + 5) if k % 12 in self.scale]
        return min(options, key=lambda k: abs(k - m))

    def _level(self, loud):
        lo, hi = self.p["loud_lo"], self.p["loud_hi"]
        return float(np.clip((loud - lo) / max(hi - lo, 1), 0, 1))

    def _start(self, note, loud, events):
        if self.note is not None:
            events.append(("off", self.note))
        if self.bend_range and self.sent_bend != 0:
            events.append(("bend", 0.0))
            self.sent_bend = 0.0
        events.append(("on", note, int(30 + 90 * self._level(loud))))
        self.note = note
        self.age, self.top, self.low = 0, loud, None

    def _new_syllable(self, loud):
        """True when the level has dipped and come back since the note began."""
        self.age += 1
        self.top = max(self.top - 0.05, loud)
        if self.age > 10 and loud < self.top - self.REPEAT_DB:
            self.low = loud if self.low is None else min(self.low, loud)
        return self.low is not None and loud > self.low + self.REPEAT_DB

    def step(self, midi, voiced, loud):
        events = []
        if not voiced:
            self.quiet += 1
            if self.quiet >= self.RELEASE:
                self.recent.clear()
                if self.note is not None:
                    events.append(("off", self.note))
                    self.note = None
            return events
        self.quiet = 0
        m = midi + self.transpose
        self.recent.append(m)
        recent = np.array(self.recent)
        if self.note is None:
            last = recent[-self.ONSET :]
            if len(last) == self.ONSET and np.ptp(last) < 0.8:
                self._start(self.quantize(np.median(last)), loud, events)
        elif len(recent) == self.change and np.all(np.abs(recent - self.note) > self.MARGIN):
            # A slide keeps moving; wait until it settles near its target.
            target = self.quantize(np.median(recent[-3:]))
            if target != self.note and np.ptp(recent[-3:]) < 0.6:
                self._start(target, loud, events)
        if self.note is not None and self._new_syllable(loud):
            self._start(self.note, loud, events)
        if self.note is not None:
            level = int(20 + 107 * self._level(loud))
            if abs(level - self.sent_expr) >= 3:
                events.append(("expression", level))
                self.sent_expr = level
            if self.bend_range:
                bend = float(np.clip(m - self.note, -self.bend_range, self.bend_range))
                if abs(bend - self.sent_bend) > 0.03:
                    events.append(("bend", bend))
                    self.sent_bend = bend
        return events

    def finish(self):
        if self.note is None:
            return []
        note, self.note = self.note, None
        return [("off", note)]


def to_message(event, bend_range):
    import mido

    kind = event[0]
    if kind == "on":
        return mido.Message("note_on", note=int(np.clip(event[1], 0, 127)), velocity=event[2])
    if kind == "off":
        return mido.Message("note_off", note=int(np.clip(event[1], 0, 127)))
    if kind == "expression":
        return mido.Message("control_change", control=11, value=event[1])
    value = int(np.clip(round(event[1] / max(bend_range, 1) * 8192), -8192, 8191))
    return mido.Message("pitchwheel", pitch=value)


def write_midi(path, timed_events, bend_range, bpm=120):
    """timed_events: list of (frame index, event); frames are 10 ms."""
    import mido

    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
    ticks_per_frame = 480 * bpm / 60 / 100
    now = 0
    for frame, event in timed_events:
        tick = round(frame * ticks_per_frame)
        track.append(to_message(event, bend_range).copy(time=tick - now))
        now = tick
    mid.save(path)
