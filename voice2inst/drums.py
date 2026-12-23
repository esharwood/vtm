"""Turn beatboxing into drum hits.

Works untrained with general rules ("b/p" kick, "k/pf" snare, "ts" hi-hat).
Training on a few of your own sounds replaces the rules with your voice.
"""

import json
from pathlib import Path

import numpy as np

from . import features as ft

HITS = {"kick": 36, "snare": 38, "hat": 42}
PROFILE = Path.home() / ".voice2inst" / "drums.json"
WAIT = 3  # hops listened to after an onset before deciding (30 ms)
GAP = 9  # hops between hits, at least
WINDOW = 1024
_EDGES = np.array([40, 120, 250, 500, 1000, 2000, 4000, 7000, 11000, 18000])
_BINS = np.searchsorted(np.fft.rfftfreq(WINDOW, 1 / ft.SR), _EDGES)
_WIN = np.hanning(WINDOW)


def _bands(frame):
    power = np.abs(np.fft.rfft(frame * _WIN)) ** 2 / (_WIN**2).sum() / WINDOW
    return np.add.reduceat(power, _BINS)[:-1]


def describe(energy):
    """Shape of a hit: how its energy is spread over the bands, in dB."""
    total = energy.sum(0)
    return 10 * np.log10(total / (total.sum() + 1e-12) + 1e-4)


def by_rule(shape):
    share = 10 ** (shape / 10)
    low, high = share[:2].sum(), share[6:].sum()
    if low > 0.45 or (low > 0.25 and high < 0.15):
        return "kick"
    return "hat" if high > 0.5 else "snare"


class DrumTracker:
    """step(480 samples) -> list of (name, velocity 0..1)."""

    def __init__(self, profile=None):
        self.p = profile
        self.buffer = np.zeros(WINDOW, np.float32)
        self.slow = np.full(len(_EDGES) - 1, 1e-7)
        self.since, self.pending, self.heard = 99, None, []

    def classify(self, shape):
        if not self.p:
            return by_rule(shape)
        spread = np.array(self.p["spread"])
        return min(self.p["sounds"], key=lambda k: np.sum(((shape - np.array(self.p["sounds"][k])) / spread) ** 2))

    def step(self, block):
        self.buffer = np.concatenate([self.buffer[ft.HOP :], block])
        e = _bands(self.buffer)
        self.since += 1
        hits = []
        if self.pending is not None:
            self.heard.append(e)
            self.pending -= 1
            if self.pending == 0:
                energy = np.array(self.heard)
                level = 10 * np.log10(energy.sum(1).max() + 1e-12)
                shape = describe(energy)
                self.last_shape = shape
                hits.append((self.classify(shape), float(np.clip((level + 50) / 38, 0.15, 1))))
                self.pending = None
        else:
            # A hit is a sudden rise over the recent level in several bands at once.
            rise = 10 * np.log10((e + 1e-8) / (self.slow + 1e-8))
            jump = 10 * np.log10((e.sum() + 1e-8) / (self.slow.sum() + 1e-8))
            loud = e.sum() > 10**-4.6
            if loud and self.since > GAP and ((rise > 8).sum() >= 3 or jump > 8):
                self.pending, self.heard, self.since = WAIT, [e], 0
        self.slow += (e - self.slow) * np.where(e > self.slow, 0.35, 0.25)
        return hits


def _shapes(x):
    tracker, found = DrumTracker(), []
    x = np.concatenate([x[: len(x) // ft.HOP * ft.HOP], np.zeros(ft.HOP * 6, np.float32)])
    for i in range(0, len(x), ft.HOP):
        if tracker.step(x[i : i + ft.HOP]):
            found.append(tracker.last_shape)
    return np.array(found)


def learn(recordings):
    """recordings: {name: audio of that sound repeated}. Returns (profile, accuracy on held-out hits)."""
    shapes = {k: _shapes(x) for k, x in recordings.items()}
    for k, s in shapes.items():
        if len(s) < 4:
            raise ValueError(f"Heard only {len(s)} {k} sounds, need at least 4. Leave a short gap between them.")

    def fit(data):
        spread = np.sqrt(np.mean([s.var(0) for s in data.values()], axis=0) + 4.0)
        return {"sounds": {k: s.mean(0).tolist() for k, s in data.items()}, "spread": spread.tolist()}

    right = total = 0
    for k, s in shapes.items():
        for i in range(len(s)):
            rest = {**shapes, k: np.delete(s, i, 0)}
            right += DrumTracker(fit(rest)).classify(s[i]) == k
            total += 1
    return fit(shapes), right / total


def save(profile, path=PROFILE):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(profile))


def load(path=PROFILE):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None
