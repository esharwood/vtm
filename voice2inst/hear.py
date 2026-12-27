"""Our own voice-to-notes model: a recording of singing in, a list of notes out.

It works in three steps:

1. `picture` turns the sound into two pictures over time. One is sharp in
   pitch, with every semitone split in three. The other is sharp in time,
   which shows where syllables begin.
2. `Hearer`, a small neural network, looks at the pictures and says for every
   10 ms: is a note being sung, does one start here, and which pitch is it?
3. `to_notes` joins those answers into notes, and `settle_ends` ends each one
   where the voice stops.

The network is trained by tools/train_hearer.py. Nothing in it comes from
anyone else's model.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly
from torch import nn

from . import features as ft

SR = 16000
HOP = 160  # 10 ms
STEPS = 3  # picture rows per semitone
LOW = 33.0  # lowest row, as a midi pitch (55 Hz)
ROWS = 84 * STEPS  # seven octaves, to about 7 kHz
BANDS = 48  # rows in the sharp-in-time picture
PITCHES = 52 * STEPS  # rows that can be a sung note: A1 to C#6
RANGE_DB = 80.0
HARMONICS = [round(12 * STEPS * np.log2(h)) for h in (0.5, 1, 2, 3, 4, 5, 6)]
NEAR_END = 15  # frames either side of a note's end in which to look for the real one
FADED = 20.0  # dB below its loudest moment at which a note counts as over
LOOKS = (3, 6, 12)  # how far each way (frames) to look for a change of pitch
# Cut-off points used when a model file has none of its own, chosen on singers the model never trained on.
DECODE = dict(start=0.5, sung=0.4, shortest=6, faint=0.2)


def _rows(centres, size):
    """Weights that read an FFT of `size` at the given frequencies (Hz), averaging where rows are wide."""
    freqs = np.arange(size // 2 + 1) * SR / size
    edges = np.r_[centres[0] ** 2 / centres[1], centres, centres[-1] ** 2 / centres[-2]]
    out = np.zeros((len(centres), len(freqs)), np.float32)
    for i, c in enumerate(centres):
        below, above = max(c - edges[i], SR / size), max(edges[i + 2] - c, SR / size)
        w = np.clip(np.where(freqs < c, 1 - (c - freqs) / below, 1 - (freqs - c) / above), 0, None)
        out[i] = w / max(w.sum(), 1e-9)
    return out


_FINE = _rows(ft.midi_to_hz(LOW + np.arange(ROWS) / STEPS), 4096)
_FAST = _rows(np.geomspace(100, 7500, BANDS), 512)


def _power(x, window, size):
    pad = np.pad(x, (window // 2, window // 2))
    frames = np.lib.stride_tricks.sliding_window_view(pad, window)[:: HOP][: len(x) // HOP]
    shape = np.hanning(window).astype(np.float32)
    return np.abs(np.fft.rfft(frames * shape, size, axis=1)).astype(np.float32) ** 2 / shape.sum() ** 2


def picture(x):
    """Audio at ft.SR to uint8 (frames, ROWS + BANDS). Frame t is centred on t * 10 ms."""
    x = resample_poly(x, 1, ft.SR // SR).astype(np.float32)
    out = []
    for i in range(0, len(x), HOP * 3000):  # in half-minute pieces to keep memory low
        a = max(i - HOP * 10, 0)
        part = x[a : i + HOP * 3010]
        both = np.concatenate([_power(part, 2048, 4096) @ _FINE.T, _power(part, 400, 512) @ _FAST.T], 1)
        out.append(both[(i - a) // HOP :][:3000])
    db = 10 * np.log10(np.concatenate(out) + 1e-12)
    for part in (db[:, :ROWS], db[:, ROWS:]):  # full scale is the loud parts of this recording
        part -= np.percentile(part.max(1), 95) + 6
    return np.clip((db / RANGE_DB + 1) * 255, 0, 255).astype(np.uint8)


class Hearer(nn.Module):
    def __init__(self, width=12, memory=96):
        super().__init__()
        self.size = dict(width=width, memory=memory)
        # Pitch: overtones of one note are lined up on top of each other, so the
        # same small filters recognise a note wherever it lies.
        def layer(a, b, k):
            return nn.Sequential(nn.Conv2d(a, b, k, padding=(k[0] // 2, k[1] // 2), bias=False), nn.BatchNorm2d(b), nn.ReLU())

        self.tone = nn.Sequential(layer(len(HARMONICS), width, (3, 5)), layer(width, width, (3, 5)), layer(width, width, (7, 3)))
        self.pitch = nn.Conv2d(width, 1, (5, 3), padding=(2, 1))
        # Rhythm: what changed, and what came before and after.
        self.squeeze = nn.Sequential(nn.Conv1d(BANDS * 2 + PITCHES // 2 + len(LOOKS), memory, 3, padding=1), nn.BatchNorm1d(memory), nn.ReLU(), nn.Dropout(0.2))
        self.time = nn.GRU(memory, memory, 2, batch_first=True, bidirectional=True, dropout=0.2)
        self.rhythm = nn.Linear(memory * 2, 2)

    def forward(self, x):
        """x: (batch, frames, ROWS + BANDS) in 0..1. Returns sung, start (batch, frames) and pitch (batch, frames, PITCHES)."""
        fine, fast = x[..., :ROWS], x[..., ROWS:]
        lined = []
        for h in HARMONICS:
            part = fine[..., max(h, 0) : h + PITCHES]
            lined.append(F.pad(part, (max(-h, 0), PITCHES - part.shape[-1] - max(-h, 0))))
        tone = self.tone(torch.stack(lined, 1))
        pitch = self.pitch(tone)[:, 0]
        change = F.pad(fast[:, 2:] - fast[:, :-2], (0, 0, 1, 1)) * 4
        seen = F.avg_pool1d(torch.log_softmax(pitch, -1).clamp(min=-10) / 10 + 1, 2)
        # How different the pitch is just after each moment from just before, so
        # a note slurred into the next is noticed even with no new syllable.
        root = F.max_pool1d(torch.softmax(pitch.detach(), -1), 3, 1, 1).sqrt()
        moved = [F.pad((root[:, 2 * k :] - root[:, : -2 * k]).abs().mean(-1) * 10, (k, k)) for k in LOOKS]
        h = self.squeeze(torch.cat([fast, change, seen, torch.stack(moved, -1)], -1).transpose(1, 2)).transpose(1, 2)
        sung, start = self.rhythm(self.time(h)[0]).unbind(-1)
        return sung, start, pitch


def _tone(pitch):
    """The pitch these frames agree on, as a midi pitch."""
    vote = pitch.mean(0)
    k = int(vote.argmax())
    near = np.arange(max(k - 2, 0), min(k + 3, len(vote)))
    return LOW + float((vote[near] * near).sum() / vote[near].sum()) / STEPS


def to_notes(sung, start, pitch, settings=DECODE):
    """Per-frame answers (probabilities) to an array of (start s, end s, midi pitch). Pitches keep the singer's exact tuning."""
    n = len(sung)
    on = sung > settings["sung"]
    # A start is the highest point of a bump that is tall enough.
    padded = np.pad(start, 3)
    peak = start == np.lib.stride_tricks.sliding_window_view(padded, 7).max(1)
    clear = start > settings["start"]
    starts = set(np.flatnonzero(peak & clear).tolist())
    # A fainter start counts too, but only where the pitch holds
    # steady for a fifth of a second on both sides, on two different notes.
    maybe = np.flatnonzero(peak & (start > min(settings["faint"], settings["start"])))
    for before, t, after in zip(np.r_[0, maybe], maybe, np.r_[maybe[1:], n]):
        a, b = max(before, t - 30), min(after, t + 30)
        if not clear[t] and min(t - before, after - t) >= 20 and on[a:b].mean() > 0.9:
            if abs(_tone(pitch[t + 3 : b]) - _tone(pitch[a : t - 2])) > 0.7:
                starts.add(int(t))
    begins = set((np.flatnonzero(on & ~np.r_[False, on[:-1]])).tolist())
    # Where singing begins with a start close by, trust the start.
    begins = {b for b in begins if not any(b + d in starts for d in range(-6, 7))}
    cuts = sorted(starts | begins) + [n]
    notes = []
    for a, b in zip(cuts, cuts[1:]):
        held = np.flatnonzero(on[a:b])
        if len(held) < settings["shortest"]:
            continue
        # A note may start a moment before the voice is steady, but ends at the first real gap.
        gaps = np.flatnonzero(np.diff(held) > 5)
        end = a + held[gaps[0] if len(gaps) else -1] + 1
        if end - a < settings["shortest"]:
            continue
        notes.append((a / 100, end / 100, _tone(pitch[a:end])))
    return np.array(notes).reshape(-1, 3)


def settle_ends(notes, conf, loud):
    """Moves each note's end to where the voice really stops. Adds and removes no notes, and leaves starts alone.

    The network is good at starts but vague about ends. The pitch tracker sees
    them sharply: its confidence collapses as soon as the voice lets go. Only the
    last moments of a note are searched, so a consonant in the middle cannot cut it short.
    """
    notes = notes.copy()
    last = len(conf) - 1
    for i, (s, e, _) in enumerate(notes):
        a, b = round(s * 100), round(e * 100)
        limit = min(b + NEAR_END, last, round(notes[i + 1, 0] * 100) if i + 1 < len(notes) else last)
        if b <= a or a + 1 >= last:
            continue
        # The tracker looks back in time, so what it says about frame t is one row later.
        held = (conf[1:] > 0.8) & (loud[1:] > loud[a + 1 : b + 1].max() - FADED)
        end, quiet = limit, 0
        for t in range(max(a + 6, b - NEAR_END), limit):
            quiet = 0 if held[t] else quiet + 1
            if quiet == 3:
                end = t - 2
                break
        notes[i, 1] = max(end, a + 5) / 100
    return notes


class Listener:
    """A trained model, ready to use on recordings."""

    def __init__(self, path):
        saved = torch.load(Path(path), map_location="cpu", weights_only=True)
        self.model = Hearer(**saved["size"])
        self.model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in saved["weights"].items()})
        self.model.eval()
        self.settings = {**DECODE, **saved.get("decode", {})}

    @torch.no_grad()
    def hear(self, x):
        seen = torch.from_numpy(picture(x))[None].float() / 255
        sung, start, pitch = self.model(seen)
        return sung[0].sigmoid().numpy(), start[0].sigmoid().numpy(), pitch[0].softmax(-1).numpy()

    def decide(self, heard, conf, loud, sensitivity=None):
        """What was heard, as notes. A `sensitivity` from 0 (few, sure notes) to 1 (many) moves both cut-offs; 0.5 is the model's own."""
        settings = dict(self.settings)
        if sensitivity is not None:
            shift = 0.5 - sensitivity
            settings["start"] = float(np.clip(settings["start"] + 0.7 * shift, 0.05, 0.95))
            settings["sung"] = float(np.clip(settings["sung"] + 0.4 * shift, 0.1, 0.9))
        return settle_ends(to_notes(*heard, settings), conf, loud)

    def notes(self, x):
        return self.decide(self.hear(x), *ft.analyze(x)[1:])
