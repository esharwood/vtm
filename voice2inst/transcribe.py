"""Turn a whole recording of singing into clean, playable notes.

A live tracker has to decide within a few milliseconds. With a finished
recording we can look ahead, so this finds the note sequence that best explains
the whole take: slides and scoops are absorbed into the notes around them.
"""

import numpy as np

from . import features as ft

SWITCH = 7.0  # cost of changing note, in frames of being a semitone off
SHORTEST = 10  # frames; anything briefer is a slide or a slip, not a note
MAJOR = np.array([0, 2, 4, 5, 7, 9, 11])
# How much a melody tends to rest on each step of its scale.
WEIGHT = np.array([1.0, 0.75, 0.9, 0.75, 1.0, 0.85, 0.5])
NAMES = "C C# D Eb E F F# G Ab A Bb B".split()


def _steady(midi, active):
    """Frames where the pitch is holding still rather than sliding."""
    still = active & (np.abs(np.gradient(midi)) < 0.2)
    return still if still.sum() > 20 else active


def _tuning(midi):
    """How far these pitches sit from standard tuning, -0.5..0.5 semitones."""
    return float(np.angle(np.exp(2j * np.pi * midi).mean()) / (2 * np.pi))


def find_key(midi):
    """The tuning offset and major scale (or its relative minor) that best fit the pitches."""
    guess = _tuning(midi)
    best = None
    for offset in guess + np.arange(-0.4, 0.41, 0.1):
        for k in range(12):
            gap = (midi[:, None] - offset - k - MAJOR + 6) % 12 - 6
            fit = (WEIGHT * np.exp(-0.5 * (gap / 0.3) ** 2)).max(1).mean() - 0.1 * abs(offset - guess)
            if best is None or fit > best[0]:
                best = (fit, float(offset), k)
    _, offset, k = best
    # More than half a semitone out is really the neighbouring key, nearer in tune.
    k, offset = k + round(offset), offset - round(offset)
    return {int(s) for s in (k + MAJOR) % 12}, f"{NAMES[k % 12]} major / {NAMES[(k + 9) % 12]} minor", offset


def _decode(midi, conf, active, allowed=None, off_scale=1.0):
    """Viterbi path over silence plus every note in range. Returns one label per frame, -1 for silence."""
    used = midi[active]
    lo, hi = int(np.floor(used.min())) - 1, int(np.ceil(used.max())) + 1
    grid = np.arange(lo, hi + 1)
    dist = np.minimum(np.abs(midi[:, None] - grid), 2.0)
    cost = dist * np.where(active, conf, 0.0)[:, None] + np.where(active, 0.0, 0.25)[:, None]
    if allowed is not None:
        cost = cost + np.where([g % 12 in allowed for g in grid], 0, off_scale) * active[:, None]
    cost = np.concatenate([np.where(active, 1.2, 0.0)[:, None], cost], axis=1)
    n, k = cost.shape
    back = np.zeros((n, k), int)
    total = cost[0].copy()
    for t in range(1, n):
        j = int(np.argmin(total))
        jump = total[j] + SWITCH / 2 if j == 0 else total[j] + SWITCH
        change = np.full(k, jump)
        change[0] = total[j] + SWITCH / 2
        move = change < total
        back[t] = np.where(move, j, np.arange(k))
        total = np.where(move, change, total) + cost[t]
    path = np.zeros(n, int)
    path[-1] = int(np.argmin(total))
    for t in range(n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return np.where(path == 0, -1, path - 1 + lo)


def _runs(labels):
    edges = np.flatnonzero(np.diff(labels)) + 1
    for a, b in zip(np.r_[0, edges], np.r_[edges, len(labels)]):
        if labels[a] >= 0:
            yield int(a), int(b), int(labels[a])


def _split_syllables(a, b, loud):
    """Frames inside a held pitch where the singer starts a new syllable."""
    cuts, last = [a], a
    t = a + 15
    while t < b - 14:
        before = loud[max(last, t - 15) : t + 1]
        dip = loud[t]
        if dip == loud[t - 3 : t + 4].min() and before.max() - dip > 5 and loud[t : t + 10].max() - dip > 5:
            cuts.append(t + 2)
            last = t
            t += 15
        else:
            t += 1
    return list(zip(cuts, cuts[1:] + [b]))


def _by_rules(f0, conf, loud, active, scale, snap):
    """Notes from hand-written rules, used when there is no trained model."""
    midi = np.where(active, ft.hz_to_midi(np.maximum(f0, 1)), 0)
    still = midi[_steady(midi, active)]
    key = None
    if scale is None and snap:
        scale, key, tuning = find_key(still)
        off = 1.0
    else:
        tuning, off = _tuning(still), 3.0
    labels = _decode(midi - tuning, conf, active, scale, off)
    notes = []
    for a, b, n in _runs(labels):
        sung = np.flatnonzero(active[a:b])
        if not len(sung):
            continue
        a, b = a + sung[0], a + sung[-1] + 1
        # Frames look back in time, so notes really start about two frames earlier.
        notes += [(max(s - 2, 0), max(e - 2, 1), n) for s, e in _split_syllables(a, b, loud) if e - s >= SHORTEST]
    return notes, key, tuning


def _by_model(found, scale, pull):
    """Notes from the trained model, each moved to a whole note.

    `pull` is how strongly the key attracts them. At 0 every note goes to the
    nearest semitone, at 1 always to a note in the key. In between, a note sung
    clearly off the key stays there and a borderline one is drawn in.
    """
    pitch = found[:, 2]
    # Long notes say more about the tuning and key than short ones.
    held = np.repeat(pitch, np.maximum((found[:, 1] - found[:, 0]) * 20, 1).astype(int))
    key = None
    if scale is None and pull > 0:
        scale, key, tuning = find_key(held)
    else:
        tuning = _tuning(held)
    choices = np.arange(128)
    cost = np.abs((pitch - tuning)[:, None] - choices)
    if scale is not None:
        outside = np.array([n % 12 not in scale for n in choices])
        cost = cost + outside * (1000 if pull >= 1 else pull)
    return [(round(s * 100), round(e * 100), int(n)) for (s, e, _), n in zip(found, cost.argmin(1))], key, tuning


class Take:
    """One recording, listened to once. After that `notes` is quick, so its settings can be changed by ear."""

    def __init__(self, x, profile, listener=None):
        self.profile, self.listener = profile, listener
        self.f0, self.conf, self.loud = ft.analyze(x)
        self.active = (self.conf > 0.8) & (self.loud > profile["gate"])
        self.silent = self.active.sum() < 5
        self.heard = None if listener is None or self.silent else listener.hear(x)

    def notes(self, scale=None, pull=1.0, sensitivity=None):
        """Returns (notes, info). Each note is (start frame, end frame, midi note, level 0..1).

        `sensitivity` runs from 0 to 1, with 0.5 as the model's own setting.
        """
        nothing = [], {"key": None, "tuning": 0.0}
        if self.silent:
            return nothing
        loud, active = self.loud, self.active
        if self.listener is None:
            spans, key, tuning = _by_rules(self.f0, self.conf, loud, active, scale, pull > 0)
        else:
            found = self.listener.decide(self.heard, self.conf, loud, sensitivity)
            # Drop anything heard only in the background, below this singer's quiet level.
            found = found[[active[int(s * 100) : int(e * 100) + 3].any() for s, e, _ in found]] if len(found) else found
            if not len(found):
                return nothing
            spans, key, tuning = _by_model(found, scale, pull)
        lo, hi = self.profile["loud_lo"], self.profile["loud_hi"]
        notes = []
        for s, e, n in spans:
            level = np.percentile(loud[min(s + 2, len(loud) - 1) : e + 2], 80)
            notes.append((s, e, n, float(np.clip((level - lo) / max(hi - lo, 1), 0, 1))))
        return notes, {"key": key, "tuning": tuning}


def transcribe(x, profile, scale=None, snap=True, listener=None, pull=None, sensitivity=None):
    """Take(...).notes(...) in one go. With a `listener` (see hear.py) the trained model finds the notes, otherwise rules do."""
    pull = (1.0 if snap else 0.0) if pull is None else pull
    return Take(x, profile, listener).notes(scale, pull, sensitivity)
