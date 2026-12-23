"""What the program learns about one singer: range, dynamics, noise floor."""

import json
from pathlib import Path

import numpy as np

from . import features as ft

PROFILE = Path.home() / ".voice2inst" / "voice.json"

DEFAULT = {
    "loud_mean": -28.0,
    "loud_std": 7.0,
    "loud_lo": -42.0,
    "loud_hi": -15.0,
    "gate": -50.0,
    "midi_median": 57.0,
    "midi_lo": 45.0,
    "midi_hi": 69.0,
}


def learn(x):
    """Measure a recording of singing that includes a little silence."""
    f0, conf, loud = ft.analyze(x)
    voiced = (conf > 0.85) & (loud > -70)
    if voiced.sum() < 200:
        raise ValueError("Heard less than 2 seconds of clear singing. Check the mic and try again.")
    midi, level = ft.hz_to_midi(f0[voiced]), loud[voiced]
    lo = float(np.percentile(level, 5))
    floor = float(np.percentile(loud, 5))
    # Gate halfway between room noise and the quietest singing, within reason.
    gate = float(np.clip((floor + lo) / 2, lo - 15, lo - 3))
    return {
        "loud_mean": float(level.mean()),
        "loud_std": float(max(level.std(), 3.0)),
        "loud_lo": lo,
        "loud_hi": float(np.percentile(level, 95)),
        "gate": gate,
        "midi_median": float(np.median(midi)),
        "midi_lo": float(np.percentile(midi, 2)),
        "midi_hi": float(np.percentile(midi, 98)),
    }


def save(profile, path=PROFILE):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(profile, indent=2))


def load(path=PROFILE):
    path = Path(path)
    return {**DEFAULT, **json.loads(path.read_text())} if path.exists() else dict(DEFAULT)


def octave_shift(profile, meta):
    """Whole octaves that move this voice to the middle of the instrument."""
    return 12 * round((meta["midi_median"] - profile["midi_median"]) / 12)
