"""A MIDI clip that makes any Ableton instrument record its own training set."""

import mido
import numpy as np


def write_training_clip(path, low, high, minutes=10, bpm=120, seed=0):
    """Random melodies that cover the range, note lengths and dynamics evenly."""
    rng = np.random.default_rng(seed)
    mid = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    mid.tracks.append(track)
    track.append(mido.MetaMessage("set_tempo", tempo=mido.bpm2tempo(bpm)))
    total = int(minutes * bpm * 480)
    events, now = [], 480
    counts = np.zeros(high - low + 1)
    note = (low + high) // 2
    while now < total:
        velocity = int(rng.integers(35, 120))
        for _ in range(rng.integers(4, 10)):
            steps = np.array([d for d in range(-7, 8) if d and low <= note + d <= high])
            weights = 1 / (1 + counts[note + steps - low]) / np.sqrt(np.abs(steps))
            note += int(rng.choice(steps, p=weights / weights.sum()))
            length = int(rng.choice([240, 480, 960, 1920], p=[0.25, 0.35, 0.25, 0.15]))
            counts[note - low] += length / 480
            velocity = int(np.clip(velocity + rng.integers(-15, 16), 30, 120))
            events.append((now, 1, mido.Message("note_on", note=note, velocity=velocity)))
            # Expression swells teach the model how tone follows loudness.
            a, b = rng.integers(50, 128, 2)
            for t in range(0, length, 60):
                value = int(a + (b - a) * t / length)
                events.append((now + t, 0, mido.Message("control_change", control=11, value=value)))
            events.append((now + length - 5, 0, mido.Message("note_off", note=note)))
            now += length
        now += 480
    events.sort(key=lambda e: (e[0], e[1]))
    last = 0
    for t, _, msg in events:
        track.append(msg.copy(time=t - last))
        last = t
    mid.save(path)
    return mid.length
