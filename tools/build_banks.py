"""Builds the included piano, guitar and drum banks from their source recordings.

Usage: python tools/build_banks.py SOURCES OUT
SOURCES holds checkouts named sal, fpg, emily and vd (links are in the README).
"""

import re
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt, sosfiltfilt

from voice2inst import features as ft
from voice2inst.player import save_bank

NAMES = {"C": 0, "C#": 1, "D": 2, "D#": 3, "E": 4, "F": 5, "F#": 6, "G": 7, "G#": 8, "A": 9, "A#": 10, "B": 11}


def read(path):
    x, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != ft.SR:
        x = resample_poly(x, 160, 147, axis=0).astype(np.float32)
    return np.repeat(x, 2, 1) if x.shape[1] == 1 else x


def trim(x, seconds, peak=0.7):
    a = np.abs(x).max(1)
    start = max(int(np.argmax(a > a.max() * 0.05)) - 48, 0)  # keep 1 ms before the attack
    x = x[start : start + int(seconds * ft.SR)].copy()
    n = min(len(x) // 3, ft.SR)
    x[-n:] *= np.linspace(1, 0, n)[:, None] ** 2
    x[:48] *= np.linspace(0, 1, 48)[:, None]
    return x * (peak / np.abs(x).max())


def measured_pitch(x):
    f0, conf, _ = ft.analyze(x.mean(1)[: 2 * ft.SR])
    good = f0[8:80][conf[8:80] > 0.85]
    return float(np.median(ft.hz_to_midi(good))) if len(good) > 10 else None


def piano(src):
    notes = []
    layers = {3: 0.2, 6: 0.4, 9: 0.6, 12: 0.8, 15: 1.0}
    for f in sorted((src / "sal/Samples").glob("*.flac")):
        m = re.fullmatch(r"([A-G]#?)(\d)v(\d+)", f.stem)
        if not m or int(m[3]) not in layers:
            continue
        pitch = NAMES[m[1]] + 12 * (int(m[2]) + 1)
        if 33 <= pitch <= 96:
            seconds = float(np.interp(pitch, [36, 60, 96], [7, 6, 2.5]))
            notes.append(dict(audio=trim(read(f), seconds), pitch=pitch, velocity=layers[int(m[3])]))
    return notes, dict(midi_median=64, release=0.35, range_db=20, wet=0.10)


def acoustic(src):
    notes = []
    for f in sorted((src / "fpg/samples").glob("*.flac")):
        x = trim(read(f), 4.5)
        pitch = measured_pitch(x)
        if pitch:
            notes.append(dict(audio=x, pitch=pitch, velocity=1.0))
    return notes, dict(midi_median=59, release=0.25, range_db=16, wet=0.14)


def amp(x):
    """A warm, slightly driven tube amp and speaker for the direct-recorded guitar."""
    x = sosfilt(butter(2, 90, "high", fs=ft.SR, output="sos"), x, axis=0)
    up = resample_poly(x, 4, 1, axis=0)
    up = np.tanh(2.2 * up + 0.15) - np.tanh(0.15)
    x = resample_poly(up, 1, 4, axis=0)
    mid = sosfilt(butter(1, [1500, 3800], "band", fs=ft.SR, output="sos"), x, axis=0)
    return sosfilt(butter(4, 5200, fs=ft.SR, output="sos"), x + 0.7 * mid, axis=0).astype(np.float32)


def electric(src):
    layers = {"p": 0.3, "mp": 0.55, "mf": 0.8, "f": 1.0}
    notes = []
    for f in sorted((src / "emily/notes").glob("*_rr1.wav")):
        _, layer, _ = f.stem.split("_")
        x = read(f)
        x = trim(amp(x / np.abs(x).max() * (0.35 + 0.65 * layers[layer])), 4.2)
        notes.append(dict(audio=x, pitch=measured_pitch(x), velocity=layers[layer]))
    return notes, dict(midi_median=59, release=0.2, range_db=14, wet=0.16)


def drums(src):
    base = src / "vd/Samples"
    mixes = {
        "kick": ("kick/{}_kick_snon_vl{}_rr1", 36, {"kickmic": 1.0, "oh": 0.5, "room": 0.25}, (1, 2, 3, 4), 1.0),
        "snare": ("snare/{}_snare_center_vl{}", 38, {"snaremic": 1.0, "oh": 0.8, "room": 0.3}, (6, 14, 24, 34), 1.2),
        "hat": ("hh/{}_hh_closed_vl{}_rr1", 42, {"oh": 1.0, "snaremic": 0.3, "room": 0.2}, (1, 2, 3, 4), 0.6),
    }
    peaks = {"kick": 0.9, "snare": 0.75, "hat": 0.3}
    notes = []
    for name, (pattern, key, mics, layers, seconds) in mixes.items():
        for v, layer in enumerate(layers):
            parts = [g * read(base / mic / (pattern.format(mic, layer) + ".flac")) for mic, g in mics.items()]
            n = min(map(len, parts))
            x = sum(p[:n] for p in parts)
            if name == "kick":  # tighten the jazz kick into a modern one
                low = sosfiltfilt(butter(2, [45, 95], "band", fs=ft.SR, output="sos"), x, axis=0)
                x = x + 1.2 * low
            x = np.tanh(1.5 * x / np.abs(x).max()).astype(np.float32)
            notes.append(dict(audio=trim(x, seconds, peaks[name]), pitch=key, velocity=(v + 1) / 4))
    return notes, dict(drums=True, release=3.0, range_db=16, wet=0.05)


def electronic(src):
    """A drum machine kit made from scratch."""
    rng, sr = np.random.default_rng(0), ft.SR
    t = np.arange(int(0.9 * sr)) / sr
    band = lambda x, kind, f, n=2: sosfilt(butter(n, f, kind, fs=sr, output="sos"), x)
    pitch = 47 + 160 * np.exp(-t / 0.022)
    kick = np.sin(2 * np.pi * np.cumsum(pitch) / sr) * np.exp(-t / 0.28)
    kick = np.tanh(1.8 * kick) + 0.25 * band(rng.normal(size=len(t)), "high", 2000) * np.exp(-t / 0.004)
    noise = rng.normal(size=len(t))
    snare = 0.7 * np.sin(2 * np.pi * np.cumsum(185 + 90 * np.exp(-t / 0.015)) / sr) * np.exp(-t / 0.07)
    snare = np.tanh(1.4 * (snare + 0.45 * band(noise, "band", [900, 9500]) * np.exp(-t / 0.11)))
    metal = sum(np.sign(np.sin(2 * np.pi * f * t)) for f in (2010, 3110, 3680, 4100, 5390, 6170))
    hat = band(metal + rng.normal(size=len(t)), "high", 7500, 4) * np.exp(-t / 0.035)
    notes = []
    for x, key, peak in ((kick, 36, 0.9), (snare, 38, 0.7), (hat, 42, 0.28)):
        notes.append(dict(audio=trim(np.stack([x, x], 1).astype(np.float32), 0.9, peak), pitch=key, velocity=1.0))
    return notes, dict(drums=True, release=3.0, range_db=14, wet=0.04)


if __name__ == "__main__":
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    todo = {"piano": piano, "acoustic-guitar": acoustic, "electric-guitar": electric, "drums": drums, "drum-machine": electronic}
    for name, make in todo.items():
        if len(sys.argv) > 3 and name not in sys.argv[3:]:
            continue
        notes, meta = make(src)
        save_bank(out / f"{name}.npz", notes, meta)
        size = (out / f"{name}.npz").stat().st_size / 1e6
        print(f"{name}: {len(notes)} recordings, {size:.1f} MB, pitches {min(n['pitch'] for n in notes):.1f}-{max(n['pitch'] for n in notes):.1f}")
