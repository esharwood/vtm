"""Train an instrument from recordings of it playing one note at a time."""

import time
from pathlib import Path

import numpy as np
import torch

from . import features as ft
from .model import Instrument, save

AUDIO_EXT = {".wav", ".aif", ".aiff", ".flac", ".ogg", ".mp3"}
FFTS = (4096, 2048, 1024, 512, 256, 128)


def find_audio(paths):
    files = []
    for p in map(Path, paths):
        if p.is_dir():
            files += [f for f in p.rglob("*") if f.suffix.lower() in AUDIO_EXT]
        elif p.exists():
            files.append(p)
        else:
            raise SystemExit(f"Not found: {p}")
    if not files:
        raise SystemExit("No audio files found in: " + ", ".join(map(str, paths)))
    return sorted(files)


def hold_pitch(f0, voiced):
    """Replace pitch in unvoiced frames with the last (or first) voiced pitch."""
    idx = np.where(voiced, np.arange(len(f0)), -1)
    idx = np.maximum.accumulate(idx)
    idx[idx < 0] = np.argmax(voiced)
    return f0[idx]


def prepare_each(files):
    """Measure every recording. Returns a list of (audio, midi, loudness, voiced) and statistics."""
    found = []
    for f in files:
        x = ft.load_audio(f)
        x = x[: len(x) // ft.HOP * ft.HOP]
        if len(x) < ft.HOP * 10:
            continue
        f0, conf, loud = ft.analyze(x)
        voiced = (conf > 0.8) & (loud > -65)
        if voiced.sum() < 10:
            continue
        found.append((x, ft.hz_to_midi(hold_pitch(f0, voiced)), loud, voiced))
    if not found:
        raise SystemExit("Could not find any clearly pitched notes in those recordings.")
    # Bring the recordings to a consistent overall level.
    gain = 0.5 / max(np.percentile(np.abs(np.concatenate([r[0] for r in found])), 99.95), 1e-6)
    found = [
        ((x * gain).astype(np.float32), midi.astype(np.float32), (loud + 20 * np.log10(gain)).astype(np.float32), voiced)
        for x, midi, loud, voiced in found
    ]
    v_midi = np.concatenate([midi[voiced] for _, midi, _, voiced in found])
    v_loud = np.concatenate([loud[voiced] for _, _, loud, voiced in found])
    meta = {
        "loud_mean": float(v_loud.mean()),
        "loud_std": float(max(v_loud.std(), 3.0)),
        "loud_lo": float(np.percentile(v_loud, 2)),
        "loud_hi": float(np.percentile(v_loud, 98)),
        "midi_median": float(np.median(v_midi)),
        "midi_lo": float(np.percentile(v_midi, 1)),
        "midi_hi": float(np.percentile(v_midi, 99)),
        "minutes": sum(len(r[0]) for r in found) / ft.SR / 60,
    }
    return found, meta


def prepare(files):
    """Join the recordings and measure them. Returns arrays plus statistics."""
    found, meta = prepare_each(files)
    return (*map(np.concatenate, zip(*found)), meta)


def spectral_loss(a, b):
    loss = 0.0
    for n in FFTS:
        w = torch.hann_window(n, device=a.device)
        A = torch.stft(a, n, n // 4, window=w, return_complex=True).abs()
        B = torch.stft(b, n, n // 4, window=w, return_complex=True).abs()
        loss = loss + (A - B).abs().mean()
        loss = loss + (torch.log(A + 1e-4) - torch.log(B + 1e-4)).abs().mean()
    return loss / len(FFTS)


def pick_device(name="auto"):
    if name != "auto":
        return name
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def train(paths, out, steps=5000, batch=8, seconds=1.0, lr=1e-3, device="auto", max_minutes=None, seed=0):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    files = find_audio(paths)
    print(f"Measuring {len(files)} recordings...", flush=True)
    x, midi, loud, voiced, meta = prepare(files)
    print(f"{meta['minutes']:.1f} minutes, notes {meta['midi_lo']:.0f}-{meta['midi_hi']:.0f}", flush=True)
    if meta["minutes"] < 3:
        print("That is a short training set. Ten minutes or more sounds better.", flush=True)

    frames = int(seconds * ft.SR / ft.HOP)
    counts = np.convolve(voiced, np.ones(frames), "valid")
    starts = np.flatnonzero(counts > frames * 0.5)
    if not len(starts):
        raise SystemExit("Notes are too short or sparse. Record longer, connected notes.")
    # Draw every pitch equally often, so rare notes are learned too.
    bins = np.round(midi[starts + frames // 2]).astype(int)
    _, inverse, sizes = np.unique(bins, return_inverse=True, return_counts=True)
    weights = 1 / sizes[inverse]
    weights /= weights.sum()

    device = pick_device(device)
    lowest = float(ft.midi_to_hz(meta["midi_lo"]))
    model = Instrument(int(np.clip(16000 / lowest, 30, 100))).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    norm = np.clip((loud - meta["loud_mean"]) / meta["loud_std"], -6, 4)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    t0, recent = time.time(), []
    print(f"Training on {device} for up to {steps} steps", flush=True)
    for step in range(1, steps + 1):
        progress = step / steps
        if max_minutes:
            progress = max(progress, (time.time() - t0) / 60 / max_minutes)
        for g in opt.param_groups:
            g["lr"] = lr * 0.1 ** min(progress, 1.0)
        pick = rng.choice(starts, batch, p=weights)
        seg = np.stack([x[i * ft.HOP : (i + frames) * ft.HOP] for i in pick])
        to = lambda a: torch.from_numpy(np.stack([a[i : i + frames] for i in pick]).astype(np.float32)).to(device)
        y, _ = model(to(midi), to(norm))
        loss = spectral_loss(y, torch.from_numpy(seg).to(device))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 3.0)
        opt.step()
        recent.append(loss.item())
        done = step == steps or progress >= 1
        if step % 100 == 0 or done:
            meta.update(steps=step, loss=float(np.mean(recent[-100:])))
            print(f"step {step}  loss {meta['loss']:.3f}  {(time.time() - t0) / 60:.1f} min", flush=True)
        if step % 500 == 0 or done:
            save(out, model, meta)
        if done:
            break
    print(f"Saved {out}")
    return meta
