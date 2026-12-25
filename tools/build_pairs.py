"""Builds a dataset of a voice and instruments playing the same thing.

Usage: python tools/build_pairs.py SOURCE FOLDER OUT [--settings dataset.toml] [--limit 20]

What goes in and how it is played is set in dataset.toml.

SOURCE is one of the loaders at the bottom. Each one yields real recordings of
a voice together with what was sung (notes) or beatboxed (hits). The notes are
lined up with the singer's own timing, given the singer's own dynamics, and
played dry on each instrument. Every pair shares one clock: sample n of
voice.flac and sample n of piano.flac are the same moment.

OUT/<source>/<id>/ holds voice.flac, one file per instrument and notes.json.
OUT/<source>/manifest.csv lists every pair that passed the checks, rejected.csv the rest.
Running the same command again continues a build that was stopped.
"""

import argparse
import csv
import json
import tomllib
import zlib
from dataclasses import dataclass, field
from functools import cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf

from voice2inst import features as ft
from voice2inst.player import load_bank
from voice2inst.synth import PRESETS, Synth
from voice2inst.transcribe import _tuning, transcribe

MODELS = Path(__file__).parent.parent / "models"
SETTINGS = Path(__file__).parent.parent / "dataset.toml"
KITS = ("drums", "drum-machine")
TAIL = 100  # frames of silence added so the last notes can ring
LATENCY = 2  # analysis frames look back in time, so events really happen about two frames earlier


@dataclass
class Take:
    id: str
    singer: str
    song: str
    audio: Path
    notes: list = None  # (start s, end s, midi pitch), or None to transcribe
    hits: list = None  # (time s, drum pitch) for beatboxing
    align: bool = False  # True when notes come from a score the singer followed
    info: dict = field(default_factory=dict)


# ---- lining a score up with a voice


def _place(notes, midi, active):
    """Best overall delay (frames) and transposition (semitones) of a score against a voice."""
    end = int(max(n[1] for n in notes) * 100) + 1
    score = np.full(end, np.nan)
    for s, e, p in notes:
        score[int(s * 100) : max(int(e * 100), int(s * 100) + 1)] = p
    best = None
    for delay in range(-300, max(len(midi) - end, 0) + 300, 4):
        a, b = max(delay, 0), min(delay + end, len(midi))
        if b - a < 50:
            continue
        want = score[a - delay : b - delay]
        both = active[a:b] & ~np.isnan(want)
        if both.sum() < 30:
            continue
        gap = midi[a:b][both] - want[both]
        shift = np.median(gap)
        # Sung frames with no note under them, and wrong pitches, both count against a placement.
        cost = np.minimum(np.abs(gap - shift), 2).sum() + 2 * (active.sum() - both.sum())
        cost += 0.5 * (~np.isnan(want) & ~active[a:b]).sum()
        if best is None or cost < best[0]:
            best = (cost, delay, float(shift))
    return best and best[1:]


def align(notes, midi, conf, active, loud, wander=40):
    """Find where each score note was actually sung.

    A Viterbi path through rest, note, rest, note... Order is fixed, so only the
    boundaries move. Returns (notes, transposition) or None, with each note as
    (sung start, sung end, pitch, written start, written end) in frames.
    """
    placed = _place(notes, midi, active)
    if placed is None:
        return None
    delay, shift = placed
    n, k = len(midi), 2 * len(notes) + 1
    smooth = np.convolve(loud, np.ones(3) / 3, "same")
    # A new syllable starts where the level has just climbed out of a dip.
    rise = np.zeros(n)
    rise[3:-3] = np.clip(smooth[6:] - smooth[:-6], 0, 12) / 12

    cost = np.empty((n, k))
    cost[:, 0::2] = np.where(active, 1.0, 0.0)[:, None]
    want = np.array([p for _, _, p in notes]) + shift
    cost[:, 1::2] = np.where(active[:, None], np.minimum(np.abs(midi[:, None] - want), 3) * conf[:, None], 0.4)
    enter = np.zeros((n, k))
    t = np.arange(n)
    for i, (s, _, _) in enumerate(notes):
        late = np.abs(t - (s * 100 + delay))
        enter[:, 2 * i + 1] = 0.05 * late + 0.2 * np.maximum(late - wander, 0) + 3 * (1 - rise)
    inf = 1e9
    total = np.full(k, inf)
    total[0], total[1] = cost[0, 0], cost[0, 1] + enter[0, 1]
    back = np.zeros((n, k), np.int8)
    for f in range(1, n):
        stay = total
        step = np.r_[inf, total[:-1]]
        skip = np.full(k, inf)  # straight from one note to the next
        skip[3::2] = total[1:-2:2]
        options = np.stack([stay, step + enter[f], skip + enter[f]])
        back[f] = options.argmin(0)
        total = options.min(0) + cost[f]
    s = k - 1 if total[-1] <= total[-2] else k - 2
    path = np.empty(n, int)
    for f in range(n - 1, -1, -1):
        path[f] = s
        s -= int(back[f, s]) if f else 0
    out = []
    for i, (s, e, p) in enumerate(notes):
        at = np.flatnonzero(path == 2 * i + 1)
        if len(at) >= 4:
            out.append((int(at[0]), int(at[-1]) + 1, p, s * 100 + delay, e * 100 + delay))
    return out, shift


# ---- playing the notes


class _Dry:
    def process(self, y):
        return y


_bank = cache(lambda name: load_bank(MODELS / f"{name}.npz")[0])


def instrument(name):
    if name in PRESETS:
        model = Synth(name)
        model.p = {**model.p, "echo": 0.0}
    else:
        model = _bank(name)
        model.playing = []
    model.room = _Dry()
    return model


def play(model, events, frames, level=None):
    """events: (frame, 0 for off or 1 for on, pitch, velocity 0..1). Mono, one block per frame."""
    events, out, k = sorted(events), np.empty((frames, ft.HOP), np.float32), 0
    for f in range(frames):
        while k < len(events) and events[k][0] <= f:
            _, on, pitch, velocity = events[k]
            model.on(pitch, velocity) if on else model.off(pitch)
            k += 1
        now = None if level is None or f >= len(level) or np.isnan(level[f]) else float(level[f])
        out[f] = model.render(None, now).mean(1)
    return out.reshape(-1)


# ---- one pair


def _write(path, x):
    peak = np.abs(x).max()
    sf.write(path, x * (0.7 / peak) if peak > 0 else x, ft.SR, subtype="PCM_16")


def problem(row, clips):
    """Why the settings leave this recording out, or None."""
    if not clips["shortest"] <= row["seconds"] <= clips["longest"]:
        return "too short or too long"
    for key, reason in (("notes_found", "notes skipped or run together"), ("pitch_match", "sung pitch differs from the notes"),
                        ("covered", "singing with no note under it")):
        if row.get(key, 1) < clips[key]:
            return reason
    return None


def build(take, out, instruments, settings):
    """Returns a manifest row. Rows with a 'rejected' reason have no files."""
    folder = out / take.id
    done = folder / "notes.json"
    if done.exists():  # lets a long build carry on where it stopped
        old = json.loads(done.read_text())
        if old["instruments"].split() == instruments and old.pop("feel") == settings["feel"]:
            del old["octaves"], old["notes_list"]
            reason = problem(old, settings["clips"])
            return {**old, "rejected": reason} if reason else old
    row = dict(id=take.id, singer=take.singer, song=take.song, **take.info)
    x = ft.load_audio(take.audio)
    x = x[: len(x) // ft.HOP * ft.HOP]
    if len(x) < ft.SR or np.abs(x).max() < 1e-4:
        return {**row, "rejected": "empty recording"}
    row["seconds"] = round(len(x) / ft.SR, 2)
    x = x * (0.7 / np.abs(x).max())
    frames = len(x) // ft.HOP + TAIL
    level = None
    feel = settings["feel"]
    row["instruments"] = " ".join(instruments)
    reason = problem(row, settings["clips"])
    if reason:
        return {**row, "rejected": reason}

    if take.hits is not None:
        env = np.sqrt(np.convolve(x**2, np.ones(1440) / 1440, "full")[1439:])  # the 30 ms after each moment
        size = [20 * np.log10(env[min(int(t * ft.SR), len(env) - 1)] + 1e-6) for t, _ in take.hits]
        if not size:
            return {**row, "rejected": "no hits"}
        top = np.percentile(size, 95)
        notes = [(round(t * 100), round(t * 100) + 5, p, float(np.clip(1 + feel["loudness"] * (s - top) / 30, 0.2, 1)))
                 for (t, p), s in zip(take.hits, size)]
    else:
        f0, conf, loud = ft.analyze(x)
        voiced = conf > 0.8
        if voiced.sum() < 50:
            return {**row, "rejected": "no clear singing"}
        gate = max(np.percentile(loud, 5) + 6, np.percentile(loud[voiced], 95) - 35)
        active = voiced & (loud > gate)
        if active.sum() < 50:
            return {**row, "rejected": "no clear singing"}
        midi = ft.hz_to_midi(np.maximum(f0, 1))
        lo, hi = np.percentile(loud[active], [5, 95])
        if take.notes is None:
            found, info = transcribe(x, dict(gate=gate, loud_lo=lo, loud_hi=hi))
            spans = [(s + LATENCY, e + LATENCY, p) for s, e, p, _ in found]
            tuning = info["tuning"]
        elif take.align:
            result = align(take.notes, midi, conf, active, loud)
            if result is None:
                return {**row, "rejected": "score does not fit"}
            spans, shift = result
            octave = round(shift)
            tuning = shift - octave
            written = [(a, b) for *_, a, b in spans]
            spans = [(s, e, int(round(p)) + octave) for s, e, p, _, _ in spans]
            row["notes_found"] = round(len(spans) / len(take.notes), 3)
        else:
            sung = np.array([p for _, _, p in take.notes])
            tuning = _tuning(sung)
            spans = [(round(s * 100) + LATENCY, round(e * 100) + LATENCY, int(round(p - tuning))) for s, e, p in take.notes]
        spans = [(s, min(e, len(loud)), p) for s, e, p in spans]
        if not any(e - s >= 4 for s, e, _ in spans):
            return {**row, "rejected": "no notes"}
        label = np.full(len(loud), np.nan)
        for s, e, p in spans:
            label[s:e] = p
        under = active & ~np.isnan(label)
        gap = np.abs(midi[under] - tuning - label[under])
        row["pitch_match"] = round(float((gap < 1).mean()), 3) if under.any() else 0.0
        row["covered"] = round(float(under.sum() / active.sum()), 3)
        row["tuning"] = round(float(tuning), 3)
        reason = problem(row, settings["clips"])
        if reason:
            return {**row, "rejected": reason}
        scaled = np.clip((loud - lo) / max(hi - lo, 1), 0, 1)
        scaled = 0.7 + feel["loudness"] * (scaled - 0.7)
        level = np.where(active, scaled, np.nan)[LATENCY:]
        notes = []
        for i, (s, e, p) in enumerate(spans):
            if e - s < 4:
                continue
            a, b = s - LATENCY, e - LATENCY
            if take.align and take.notes is not None:
                a = round(a + (1 - feel["timing"]) * (written[i][0] - a))
                b = max(round(b + (1 - feel["timing"]) * (written[i][1] - b)), a + 1)
            notes.append((max(a, 0), max(b, 1), p, float(0.3 + 0.7 * np.percentile(scaled[s:e], 80))))

    row["notes"] = len(notes)
    folder.mkdir(parents=True, exist_ok=True)
    _write(folder / "voice.flac", np.pad(x, (0, TAIL * ft.HOP)))
    octaves = {}
    for name in instruments:
        shift, swap = 0, {46: 42} if name in KITS else {}  # neither kit has an open hi-hat
        if name == "synth-bass":  # the only instrument moved out of the singer's octave
            shift = 12 * round((38 - np.median([n[2] for n in notes])) / 12)
        octaves[name] = shift // 12
        events = [e for s, t, p, v in ((s, t, swap.get(p, p), v) for s, t, p, v in notes) for e in ((s, 1, p + shift, v), (t, 0, p + shift, 0.0))]
        _write(folder / f"{name}.flac", play(instrument(name), events, frames, level))
    done.write_text(json.dumps({
        **row, "octaves": octaves, "feel": feel,
        "notes_list": [dict(start=s / 100, end=e / 100, pitch=p, velocity=round(v, 3)) for s, e, p, v in notes],
    }))
    return row


def split(take, test_singers):
    """Test singers are never heard in training. Validation holds out whole songs."""
    if take.singer in test_singers:
        return "test"
    return "validation" if zlib.crc32(take.song.encode()) % 20 == 0 else "train"


# ---- loaders


def from_folder(root):
    """Any recordings. A .mid with the same name is the score; without one the notes are transcribed."""
    for f in sorted(p for p in root.rglob("*") if p.suffix.lower() in (".wav", ".flac", ".mp3")):
        score = f.with_suffix(".mid")
        yield Take(f.stem, "me", f.stem, f, read_midi(score) if score.exists() else None, align=True)


def read_midi(path):
    import mido

    now, held, notes = 0.0, {}, []
    for m in mido.MidiFile(path):
        now += m.time
        if m.type in ("note_on", "note_off"):
            if m.note in held:
                notes.append((held.pop(m.note), now, m.note))
            if m.type == "note_on" and m.velocity:
                held[m.note] = now
    return sorted(notes)


def _table(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return [[c.strip() for c in row] for row in csv.reader(f) if row and row[0].strip()]


def humtrans(root):
    """People humming "da da da" along to a melody in their headphones."""
    scores = {p.stem: p for p in root.rglob("*.mid")}
    for f in sorted(root.rglob("*.wav")):
        if f.stem in scores and not f.name.startswith("."):
            singer, song = f.stem.split("_")[:2]
            yield Take(f.stem, singer, song, f, read_midi(scores[f.stem]), align=True)


def vocadito(root):
    """Short solo songs in seven languages, notes marked by hand on the recording."""
    singers = {r[0]: r[1] for r in _table(next(root.rglob("vocadito_metadata.csv")))[1:]}
    for f in sorted(root.rglob("vocadito_*.wav")):
        n = f.stem.split("_")[1]
        rows = np.array(_table(next(root.rglob(f"{f.stem}_notesA1.csv"))), float)
        notes = [(s, s + d, float(ft.hz_to_midi(hz))) for s, hz, d in rows]
        yield Take(f.stem, singers[n], n, f, notes)


def csd(root):
    """Children's songs in Korean and English by one professional singer, timed by hand."""
    for f in sorted(p for p in root.rglob("*.wav") if not p.name.startswith(".")):
        rows = _table(f.parent.parent / "csv" / f"{f.stem}.csv")[1:]
        yield Take(f.stem, "csd", f.stem[:-1], f, [(float(r[0]), float(r[1]), float(r[2])) for r in rows])


def avp(root):
    """Beatboxing by 28 people, every sound marked and named by hand."""
    drum = {"kd": 36, "sd": 38, "hhc": 42, "hho": 46}
    for f in sorted(p for p in root.rglob("P*.wav") if not p.name.startswith(".")):
        hits = [(float(r[0]), drum[r[1]]) for r in _table(f.with_suffix(".csv")) if r[1]]
        kind = "improvised beat" if "mprov" in f.stem else "one sound repeated"
        yield Take(f.stem, f.stem.split("_")[0], f.stem, f, hits=hits, info=dict(kind=kind))


# name: (loader, licence, singers kept for testing)
SOURCES = {
    "humtrans": (humtrans, "CC BY-NC 4.0", ("F05", "M05")),
    "vocadito": (vocadito, "CC BY 4.0", ("S2", "S7", "S12", "S20")),
    "csd": (csd, "CC BY-NC-SA 4.0", ()),
    "avp": (avp, "CC BY 4.0", ("P3", "P9", "P17", "P25")),
    "folder": (from_folder, "your own", ()),
}


def _job(args):
    take, out, instruments, settings = args
    try:
        return take, build(take, out, instruments, settings)
    except Exception as e:  # one unreadable file should not stop a long build
        return take, dict(id=take.id, singer=take.singer, song=take.song, rejected=f"{type(e).__name__}: {e}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("source", choices=SOURCES)
    p.add_argument("folder", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--settings", type=Path, default=SETTINGS)
    p.add_argument("--limit", type=int, help="only this many recordings, spread over the source")
    p.add_argument("--jobs", type=int, default=4)
    a = p.parse_args()
    load, licence, test_singers = SOURCES[a.source]
    settings = tomllib.loads(a.settings.read_text())
    skip = set(settings["clips"]["leave_out"])
    takes = [t for t in load(a.folder) if not {t.id, t.singer} & skip]
    if not takes:
        raise SystemExit(f"No recordings found in {a.folder}")
    if a.limit and a.limit < len(takes):
        takes = [takes[i] for i in np.linspace(0, len(takes) - 1, a.limit).astype(int)]
    pick = settings["instruments"]
    instruments = pick["beats"] if takes[0].hits is not None else pick["melody"]
    if not instruments:
        raise SystemExit("No instruments are chosen for this source in the settings.")
    each = min(pick["per_recording"] or len(instruments), len(instruments))
    # Consecutive recordings are usually the same tune by the same singer, so they get different instruments.
    jobs = [(t, a.out / a.source, [instruments[(i * each + k) % len(instruments)] for k in range(each)], settings) for i, t in enumerate(takes)]
    out = a.out / a.source
    good, bad = [], []
    with Pool(a.jobs) as pool:
        for i, (take, row) in enumerate(pool.imap_unordered(_job, jobs), 1):
            row = dict(source=a.source, licence=licence, split=split(take, test_singers), **row)
            (bad if "rejected" in row else good).append(row)
            if i % 200 == 0:
                print(f"{i}/{len(takes)}", flush=True)
    for name, rows in (("manifest", good), ("rejected", bad)):
        path = out / f"{name}.csv"
        if rows:
            rows.sort(key=lambda r: r["id"])
            keys = list(dict.fromkeys(k for r in rows for k in r))
            path.parent.mkdir(parents=True, exist_ok=True)
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, keys)
                w.writeheader()
                w.writerows(rows)
    print(f"{len(good)} pairs, {sum(r['seconds'] for r in good) / 3600:.2f} hours, {len(bad)} rejected, in {out}")


if __name__ == "__main__":
    main()
