"""Gets singing ready for training: pictures of the sound, and corrected notes.

Usage: python -m tools.prepare_hearer humtrans HUMTRANS_WAV_ZIP MIDI_FOLDER OUT
       python -m tools.prepare_hearer pairs FOLDER_FROM_BUILD_PAIRS OUT

HumTrans singers followed a melody in their headphones, so its written notes
are a little early or late. Each note is moved to where it was really sung,
and given the pitch that was really sung. Takes that do not fit are left out.
"""

import io
import json
import random
import sys
import tomllib
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from tools.build_pairs import LATENCY, SETTINGS, align, problem, read_midi
from voice2inst import features as ft
from voice2inst.hear import picture

_zip = None


def _load(data):
    x, sr = sf.read(data, dtype="float32", always_2d=True)
    g = np.gcd(sr, ft.SR)
    return resample_poly(x.mean(1), ft.SR // g, sr // g).astype(np.float32)


def _save(out, name, x, notes):
    np.savez(out / f"{name}.npz", seen=picture(x), notes=np.array(notes, np.float32))


def humtrans(job):
    path, member, score, out, clips = job
    global _zip
    _zip = _zip or zipfile.ZipFile(path)
    name = Path(member).stem
    if (out / f"{name}.npz").exists():
        return None
    x = _load(io.BytesIO(_zip.read(member)))
    if len(x) < ft.SR or np.abs(x).max() < 1e-4:
        return "empty"
    x = x * (0.7 / np.abs(x).max())
    f0, conf, loud = ft.analyze(x)
    voiced = conf > 0.8
    if voiced.sum() < 50:
        return "no clear singing"
    active = voiced & (loud > max(np.percentile(loud, 5) + 6, np.percentile(loud[voiced], 95) - 35))
    if active.sum() < 50:
        return "no clear singing"
    midi = ft.hz_to_midi(np.maximum(f0, 1))
    written = read_midi(score)
    fit = align(written, midi, conf, active, loud) if written else None
    if fit is None:
        return "score does not fit"
    spans, shift = fit
    label = np.full(len(loud), np.nan)
    for s, e, p, *_ in spans:
        label[s:e] = p + shift
    under = active & ~np.isnan(label)
    row = dict(seconds=len(x) / ft.SR, notes_found=len(spans) / len(written), covered=under.sum() / active.sum(),
               pitch_match=float((np.abs(midi[under] - label[under]) < 1).mean()) if under.any() else 0.0)
    why = problem(row, clips)
    if why:
        return why
    notes = []
    for s, e, p, *_ in spans:
        sung = midi[s:e][active[s:e]]
        sung = sung[np.abs(sung - p - shift) < 1]
        # 0 marks a note whose sung pitch is unclear; training skips its pitch but uses its timing.
        notes.append(((s - LATENCY) / 100, (e - LATENCY) / 100, float(np.median(sung)) if len(sung) >= 4 else 0.0))
    _save(out, name, x, notes)
    return "kept"


def pairs(job):
    folder, out = job
    row = json.loads((folder / "notes.json").read_text())
    x = _load(folder / "voice.flac")
    _save(out, folder.name, x, [(n["start"], n["end"], n["pitch"] + row["tuning"]) for n in row["notes_list"]])
    return "kept"


def main():
    kind, *rest = sys.argv[1:]
    out = Path(rest[-1])
    out.mkdir(parents=True, exist_ok=True)
    if kind == "pairs":
        work, jobs = pairs, [(p.parent, out) for p in sorted(Path(rest[0]).rglob("notes.json"))]
    else:
        clips = tomllib.loads(SETTINGS.read_text())["clips"]
        scores = {p.stem: p for p in Path(rest[1]).rglob("*.mid")}
        names = [n for n in zipfile.ZipFile(rest[0]).namelist() if n.endswith(".wav") and "__MACOSX" not in n and Path(n).stem in scores]
        random.Random(0).shuffle(names)  # so a part-finished run is already a fair sample
        work, jobs = humtrans, [(rest[0], n, scores[Path(n).stem], out, clips) for n in names]
    count = {}
    with Pool() as pool:
        for i, why in enumerate(pool.imap_unordered(work, jobs), 1):
            count[why] = count.get(why, 0) + 1
            if i % 500 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} {count}", flush=True)


if __name__ == "__main__":
    main()
