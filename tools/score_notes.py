"""Scores voice-to-MIDI on Vocadito: 40 solo songs whose notes were marked by hand by two people.

Usage: python -m tools.score_notes VOCADITO_FOLDER [--model models/voice-notes.pt] [--show]

Nothing here is ever used for training. A note counts as right when it starts
within 50 ms and is within half a semitone of a hand-marked one. The scores:

  right      right notes, balancing missed ones against invented ones (F-score)
  +length    the same, but the note must also end in the right place
  start      note starts only, ignoring pitch
  pitch      of the notes that start in the right place, how many have the right pitch
  octave     the same, how many are exactly an octave (or two) out
  missed     marked notes that nothing was found for, as a share of the marked notes
  extra      found notes that nobody marked, as a share of the marked notes

A second test, --humming, uses the two HumTrans singers the model never heard.
There we know the tune they were asked to sing, so it checks the finished MIDI
notes, after rounding to the key, against the notes that were meant.

The two people do not fully agree with each other, so their score against each
other is shown as the practical ceiling.
"""

import argparse
import io
import zipfile
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import mir_eval.transcription as mt
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from tools.build_pairs import read_midi
from voice2inst import features as ft
from voice2inst import voice
from voice2inst.hear import Listener
from voice2inst.transcribe import transcribe

NAMES = ("right", "+length", "start", "pitch", "octave", "missed", "extra")


def score(ref, est):
    """Both are arrays of (start s, end s, midi pitch). Returns one value per NAMES."""
    if not len(est):
        return np.array([0, 0, 0, np.nan, np.nan, 1, 0.0])
    a, b = ref[:, :2], est[:, :2]
    fa, fb = ft.midi_to_hz(ref[:, 2]), ft.midi_to_hz(est[:, 2])
    right = mt.precision_recall_f1_overlap(a, fa, b, fb, offset_ratio=None)[2]
    full = mt.precision_recall_f1_overlap(a, fa, b, fb)[2]
    start = mt.onset_precision_recall_f1(a, b)[2]
    pairs = mt.match_note_onsets(a, b)
    gap = np.array([est[j, 2] - ref[i, 2] for i, j in pairs])
    near = float((np.abs(gap) <= 0.5).mean()) if len(gap) else np.nan
    octave = float(((np.abs(gap) > 6) & (np.abs(gap - 12 * np.round(gap / 12)) <= 0.5)).mean()) if len(gap) else np.nan
    return np.array([right, full, start, near, octave, 1 - len(pairs) / len(ref), (len(est) - len(pairs)) / len(ref)])


def marked(folder, clip, who):
    rows = np.loadtxt(next(p for p in folder.rglob(f"{clip}_notes{who}.csv") if p.name[0] != "."), delimiter=",", ndmin=2)
    return np.stack([rows[:, 0], rows[:, 0] + rows[:, 2], ft.hz_to_midi(rows[:, 1])], 1)


def by_rules(path, snap=True):
    """vtm's hand-written note finder."""
    x = ft.load_audio(path)
    x = x * (0.7 / np.abs(x).max())
    _, conf, loud = ft.analyze(x)
    voiced = conf > 0.8
    gate = max(np.percentile(loud, 5) + 6, np.percentile(loud[voiced], 95) - 35)
    notes, info = transcribe(x, dict(gate=gate, loud_lo=gate, loud_hi=gate + 30), snap=snap)
    return np.array([(s / 100, e / 100, n + info["tuning"]) for s, e, n, _ in notes]).reshape(-1, 3)


def humming(job):
    """(recording, notes that were meant), for a prepared HumTrans take where every written note was sung."""
    path, archive, midi = job
    sung, written = np.load(path)["notes"], read_midi(midi / f"{path.stem}.mid")
    if len(sung) != len(written) or (sung[:, 2] <= 0).any():
        return None
    pitch = np.array([p for *_, p in written], float)
    shift = np.round(np.median(sung[:, 2] - pitch))
    with zipfile.ZipFile(archive) as z:
        x, sr = sf.read(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith(f"/{path.stem}.wav") and "__MACOSX" not in n))), dtype="float32", always_2d=True)
    g = np.gcd(sr, ft.SR)
    return resample_poly(x.mean(1), ft.SR // g, sr // g).astype(np.float32), np.column_stack([sung[:, :2], pitch + shift])


def finished(x, listener=None):
    """What `voice2inst convert` would write, as (start s, end s, midi note)."""
    notes, _ = transcribe(x, voice.learn(x), listener=listener)
    return np.array([(s / 100, e / 100, n) for s, e, n, _ in notes], float).reshape(-1, 3)


def meant_score(ref, est):
    """The whole take may sit a semitone up or down, because singers drift and tuning is relative."""
    return max((score(ref, est + [0, 0, k]) for k in (-1, 0, 1)), key=lambda r: r[0]) if len(est) else score(ref, est)


def table(rows):
    print(f"{'':24}" + "".join(f"{n:>9}" for n in NAMES))
    for name, scores in rows.items():
        print(f"{name:24}" + "".join(f"{v:9.2f}" for v in np.nanmean(scores, 0)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--model", type=Path, nargs="*", default=[])
    p.add_argument("--show", action="store_true", help="also print every song")
    p.add_argument("--half", choices=["odd", "even"], help="only these songs: odd to look for problems, even to check a fix fairly")
    p.add_argument("--humming", type=Path, nargs=3, metavar=("PREPARED", "WAV_ZIP", "MIDI_FOLDER"))
    a = p.parse_args()
    files = sorted((f for f in a.folder.rglob("vocadito_*.wav") if f.name[0] != "."), key=lambda f: int(f.stem.split("_")[1]))
    if a.half:
        files = [f for f in files if int(f.stem.split("_")[1]) % 2 == (a.half == "odd")]
    refs = [[marked(a.folder, f.stem, who) for who in ("A1", "A2")] for f in files]
    found = {}
    with Pool(4) as pool:
        found["rules, snapped to key"] = pool.map(by_rules, files)
        found["rules, every semitone"] = pool.map(partial(by_rules, snap=False), files)
    for m in a.model:
        found[m.stem] = [Listener(m).notes(ft.load_audio(f)) for f in files]
    # Averaged over the two people, so neither one's habits decide the result.
    rows = {k: np.array([np.mean([score(r, e) for r in rs], 0) for rs, e in zip(refs, v)]) for k, v in found.items()}
    rows["one person vs the other"] = np.array([(score(x, y) + score(y, x)) / 2 for x, y in refs])
    table(rows)
    if a.show:
        print()
        for i, f in enumerate(files):
            print(f"{f.stem:14}" + "  ".join(f"{v[i, 0]:.2f}" for v in rows.values()))

    if a.humming:
        prepared, archive, midi = a.humming
        takes = sorted(f for f in prepared.glob("*.npz") if f.name[:3] in ("F05", "M05"))
        takes = takes[:: max(len(takes) // 100, 1)]
        with Pool(4) as pool:
            songs = [s for s in pool.map(humming, [(t, archive, midi) for t in takes]) if s]
            rows = {"rules": np.array([meant_score(r, e) for (_, r), e in zip(songs, pool.map(finished, [x for x, _ in songs]))])}
        for m in a.model:
            ears = Listener(m)
            rows[m.stem] = np.array([meant_score(r, finished(x, ears)) for x, r in songs])
        print(f"\nFinished notes against the tune that was meant, {len(songs)} takes by singers it never heard")
        table(rows)


if __name__ == "__main__":
    main()
