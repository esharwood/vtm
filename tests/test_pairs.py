import sys
import tomllib
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
import build_pairs as bp
from voice2inst import features as ft

SETTINGS = tomllib.loads(bp.SETTINGS.read_text())
SCORE = [(0.0, 0.4, 60), (0.5, 0.9, 60), (1.0, 1.4, 64), (1.5, 1.9, 67), (2.0, 2.8, 65)]
SUNG = [(1.05, 1.42, 60), (1.61, 1.95, 60), (2.02, 2.45, 64), (2.60, 2.95, 67), (3.12, 3.9, 65)]


def hum(notes, seconds, transpose=0):
    """A buzzy tone with vibrato, standing in for a singer."""
    x = np.random.default_rng(0).normal(0, 1e-4, int(seconds * ft.SR))
    for s, e, p in notes:
        t = np.arange(int((e - s) * ft.SR)) / ft.SR
        f = ft.midi_to_hz(p + transpose + 0.2 * np.sin(2 * np.pi * 5 * t))
        phase = 2 * np.pi * np.cumsum(f) / ft.SR
        env = np.minimum(1, np.minimum(t, t[::-1]) / 0.02)
        a = int(s * ft.SR)
        x[a : a + len(t)] += 0.2 * env * sum(np.sin(k * phase) / k for k in range(1, 6))
    return x.astype(np.float32)


def aligned(x):
    f0, conf, loud = ft.analyze(x)
    active = (conf > 0.8) & (loud > -60)
    return bp.align(SCORE, ft.hz_to_midi(np.maximum(f0, 1)), conf, active, loud)


def test_score_moves_to_the_singer():
    notes, shift = aligned(hum(SUNG, 4.5, transpose=-12))
    assert round(shift) == -12
    assert len(notes) == len(SUNG)
    for (s, e, p, *_), (s0, e0, p0) in zip(notes, SUNG):
        assert p == p0
        assert abs((s - bp.LATENCY) / 100 - s0) < 0.05


def test_pair_shares_one_clock(tmp_path):
    import soundfile as sf

    sf.write(tmp_path / "a.wav", hum(SUNG, 4.5), ft.SR)
    take = bp.Take("a", "s", "a", tmp_path / "a.wav", SCORE, align=True)
    row = bp.build(take, tmp_path / "out", ["piano", "synth-lead"], SETTINGS)
    assert "rejected" not in row and row["pitch_match"] > 0.95
    voice, _ = sf.read(tmp_path / "out/a/voice.flac")
    for name in ("piano", "synth-lead"):
        y, _ = sf.read(tmp_path / f"out/a/{name}.flac")
        assert len(y) == len(voice)
        start = np.argmax(np.abs(y) > 0.05) / ft.SR
        assert abs(start - SUNG[0][0]) < 0.05


def test_wrong_song_is_rejected(tmp_path):
    import soundfile as sf

    wrong = [(s, e, p) for (s, e, _), p in zip(SUNG, (60, 71, 55, 62, 74))]
    sf.write(tmp_path / "a.wav", hum(wrong, 4.5), ft.SR)
    take = bp.Take("a", "s", "a", tmp_path / "a.wav", SCORE, align=True)
    assert "rejected" in bp.build(take, tmp_path / "out", ["piano"], SETTINGS)


def test_settings_change_the_result(tmp_path):
    import json
    import soundfile as sf

    sf.write(tmp_path / "a.wav", hum(SUNG, 4.5), ft.SR)
    take = bp.Take("a", "s", "a", tmp_path / "a.wav", SCORE, align=True)

    def notes(**feel):
        bp.build(take, tmp_path / "out", ["piano"], {**SETTINGS, "feel": {"timing": 1.0, "loudness": 1.0, **feel}})
        return json.loads((tmp_path / "out/a/notes.json").read_text())["notes_list"]

    gaps = np.diff([n["start"] for n in notes(timing=0.0)])
    assert np.allclose(gaps, np.diff([n[0] for n in SCORE]), atol=0.02)
    assert len({n["velocity"] for n in notes(loudness=0.0)}) == 1
    strict = {**SETTINGS, "clips": {**SETTINGS["clips"], "longest": 2.0}}
    assert bp.build(take, tmp_path / "out", ["piano"], strict)["rejected"] == "too short or too long"
