import numpy as np
import pytest

from tests.test_voice2inst import tone
from voice2inst import drums, voice
from voice2inst import features as ft
from voice2inst.engine import Engine
from voice2inst.notes import NoteTracker
from voice2inst.player import NotePlayer, Reverb, load_bank, save_bank
from voice2inst.synth import PRESETS, Synth
from voice2inst.transcribe import transcribe

MELODY = [(57, 0.4), (59, 0.3), (61, 0.5), (62, 0.3), (64, 0.7), (61, 0.3), (59, 0.4), (57, 0.8)]


def sing(melody, seed=0, detune=0.25):
    """An untidy singer: flat tuning, scoops, slides, vibrato and wobble."""
    rng = np.random.default_rng(seed)
    curve, level = [], []
    for m, sec in melody:
        n = int(sec * 100)
        t = np.arange(n) / 100
        p = m + detune - 1.5 * np.exp(-t / 0.04) + 0.35 * np.sin(2 * np.pi * 5.5 * t) * (t > 0.15)
        curve.append(p)
        level.append(np.minimum(1, 0.25 + t / 0.05))
    curve = np.concatenate(curve)
    curve += np.convolve(rng.normal(0, 0.4, len(curve)), np.ones(5) / 5, "same")
    up = lambda a: np.interp(np.arange(len(a) * ft.HOP) / ft.HOP, np.arange(len(a)), a)
    phase = 2 * np.pi * np.cumsum(ft.midi_to_hz(up(curve))) / ft.SR
    x = sum(np.sin(k * phase) / k for k in range(1, 15)) * up(np.concatenate(level)) * 0.15
    return np.concatenate([np.zeros(4800), x, np.zeros(9600)]).astype(np.float32)


@pytest.mark.parametrize("seed", range(4))
def test_untidy_singing_becomes_the_intended_notes(seed):
    x = sing(MELODY, seed)
    notes, info = transcribe(x, voice.learn(x))
    assert [n[2] for n in notes] == [m for m, _ in MELODY]
    starts = 0.1 + np.cumsum([0] + [s for _, s in MELODY[:-1]])
    assert np.max(np.abs(np.array([n[0] for n in notes]) / 100 - starts)) < 0.09
    assert abs(info["tuning"] - 0.25) < 0.15


def test_repeated_syllables_repeat_the_note():
    x = tone([60], seconds=1.2, gap=0)
    dip = 1 - 0.9 * np.exp(-(((np.arange(len(x)) / ft.SR - 0.6) / 0.03) ** 2))
    notes, _ = transcribe((x * dip).astype(np.float32), dict(voice.DEFAULT))
    assert [n[2] for n in notes] == [60, 60]
    tracker, ons = NoteTracker(dict(voice.DEFAULT)), 0
    f0, conf, loud = ft.analyze((x * dip).astype(np.float32))
    for f, c, l in zip(f0, conf, loud):
        ons += sum(e[0] == "on" for e in tracker.step(ft.hz_to_midi(f), c > 0.8, l))
    assert ons == 2


def test_silence_gives_no_notes():
    assert transcribe(np.zeros(ft.SR, np.float32), dict(voice.DEFAULT))[0] == []


def test_bank_round_trip_and_playback(tmp_path):
    x = np.stack([tone([60], gap=0, seconds=2.0)] * 2, 1)
    save_bank(tmp_path / "b.npz", [dict(audio=x, pitch=60.0, velocity=1.0)], {"midi_median": 60, "release": 0.1})
    bank, meta = load_bank(tmp_path / "b.npz")
    bank.on(64, 1.0)
    y = np.concatenate([bank.render() for _ in range(60)])
    f0, _, _ = ft.analyze(y.mean(1))
    assert abs(ft.hz_to_midi(np.median(f0[20:50])) - 64) < 0.1
    bank.off(64)
    for _ in range(30):
        bank.render()
    assert not bank.playing


def test_reverb_matches_direct_convolution():
    r = Reverb(seconds=0.1)
    x = np.random.default_rng(0).normal(size=(480 * 20, 2)).astype(np.float32)
    y = np.concatenate([r.process(x[i : i + 480]) for i in range(0, len(x), 480)])
    ir = np.fft.irfft(r.h, 960, axis=1)[:, :480].reshape(-1, 2)
    want = x[:, 0] + np.convolve(x[:, 0], ir[:, 0])[: len(x)]
    assert np.allclose(y[:, 0], want, atol=1e-3)


@pytest.mark.parametrize("name", PRESETS)
def test_synths_play_in_tune_and_stop(name):
    s = Synth(name)
    s.on(57, 0.8)
    y = np.concatenate([s.render(57.0, 0.7) for _ in range(60)])
    assert np.isfinite(y).all() and 0.05 < np.abs(y).max() < 1
    f0, conf, _ = ft.analyze(y.mean(1))
    err = (ft.hz_to_midi(np.median(f0[25:55])) - 57) % 12
    assert min(err, 12 - err) < 0.15
    s.off(57)
    tail = np.concatenate([s.render() for _ in range(500)])
    assert np.abs(tail[-4800:]).max() < 1e-3


def test_synth_level_changes_do_not_click():
    s = Synth("synth-bass")
    s.on(45, 0.8)
    y = np.concatenate([s.render(45.0, 0.9 if (i // 8) % 2 else 0.2) for i in range(100)]).mean(1)
    spec = np.abs(np.fft.rfft(y[9600:] * np.hanning(len(y) - 9600))) ** 2
    freqs = np.fft.rfftfreq(len(y) - 9600, 1 / ft.SR)
    assert spec[freqs > 8000].sum() / spec.sum() < 1e-5


def hit(kind, rng):
    """Mouth-like drum sounds: a thump, a noisy crack, a hiss."""
    from scipy.signal import butter, sosfilt

    t = np.arange(int(0.12 * ft.SR)) / ft.SR
    noise = rng.normal(size=len(t))
    band = lambda lo, hi: sosfilt(butter(2, [lo, hi], "band", fs=ft.SR, output="sos"), noise)
    if kind == "kick":
        x = np.sin(2 * np.pi * (70 + 60 * np.exp(-t / 0.02)) * t) * np.exp(-t / 0.04) + 0.05 * band(300, 3000)
    elif kind == "snare":
        x = band(900, 5000) * np.exp(-t / 0.04)
    else:
        x = band(7000, 14000) * np.exp(-t / 0.03)
    return 0.4 * rng.uniform(0.6, 1) * x / np.abs(x).max()


def beat(names, seed=0, gap=0.25):
    rng = np.random.default_rng(seed)
    out = np.zeros(int((len(names) * gap + 0.4) * ft.SR), np.float32) + rng.normal(0, 3e-4, 1)
    for i, n in enumerate(names):
        h = hit(n, rng)
        a = int((0.1 + i * gap) * ft.SR)
        out[a : a + len(h)] += h
    return out.astype(np.float32)


def test_beatbox_becomes_the_same_pattern():
    pattern = ["kick", "hat", "snare", "hat", "kick", "kick", "snare", "hat"] * 2
    _, events = Engine(dict(voice.DEFAULT), midi=True, drums={}).run(beat(pattern))
    ons = [(t, e[1]) for t, e in events if e[0] == "on"]
    assert [n for _, n in ons] == [drums.HITS[p] for p in pattern]
    late = np.array([t for t, _ in ons]) / 100 - (0.1 + 0.25 * np.arange(len(pattern)))
    assert late.max() < 0.06


def test_drums_learn_a_personal_mapping():
    # This person uses a hiss for the snare and a crack for the hat.
    takes = {"kick": beat(["kick"] * 8, 1), "snare": beat(["hat"] * 8, 2), "hat": beat(["snare"] * 8, 3)}
    profile, accuracy = drums.learn(takes)
    assert accuracy > 0.9
    _, events = Engine(dict(voice.DEFAULT), midi=True, drums=profile).run(beat(["kick", "snare", "hat"], 9))
    assert [e[1] for _, e in events if e[0] == "on"] == [36, 42, 38]
    with pytest.raises(ValueError):
        drums.learn({"kick": np.zeros(ft.SR, np.float32)})
