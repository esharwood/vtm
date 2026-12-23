import mido
import numpy as np
import pytest
import torch

from voice2inst import features as ft
from voice2inst import model, voice
from voice2inst.clip import write_training_clip
from voice2inst.engine import Engine
from voice2inst.notes import NoteTracker, parse_scale, write_midi


def tone(notes, seconds=0.5, gap=0.1, level=0.2):
    """A buzzy, voice-like source singing the given MIDI notes."""
    out = []
    for m in notes:
        t = np.arange(int(seconds * ft.SR)) / ft.SR
        f = ft.midi_to_hz(m)
        x = sum(np.sin(2 * np.pi * f * k * t) / k for k in range(1, 12) if f * k < 20000)
        env = np.minimum(1, np.minimum(t, t[::-1]) / 0.02)
        out += [level * x * env, np.zeros(int(gap * ft.SR))]
    return np.concatenate(out).astype(np.float32)


@pytest.mark.parametrize("midi", [38, 45, 57, 69, 81, 93])
def test_pitch_is_accurate(midi):
    f0, conf, _ = ft.analyze(tone([midi]))
    mid = slice(10, 45)
    assert np.all(conf[mid] > 0.9)
    assert np.max(np.abs(ft.hz_to_midi(f0[mid]) - midi)) < 0.1


def test_silence_and_noise_are_unvoiced():
    _, conf, loud = ft.analyze(np.zeros(ft.SR, np.float32))
    assert conf.max() == 0 and loud.max() <= -100
    noise = np.random.default_rng(0).normal(0, 0.1, ft.SR).astype(np.float32)
    assert np.mean(ft.analyze(noise)[1] > 0.8) < 0.02


def test_streaming_matches_offline():
    torch.manual_seed(0)
    m = model.Instrument(40, 32).eval()
    midi, loud = 60 + torch.randn(1, 50).cumsum(1) * 0.3, torch.randn(1, 50)
    noise = torch.rand(1, 50 * ft.HOP) * 2 - 1
    with torch.no_grad():
        whole, _ = m(midi, loud, noise=noise)
        state, parts = None, []
        for i in range(50):
            y, state = m(midi[:, i : i + 1], loud[:, i : i + 1], state, noise[:, i * ft.HOP : (i + 1) * ft.HOP])
            parts.append(y)
    assert torch.allclose(whole, torch.cat(parts, 1), atol=2e-3)


def test_melody_becomes_the_same_notes(tmp_path):
    melody = [57, 59, 61, 57, 64, 64]
    engine = Engine(dict(voice.DEFAULT), midi=True, bend_range=2)
    _, events = engine.run(tone(melody))
    path = tmp_path / "m.mid"
    write_midi(path, events, 2)
    msgs = [m for m in mido.MidiFile(path)]
    assert [m.note for m in msgs if m.type == "note_on"] == melody
    assert [m.note for m in msgs if m.type == "note_off"] == melody


def test_vibrato_stays_one_note():
    tracker = NoteTracker(dict(voice.DEFAULT))
    events = []
    for i in range(200):
        events += tracker.step(60 + 0.6 * np.sin(2 * np.pi * 5.5 * i / 100), True, -25)
    assert sum(e[0] == "on" for e in events) == 1


def test_scale_snaps():
    t = NoteTracker(dict(voice.DEFAULT), scale=parse_scale("C major"))
    assert t.quantize(61.2) in (60, 62) and t.quantize(64.1) == 64
    assert parse_scale("Bb minor pentatonic") == {10, 1, 3, 5, 8}
    with pytest.raises(ValueError):
        parse_scale("H major")


def test_voice_profile_learns_range():
    x = np.concatenate([np.zeros(ft.SR, np.float32), tone(range(50, 63))])
    p = voice.learn(x)
    assert 49 < p["midi_lo"] < 52 and 60 < p["midi_hi"] < 63
    assert p["gate"] < p["loud_lo"]
    with pytest.raises(ValueError):
        voice.learn(np.zeros(ft.SR * 5, np.float32))


def test_training_clip_covers_range(tmp_path):
    path = tmp_path / "c.mid"
    write_training_clip(path, 48, 72, minutes=5)
    held, seen = set(), set()
    for m in mido.MidiFile(path):
        if m.type == "note_on":
            assert not held, "must stay monophonic"
            held.add(m.note)
            seen.add(m.note)
        elif m.type == "note_off":
            held.discard(m.note)
    assert seen == set(range(48, 73))


def test_train_then_play(tmp_path):
    import soundfile as sf

    from voice2inst.train import train

    sf.write(tmp_path / "a.wav", tone([55, 57, 59, 60, 62], seconds=1.5), ft.SR)
    out = tmp_path / "toy.pt"
    train([tmp_path], out, steps=3, batch=2, device="cpu")
    engine = Engine(dict(voice.DEFAULT), model.load(out), midi=True)
    y, events = engine.run(tone([57, 60]))
    assert np.isfinite(y).all() and np.abs(y).max() <= 1 and np.abs(y).max() > 0
    assert any(e[0] == "on" for _, e in events)


def make_bank():
    from voice2inst import sampled

    notes = []
    for m in range(52, 70, 3):
        x = tone([m], seconds=1.5, gap=0)
        n = len(x) // ft.HOP
        notes.append(dict(audio=x, midi=np.full(n, m, np.float32), loud=np.full(n, -20.0), pitch=float(m), level=-20.0))
    meta = dict(loud_mean=-22.0, loud_std=5.0, loud_lo=-32.0, loud_hi=-15.0, midi_median=57.0)
    return sampled.Sampled(notes), meta


def test_sampled_instrument_follows_pitch_without_clicks():
    engine = Engine(dict(voice.DEFAULT), make_bank(), midi=True)
    y, _ = engine.run(tone([57, 62, 66], seconds=2.5, gap=0))  # long enough to loop
    y = y.mean(1)
    f0, conf, _ = ft.analyze(y)
    for i, m in enumerate([57, 62, 66]):
        part = slice(i * 250 + 40, i * 250 + 240)
        assert np.mean(np.abs(ft.hz_to_midi(f0[part]) - m) < 0.2) > 0.97
        level = ft.analyze(y)[2][part]
        assert level.max() - level.min() < 4, "crossfades must not dip or bump"
    assert np.abs(y).max() <= 1


def test_consonant_gap_does_not_retrigger():
    x = tone([57], seconds=1.0, gap=0)
    x[24000:27000] = 0  # 60 ms closure
    y, _ = Engine(dict(voice.DEFAULT), make_bank()).run(x)
    level = ft.analyze(y.mean(1))[2]
    assert level[30:95].min() > level[30:95].max() - 9


def test_split_and_reload(tmp_path):
    import soundfile as sf

    from voice2inst import sampled

    sf.write(tmp_path / "a.wav", tone([55, 57, 60], seconds=1.0, gap=0), ft.SR)
    notes, meta = sampled.build([tmp_path / "a.wav"])
    assert [round(n["pitch"]) for n in notes] == [55, 57, 60]
    sampled.save(tmp_path / "b.npz", notes, meta)
    bank, meta2 = sampled.load(tmp_path / "b.npz")
    assert len(bank.notes) == 3 and meta2["loud_mean"] == pytest.approx(meta["loud_mean"])
