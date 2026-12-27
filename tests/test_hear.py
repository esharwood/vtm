import numpy as np
import pytest
import torch

from tests.test_notes_and_drums import MELODY, sing
from voice2inst import features as ft
from voice2inst import hear, voice
from voice2inst.cli import BUILT_IN
from voice2inst.transcribe import find_key, transcribe


def answers(notes, n):
    """What a perfect model would say about these (start, end, pitch) notes, in frames."""
    sung, start, pitch = np.zeros(n), np.zeros(n), np.full((n, hear.PITCHES), 1e-6)
    for s, e, p in notes:
        sung[s:e] = 1
        start[s - 1 : s + 2] = 0.5, 0.9, 0.5
        pitch[s:e, round((p - hear.LOW) * hear.STEPS)] = 1
    return sung, start, pitch


def test_answers_become_notes_including_repeats():
    want = [(20, 50, 60), (50, 90, 60), (100, 140, 64)]
    got = hear.to_notes(*answers(want, 200))
    assert np.allclose(got, [[0.2, 0.5, 60], [0.5, 0.9, 60], [1.0, 1.4, 64]], atol=0.02)


def test_a_faint_start_counts_only_where_the_pitch_really_changes():
    sung, start, pitch = answers([(20, 60, 60), (60, 100, 62)], 150)
    start[58:63] = 0.1, 0.2, 0.3, 0.2, 0.1
    assert [round(n[2]) for n in hear.to_notes(sung, start, pitch)] == [60, 62]
    sung, _, pitch = answers([(20, 60, 60), (60, 100, 60)], 150)
    assert len(hear.to_notes(sung, start, pitch)) == 1


def test_ends_move_to_where_the_voice_stops():
    conf, loud = np.full(300, 0.95), np.full(300, -20.0)
    conf[111:], loud[111:] = 0.2, -60  # voice stops at 1.10 s
    conf[41:45] = 0.3  # a consonant, too far from the end to matter
    for guess in (1.0, 1.1, 1.2):
        got = hear.settle_ends(np.array([[0.2, guess, 60.0]]), conf, loud)
        assert np.allclose(got, [[0.2, 1.1, 60]], atol=0.011)


def test_ends_never_run_into_the_next_note():
    conf, loud = np.full(300, 0.95), np.full(300, -20.0)
    got = hear.settle_ends(np.array([[0.2, 0.95, 60.0], [1.0, 2.0, 62.0]]), conf, loud)
    assert got[0, 1] <= 1.0 and got[1, 1] <= 3.0 and (got[:, 0] == [0.2, 1.0]).all()


def test_slips_are_not_notes():
    assert len(hear.to_notes(*answers([(20, 23, 60)], 100))) == 0


@pytest.mark.parametrize("midi", [45, 57, 69, 80])
def test_picture_shows_the_pitch_at_the_right_height_and_moment(midi):
    x = np.zeros(ft.SR, np.float32)
    t = np.arange(ft.SR // 2) / ft.SR
    x[ft.SR // 2 :] = 0.3 * np.sin(2 * np.pi * ft.midi_to_hz(midi) * t)
    seen = hear.picture(x)
    assert seen.shape == (100, hear.ROWS + hear.BANDS)
    assert abs(hear.LOW + seen[75, : hear.ROWS].argmax() / hear.STEPS - midi) < 0.7
    level = seen[:, hear.ROWS :].max(1).astype(float)
    assert abs(int(np.diff(level).argmax()) - 50) <= 2


def test_long_recordings_are_seen_without_seams():
    x = np.random.default_rng(0).normal(0, 0.1, ft.SR * 31).astype(np.float32)
    whole = hear.picture(x)
    assert len(whole) == 3100
    level = whole[:, hear.ROWS :].mean(1)
    assert abs(level[2995:3005].mean() - level.mean()) < 3 * level.std()


@pytest.mark.parametrize("detune", [-0.45, -0.2, 0.3, 0.49])
def test_notes_are_never_moved_more_than_half_a_semitone_to_reach_a_key(detune):
    tune = np.repeat([57, 59, 61, 62, 64, 66, 68, 69, 61, 57], 20) + detune + np.random.default_rng(0).normal(0, 0.2, 200)
    scale, _, tuning = find_key(tune)
    assert abs(tuning) <= 0.5 and len(scale) == 7


def test_model_size_and_output_shapes():
    a, b, c = hear.Hearer()(torch.rand(2, 50, hear.ROWS + hear.BANDS))
    assert a.shape == b.shape == (2, 50) and c.shape == (2, 50, hear.PITCHES)


@pytest.mark.skipif(not (BUILT_IN / "voice-notes.pt").exists(), reason="no trained model")
def test_trained_model_hears_a_melody():
    x = sing(MELODY)
    notes, _ = transcribe(x, voice.learn(x), listener=hear.Listener(BUILT_IN / "voice-notes.pt"))
    assert [n[2] for n in notes] == [m for m, _ in MELODY]


@pytest.mark.parametrize("bpm", [73.5, 95, 120])
def test_tempo_moves_the_beats_but_not_the_timing(tmp_path, bpm):
    import mido

    from voice2inst.notes import write_midi

    write_midi(tmp_path / "a.mid", [(100, ("on", 60, 90)), (250, ("off", 60))], 0, bpm)
    file = mido.MidiFile(tmp_path / "a.mid")
    notes = [m for m in file if m.type.startswith("note")]
    assert np.allclose([m.time for m in notes], [1.0, 1.5], atol=0.002)  # still seconds as sung
    ticks = [m.time for m in file.tracks[0] if m.type.startswith("note")]
    assert abs(ticks[0] / 480 - bpm / 60) < 0.002  # one second is this many beats
