import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from voice2inst import ableton

# Live 10 runs scripts on Python 2.7. Set PYTHON27 to also test there.
PYTHONS = [sys.executable] + ([os.environ["PYTHON27"]] if os.environ.get("PYTHON27") else [])
EVENTS = [(100, ("on", 60, 90)), (150, ("off", 60)), (150, ("on", 62, 80)), (200, ("off", 62))]


@pytest.fixture(params=PYTHONS)
def live(request):
    running = []

    def start(kind=""):
        p = subprocess.Popen([request.param, str(Path(__file__).parent / "ableton_stand_in.py"), kind],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        assert p.stdout.readline().strip() == "ready"
        running.append(p)


        def finish():
            return json.loads(p.communicate("\n", timeout=5)[0])

        def tell(command):
            p.stdin.write(command + "\n")
            p.stdin.flush()
            return json.loads(p.stdout.readline()) if command == "tracks" else None

        finish.tell = tell
        return finish

    yield start
    for p in running:
        p.kill()
        p.wait()


def test_a_take_becomes_a_clip_at_the_projects_tempo(live):
    finish = live()
    state = ableton.ask("status")
    assert state["tempo"] == 90 and state["midi"] and state["track"] == "Pi\u00e4no"
    notes, beats = ableton.to_clip(EVENTS, state, time.time())
    assert ableton.ask("clip", notes=notes, beats=beats, name="Voice 1")["slot"] == 1
    assert ableton.ask("clip", notes=notes, beats=beats, name="Voice 2")["slot"] == 2
    clips = finish()
    assert [c[1] for c in clips] == ["Voice 1", "Voice 2"]
    length, _, notes = clips[0]
    assert length == 4
    assert np.allclose([n[:4] for n in notes], [[60, 0, 0.75, 90], [62, 0.75, 0.75, 80]])


def test_a_full_track_gets_a_new_slot(live):
    finish = live("full")
    assert ableton.ask("clip", notes=[[60, 0, 1, 90]], beats=4.0, name="Voice 1")["slot"] == 3
    assert len(finish()) == 1


def test_audio_tracks_are_refused_with_a_reason(live):
    finish = live("audio")
    with pytest.raises(SystemExit, match="MIDI track"):
        ableton.ask("clip", notes=[[60, 0, 1, 90]], beats=4.0, name="Voice 1")
    assert finish() == []


def test_a_long_take_arrives_whole(live):
    finish = live()
    ableton.ask("clip", notes=[[60, i, 0.5, 90] for i in range(20000)], beats=20000.0, name="Long")
    assert len(finish()[0][2]) == 20000


def test_strangers_are_ignored(live):
    finish = live()
    for words in (b"POST / HTTP/1.1\r\n\r\n" + b'{"voice2inst": "clip"}\n', b"[]\n", b"\xff\xfe\n", b""):
        with socket.create_connection(("127.0.0.1", ableton.PORT), timeout=5) as s:
            s.sendall(words)
            s.shutdown(socket.SHUT_WR)
            try:
                assert s.recv(100) == b""
            except ConnectionResetError:
                pass
    assert ableton.ask("status")["tempo"] == 90
    assert finish() == []


def test_the_shared_clock_puts_sung_beats_on_the_beat(live):
    finish = live("playing")
    first = ableton.ask("status")
    began = first["at"]  # a take that starts 0.2 of a beat after some beat, sung on the later beats
    offset = -first["beat"] % 1 / 1.5
    events = [(100 * (offset + k / 1.5), ("on" if k % 2 == 0 else "off", 60, 90)[: 3 if k % 2 == 0 else 2]) for k in range(6)]
    time.sleep(0.4)
    notes, _ = ableton.to_clip(events, ableton.ask("status"), began)
    finish()
    assert all(abs(n[1] - round(n[1])) < 0.03 for n in notes) and 0 <= notes[0][1] < 4.03


def test_without_playback_the_clip_starts_at_the_first_note():
    state = dict(tempo=120, bar=4.0, playing=False, beat=3.3, at=0)
    notes, beats = ableton.to_clip(EVENTS, state, 50.0)
    assert np.allclose([n[1:3] for n in notes], [[0, 1], [1, 1]]) and beats == 4
    assert ableton.to_clip([], state, 0) == ([], 0.0)


def test_repeated_notes_that_touch_are_both_kept():
    events = sorted([(0, ("on", 60, 90)), (50, ("off", 60)), (50, ("on", 60, 90)), (90, ("off", 60))], key=lambda e: (e[0], e[1][0] == "on"))
    notes, _ = ableton.to_clip(events, dict(tempo=60, bar=4.0, playing=False), 0)
    assert np.allclose([n[1:3] for n in notes], [[0, 0.5], [0.5, 0.4]])


def test_no_ableton_says_what_to_do():
    with pytest.raises(SystemExit, match="Control Surface"):
        ableton.ask("status")


def test_install_copies_the_script(tmp_path):
    target = ableton.install(tmp_path)
    assert target == tmp_path / "Remote Scripts" / "Voice2Inst"
    assert (target / "__init__.py").read_text() == (ableton.SCRIPT / "__init__.py").read_text()
    with pytest.raises(SystemExit, match="User Library"):
        ableton.install(tmp_path / "missing")


def test_sing_from_mic_to_clip(live, monkeypatch, capsys):
    from tests.test_notes_and_drums import MELODY, sing
    from voice2inst import cli

    finish = live()
    x, answers = sing(MELODY), iter(["", "q"])
    monkeypatch.setattr("builtins.input", lambda *_: next(answers))
    monkeypatch.setattr(ableton, "record_until_enter", lambda mic: (x, time.time() - len(x) / 48000))
    cli.main(["sing"])
    (_, name, notes), = finish()
    assert name == "Voice 1" and [n[0] for n in notes] == [m for m, _ in MELODY]
    assert "slot 1" in capsys.readouterr().out


def test_tracks_are_added_once_and_ready_to_record(live):
    tell = live().tell
    assert not ableton.ask("status")["ready"]
    assert ableton.ask("setup")["made"] == ["Voice", "Voice notes"]
    assert ableton.ask("setup")["made"] == [] and ableton.ask("status")["ready"]
    _, sung, notes = tell("tracks")
    assert (sung["name"], sung["arm"], sung["monitor"]) == ("Voice", True, 2) and not notes["arm"]


def test_presets_come_from_live_and_load_on_the_notes_track(live):
    tell = live().tell
    with pytest.raises(SystemExit, match="Set up tracks"):
        ableton.load("piano", "Grand Piano.adg")
    ableton.ask("setup")
    names = ableton.presets("piano")
    assert names == ["My Piano.adg", "Bright Keys.adg", "Grand Piano.adg"]
    assert ableton.best("piano", names) == "Grand Piano.adg"
    assert all(ableton.presets(name) for name in ableton.PRESETS)
    ableton.load("piano", "Grand Piano.adg")
    assert [t["instrument"] for t in tell("tracks")] == [None, None, "Grand Piano.adg"]
    with pytest.raises(SystemExit, match="no preset"):
        ableton.load("piano", "Gone.adg")


def test_check_reports_without_changing_anything(live, capsys):
    from voice2inst import cli

    tell = live().tell
    before = tell("tracks")
    cli.main(["check-ableton"])
    out = capsys.readouterr().out
    assert "Live 10.1.43" in out and "yes  Can load instruments" in out and "no   No Voice track yet" in out
    assert tell("tracks") == before


def test_an_older_script_is_noticed(live):
    from voice2inst import cli

    live("old")
    with pytest.raises(SystemExit, match="older Voice2Inst script"):
        cli.main(["check-ableton"])


def test_beats_follow_the_file_whatever_its_rate_or_warping(tmp_path):
    import soundfile as sf

    path = str(tmp_path / "a.wav")
    sf.write(path, np.random.default_rng(0).normal(0, 0.1, (44100 * 5, 2)), 44100)
    told = dict(file=path, name="a", warped=True, begin=2.0, end=6.0, tempo=120.0, beats=[2.0, 4.0, 6.0], places=[0.2, 0.4, 0.8])
    clip = ableton.Clip(told)  # one beat is 0.5 s, then 1 s
    assert clip.length == 4 and abs(len(clip.audio) - 48000 * 3) < 5
    found = [(0, 50, 60, 0.5), (100, 200, 62, 0.5), (290, 400, 64, 1.0), (300, 400, 65, 1.0)]
    assert np.allclose(clip.notes(found), [[60, 0, 1, 75], [62, 2, 1, 75], [64, 3.9, 0.1, 120]])
    clip = ableton.Clip(dict(told, warped=False, begin=1.0, end=3.0, tempo=90.0))
    assert clip.length == 3 and np.allclose(clip.notes([(100, 150, 60, 0.5)], 12), [[72, 1.5, 0.75, 75]])
    with pytest.raises(ValueError, match="Can't read"):
        ableton.Clip(dict(told, file=str(tmp_path / "missing.wav")))


def test_the_program_and_the_script_agree_on_the_version(live):
    live()
    assert ableton.ask("status")["script"] == ableton.VERSION
