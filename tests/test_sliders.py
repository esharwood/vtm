import io
import json
import sys
import threading
import types
import urllib.error
import urllib.request

import numpy as np
import pytest
import soundfile as sf

from tests.test_ableton import live  # noqa: F401
from tests.test_notes_and_drums import MELODY, sing
from voice2inst import features as ft
from voice2inst import sliders
from voice2inst.cli import BUILT_IN
from voice2inst.hear import Listener
from voice2inst.transcribe import _by_model


@pytest.fixture
def page(tmp_path, monkeypatch):
    monkeypatch.setattr(sliders, "SAVED", tmp_path / "home" / "sliders.json")
    server, desk = sliders.make_server(Listener(BUILT_IN / "voice-notes.pt"), port=0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    address = f"http://127.0.0.1:{server.server_port}"
    html = urllib.request.urlopen(address).read().decode()
    token = html.split('TOKEN = "')[1].split('"')[0]

    def call(path, body=None, headers=None, raw=False):
        data = body if isinstance(body, bytes) else json.dumps(body or {}).encode()
        r = urllib.request.Request(address + path, data, headers or {"X-Token": token})
        try:
            got = urllib.request.urlopen(r).read()
        except urllib.error.HTTPError as e:
            return {"status": e.code, **json.loads(e.read())}
        return got if raw else json.loads(got)

    yield call
    server.shutdown()
    server.server_close()


def as_wav(x, tmp_path):
    sf.write(tmp_path / "a.wav", x, ft.SR)
    return (tmp_path / "a.wav").read_bytes()


def test_sliders_change_the_notes_and_are_remembered(page, tmp_path):
    take = page("/open", as_wav(sing(MELODY), tmp_path))
    assert [n[2] for n in take["notes"]] == [m for m, _ in MELODY]
    few = len(page("/notes", {"sensitivity": 0, "correction": 100})["notes"])
    many = len(page("/notes", {"sensitivity": 100, "correction": 100})["notes"])
    assert few <= len(MELODY) <= many
    page("/notes", {"sensitivity": 30, "correction": 250})
    assert sliders.load() == {"sensitivity": 30, "correction": 100} == page("/start")["sliders"]


def test_midi_and_voice_can_be_fetched(page, tmp_path):
    page("/open", as_wav(sing(MELODY), tmp_path))
    assert page("/midi", {"bpm": 95}, raw=True)[:4] == b"MThd"
    assert page("/voice", raw=True)[:4] == b"RIFF"


def test_only_the_page_itself_may_ask(page):
    assert page("/start", headers={"X-Token": "guess"})["status"] == 403
    assert page("/start", headers={"Host": "elsewhere.example", "X-Token": "guess"})["status"] == 403


def test_problems_are_explained(page, tmp_path):
    assert "Record or open" in page("/midi")["error"]
    assert "Can't read" in page("/open", b"not audio")["error"]
    assert "silent" in page("/open", as_wav(np.zeros(ft.SR), tmp_path))["error"]
    assert "Not recording" in page("/stop")["error"]


def test_record_and_send_to_ableton(page, live, monkeypatch):  # noqa: F811
    x = sing(MELODY).astype(np.float32)

    class Stream:
        def __init__(self, callback, **_):
            self.callback = callback

        def start(self):
            self.callback(x[:, None], len(x), types.SimpleNamespace(currentTime=1.0, inputBufferAdcTime=0.99), None)

        stop = close = lambda self: None

    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(InputStream=Stream, query_devices=lambda: []))
    finish = live()
    assert page("/record") == {}
    assert len(page("/stop")["notes"]) == len(MELODY)
    assert page("/send")["slot"] == 1
    assert [n[0] for n in finish()[0][2]] == [m for m, _ in MELODY]


def test_pitch_correction_draws_in_borderline_notes_first():
    scale = {0, 2, 4, 5, 7, 9, 11}
    found = np.array([[i, i + 1, p] for i, p in enumerate((60, 62, 64, 65, 67, 61.4, 61.1))], float)
    last = lambda pull: [n[2] for n in _by_model(found, scale, pull)[0]][-2:]
    assert last(0) == [61, 61]
    assert last(0.4) == [62, 61]
    assert last(1) in ([62, 62], [62, 60])


def test_sensitivity_lets_in_fainter_notes():
    from tests.test_hear import answers

    sung, start, pitch = answers([(20, 60, 60), (60, 100, 60), (100, 140, 60)], 200)
    start[59:62] *= 0.4  # peaks of 0.36 and 0.9 where the same note repeats
    listener = Listener(BUILT_IN / "voice-notes.pt")
    count = lambda s: len(listener.decide((sung, start, pitch), np.full(200, 0.95), np.full(200, -20.0), s))
    assert [count(0.0), count(0.5), count(0.8)] == [2, 2, 3]
    assert count(None) == count(0.5)


def test_every_instrument_plays_the_take_and_single_notes(page, tmp_path):
    assert "Record or open" in page("/sound", {"instrument": "piano"})["error"]
    seconds = page("/open", as_wav(sing(MELODY), tmp_path))["seconds"]
    heard = {}
    for name in page("/start")["sounds"]:
        y, sr = sf.read(io.BytesIO(page("/sound", {"instrument": name}, raw=True)))
        assert sr == ft.SR and seconds < len(y) / sr < seconds + 2
        assert 0.05 < np.abs(y).max() < 1
        heard[name] = y
        one, _ = sf.read(io.BytesIO(page("/note", {"instrument": name, "pitch": 60}, raw=True)))
        assert np.abs(one).max() > 0.02
    assert not any(np.allclose(heard["piano"], y) for name, y in heard.items() if name != "piano")
    assert "no such instrument" in page("/sound", {"instrument": "../secret"})["error"]
    assert "no such note" in page("/note", {"instrument": "piano", "pitch": 400})["error"]


@pytest.mark.parametrize("name", ["piano", "acoustic-guitar"])  # the synths add a tone an octave below
def test_instruments_play_the_pitches_that_were_sung(page, tmp_path, name):
    take = page("/open", as_wav(sing(MELODY), tmp_path))
    y, _ = sf.read(io.BytesIO(page("/sound", {"instrument": name}, raw=True)))
    f0, conf, _ = ft.analyze(y.mean(1).astype(np.float32))
    for start, end, pitch, _ in take["notes"]:
        middle = slice(int(start * 100) + 15, int(end * 100) - 5)
        assert abs(np.median(ft.hz_to_midi(f0[middle])) - pitch) < 0.6
