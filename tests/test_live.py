"""Runs the live loop against a stand-in audio driver and MIDI port."""

import sys
import types

import numpy as np

from voice2inst import voice
from voice2inst import features as ft
from voice2inst.engine import Engine
from tests.test_voice2inst import tone


def test_live_sends_notes_and_cleans_up(monkeypatch):
    sent, closed = [], []
    song = tone([57, 60])

    class Stream:
        def __init__(self, callback, blocksize, **kw):
            self.callback, self.n = callback, blocksize

        def __enter__(self):
            for i in range(0, len(song) - self.n + 1, self.n):
                self.callback(song[i : i + self.n, None], self.n, None, None)

        def __exit__(self, *a):
            pass

    monkeypatch.setitem(sys.modules, "sounddevice", types.SimpleNamespace(InputStream=Stream))
    sys.modules.pop("voice2inst.live", None)
    from voice2inst import live

    class Port:
        def send(self, m):
            sent.append(m)
            if sum(x.type == "note_off" for x in sent) == 2:
                raise KeyboardInterrupt  # the user pressing Ctrl+C

        def panic(self):
            closed.append("panic")

        def close(self):
            closed.append("close")

    monkeypatch.setattr(live, "open_midi", Port)
    live.play(Engine(dict(voice.DEFAULT), midi=True))
    assert [m.note for m in sent if m.type == "note_on"] == [57, 60]
    assert closed == ["panic", "close"]
