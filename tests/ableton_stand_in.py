"""A stand-in for Ableton Live that loads the real script. Works on Python 2.7, which Live 10 uses, and on 3.

Usage: python tests/ableton_stand_in.py [audio|full|playing]   (prints the clips it was given when told to stop)
"""

from __future__ import print_function

import json
import os
import select
import sys
import time
import types


class Thing(object):
    def __init__(self, **k):
        self.__dict__.update(k)


class Clip(object):
    def set_notes(self, notes):
        # Live's own checks: a tuple of (int, float, float, int, bool)
        assert isinstance(notes, tuple)
        for n in notes:
            assert [type(v) for v in n] == [int, float, float, int, bool], n
            assert 0 <= n[0] < 128 and n[1] >= 0 and n[2] > 0 and 1 <= n[3] <= 127, n
        self.notes = notes


class Slot(object):
    clip = None

    @property
    def has_clip(self):
        return self.clip is not None

    def create_clip(self, length):
        assert not self.has_clip and isinstance(length, float) and length > 0
        self.clip = Clip()
        self.clip.length = length


kind = sys.argv[1] if len(sys.argv) > 1 else ""
track = Thing(name=u"Pi\xe4no", has_midi_input=kind != "audio", is_foldable=False, clip_slots=[Slot(), Slot()])
if kind == "full":
    for s in track.clip_slots:
        s.create_clip(4.0)
started = time.time()


class Song(object):
    tempo, signature_numerator, signature_denominator = 90.0, 4, 4
    is_playing = kind == "playing"
    tracks = [track]
    view = Thing(selected_track=track, highlighted_clip_slot=track.clip_slots[0])

    @property
    def current_song_time(self):
        return 8 + (time.time() - started) * 1.5 if self.is_playing else 0.0

    def create_scene(self, at):
        track.clip_slots.append(Slot())

    def begin_undo_step(self):
        pass

    end_undo_step = begin_undo_step


class ControlSurface(object):
    def __init__(self, c_instance):
        self._song = Song()

    def song(self):
        return self._song

    def update_display(self):
        pass

    disconnect = update_display

    def show_message(self, text):
        pass

    log_message = show_message


framework, part = types.ModuleType("_Framework"), types.ModuleType("_Framework.ControlSurface")
part.ControlSurface = ControlSurface
sys.modules.update({"_Framework": framework, "_Framework.ControlSurface": part})
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ableton"))
sys.dont_write_bytecode = True
import Voice2Inst  # noqa: E402

script = Voice2Inst.create_instance(None)
print("ready" if script._listener else "failed")
sys.stdout.flush()
while not select.select([sys.stdin], [], [], 0.05)[0]:
    script.update_display()
script.disconnect()
print(json.dumps([[s.clip.length, s.clip.name, s.clip.notes] for s in track.clip_slots if s.has_clip and hasattr(s.clip, "notes")]))
