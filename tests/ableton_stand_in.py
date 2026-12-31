"""A stand-in for Ableton Live that loads the real script. Works on Python 2.7, which Live 10 uses, and on 3.

Usage: python tests/ableton_stand_in.py [audio|full|playing|voice|old]

One command per line on stdin: "record FILE BEATS SAMPLES_PER_BEAT", "arrange FILE BEATS SAMPLES_PER_BEAT AT",
"edit", "tracks" (prints every track as JSON), or nothing to stop (prints the clips it was given).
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
    is_audio_clip = is_recording = is_arrangement_clip = False
    notes, name = (), u""

    def get_notes(self, start, low, span, pitches):
        assert [type(v) for v in (start, low, span, pitches)] == [float, int, float, int]
        return tuple(n for n in self.notes if start <= n[1] < start + span and low <= n[0] < low + pitches)

    def remove_notes(self, start, low, span, pitches):
        gone = self.get_notes(start, low, span, pitches)
        self.notes = tuple(n for n in self.notes if n not in gone)

    def set_notes(self, notes):
        # Live's own checks: a tuple of (int, float, float, int, bool)
        assert isinstance(notes, tuple)
        for n in notes:
            assert [type(v) for v in n] == [int, float, float, int, bool], n
            assert 0 <= n[0] < 128 and n[1] >= 0 and n[2] > 0 and 1 <= n[3] <= 127, n
        self.notes = self.notes + notes


class Recording(object):
    """An audio clip. Its first beat falls half a beat into the file."""

    is_audio_clip = warping = looping = is_recording = True
    is_arrangement_clip = False
    name, start_marker = u"1-Voice", 0.0

    def __init__(self, path, beats, rate):
        self.file_path, self.end_marker, self.loop_end, self.rate = path, float(beats), float(beats), float(rate)
        self.sample_length = (beats + 0.5) * self.rate

    def beat_to_sample_time(self, beat):
        assert self.warping and isinstance(beat, float)
        return (beat + 0.5) * self.rate


class Slot(object):
    clip = None

    @property
    def has_clip(self):
        return self.clip is not None

    def create_clip(self, length):
        assert not self.has_clip and isinstance(length, float) and length > 0
        self.clip = Clip()
        self.clip.length = length

    def delete_clip(self):
        assert self.has_clip
        self.clip = None


class Track(Thing):
    def duplicate_clip_to_arrangement(self, clip, at):
        assert isinstance(at, float) and self.has_midi_input
        copy = Clip()
        copy.length, copy.name, copy.notes, copy.start_time, copy.is_arrangement_clip = clip.length, clip.name, clip.notes, at, True
        self.arranged.append(copy)
        return copy


def new_track(name, midi):
    return Track(name=name, has_midi_input=midi, is_foldable=False, arm=False, current_monitoring_state=1, instrument=None, arranged=[], clip_slots=[Slot(), Slot()])


kind = sys.argv[1] if len(sys.argv) > 1 else ""
track = new_track(u"Pi\xe4no", kind != "audio")
if kind == "full":
    for s in track.clip_slots:
        s.create_clip(4.0)
started = time.time()


class Song(object):
    tempo, signature_numerator, signature_denominator = 90.0, 4, 4
    is_playing = kind == "playing"
    tracks = [track]
    view = Thing(selected_track=track, highlighted_clip_slot=track.clip_slots[0], detail_clip=None)

    @property
    def current_song_time(self):
        return 8 + (time.time() - started) * 1.5 if self.is_playing else 0.0

    def create_scene(self, at):
        for t in self.tracks:
            t.clip_slots.append(Slot())

    def create_audio_track(self, at):
        self.tracks.append(new_track(u"1-Audio", False))
        assert at == -1

    def create_midi_track(self, at):
        self.tracks.append(new_track(u"2-MIDI", True))
        assert at == -1

    def begin_undo_step(self):
        pass

    end_undo_step = begin_undo_step


def item(name, *children):
    return Thing(name=name, children=children, is_folder=bool(children), is_loadable=not children)


class Browser(object):
    sounds = item(u"Sounds", item(u"Piano & Keys", item(u"Bright Keys.adg"), item(u"Grand Piano.adg")),
                  item(u"Guitar & Plucked", item(u"Pluck Box.adg"), item(u"Steel Guitar.adg")),
                  item(u"Synth Lead", item(u"Fat Lead.adg")), item(u"Pad", item(u"Warm Pad.adg")), item(u"Bass", item(u"Sub Bass.adg")))
    user_library = item(u"User Library", item(u"Presets", item(u"My Pi\xe4no.adg"), item(u"My Piano.adg")), item(u"piano loop.wav"))

    def load_item(self, wanted):
        Song.view.selected_track.instrument = wanted.name


class App(object):
    browser = Browser()
    get_major_version, get_minor_version, get_bugfix_version = lambda self: 10, lambda self: 1, lambda self: 43


class ControlSurface(object):
    def __init__(self, c_instance):
        self._song = Song()

    def application(self):
        return App()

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
voice = lambda: [t for t in Song.tracks if t.name == u"Voice"][0]
notes = lambda: [t for t in Song.tracks if t.name == u"Voice notes"][0]
if kind == "old":
    whole = script._status
    script._status = lambda request: {k: v for k, v in whole(request).items() if k in ("tempo", "beat", "at", "playing", "bar", "track", "midi")}
while True:
    script.update_display()
    if not select.select([sys.stdin], [], [], 0.05)[0]:
        continue
    command = sys.stdin.readline().split()
    if not command:
        break
    if command[0] == "record":
        slot = [s for s in voice().clip_slots if not s.has_clip][0]
        slot.clip = Recording(command[1], float(command[2]), float(command[3]))
        script.update_display()
        script.update_display()
        slot.clip.is_recording = False
    elif command[0] == "arrange":
        clip = Recording(command[1], float(command[2]), float(command[3]))
        clip.is_recording, clip.is_arrangement_clip, clip.start_time = False, True, float(command[4])
        Song.view.detail_clip = clip
    elif command[0] == "edit":
        clip = [s.clip for s in notes().clip_slots if s.has_clip][0]
        clip.notes = clip.notes[1:]
    elif command[0] == "tracks":
        print(json.dumps([dict(name=t.name, arm=t.arm, monitor=t.current_monitoring_state, instrument=t.instrument,
                               slots=[s.has_clip and list(getattr(s.clip, "notes", [])) for s in t.clip_slots],
                               arranged=[[c.start_time, c.length, c.notes] for c in t.arranged]) for t in Song.tracks]))
        sys.stdout.flush()
script.disconnect()
print(json.dumps([[s.clip.length, s.clip.name, s.clip.notes] for s in track.clip_slots if s.has_clip and getattr(s.clip, "notes", None)]))
