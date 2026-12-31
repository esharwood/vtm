"""Runs inside Ableton Live. Tells voice2inst about finished voice recordings, and puts notes and instruments on tracks.

Live loads this folder as a control surface. It listens on this computer only,
and understands these requests, each one line of JSON:

    {"voice2inst": "status"}                      -> tempo, position, selected track, newest take
    {"voice2inst": "clip", "notes": [...], ...}   -> a new clip in an empty slot of the selected track
    {"voice2inst": "setup"}                       -> makes the Voice and Voice notes tracks
    {"voice2inst": "take", "after": 3}            -> the first voice recording finished after take 3
    {"voice2inst": "selected"}                    -> treats the audio clip on show as a new take
    {"voice2inst": "place", "take": 4, ...}       -> puts a take's notes on Voice notes, or updates them there
    {"voice2inst": "sounds", "where": [...], ...} -> matching presets in Live's browser
    {"voice2inst": "load", "name": ..., ...}      -> loads one of them on Voice notes
    {"voice2inst": "check"}                       -> what this copy of Live offers. Changes nothing

Live 10 runs scripts on Python 2.7 and later versions on Python 3, so this file
has to work on both.
"""

from __future__ import absolute_import, division, print_function

import errno
import json
import socket
import time

from _Framework.ControlSurface import ControlSurface

PORT = 47810
VERSION = 2  # raise this when voice2inst needs a newer script than the one installed
VOICE, NOTES = "Voice", "Voice notes"  # the two tracks, found by name
KEPT = 50  # takes to remember
OTHERS = (".wav", ".aif", ".aiff", ".mp3", ".flac", ".ogg", ".mid", ".als", ".alc", ".amxd", ".agr", ".asd", ".ask", ".ams")  # in the User Library, but not presets
MOST, PATIENCE = 400, 1.5  # presets and seconds to spend looking through the browser, which holds up Live
LIMIT = 4 * 1024 * 1024  # bytes; far more than any take needs
WAITING = (errno.EAGAIN, errno.EWOULDBLOCK, errno.EINTR)


class Voice2Inst(ControlSurface):
    def __init__(self, c_instance):
        super(Voice2Inst, self).__init__(c_instance)
        self._listener, self._callers = None, []
        self._recording, self._takes, self._newest = [], {}, 0
        self._since = time.time()  # tells voice2inst when Live has started afresh and take numbers begin again
        try:
            self._listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._listener.bind(("127.0.0.1", PORT))
            self._listener.listen(2)
            self._listener.setblocking(False)
            self.show_message("Voice2Inst is ready")
        except (OSError, socket.error) as e:
            self._close()
            self.show_message("Voice2Inst could not start: %s" % e)

    def disconnect(self):
        self._close()
        super(Voice2Inst, self).disconnect()

    def _close(self):
        for s in [c[0] for c in self._callers] + [self._listener]:
            if s is not None:
                s.close()
        self._callers, self._listener = [], None

    def update_display(self):
        """Live calls this about ten times a second. Everything happens here, because Live may only be changed from its own thread."""
        super(Voice2Inst, self).update_display()
        try:
            self._watch()
        except Exception as e:  # a track or clip may vanish while it is being looked at
            self.log_message("Voice2Inst: %r" % e)
        if self._listener is None:
            return
        try:
            caller = self._listener.accept()[0]
            caller.setblocking(False)
            self._callers.append((caller, bytearray(), time.time()))
        except (OSError, socket.error) as e:
            if e.errno not in WAITING:
                self.log_message("Voice2Inst: %s" % e)
        self._callers = [c for c in self._callers if self._serve(*c)]

    def _serve(self, caller, heard, since):
        """One step of a conversation. True while there is more to hear."""
        try:
            while True:
                part = caller.recv(65536)
                if not part:
                    break
                heard.extend(part)
                if b"\n" in heard or len(heard) > LIMIT:
                    break
        except (OSError, socket.error) as e:
            if e.errno in WAITING and time.time() - since < 5:
                return True
        line = bytes(heard).split(b"\n")[0]
        try:
            request = json.loads(line.decode("utf-8"))
            action = {
                "status": self._status, "clip": self._clip, "setup": self._setup, "take": self._take, "selected": self._selected,
                "place": self._place, "sounds": self._sounds, "load": self._load, "check": self._check,
            }[request["voice2inst"]]
        except (ValueError, KeyError, TypeError):
            caller.close()  # not from voice2inst
            return False
        try:
            answer = action(request)
        except Exception as e:  # tell the person at the terminal instead of failing silently inside Live
            self.log_message("Voice2Inst: %r" % e)
            answer = {"error": str(e)}
        try:
            caller.setblocking(True)
            caller.settimeout(1)
            caller.sendall(json.dumps(answer).encode("utf-8") + b"\n")
        except (OSError, socket.error):
            pass
        caller.close()
        return False

    def _status(self, request):
        song = self.song()
        track = song.view.selected_track
        return {
            "tempo": float(song.tempo),
            "beat": float(song.current_song_time),
            "at": time.time(),  # when "beat" was true, on the clock both programs share
            "playing": bool(song.is_playing),
            "bar": 4.0 * song.signature_numerator / song.signature_denominator,
            "track": track.name,
            "midi": self._takes_midi(track),
            "script": VERSION,
            "since": self._since,
            "newest": self._newest,
            "ready": bool(self._track(VOICE, False) and self._track(NOTES, True)),
        }

    def _takes_midi(self, track):
        song = self.song()
        return track in tuple(song.tracks) and bool(track.has_midi_input) and not track.is_foldable

    def _clip(self, request):
        song = self.song()
        track = song.view.selected_track
        if not self._takes_midi(track):
            return {"error": "Select a MIDI track in Ableton first."}
        notes = self._as_live(request["notes"])
        song.begin_undo_step()
        try:
            slot = self._empty_slot(track, song.view.highlighted_clip_slot)
            slot.create_clip(float(request["beats"]))
            slot.clip.set_notes(notes)
            slot.clip.name = str(request.get("name", "Voice"))
            song.view.highlighted_clip_slot = slot
        finally:
            song.end_undo_step()
        self.show_message("Voice2Inst: %d notes added" % len(notes))
        return {"track": track.name, "slot": list(track.clip_slots).index(slot) + 1}

    def _as_live(self, notes):
        return tuple((int(pitch), float(start), max(float(length), 0.01), int(velocity), False) for pitch, start, length, velocity in notes)

    def _empty_slot(self, track, wanted):
        """The wanted slot if it is empty, otherwise the first empty one, otherwise one in a new scene."""
        empty = [s for s in track.clip_slots if not s.has_clip]
        if wanted in empty:
            return wanted
        if not empty:
            self.song().create_scene(-1)
            return list(track.clip_slots)[-1]
        return empty[0]

    # ---- the Voice and Voice notes tracks

    def _track(self, name, midi):
        for track in self.song().tracks:
            if track.name == name and not track.is_foldable and bool(track.has_midi_input) == midi:
                return track
        return None

    def _need_notes_track(self):
        track = self._track(NOTES, True)
        if track is None:
            raise ValueError("There is no MIDI track called %s. Press Set up tracks first." % NOTES)
        return track

    def _setup(self, request):
        """Adds whichever of the two tracks is missing, at the end. Tracks that exist are left alone."""
        song, made = self.song(), []
        song.begin_undo_step()
        try:
            if self._track(VOICE, False) is None:
                song.create_audio_track(-1)
                track = list(song.tracks)[-1]
                track.name = VOICE
                track.arm = True
                track.current_monitoring_state = 2  # off, so the mic never feeds back through the speakers
                made.append(VOICE)
            if self._track(NOTES, True) is None:
                song.create_midi_track(-1)
                list(song.tracks)[-1].name = NOTES
                made.append(NOTES)
        finally:
            song.end_undo_step()
        return {"made": made}

    # ---- voice recordings

    def _watch(self):
        """Notices when a recording on the Voice track stops."""
        voice = self._track(VOICE, False)
        now = [s for s in voice.clip_slots if s.has_clip and s.clip.is_recording] if voice else []
        done = [s for s in self._recording if s not in now]
        self._recording = now
        for slot in done:
            if slot.has_clip:  # not if it was undone or deleted
                self._new_take(slot.clip)

    def _new_take(self, clip):
        self._newest += 1
        self._takes[self._newest] = {"voice": clip}
        self._takes.pop(self._newest - KEPT, None)
        return self._newest

    def _selected(self, request):
        clip = self.song().view.detail_clip
        if clip is None or not clip.is_audio_clip:
            raise ValueError("Click an audio clip in Ableton first.")
        if clip.is_recording:
            raise ValueError("That clip is still recording.")
        self._need_notes_track()
        return {"take": self._new_take(clip)}

    def _take(self, request):
        for number in range(max(int(request["after"]) + 1, self._newest - KEPT + 1), self._newest + 1):
            try:
                return dict(self._describe(self._takes[number]["voice"]), take=number)
            except Exception as e:  # deleted since; move on to the next one
                self.log_message("Voice2Inst: %r" % e)
        return {"take": None, "newest": self._newest}

    def _describe(self, clip):
        """Where the clip's audio is, and which moment of the file each beat falls on."""
        warped = bool(clip.warping)
        begin, end = float(clip.start_marker), float(clip.loop_end if clip.looping else clip.end_marker)
        told = {"name": clip.name, "file": clip.file_path, "warped": warped, "begin": begin, "end": end, "tempo": float(self.song().tempo)}
        if warped:
            count = int(min(max(end - begin, 1), 4000)) + 1
            told["beats"] = [begin + (end - begin) * i / (count - 1) for i in range(count)]
            whole = float(clip.sample_length)  # as shares of the file, so the unit Live counts in does not matter
            told["places"] = [clip.beat_to_sample_time(b) / whole for b in told["beats"]]
        return told

    # ---- a take's notes

    def _place(self, request):
        """Puts a take's notes beside its recording. The next time, changes that same clip."""
        take = self._takes.get(int(request["take"]))
        if take is None:
            raise ValueError("Ableton no longer remembers that take.")
        notes, song = self._as_live(request["notes"]), self.song()
        if "notes" in take and not request.get("again"):
            try:
                clip, written = take["notes"], take["written"]
                now = self._read(clip)
            except Exception:
                return {"kept": "gone"}
            if now != written:
                return {"kept": "edited"}  # changed by hand in Ableton, so not ours to overwrite
            song.begin_undo_step()
            try:
                clip.remove_notes(0.0, 0, 100000.0, 128)
                if notes:
                    clip.set_notes(notes)
            finally:
                song.end_undo_step()
            take["written"] = self._read(clip)
            return {"updated": True, "track": NOTES}
        if not notes:
            return {"kept": "empty"}
        track, voice = self._need_notes_track(), take["voice"]
        arranged, wanted = False, None
        try:
            arranged = bool(voice.is_arrangement_clip)
            if not arranged:
                for other in song.tracks:
                    for row, slot in enumerate(other.clip_slots):
                        if slot.has_clip and slot.clip == voice:
                            wanted = list(track.clip_slots)[row]
        except Exception:
            pass  # the recording is gone, so any empty slot will do
        song.begin_undo_step()
        try:
            slot = self._empty_slot(track, wanted)
            slot.create_clip(float(request["beats"]))
            clip = slot.clip
            clip.set_notes(notes)
            clip.name = str(request.get("name", "Voice"))
            answer = {"track": track.name, "slot": list(track.clip_slots).index(slot) + 1}
            if arranged and hasattr(track, "duplicate_clip_to_arrangement"):
                copy = track.duplicate_clip_to_arrangement(clip, float(voice.start_time))
                slot.delete_clip()
                clip, answer = copy, {"track": track.name, "arrangement": True}
        finally:
            song.end_undo_step()
        take["notes"] = clip
        try:
            take["written"] = self._read(clip)
        except Exception:  # this Live does not hand back the copy, so it can't be followed
            take["written"] = None
        self.show_message("Voice2Inst: %d notes added" % len(notes))
        return answer

    def _read(self, clip):
        return sorted((int(n[0]), round(n[1], 4), round(n[2], 4), int(n[3]), bool(n[4])) for n in clip.get_notes(0.0, 0, 100000.0, 128))

    # ---- instruments

    def _presets(self, where, like):
        """Presets in the sound categories whose names contain a word from `where`, then your own whose names contain one from `like`."""
        browser, until = self.application().browser, time.time() + PATIENCE
        shelves = [i for i in browser.sounds.children if any(w in i.name.lower() for w in where)]
        found, own = [], []

        def look(item, keep, into):
            for child in item.children:
                if len(found) + len(own) >= MOST or time.time() > until:
                    return
                if child.is_loadable and not child.is_folder:
                    if keep(child.name.lower()):
                        into.append(child)
                elif child.is_folder:
                    look(child, keep, into)

        look(browser.user_library, lambda name: not name.endswith(OTHERS) and any(w in name for w in like), own)
        for shelf in shelves:
            look(shelf, lambda name: True, found)
        return own + found

    def _sounds(self, request):
        return {"names": [i.name for i in self._presets(request["where"], request["like"])]}

    def _load(self, request):
        track, song = self._need_notes_track(), self.song()
        for item in self._presets(request["where"], request["like"]):
            if item.name == request["name"]:
                song.view.selected_track = track  # Live loads onto the selected track
                self.application().browser.load_item(item)
                return {"loaded": item.name, "track": track.name}
        raise ValueError("Ableton has no preset called %s any more." % request["name"])

    def _check(self, request):
        """What this Live offers, by looking only."""
        song, app = self.song(), self.application()
        track = (list(song.tracks) or [None])[0]
        browser = getattr(app, "browser", None)
        try:
            shelves = [i.name for i in browser.sounds.children]
        except Exception as e:
            shelves = []
            self.log_message("Voice2Inst: %r" % e)
        return {
            "live": "%d.%d.%d" % (app.get_major_version(), app.get_minor_version(), app.get_bugfix_version()),
            "script": VERSION,
            "tracks": hasattr(song, "create_audio_track") and hasattr(song, "create_midi_track"),
            "arrangement": hasattr(track, "duplicate_clip_to_arrangement"),
            "load": hasattr(browser, "load_item"),
            "sounds": shelves,
            "voice": self._track(VOICE, False) is not None,
            "notes": self._track(NOTES, True) is not None,
        }


def create_instance(c_instance):
    return Voice2Inst(c_instance)
