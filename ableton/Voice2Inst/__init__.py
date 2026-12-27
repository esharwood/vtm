"""Runs inside Ableton Live and puts clips from `voice2inst sing` on the selected track.

Live loads this folder as a control surface. It listens on this computer only,
and understands two requests, each one line of JSON:

    {"voice2inst": "status"}                      -> tempo, position, selected track
    {"voice2inst": "clip", "notes": [...], ...}   -> a new clip in an empty slot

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
LIMIT = 4 * 1024 * 1024  # bytes; far more than any take needs
WAITING = (errno.EAGAIN, errno.EWOULDBLOCK, errno.EINTR)


class Voice2Inst(ControlSurface):
    def __init__(self, c_instance):
        super(Voice2Inst, self).__init__(c_instance)
        self._listener, self._callers = None, []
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
            action = {"status": self._status, "clip": self._clip}[request["voice2inst"]]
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
        }

    def _takes_midi(self, track):
        song = self.song()
        return track in tuple(song.tracks) and bool(track.has_midi_input) and not track.is_foldable

    def _clip(self, request):
        song = self.song()
        track = song.view.selected_track
        if not self._takes_midi(track):
            return {"error": "Select a MIDI track in Ableton first."}
        notes = tuple(
            (int(pitch), float(start), max(float(length), 0.01), int(velocity), False)
            for pitch, start, length, velocity in request["notes"]
        )
        song.begin_undo_step()
        try:
            slots = list(track.clip_slots)
            chosen = song.view.highlighted_clip_slot
            empty = [s for s in slots if not s.has_clip]
            if chosen in empty:
                slot = chosen
            elif empty:
                slot = empty[0]
            else:
                song.create_scene(-1)
                slot = list(track.clip_slots)[-1]
            slot.create_clip(float(request["beats"]))
            slot.clip.set_notes(notes)
            slot.clip.name = str(request.get("name", "Voice"))
            song.view.highlighted_clip_slot = slot
        finally:
            song.end_undo_step()
        self.show_message("Voice2Inst: %d notes added" % len(notes))
        return {"track": track.name, "slot": list(track.clip_slots).index(slot) + 1}


def create_instance(c_instance):
    return Voice2Inst(c_instance)
