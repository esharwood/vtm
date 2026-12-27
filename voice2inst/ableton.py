"""Puts sung takes into Ableton Live as clips, through the script in ableton/Voice2Inst."""

import json
import math
import shutil
import socket
import time
from pathlib import Path

import numpy as np

from . import features as ft

PORT = 47810
SCRIPT = Path(__file__).resolve().parent.parent / "ableton" / "Voice2Inst"
LIBRARY = Path.home() / "Music" / "Ableton" / "User Library"
SETUP = "Open Ableton and choose Voice2Inst under Preferences > Link/MIDI > Control Surface. If it is not listed, run: voice2inst install-ableton"


def install(library=None):
    library = Path(library).expanduser() if library else LIBRARY
    if not library.is_dir():
        raise SystemExit(
            f"There is no Ableton User Library at {library}.\n"
            "Find yours in Ableton under Preferences > Library, then run: voice2inst install-ableton --library 'THAT FOLDER'"
        )
    target = library / "Remote Scripts" / SCRIPT.name
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy(SCRIPT / "__init__.py", target / "__init__.py")
    return target


def ask(what, **details):
    """One request to Ableton. Returns its answer or stops with a readable message."""
    try:
        with socket.create_connection(("127.0.0.1", PORT), timeout=5) as s:
            s.sendall(json.dumps({"voice2inst": what, **details}).encode() + b"\n")
            heard = b""
            while not heard.endswith(b"\n"):
                part = s.recv(65536)
                if not part:
                    break
                heard += part
        answer = json.loads(heard)
    except (OSError, ValueError):
        raise SystemExit(f"Can't reach Ableton. {SETUP}")
    if "error" in answer:
        raise SystemExit(answer["error"])
    return answer


def to_clip(events, state, began):
    """Turns notes timed from the start of a take into notes timed in beats from the start of a clip.

    events: (frame, message) pairs from Engine.run. began: clock time of the take's first sample.
    If Ableton was playing, the clip begins on the bar line before the take, so
    what was sung on the beat lands on the beat. Otherwise the clip begins at the first note.
    Returns (notes as [pitch, start, length, velocity], clip length in beats).
    """
    speed, bar = state["tempo"] / 60, state["bar"]
    held, notes = {}, []
    for frame, e in events:
        if e[0] in ("on", "off") and e[1] in held:
            start, velocity = held.pop(e[1])
            notes.append([e[1], start * speed / 100, (frame - start) * speed / 100, velocity])
        if e[0] == "on":
            held[e[1]] = (frame, e[2])
    if not notes:
        return [], 0.0
    notes.sort(key=lambda n: n[1])
    first = notes[0][1]
    shift = -first
    if state["playing"]:
        beat = state["beat"] + (began - state["at"]) * speed  # the song position when the take began
        shift = beat - math.floor((beat + first) / bar + 1e-6) * bar
    for n in notes:
        n[1] = max(n[1] + shift, 0.0)
    end = max(n[1] + n[2] for n in notes)
    return notes, max(math.ceil(end / bar - 1e-6), 1) * bar


class Recorder:
    """Records the mic from start() to stop()."""

    def __init__(self, device=None):
        import sounddevice as sd

        from .live import find_device

        self.parts, self.began = [], None
        self.stream = sd.InputStream(samplerate=ft.SR, channels=1, dtype="float32", device=find_device(device, "input"), callback=self._keep)

    def _keep(self, data, frames, times, status):
        if self.began is None:
            # How long ago this block's first sample reached the microphone.
            self.began = time.time() - max(times.currentTime - times.inputBufferAdcTime, 0)
        self.parts.append(data[:, 0].copy())

    def start(self):
        self.stream.start()
        return self

    def stop(self):
        """Returns (audio, clock time of its first sample)."""
        self.stream.stop()
        self.stream.close()
        if not self.parts:
            raise SystemExit("Nothing came from the mic. Check it with: voice2inst devices")
        return np.concatenate(self.parts), self.began


def record_until_enter(device=None):
    recorder = Recorder(device).start()
    input("Recording. Sing, then press Enter to stop.")
    return recorder.stop()
