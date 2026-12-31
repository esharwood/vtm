"""Puts sung takes into Ableton Live as clips, through the script in ableton/Voice2Inst."""

import json
import math
import shutil
import socket
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from . import features as ft

PORT = 47810
VERSION = 2  # the script this program needs; matches VERSION in ableton/Voice2Inst
SCRIPT = Path(__file__).resolve().parent.parent / "ableton" / "Voice2Inst"
LIBRARY = Path.home() / "Music" / "Ableton" / "User Library"
OLD = "Ableton is still using an older Voice2Inst script. Run voice2inst install-ableton, then restart Ableton."
SETUP = "Open Ableton and choose Voice2Inst under Preferences > Link/MIDI > Control Surface. If it is not listed, run: voice2inst install-ableton"


# Where Live's browser keeps presets for each of our instruments: words in the names of its Sounds
# categories, then words to prefer in a preset's name, best first.
PRESETS = {
    "piano": (["piano"], ["grand piano", "piano"]),
    "acoustic-guitar": (["guitar"], ["acoustic", "nylon", "steel", "guitar"]),
    "electric-guitar": (["guitar"], ["electric guitar", "guitar"]),
    "synth-lead": (["lead"], ["lead"]),
    "synth-pad": (["pad"], ["pad"]),
    "synth-pluck": (["pluck", "synth"], ["pluck"]),
    "synth-bass": (["bass"], ["synth bass", "bass"]),
}


class Unreachable(SystemExit):
    """Ableton is closed, or the script is not switched on there."""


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
        raise Unreachable(f"Can't reach Ableton. {SETUP}")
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


class Clip:
    """The part of a recording that one of Ableton's audio clips plays, and where the song's beats fall in it."""

    def __init__(self, told):
        try:
            info = sf.info(told["file"])
            whole = info.frames / info.samplerate
            if told["warped"]:
                self.beats = np.array(told["beats"]) - told["begin"]
                self.seconds = np.array(told["places"]) * whole
            else:  # these clips are measured in seconds and play at their own speed
                self.seconds = np.array([told["begin"], told["end"]])
                self.beats = (self.seconds - told["begin"]) * told["tempo"] / 60
            self.length = float(self.beats[-1])
            self.start, stop = max(self.seconds[0], 0.0), min(self.seconds[-1], whole)
            if stop - self.start > 600:
                raise ValueError("That clip is longer than 10 minutes. Use a shorter one.")
            if stop <= self.start:
                raise ValueError("That clip has no sound in it.")
            with sf.SoundFile(told["file"]) as f:
                f.seek(int(self.start * info.samplerate))
                x = f.read(int((stop - self.start) * info.samplerate), dtype="float32", always_2d=True)
        except (OSError, sf.LibsndfileError):
            raise ValueError(f"Can't read Ableton's recording at {told['file']}.") from None
        self.audio = ft.as_mono(x, info.samplerate)

    def notes(self, found, shift=0):
        """Take.notes moved onto the clip's beats, as [pitch, start, length, velocity]. Leaves out anything outside the clip."""
        out = []
        for s, e, n, v in found:
            a, b = np.interp([self.start + s / 100, self.start + e / 100], self.seconds, self.beats)
            if b > a:
                out.append([min(max(n + shift, 0), 127), float(a), float(b - a), int(30 + 90 * v)])
        return out


def presets(instrument):
    """Names of the presets in Ableton that suit one of our instruments."""
    where, like = PRESETS[instrument]
    return ask("sounds", where=where, like=like)["names"]


def best(instrument, names):
    for word in PRESETS[instrument][1]:
        for name in names:
            if word in name.lower():
                return name
    return names[0] if names else None


def load(instrument, name):
    where, like = PRESETS[instrument]
    return ask("load", where=where, like=like, name=name)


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
