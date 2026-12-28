"""A page on this computer for recording or opening a take and adjusting its notes by ear."""

import functools
import io
import json
import secrets
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import soundfile as sf

from . import ableton, voice
from . import features as ft
from .engine import Engine
from .notes import write_midi
from .player import NotePlayer
from .synth import PRESETS, Synth
from .transcribe import Take

SAVED = Path.home() / ".voice2inst" / "sliders.json"
DEFAULT = {"sensitivity": 50, "correction": 100}
PAGE = Path(__file__).with_name("sliders.html")
PORT = 47811
LARGEST = 200 * 1024 * 1024  # bytes of audio
LONGEST = 600  # seconds
SOUNDS = {
    "piano": "Piano",
    "acoustic-guitar": "Acoustic guitar",
    "electric-guitar": "Electric guitar",
    "synth-lead": "Synth lead",
    "synth-pad": "Synth pad",
    "synth-pluck": "Synth pluck",
    "synth-bass": "Synth bass",
}


def clean(values):
    return {k: int(min(max(float(values.get(k, v)), 0), 100)) for k, v in DEFAULT.items()}


def load():
    try:
        return clean(json.loads(SAVED.read_text()))
    except (OSError, ValueError, TypeError, AttributeError):
        return dict(DEFAULT)


def save(values):
    SAVED.parent.mkdir(parents=True, exist_ok=True)
    SAVED.write_text(json.dumps(values))


@functools.lru_cache(maxsize=None)
def recordings(name):
    from .cli import load_instrument

    return load_instrument(name)[0]


def instrument(name):
    """A silent, ready to play copy of one of the SOUNDS, set up for this voice."""
    if name not in SOUNDS:
        raise ValueError("There is no such instrument.")
    if name in PRESETS:
        player = Synth(name)
    else:
        bank = recordings(name)
        player = NotePlayer(bank.notes, bank.meta)
    profile = voice.load()
    # Everything plays where it was sung, to match the MIDI. Only the bass is no bass up there.
    shift = min(voice.octave_shift(profile, player.meta), 0) if name == "synth-bass" else 0
    return Engine(profile, (player, player.meta), transpose=shift)


def as_wav(audio):
    out = io.BytesIO()
    sf.write(out, audio, ft.SR, format="WAV", subtype="PCM_16")
    return out.getvalue()


class Desk:
    """What the page can do. One take at a time."""

    def __init__(self, listener, mic=None):
        self.listener, self.mic = listener, mic
        self.lock = threading.Lock()
        self.recorder = self.take = self.audio = None
        self.began, self.state, self.name, self.sent = 0.0, None, "", 0

    def open(self, x, name, began=0.0, state=None):
        if len(x) < ft.SR // 2:
            raise ValueError("That is too short. Record at least half a second.")
        if len(x) > LONGEST * ft.SR:
            raise ValueError("That is longer than 10 minutes. Cut it into shorter takes first.")
        if np.abs(x).max() < 1e-4:
            raise ValueError("That recording is silent. Check the mic, and that your terminal is allowed to use it.")
        profile = voice.load()
        if not voice.PROFILE.exists():
            try:
                profile = voice.learn(x)
            except ValueError:
                pass  # too little singing to measure; the generic voice will do
        self.take, self.audio = Take(x, profile, self.listener), x
        self.name, self.began, self.state = name, began, state
        return self.describe()

    def describe(self):
        """The sung pitch for the page to draw. Unvoiced moments are null."""
        t = self.take
        midi = ft.hz_to_midi(np.maximum(t.f0, 1))
        line = [round(float(m), 2) if a else None for m, a in zip(midi[1::2], t.active[1::2])]
        return {"name": self.name, "seconds": len(self.audio) / ft.SR, "step": 0.02, "line": line, **self.notes(load())}

    def _found(self):
        if self.take is None:
            raise ValueError("Record or open something first.")
        s = load()
        return self.take.notes(pull=s["correction"] / 100, sensitivity=s["sensitivity"] / 100)

    def notes(self, values):
        save(clean(values))
        if self.take is None:
            return {"notes": []}
        found, info = self._found()
        return {"notes": [[s / 100, e / 100, n, round(v, 3)] for s, e, n, v in found], "key": info["key"], "tuning": info["tuning"]}

    def record(self):
        if self.recorder:
            raise ValueError("Already recording.")
        self.recorder = ableton.Recorder(self.mic).start()
        return {}

    def stop(self):
        if not self.recorder:
            raise ValueError("Not recording.")
        recorder, self.recorder = self.recorder, None
        x, began = recorder.stop()
        try:
            state = ableton.ask("status")  # where the song was, so the clip can line up with it
        except SystemExit:
            state = None  # Ableton is only needed for sending
        return self.open(x, "Your take", began, state)

    def events(self):
        found, _ = self._found()
        events = [e for s, t, n, v in found for e in ((s, 1, ("on", n, int(30 + 90 * v))), (t, 0, ("off", n)))]
        return [(t, e) for t, _, e in sorted(events, key=lambda e: e[:2])]

    def send(self):
        events = self.events()
        if not events:
            raise ValueError("There are no notes to send.")
        now = ableton.ask("status")
        state = self.state if self.state and self.state["playing"] else {**now, "playing": False}
        notes, beats = ableton.to_clip(events, state, self.began)
        self.sent += 1
        return ableton.ask("clip", notes=notes, beats=beats, name=f"Voice {self.sent}")

    def midi(self, bpm):
        out = Path(SAVED.parent / "last.mid")
        out.parent.mkdir(parents=True, exist_ok=True)
        write_midi(out, self.events(), 0, bpm)
        return out.read_bytes()

    def wav(self):
        if self.audio is None:
            raise ValueError("Record or open something first.")
        return as_wav(self.audio)

    def sound(self, name):
        """The whole take played by an instrument. Slow for long takes, so only finding the notes holds the lock."""
        engine = instrument(name)
        with self.lock:
            (notes, info), take = self._found(), self.take
        engine.profile = take.profile
        return as_wav(engine.perform(notes, take, info["tuning"], tail=1.5)[0])

    def note(self, name, pitch):
        """One short note, for pressing notes and trying instruments."""
        engine = instrument(name)
        if not 0 <= pitch <= 127:
            raise ValueError("There is no such note.")
        out = []
        engine.model.on(pitch + engine.transpose, 0.75)
        for i in range(150):
            if i == 40:
                engine.model.off(pitch + engine.transpose)
            out.append(engine._limit(engine.model.render()))
        return as_wav(np.concatenate(out))


def handler(desk, token, port):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def reply(self, body, kind="application/json", status=200):
            body = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def allowed(self, needs_token):
            """Only this page may use the mic and Ableton, not some other website open in the browser."""
            ours = self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")
            if ours and (not needs_token or secrets.compare_digest(self.headers.get("X-Token", ""), token)):
                return True
            self.close_connection = True
            self.reply({"error": "Not allowed."}, status=403)
            return False

        def do_GET(self):
            if self.allowed(False):
                if self.path == "/":
                    page = PAGE.read_text(encoding="utf-8").replace("{{TOKEN}}", token)
                    return self.reply(page.encode(), "text/html; charset=utf-8")
                self.reply({"error": "Not found."}, status=404)

        def do_POST(self):
            if not self.allowed(True):
                return
            size = int(self.headers.get("Content-Length") or 0)
            if size > LARGEST:
                self.close_connection = True
                return self.reply({"error": "That file is too big."}, status=413)
            body = self.rfile.read(size)
            try:
                if self.path in ("/sound", "/note"):
                    values = json.loads(body)
                    name = str(values.get("instrument"))
                    return self.reply(desk.sound(name) if self.path == "/sound" else desk.note(name, int(values.get("pitch", -1))), "audio/wav")
                with desk.lock:
                    self.act(body)
            except SystemExit as e:  # the messages the command line would show
                self.reply({"error": str(e)}, status=400)
            except ValueError as e:
                self.reply({"error": str(e)}, status=400)
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception as e:
                self.reply({"error": f"Something went wrong: {e}"}, status=500)

        def act(self, body):
            if self.path == "/open":
                try:
                    x = ft.load_audio(io.BytesIO(body))
                except sf.LibsndfileError:
                    raise ValueError("Can't read that file. Use WAV, AIFF, FLAC or MP3.") from None
                return self.reply(desk.open(x, "Your file"))
            if self.path == "/voice":
                return self.reply(desk.wav(), "audio/wav")
            values = json.loads(body or b"{}")
            if self.path == "/midi":
                return self.reply(desk.midi(min(max(float(values.get("bpm") or 120), 20), 999)), "audio/midi")
            actions = {
                "/start": lambda: {"sliders": load(), "sounds": SOUNDS, "recording": bool(desk.recorder), "take": desk.describe() if desk.take else None},
                "/notes": lambda: desk.notes(values),
                "/record": desk.record,
                "/stop": desk.stop,
                "/send": desk.send,
            }
            if self.path not in actions:
                return self.reply({"error": "Not found."}, status=404)
            self.reply(actions[self.path]())

    return Handler


def make_server(listener, mic=None, port=PORT):
    desk, token = Desk(listener, mic), secrets.token_urlsafe(24)
    try:
        server = ThreadingHTTPServer(("127.0.0.1", port), BaseHTTPRequestHandler)
    except OSError:
        raise SystemExit("The sliders page is already open in another terminal. Close that one first with Ctrl+C.")
    server.daemon_threads = True
    server.RequestHandlerClass = handler(desk, token, server.server_port)
    return server, desk


def serve(listener, file=None, mic=None, browser=True):
    server, desk = make_server(listener, mic)
    if file:
        desk.open(ft.load_audio(file), Path(file).name)
    address = f"http://127.0.0.1:{server.server_port}"
    print(f"Your sliders are at {address}\nPress Ctrl+C here when you are done.")
    if browser:
        threading.Thread(target=lambda: (time.sleep(0.3), webbrowser.open(address)), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
