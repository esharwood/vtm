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


FIRST_CHOICE = next(iter(SOUNDS))


def favourites():
    """The Ableton preset last used for each instrument."""
    try:
        return dict(json.loads((SAVED.parent / "ableton.json").read_text()))
    except (OSError, ValueError, TypeError):
        return {}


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
        # Following Ableton: its state, the last take seen there, and the clip the current take came from.
        self.link, self.since, self.after = {"on": False}, None, 0
        self.clip = self.number = self.placed = None
        self.opened, self.news, self.chosen = 0, "", FIRST_CHOICE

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
        self.clip = self.number = self.placed = None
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

    # ---- recordings made in Ableton itself

    def follow(self):
        """One look at Ableton. Any recording that has finished there becomes the current take, and its notes go back as a clip."""
        try:
            state = ableton.ask("status")
        except SystemExit:
            self.link = {"on": False}
            return
        if state.get("script", 1) < ableton.VERSION:
            self.link = {"on": False, "old": ableton.OLD}
            return
        self.link = {"on": True, "ready": state["ready"]}
        if state["since"] != self.since:  # a first meeting, or Ableton opened something else and counts from 1 again
            self.after = state["newest"] if self.since is None else 0
            self.since, self.clip, self.number = state["since"], None, None
        if state["newest"] <= self.after or self.recorder:
            return
        with self.lock:
            try:
                told = ableton.ask("take", after=self.after)
                self.after = told["take"] or told["newest"]
                if told["take"]:
                    self.hear(told)
            except (ValueError, SystemExit) as e:
                self.news = str(e)
                self.opened += 1

    def hear(self, told):
        for wait in (0.2, 0.5, 1.0, 0):  # Ableton may still be finishing the file
            try:
                clip = ableton.Clip(told)
                break
            except ValueError:
                if not wait:
                    raise
                time.sleep(wait)
        self.open(clip.audio, told["name"])
        self.clip, self.number = clip, told["take"]
        self.news = self.place()
        self.opened += 1

    def place(self, again=False):
        """Puts the current take's notes in Ableton, or updates the clip already there. Returns what happened, in words."""
        if self.clip is None:
            return ""
        # Only the bass plays lower than it was sung, the same as on this page.
        shift = instrument("synth-bass").transpose if self.chosen == "synth-bass" else 0
        notes = self.clip.notes(self._found()[0], shift)
        if notes == self.placed and not again:
            return ""
        got = ableton.ask("place", take=self.number, notes=notes, beats=self.clip.length, name=f"Voice {self.number}", again=again)
        if got.get("kept"):
            return {
                "empty": "No notes heard. Try raising the sensitivity.",
                "edited": "You changed that clip in Ableton, so the sliders left it alone. Press Send to Ableton for a new one.",
                "gone": "The sliders can't reach that clip in Ableton any more. Press Send to Ableton for a new one.",
            }[got["kept"]]
        self.placed = notes
        if got.get("updated"):
            return "Updated the clip in Ableton."
        spot = "in the Arrangement" if got.get("arrangement") else f"slot {got['slot']}"
        return f"Added to “{got['track']}”, {spot}."

    def choose(self, name):
        if name not in SOUNDS:
            raise ValueError("There is no such instrument.")
        self.chosen = name
        return {"say": self.place()}

    def presets(self, name):
        if name not in SOUNDS:
            raise ValueError("There is no such instrument.")
        names, last = ableton.presets(name), favourites().get(name)
        return {"names": names, "chosen": last if last in names else ableton.best(name, names)}

    def load(self, name, preset):
        if name not in SOUNDS:
            raise ValueError("There is no such instrument.")
        got = ableton.load(name, preset)
        SAVED.parent.mkdir(parents=True, exist_ok=True)
        (SAVED.parent / "ableton.json").write_text(json.dumps({**favourites(), name: preset}))
        return got

    def send(self):
        if self.clip is not None:
            return {"say": self.place(again=True)}
        events = self.events()
        if not events:
            raise ValueError("There are no notes to send.")
        now = ableton.ask("status")
        state = self.state if self.state and self.state["playing"] else {**now, "playing": False}
        notes, beats = ableton.to_clip(events, state, self.began)
        self.sent += 1
        got = ableton.ask("clip", notes=notes, beats=beats, name=f"Voice {self.sent}")
        return {**got, "say": f"Added to “{got['track']}”, slot {got['slot']}. It plays with that track’s own instrument."}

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
                if self.path.startswith("/ableton"):  # may have to wait for Ableton, so these don't hold the lock
                    return self.reply(self.ableton(json.loads(body or b"{}")))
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

        def ableton(self, values):
            name, preset = str(values.get("instrument")), str(values.get("preset"))
            actions = {
                "/ableton": lambda: {"link": desk.link, "opened": desk.opened, "say": desk.news},
                "/ableton/setup": lambda: ableton.ask("setup"),
                "/ableton/selected": lambda: ableton.ask("selected"),
                "/ableton/presets": lambda: desk.presets(name),
                "/ableton/load": lambda: desk.load(name, preset),
            }
            if self.path not in actions:
                raise ValueError("There is no such page.")
            return actions[self.path]()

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
                "/take": lambda: {"take": desk.describe() if desk.take else None},
                "/follow": lambda: {"say": desk.place()},
                "/choose": lambda: desk.choose(str(values.get("instrument"))),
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


def keep_following(desk, every=0.5):
    while True:
        try:
            desk.follow()
        except Exception as e:  # keep watching whatever happens to one take
            desk.news, desk.opened = f"Something went wrong with that recording: {e}", desk.opened + 1
        time.sleep(every)


def serve(listener, file=None, mic=None, browser=True):
    server, desk = make_server(listener, mic)
    if file:
        desk.open(ft.load_audio(file), Path(file).name)
    address = f"http://127.0.0.1:{server.server_port}"
    print(f"Your sliders are at {address}\nPress Ctrl+C here when you are done.")
    threading.Thread(target=keep_following, args=(desk,), daemon=True).start()
    if browser:
        threading.Thread(target=lambda: (time.sleep(0.3), webbrowser.open(address)), daemon=True).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
