"""Microphone in, virtual MIDI port and/or instrument audio out."""

import queue
import sys
import time

import numpy as np
import sounddevice as sd

from . import features as ft
from .notes import to_message

PORT_NAME = "Voice2Inst"


def find_device(name, kind):
    """Match a device by number or part of its name; None is the system default."""
    if name is None:
        return None
    if str(name).isdigit():
        return int(name)
    channels = f"max_{kind}_channels"
    for i, d in enumerate(sd.query_devices()):
        if str(name).lower() in d["name"].lower() and d[channels] > 0:
            return i
    raise SystemExit(f"No {kind} device matches '{name}'. Run: voice2inst devices")


def record(seconds, device=None):
    x = sd.rec(int(seconds * ft.SR), samplerate=ft.SR, channels=1, dtype="float32", device=find_device(device, "input"))
    sd.wait()
    return x[:, 0]


def open_midi():
    import mido

    try:
        return mido.open_output(PORT_NAME, virtual=True)
    except (NotImplementedError, OSError, ValueError) as e:
        raise SystemExit(f"Could not create the virtual MIDI port: {e}")


def play(engine, mic=None, out=None):
    """Run until Ctrl+C."""
    if engine.uses_torch:
        import torch

        torch.set_num_threads(1)
    engine.warm_up()
    port = open_midi() if engine.midi else None
    pending, late, slowest = queue.SimpleQueue(), 0, 0.0

    def handle(indata, outdata, status):
        nonlocal late, slowest
        t = time.perf_counter()
        audio, events = engine.process(indata[:, 0].copy())
        if outdata is not None:
            outdata[:] = audio
        for e in events:
            pending.put(e)
        slowest = max(slowest, time.perf_counter() - t)
        late += bool(status)

    common = dict(samplerate=ft.SR, blocksize=ft.HOP, dtype="float32", latency="low")
    mic = find_device(mic, "input")
    if engine.model is not None:
        stream = sd.Stream(
            device=(mic, find_device(out, "output")), channels=(1, 2),
            callback=lambda i, o, n, t, s: handle(i, o, s), **common,
        )
    else:
        stream = sd.InputStream(device=mic, channels=1, callback=lambda i, n, t, s: handle(i, None, s), **common)
    bend = engine.tracker.bend_range
    try:
        with stream:
            print("Listening. Sing, and press Ctrl+C to stop.")
            if port:
                print(f"MIDI is going to the port '{PORT_NAME}'.")
            while True:
                try:
                    e = pending.get(timeout=0.2)
                except queue.Empty:
                    continue
                port.send(to_message(e, bend))
    except KeyboardInterrupt:
        pass
    finally:
        if port:
            for e in engine.tracker.finish():
                port.send(to_message(e, bend))
            port.panic()
            port.close()
    print(f"\nStopped. Slowest block {slowest * 1000:.1f} ms of 10 ms, {late} audio dropouts.", file=sys.stderr)
