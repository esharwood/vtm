"""Command line entry point."""

import argparse
from pathlib import Path

import soundfile as sf

from . import features as ft
from . import drums, voice

BUILT_IN = Path(__file__).resolve().parent.parent / "models"
USER = Path.home() / ".voice2inst" / "models"


DRUM_KITS = ("drums", "drum-machine")


def load_instrument(name, engine="auto"):
    """Included instruments come first, then ones you trained."""
    from .synth import PRESETS, Synth

    if name in PRESETS:
        synth = Synth(name)
        return synth, synth.meta
    if (BUILT_IN / f"{name}.npz").exists():
        from .player import load_bank

        return load_bank(BUILT_IN / f"{name}.npz")
    if engine != "neural" and (USER / f"{name}.npz").exists():
        from .sampled import load

        return load(USER / f"{name}.npz")
    if engine != "sampled" and (USER / f"{name}.pt").exists():
        from .model import load

        return load(USER / f"{name}.pt")
    raise SystemExit(f"No instrument '{name}'. Available:\n{listing()}")


def listing():
    from .synth import PRESETS

    yours = sorted({p.stem for p in USER.glob("*") if p.suffix in (".npz", ".pt")}) if USER.exists() else []
    lines = sorted(p.stem for p in BUILT_IN.glob("*.npz")) + list(PRESETS)
    return "\n".join(lines + [f"{n} (yours)" for n in yours])


def build_engine(args, midi, audio):
    from .engine import Engine
    from .notes import parse_scale

    instrument = load_instrument(args.instrument, args.engine) if audio else None
    try:
        scale = parse_scale(args.scale)
    except ValueError as e:
        raise SystemExit(str(e))
    drum_profile = (drums.load() or {}) if args.instrument in DRUM_KITS else None
    engine = Engine(
        voice.load(), instrument, args.transpose, midi=midi, scale=scale, bend_range=args.bend,
        gain_db=args.gain, response=args.response, tune=args.tune, drums=drum_profile,
    )
    if engine.is_drums:
        if not drum_profile:
            print("Using general drum rules. Run 'voice2inst learn-drums' to train it on your own sounds.")
        return engine
    if not voice.PROFILE.exists():
        print("Using a generic voice. Run 'voice2inst learn-voice' once for a better match.")
    print(f"Transpose: {engine.transpose:+d} semitones")
    return engine


def cmd_devices(args):
    import sounddevice as sd

    print(sd.query_devices())


def cmd_learn_voice(args):
    if args.file:
        x = ft.load_audio(args.file)
    else:
        from .live import record

        input(
            f"You will have {args.seconds} seconds. Stay silent for the first 3, then sing low to high,\n"
            "soft to loud, in the way you plan to perform. Press Enter to start."
        )
        print("Recording...")
        x = record(args.seconds, args.mic)
    try:
        p = voice.learn(x)
    except ValueError as e:
        raise SystemExit(str(e))
    voice.save(p)
    print(f"Learned your voice: notes {p['midi_lo']:.0f} to {p['midi_hi']:.0f}, saved to {voice.PROFILE}")


def cmd_learn_drums(args):
    prompts = {"kick": args.kick, "snare": args.snare, "hat": args.hat}
    takes = {}
    for name, file in prompts.items():
        if file:
            takes[name] = ft.load_audio(file)
            continue
        from .live import record

        input(f"Make your {name} sound about 8 times with short gaps, for {args.seconds} seconds. Press Enter to start.")
        print("Recording...")
        takes[name] = record(args.seconds, args.mic)
    try:
        profile, accuracy = drums.learn(takes)
    except ValueError as e:
        raise SystemExit(str(e))
    if accuracy < 0.7:
        raise SystemExit(f"Those sounds are too alike: only {accuracy:.0%} told apart. Make them more different and retry.")
    drums.save(profile)
    print(f"Learned your drum sounds. It told them apart {accuracy:.0%} of the time in testing.")


def cmd_training_clip(args):
    from .clip import write_training_clip

    if not 0 <= args.low < args.high <= 127:
        raise SystemExit("--low must be below --high, both within 0-127")
    seconds = write_training_clip(args.out, args.low, args.high, args.minutes)
    print(f"Wrote {args.out} ({seconds / 60:.1f} min at 120 BPM). Put it on the instrument and export the audio.")


def cmd_train(args):
    from .train import find_audio, train

    USER.mkdir(parents=True, exist_ok=True)
    if args.engine != "neural":
        from . import sampled

        notes, meta = sampled.build(find_audio(args.audio))
        sampled.save(USER / f"{args.name}.npz", notes, meta)
        print(f"Sampled version ready: {len(notes)} notes. Play it with: voice2inst live -i {args.name}", flush=True)
    if args.engine != "sampled":
        train(args.audio, USER / f"{args.name}.pt", steps=args.steps, device=args.device, max_minutes=args.max_minutes)
        print(f"Play the neural version with: voice2inst live -i {args.name} --engine neural")


def load_listener(path, sure=None):
    if not path.exists():
        raise SystemExit(f"There is no note-finding model at {path}. Use --notes-by rules instead.")
    from .hear import Listener

    listener = Listener(path)
    if sure is not None:
        listener.settings["start"] = sure
    return listener


def use_sliders(engine, args):
    """The sliders saved on the `voice2inst sliders` page, unless the command says otherwise."""
    from . import sliders

    saved = sliders.load()
    if args.sure is None:
        engine.sensitivity = saved["sensitivity"] / 100
    engine.pull = saved["correction"] / 100
    if saved != sliders.DEFAULT:
        print(f"Using your sliders: sensitivity {saved['sensitivity']}, pitch correction {saved['correction']}.")


def cmd_sliders(args):
    from . import sliders

    sliders.serve(load_listener(Path(args.notes_model) if args.notes_model else BUILT_IN / "voice-notes.pt"), args.file, args.mic, not args.no_browser)


def fit_to_take(engine, x):
    """Without a learned voice, measure loudness from the take itself, so quiet or loud recordings both work."""
    if not voice.PROFILE.exists() and not engine.is_drums and engine.model is None:
        try:
            engine.profile = voice.learn(x)
        except ValueError:
            pass  # too short to measure; the generic voice will do


def cmd_install_ableton(args):
    from . import ableton

    print(f"Installed in {ableton.install(args.library)}\n"
          "Now restart Ableton, open Preferences > Link/MIDI, and choose Voice2Inst under Control Surface.\n"
          "Leave its Input and Output as None. Then run: voice2inst check-ableton")


def cmd_check_ableton(args):
    from . import ableton

    if ableton.ask("status").get("script", 1) < ableton.VERSION:
        raise SystemExit(ableton.OLD)
    got = ableton.ask("check")
    missing = [name for name in ableton.PRESETS if got["load"] and not ableton.presets(name)]
    print(f"Connected to Ableton Live {got['live']}. Nothing in your set was changed.\n")
    for good, text in (
        (got["tracks"], "Can add the Voice and Voice notes tracks"),
        (got["voice"], "The Voice track is there" if got["voice"] else "No Voice track yet: press Set up tracks on the sliders page"),
        (got["notes"], "The Voice notes track is there" if got["notes"] else "No Voice notes track yet: press Set up tracks on the sliders page"),
        (got["arrangement"], "Can put clips in the Arrangement"),
        (got["load"], "Can load instruments"),
        (got["load"] and not missing, "Has presets for every instrument" if not missing else f"Found no presets for: {', '.join(missing)}"),
    ):
        print(("yes  " if good else "no   ") + text)
    print(f"\nSound categories in Ableton: {', '.join(got['sounds']) or 'none found'}")


def cmd_sing(args):
    from . import ableton
    from .engine import Engine
    from .notes import parse_scale

    try:
        scale = parse_scale(args.scale)
    except ValueError as e:
        raise SystemExit(str(e))
    engine = Engine(voice.load(), None, args.transpose, midi=True, scale=scale,
                    listener=load_listener(Path(args.notes_model) if args.notes_model else BUILT_IN / "voice-notes.pt", args.sure))
    use_sliders(engine, args)
    state = ableton.ask("status")
    if not state["midi"]:
        raise SystemExit("Select a MIDI track in Ableton first.")
    print(f"Ableton is at {state['tempo']:g} BPM with '{state['track']}' selected."
          + ("" if state["playing"] else " Press play there first if you want to sing to its metronome."))
    take = 1
    while True:
        if input("Press Enter to record, or type q and Enter to quit. ").strip().lower() == "q":
            return
        x, began = ableton.record_until_enter(args.mic)
        state = ableton.ask("status")
        fit_to_take(engine, x)
        _, events = engine.run(x)
        notes, beats = ableton.to_clip(events, state, began)
        if not notes:
            print("No notes heard in that one.")
            continue
        where = ableton.ask("clip", notes=notes, beats=beats, name=f"Voice {take}")
        print(f"Added {len(notes)} notes to '{where['track']}', slot {where['slot']}.")
        take += 1


def tempo(text):
    bpm = float(text)
    if not 20 <= bpm <= 999:  # the range Ableton allows
        raise argparse.ArgumentTypeError("use a tempo from 20 to 999 BPM")
    return bpm


def cmd_convert(args):
    from .notes import write_midi

    src = Path(args.file)
    audio, midi = args.output != "midi", args.output != "audio"
    engine = build_engine(args, midi, audio)
    ears = Path(args.notes_model) if args.notes_model else BUILT_IN / "voice-notes.pt"
    x = ft.load_audio(src)
    if not engine.is_drums and args.notes_by == "model":
        engine.listener = load_listener(ears, args.sure)
        use_sliders(engine, args)
    fit_to_take(engine, x)
    y, events = engine.run(x)
    base = Path(args.out) if args.out else src.with_name(f"{src.stem}-{args.instrument if audio else 'notes'}")
    if audio:
        sf.write(f"{base}.wav", y, ft.SR, subtype="PCM_24")
        print(f"Wrote {base}.wav")
    if engine.model is None or not engine.is_drums:
        key = getattr(engine, "info", {}).get("key")
        if key:
            print(f"Key: {key} (before transposing). Set another with --scale.")
    if midi:
        write_midi(f"{base}.mid", events, args.bend, args.tempo)
        print(f"Wrote {base}.mid ({sum(e[0] == 'on' for _, e in events)} notes)")


def cmd_live(args):
    from .live import play

    engine = build_engine(args, midi=args.output != "audio", audio=args.output != "midi")
    play(engine, args.mic, args.out)


def cmd_instruments(args):
    print(listing())


def main(argv=None):
    ap = argparse.ArgumentParser(prog="voice2inst", description=__doc__)
    sub = ap.add_subparsers(required=True, metavar="command")

    def add(name, fn, text):
        p = sub.add_parser(name, help=text, description=text)
        p.set_defaults(fn=fn)
        return p

    def shared(p):
        p.add_argument("-i", "--instrument", default="piano")
        p.add_argument("--engine", choices=["auto", "sampled", "neural"], default="auto",
                       help="sampled plays real recordings; neural is the trained synthesizer")
        p.add_argument("--tune", type=float, default=0.6, help="pitch correction for audio, 0 (off) to 1 (full)")
        p.add_argument("-o", "--output", choices=["midi", "audio", "both"], default="both")
        p.add_argument("--transpose", type=int, help="semitones (default: nearest octave that fits)")
        p.add_argument("--scale", help="snap notes, e.g. 'A minor', 'C pentatonic' or 'chromatic' (default: found from the recording; live has none)")
        p.add_argument("--bend", type=int, default=0, metavar="SEMITONES",
                       help="send pitch bend; match your synth's bend range, e.g. 2")
        p.add_argument("--response", choices=["fast", "normal", "smooth"], default="normal",
                       help="how quickly MIDI follows note changes; smooth ignores slides")
        p.add_argument("--gain", type=float, default=0.0, help="instrument audio gain in dB")

    add("devices", cmd_devices, "List microphones and outputs")
    add("instruments", cmd_instruments, "List trained instruments")
    p = add("learn-voice", cmd_learn_voice, "Learn your range and dynamics")
    p.add_argument("--file", help="use a recording instead of the mic")
    p.add_argument("--mic")
    p.add_argument("--seconds", type=int, default=30)
    p = add("learn-drums", cmd_learn_drums, "Train drum hits on your own mouth sounds")
    for name in ("kick", "snare", "hat"):
        p.add_argument(f"--{name}", metavar="FILE", help=f"use a recording of your {name} sound")
    p.add_argument("--mic")
    p.add_argument("--seconds", type=int, default=6)
    p = add("training-clip", cmd_training_clip, "Make a MIDI clip that captures an Ableton instrument")
    p.add_argument("--out", default="training-clip.mid")
    p.add_argument("--low", type=int, default=48, help="lowest MIDI note")
    p.add_argument("--high", type=int, default=84, help="highest MIDI note")
    p.add_argument("--minutes", type=float, default=10)
    p = add("train", cmd_train, "Train an instrument from recordings")
    p.add_argument("name")
    p.add_argument("audio", nargs="+", help="audio files or folders, one note at a time")
    p.add_argument("--engine", choices=["both", "sampled", "neural"], default="both")
    p.add_argument("--steps", type=int, default=5000)
    p.add_argument("--max-minutes", type=float)
    p.add_argument("--device", default="auto", help="auto, mps, cuda or cpu")
    p = add("convert", cmd_convert, "Convert a voice recording to files")
    p.add_argument("file")
    p.add_argument("--out", help="output path without extension")
    p.add_argument("--tempo", type=tempo, default=120, help="your Ableton project's tempo in BPM, so the notes line up with the recording (default 120)")
    p.add_argument("--notes-by", choices=["model", "rules"], default="model", help="find the notes with the trained model or the older hand-written rules")
    p.add_argument("--sure", type=float, help="how sure to be, 0 to 1, that a new note starts: higher for fewer extra notes, lower to catch more (default 0.5)")
    p.add_argument("--notes-model", help="your own trained note-finding model (.pt)")
    shared(p)
    p = add("install-ableton", cmd_install_ableton, "Set up Ableton Live to receive clips (once)")
    p.add_argument("--library", help="your Ableton User Library folder, if it is not in the usual place")
    add("check-ableton", cmd_check_ableton, "Show what works with your copy of Ableton Live, without changing your set")
    p = add("sing", cmd_sing, "Sing, stop, and the notes appear as a clip in Ableton")
    p.add_argument("--mic")
    p.add_argument("--scale", help="snap notes, e.g. 'A minor' or 'chromatic' (default: found from the take)")
    p.add_argument("--transpose", type=int, default=0, help="semitones to move the notes")
    p.add_argument("--sure", type=float, help="how sure to be, 0 to 1, that a new note starts: higher for fewer extra notes (default 0.5)")
    p.add_argument("--notes-model", help="your own trained note-finding model (.pt)")
    p = add("sliders", cmd_sliders, "Open a page to record or load a take and adjust its notes by ear")
    p.add_argument("file", nargs="?", help="a recording to start with")
    p.add_argument("--mic")
    p.add_argument("--notes-model", help="your own trained note-finding model (.pt)")
    p.add_argument("--no-browser", action="store_true", help="print the address instead of opening it")
    p = add("live", cmd_live, "Play live into Ableton")
    p.add_argument("--mic")
    p.add_argument("--out", help="audio output device, e.g. BlackHole")
    shared(p)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
