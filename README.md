# Voice2Inst

Sing or beatbox into a microphone and play piano, guitar, synths or drums, live in Ableton or from a recording.

| Instrument | `-i` name |
| --- | --- |
| Concert grand piano | `piano` |
| Guitars | `acoustic-guitar`, `electric-guitar` |
| Synths | `synth-lead`, `synth-pad`, `synth-bass`, `synth-pluck` |
| Drums from beatboxing | `drums`, `drum-machine` |

It can send **MIDI** to any instrument you already have in Ableton, play its own **audio**, or do both.

## Install (macOS)

Needs Python 3.10 or newer.

```sh
cd voice2inst
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
brew install blackhole-2ch   # only to send audio straight into Ableton
```

The first time you use the mic, macOS asks to let your terminal use it. Restart the terminal after allowing it.

## Teach it your voice (30 seconds, once)

```sh
voice2inst devices                 # find your mic
voice2inst learn-voice --mic "MacBook"
```

This measures your range, dynamics and room noise. It does not train a network. It is what lets the
instrument land in the right octave and respond to how loudly *you* sing.

## Teach it your drum sounds (once)

```sh
voice2inst learn-drums --mic "MacBook"
```

Make your own kick, snare and hi-hat sounds about eight times each. It trains a small classifier on them and
tells you how reliably it can tell them apart. Without this it uses general rules: "b" is a kick, "k" a snare,
"ts" a hi-hat.

## Play into Ableton

Wear headphones, or the mic will hear the instrument.

```sh
voice2inst live -o midi --mic "MacBook"                              # MIDI only
voice2inst live -i piano -o audio --mic "MacBook" --out "BlackHole"  # instrument audio
voice2inst live -i piano --mic "MacBook" --out "BlackHole"           # both
```

**MIDI in Ableton:** with the program running, open Settings > Link, Tempo & MIDI and turn on **Track**
for the input `Voice2Inst`. Add an instrument to a MIDI track, choose `Voice2Inst` under MIDI From, and arm it.

**Audio in Ableton:** in Settings > Audio choose `BlackHole 2ch` as the input device and keep your
headphones as the output. Set an audio track's input to 1/2, then arm it or set Monitor to In.

Set both to 48 kHz to avoid extra resampling. Leave out `--out` to hear it on your default output instead.

Useful options: `--scale "A minor"` snaps MIDI notes to a key, `--bend 2` sends pitch bend (set the same
range on your synth), `--response fast|normal|smooth` trades speed against steadiness, `--transpose 12`
overrides the automatic octave, `--gain 6` turns the instrument up. For synths, `--tune 0.6` sets
pitch correction from 0 (your exact pitch) to 1 (locked to notes).

## Convert a recording

```sh
voice2inst convert take.wav -i piano     # writes take-piano.wav and take-piano.mid
voice2inst convert beat.wav -i drums     # beatboxing to a drum track
```

Converting a recording gives cleaner notes than playing live, because it can look ahead. It works out your
tuning and key, and absorbs slides into the notes around them. Use `--scale` to choose the key yourself, or
`--scale chromatic` to allow every note.

## Train a sustained instrument (experimental)

This suits held sounds such as strings or leads. For piano, guitar and drums use the included ones, or send
MIDI to Ableton's.

1. Make a clip covering the instrument's range: `voice2inst training-clip --low 48 --high 84`
2. Drag `training-clip.mid` onto a MIDI track with the instrument, at 120 BPM. Make it monophonic, and turn
   off reverb, delay and chorus. Map CC11 (expression) to volume if the instrument ignores it.
3. Export the track as a WAV.
4. `voice2inst train my-synth exported.wav`
5. `voice2inst live -i my-synth`

The sampled version is ready in seconds and the neural one trains after it. Add `--engine sampled` to skip
the network.

Your own recordings work too: ten minutes or more of dry, solo, one-note-at-a-time playing. Training uses the
Mac's GPU when it can; `--max-minutes 60` sets a time limit. Add `--engine neural` to `live` or `convert` to hear the network.

Check the licence of a sample library before sharing a model trained on it.

## How it works

- `features.py` tracks pitch (YIN) and loudness every 10 ms.
- `transcribe.py` finds the best note sequence for a whole recording; `notes.py` does it live.
- `player.py` plays recorded notes with velocity layers and a small room; `synth.py` is a subtractive synth
  whose filter follows how loudly you sing.
- `drums.py` detects and classifies beatbox hits.
- `sampled.py`, `model.py` and `train.py` are the experimental trained instruments.
- `engine.py` ties it together, live and on files.

## Sound credits

- Piano: [Salamander Grand Piano V3](https://github.com/sfzinstruments/SalamanderGrandPiano) by Alexander Holm,
  [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/). Trimmed, levelled and compressed.
- Acoustic guitar: [FreePats Spanish Classical Guitar](https://github.com/freepats/spanish-classical-guitar), CC0.
- Electric guitar: [Emilyguitar](https://github.com/sfzinstruments/karoryfer.emilyguitar) by Karoryfer Samples, CC0.
- Drums: [Virtuosity Drums](https://github.com/sfzinstruments/virtuosity_drums), CC0. The drum machine is made in code.

`tools/build_banks.py` rebuilds these files from the sources.

Tests: `pip install -e ".[dev]" && pytest`
