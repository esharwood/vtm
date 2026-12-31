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

## Sing straight into Ableton

Record on a track in Ableton, stop, and the notes appear as a clip on the track beside it, with an instrument loaded. It uses
the trained model, so it is the most accurate way in. It needs Live 10.1.13 or newer, any edition. Set it up once:

1. `voice2inst install-ableton`. Run it again whenever you update this program.
2. Restart Ableton. In Preferences > Link/MIDI, choose `Voice2Inst` under Control Surface. Leave Input and Output as None.
3. In Preferences > Audio, choose your mic as the Audio Input Device.
4. `voice2inst check-ableton` shows what works with your copy of Live, without changing anything in it.

Then, each time:

1. Run `voice2inst sliders` and leave it running. Its page says when Ableton is connected.
2. Press **Set up tracks**, once per set. This adds a **Voice** track to sing on and a **Voice notes** track for the notes.
3. In Session View, press the record button in a slot on Voice, sing, and stop the clip. Wear headphones if the metronome is on.

The notes land on Voice notes in the same row, lined up with your recording. On the page:

- The sliders change that same clip. If you have edited it by hand in Ableton, they leave it alone.
- Picking an instrument loads a matching preset from your Ableton onto Voice notes, replacing the instrument there. **Sound
  in Ableton** lists the others. Presets you saved yourself appear too if their name includes a word such as "piano" or "guitar".
- **Use selected clip** turns any audio clip you have clicked in Ableton into notes. Use this for recordings made in
  Arrangement View, which are not picked up by themselves. Their notes go at the same place in the Arrangement if your Live allows it.

Ableton finds the tracks by name, so keep the names Voice and Voice notes. Undo in Ableton takes back anything this adds.
The script in Ableton only accepts connections from your own computer.

### Or from the terminal

1. In Ableton, put an instrument on a MIDI track and select that track.
2. For notes that sit on the grid, turn on the metronome and press play. Wear headphones.
3. Run `voice2inst sing`. Press Enter to record, sing, and press Enter to stop.

The clip goes in the highlighted slot if it is empty, otherwise the first empty one, in Session View. If Ableton was playing, the clip starts on the
bar line before you sang; if not, it starts at your first note. Timing stays as you sang it, so quantize it in
Ableton (Cmd+U) if you want it tighter.

## Set it by ear with sliders

```sh
voice2inst sliders              # or: voice2inst sliders take.wav
```

This opens a page on your own computer. Record a take or open one, then move the sliders and watch and hear the notes change:

- **Sensitivity**: how easily a sound counts as a note. 50 is the normal setting.
- **Pitch correction**: how strongly each note is pulled into the key. At 0 it goes to the nearest note to what you
  sang, at 100 it is always in the key.

Pick an **instrument** (piano, acoustic or electric guitar, or a synth) to hear the notes played with it, and use
**Save audio** to keep that as a WAV file you can drag into Ableton. A clip sent to Ableton has only the notes, so it
plays with whatever instrument is on its track.

Press a note to hear it, and double-click a slider to put it back to its normal setting. **Slider clicks** turns the
clicking sound on or off.

You can also save a MIDI file or send the clip to Ableton. Your slider positions are remembered, and `sing`
and `convert` use them too.

## Play into Ableton live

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

Add `--tempo 95` with your Ableton project's tempo, so the notes line up with the recording. The timing stays as you
sang it: this sets where the beats fall, it does not move notes onto the grid. Without it the file is at 120 BPM.

The notes are found by our own trained model, `models/voice-notes.pt`. Add `--notes-by rules` to compare it with
the older hand-written rules, `--sure 0.6` for fewer extra notes (`0.4` to catch more, normally 0.5), or `--notes-model my.pt` to use one you trained. Live playing still uses the rules.

## The voice-to-notes model

A recording is turned into a picture of its pitches and a picture of its rhythm. A small network looks at both and
says, every 10 ms, whether a note is being sung, whether one starts, and which pitch it is. Each note then ends where the pitch tracker
hears the voice stop. `voice2inst/hear.py`
has the whole thing.

It learned from 45 hours of people singing "da da da" along to a melody (HumTrans) and 5 hours of children's songs.
Scores are the share of notes that are right, balancing missed notes against invented ones:

| Test | Rules | Model | A person |
| --- | --- | --- | --- |
| 40 real songs with words, exact sung pitch (Vocadito, never trained on) | 0.63 | 0.76 | 0.74 |
| 50 hummed tunes by two unheard singers, finished notes against the tune that was meant | 0.78 | 0.93 | |

"A person" is how well the two people who marked the songs by hand agree with each other. The model can edge past
that because its score is averaged over both of them. On the hummed test the singers are new to the model, but it had
heard other people sing the same tunes. On the songs it misses 20 of every 100 notes and adds 14 nobody marked.
Counting only notes that also end in the right place, it scores 0.62, against 0.64 between the two people.

"Da da da" has a new syllable on every note, so slurred notes were often missed. Training now bends some held notes
into slurs (`slurs` in `hearer.toml`) and adds small wobbles that should not count as notes (`wobbles`).

The cut-offs and the rule for faint starts were chosen on the odd-numbered songs. On the even-numbered ones, which
were kept out of those choices, the score is also 0.76. Use `--half odd` to look for problems and `--half even` to check.
The published file averages the weights of three training runs that continued from the first model.

To change how it learns, edit `hearer.toml`, where every setting is explained, then:

```sh
pip install -e ".[train]"
python -m tools.prepare_hearer humtrans all_wav.zip midi_data out/humtrans   # files from HumTrans
python -m tools.prepare_hearer pairs out/csd out/songs                       # made by tools/build_pairs.py
python -m tools.train_hearer out/humtrans out/songs my.pt                    # about an hour on 4 cores
python -m tools.score_notes vocadito --model my.pt
```

Never train on Vocadito, or the score stops meaning anything.

The model is for non-commercial use, because its training recordings are:
[HumTrans](https://huggingface.co/datasets/dadinghh2/HumTrans) (CC BY-NC 4.0) and the Children's Song Dataset
(CC BY-NC-SA 4.0).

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

## Build a training dataset

`tools/build_pairs.py` makes matched recordings of a real voice and an instrument playing the same thing, for
training a model from scratch. It needs Python 3.11 or newer. Download a source, unzip it, then run:

```sh
python tools/build_pairs.py humtrans path/to/HumTrans dataset
```

| Source | What it is | Licence |
| --- | --- | --- |
| [`humtrans`](https://huggingface.co/datasets/dadinghh2/HumTrans) | 56 hours of ten people humming melodies (unzip both files into one folder) | CC BY-NC 4.0 |
| [`csd`](https://zenodo.org/records/4785016) | 100 children's songs, each in two keys, one professional singer | CC BY-NC-SA 4.0 |
| [`vocadito`](https://zenodo.org/records/5578807) | 40 short solo songs by 29 singers | CC BY 4.0 |
| [`avp`](https://zenodo.org/records/5036529) | Beatboxing by 28 people | CC BY 4.0 |
| `folder` | Your own recordings, with a `.mid` of the same name if you sang to a score | yours |

A model trained on the two NC sources is for non-commercial use. The recordings are not in this repository.

How it works, for each recording:

1. **Listen.** It measures the voice's pitch and loudness every 10 ms.
2. **Line up.** The source says which notes were sung. If they come from a score, each note is moved to the moment
   the singer really sang it, and to the octave they sang it in.
3. **Check.** Recordings where the voice and the notes disagree are left out and listed in `rejected.csv`.
4. **Play.** The notes are played on an instrument, loud where the singer was loud, with no reverb or echo.
5. **Save.** `voice.flac` and, say, `piano.flac` have the same length and start together. `notes.json` holds the notes.

`manifest.csv` lists every pair with its scores and whether it is for `train`, `validation` or `test`. Test singers
are never in the training part, so a test score shows how the model does on a voice it has not heard.

[`dataset.toml`](dataset.toml) holds the choices you can change: which recordings stay in, which instruments play, and
how closely they follow the singer's timing and loudness.

## How it works

- `features.py` tracks pitch (YIN) and loudness every 10 ms.
- `hear.py` is the trained model that finds notes in a recording, and `transcribe.py` fits them to a key.
  `notes.py` does it live.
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
