# voicechange

Real-time voice changer for Windows: classic DSP effects and RVC character voices. See [`SPEC.md`](SPEC.md) for the full specification and milestones.

## Install (Windows)

You need:

- Windows 10/11 and the [uv](https://docs.astral.sh/uv/getting-started/installation/) installer (it installs Python 3.11 for you).
- For character voices (RVC): an NVIDIA GPU with a recent driver (CUDA 13 support, driver 580 or newer). DSP presets work on any PC.
- To use it in Discord or games: [VB-Audio Virtual Cable](https://vb-audio.com/Cable/).

```
git clone <repo-url> voicechange
cd voicechange
uv sync                              # first time downloads ~3 GB (PyTorch with CUDA)
uv run voicechange rvc download      # base RVC weights, ~560 MB, only needed for character voices
```

Your microphone and output device must be set to **48 000 Hz** in Windows sound settings (Device properties → Advanced).

## Usage

```
uv run voicechange devices                                  # list devices (index and API)
uv run voicechange run -i 3 -o 7 --preset robot             # real time; keys 1-9 switch preset, 0 off, q quit
uv run voicechange ui                                       # window (see below)
uv run voicechange bench                                    # speed of each preset
uv run voicechange process in.wav out.wav --preset grave    # a file with a DSP preset
uv run voicechange process in.wav out.wav -m models/ahri/ahri.pth --pitch 4   # a file with an RVC model
```

DSP presets: `ardilla`, `grave`, `radio`, `robot` (in `presets/`, YAML).

RVC models (`.pth` + optional `.index`, trained with [Applio](https://github.com/IAHispano/Applio)) go in `models/`. If there is a single `.index` next to the `.pth` it is used automatically. Useful options: `--pitch` (semitones; e.g. +12 for a male voice into a female model), `--index-rate` (0-1), `--protect` (0-0.5), `--device cpu`.

### Window

```
uv run voicechange ui
```

1. Choose the microphone, the output (`CABLE Input` for Discord) and a voice: a preset or a model from `models/`.
2. Press **Start audio**. A model takes a few seconds to load; nobody hears you until it is ready.
3. The bar at the top says what others hear: green = the voice, red = **your real voice** (effect off), orange = the voice is failing and those parts are silent, grey = nothing.

Your choices are remembered in `%APPDATA%\voicechange\settings.json`. To see a device connected later, open the window again.

**Global key** (optional, none by default) turns the effect on and off from any program: *Press to switch* or *Hold to talk*. voicechange only reads whether that key is down, but how game anti-cheats react has not been checked: leave it at `(none)` if in doubt. With an RVC model selected, the GPU also works while the effect is off, so that the voice is ready at once.

**Discord:** choose `CABLE Input` as the voicechange output device, and `CABLE Output` as the microphone in Discord.

Models trained on game audio are for private use among friends only: never upload them anywhere (see `SPEC.md` §8).

## Train a character voice

Training is done in [Applio](https://github.com/IAHispano/Applio); voicechange prepares the audio and uses the result. You need a folder with audio **you already have** of one character: voicechange does not download or extract anything.

**1. Prepare the clips**

```
uv run voicechange dataset in/character out/character
```

It removes silences, makes clips of 3-10 s and rejects what seems to have music, noise or no voice. Your files are never changed. You get:

- `clips/`: for training.
- `rejected/`: what was left out, named by reason. Copy what is good to `clips/`.
- `report.csv`: where each piece comes from and why it was rejected. Do not edit it.

To repeat with other limits, add `--overwrite`. It only removes what the earlier run made: if you edited a clip, it stops and tells you which one, so that you can move it to another folder.

**Listen to `clips/` before training.** The detection makes mistakes: in our synthetic tests it caught nearly all music and noise only when the voice was at most 10 dB louder, and **never** caught a short effect over the voice ([ADR 0007](docs/decisions/0007-training-audio.md) has the numbers). Limits can be changed (`--help`): for example, `--max-steady 0.4` if a low voice is rejected as music.

**2. Train in Applio** (names can change between versions; its documentation has the details)

1. In the *Train* tab, give the model a name and choose the `clips` folder as the dataset.
2. Preprocess. The clips are already clean of silences; no noise reduction is needed.
3. Extract the features with `rmvpe` for pitch and **`contentvec`** as the embedder: voicechange only has that one, and a model trained with another will sound wrong.
4. Train from the pretrained base models, and generate the index.
5. Listen to several checkpoints: more epochs are not always better.

**3. Use it here.** Copy the exported `.pth` and its `.index` to a folder in `models/`, such as `models/character/`:

```
uv run voicechange process in.wav out/test.wav -m models/character/character.pth --pitch 4
uv run voicechange run -i 3 -o 7 -m models/character/character.pth --pitch 4
```

**4. Share it with friends, in private.** Send the `.pth` and the `.index` directly to the person: a private message or a file shared only with their account, not a link that anyone can open. They copy them to their `models/` folder.

- **Never publish** a model trained on game audio, or its clips: no repo, release, model site or public server. The audio belongs to the game's owner and the voice to a real actor.
- Ask your friends not to pass it on.
- For public videos or demos use the DSP presets or your own voice.
- Do not train the voice of a real person without their permission, and do not use a voice to pass as someone.
- A `.pth` from a stranger can be dangerous to open in other programs: only open models from people you trust.

## Development

```
uv sync                                  # on Linux/WSL installs the CPU build of PyTorch
uv run pytest -q -m "not audio_device and not gpu"
uv run ruff check . && uv run ruff format .
```

On Linux/WSL install PortAudio: `sudo apt install libportaudio2`. Tests that need the RVC base weights skip if `voicechange rvc download` has not been run.
