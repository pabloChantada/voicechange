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
uv run voicechange bench                                    # speed of each preset
uv run voicechange process in.wav out.wav --preset grave    # a file with a DSP preset
uv run voicechange process in.wav out.wav -m models/ahri/ahri.pth --pitch 4   # a file with an RVC model
```

DSP presets: `ardilla`, `grave`, `radio`, `robot` (in `presets/`, YAML).

RVC models (`.pth` + optional `.index`, trained with [Applio](https://github.com/IAHispano/Applio)) go in `models/`. If there is a single `.index` next to the `.pth` it is used automatically. Useful options: `--pitch` (semitones; e.g. +12 for a male voice into a female model), `--index-rate` (0-1), `--protect` (0-0.5), `--device cpu`.

**Discord:** choose `CABLE Input` as the voicechange output device, and `CABLE Output` as the microphone in Discord.

Models trained on game audio are for private use among friends only: never upload them anywhere (see `SPEC.md` §8).

## Development

```
uv sync                                  # on Linux/WSL installs the CPU build of PyTorch
uv run pytest -q -m "not audio_device and not gpu"
uv run ruff check . && uv run ruff format .
```

On Linux/WSL install PortAudio: `sudo apt install libportaudio2`. Tests that need the RVC base weights skip if `voicechange rvc download` has not been run.
