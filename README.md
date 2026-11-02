# voicechange

Real-time voice changer for Windows: classic DSP effects and RVC character voices. See [`SPEC.md`](SPEC.md) for the full specification and milestones.

## Setup

Requires Python 3.11 and [uv](https://docs.astral.sh/uv/).

```
uv sync
```

On Linux/WSL (development and tests only) install PortAudio: `sudo apt install libportaudio2`.

## Usage (M0)

```
uv run voicechange devices                         # WASAPI devices (use --all for every host API)
uv run voicechange run --input 3 --output 7        # passthrough, Ctrl+C to stop
uv run voicechange run -i 3 -o 7 --blocksize 256   # 256 | 512 | 1024
```

To send your voice to Discord, install [VB-Audio Virtual Cable](https://vb-audio.com/Cable/), use `CABLE Input` as the output device and select `CABLE Output` as the microphone in Discord.

## Development

```
uv run pytest -q
uv run ruff check . && uv run ruff format .
```
