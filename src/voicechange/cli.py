"""Command-line interface: `voicechange devices | run | process | bench`."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import typer

from voicechange.audio.devices import (
    PREFERRED_HOSTAPI,
    DeviceError,
    DeviceInfo,
    list_devices,
    validate_pair,
)

if TYPE_CHECKING:
    from voicechange.presets import Voice

SAMPLERATE = 48_000
BLOCKSIZES = (256, 512, 1024)

app = typer.Typer(help="Real-time voice changer.", no_args_is_help=True)
rvc_app = typer.Typer(help="Character voices (RVC models).", no_args_is_help=True)
app.add_typer(rvc_app, name="rvc")


@app.callback()
def _main() -> None:
    """Real-time voice changer (DSP effects + RVC models)."""


def _fail(message: str) -> None:
    # Plain print: typer.secho(err=True) crashed on a Windows console with
    # "OSError: Windows error 6" inside its colorama wrapper.
    print(f"Error: {message}", file=sys.stderr)
    raise typer.Exit(code=1)


def _format_devices(devices: list[DeviceInfo]) -> str:
    rows = [f"{'idx':>4}  {'in':>3}  {'out':>3}  {'rate':>6}  {'api':<20}  name"]
    for d in devices:
        rows.append(
            f"{d.index:>4}  {d.max_input_channels:>3}  {d.max_output_channels:>3}  "
            f"{d.default_samplerate:>6.0f}  {d.hostapi:<20}  {d.name}"
        )
    return "\n".join(rows)


@app.command()
def devices(
    all_apis: Annotated[
        bool, typer.Option("--all", help="Show every host API (MME, DirectSound, WDM-KS...).")
    ] = False,
) -> None:
    """List input and output devices with their index and host API."""
    try:
        found = list_devices()
    except DeviceError as exc:
        _fail(str(exc))
        return

    shown = found
    if not all_apis:
        preferred = [d for d in found if d.hostapi == PREFERRED_HOSTAPI]
        if preferred:
            shown = preferred
            typer.echo(f"Showing {PREFERRED_HOSTAPI} devices only (use --all to see the rest).\n")
    typer.echo(_format_devices(shown))


def _check_blocksize(value: int) -> int:
    if value not in BLOCKSIZES:
        raise typer.BadParameter(f"must be one of {', '.join(map(str, BLOCKSIZES))}")
    return value


def _load_engine() -> type:
    """Import AudioEngine lazily: it needs PortAudio, which `devices --help` or tests may lack."""
    try:
        from voicechange.audio.engine import AudioEngine
    except ModuleNotFoundError as exc:
        if exc.name == "voicechange.audio.engine":
            _fail("audio/engine.py is not implemented yet.")
        raise
    return AudioEngine


def _key_reader():
    from voicechange.keyboard import KeyReader

    return KeyReader()


def _load_voices(preset: str | None) -> tuple[dict[str, Voice | None], Voice | None]:
    """Build every voice up front (pitch takes ~50 ms), never while the stream runs.

    Returns the key map ("0" = passthrough, "1".."9" = presets) and the initial voice.
    """
    from voicechange.presets import list_presets, load_preset

    names = list_presets()[:9]
    keymap: dict[str, Voice | None] = {"0": None}
    for i, name in enumerate(names, start=1):
        keymap[str(i)] = load_preset(name)
    if preset is None:
        return keymap, None
    for voice in keymap.values():
        if voice is not None and voice.voice_name == preset:
            return keymap, voice
    return keymap, load_preset(preset)  # a path, or a preset beyond key 9


def _describe(voice: Voice | None) -> str:
    if voice is None:
        return "passthrough"
    if not voice.latency_samples:
        return voice.voice_name
    return f"{voice.voice_name}, +{1000 * voice.latency_samples / SAMPLERATE:.0f} ms"


def _control_loop(engine, keymap: dict[str, Voice | None], keys, poll_s: float = 0.05) -> None:
    """Switch voices on key presses until q (or Ctrl+C)."""
    while True:
        key = keys.poll()
        if key is None:
            time.sleep(poll_s)
            continue
        key = key.lower()
        if key in ("q", "\x03"):
            return
        if key in keymap:
            voice = keymap[key]
            if voice is engine.effect:
                continue  # already active: resetting it here would race with the callback
            if voice is not None:
                voice.reset()  # before the swap: the callback is not using it yet
            engine.set_effect(voice)
            typer.echo(f"-> {_describe(voice)}")


@app.command()
def run(
    input_device: Annotated[int, typer.Option("--input", "-i", help="Input device index.")],
    output_device: Annotated[int, typer.Option("--output", "-o", help="Output device index.")],
    blocksize: Annotated[
        int, typer.Option(callback=_check_blocksize, help="Samples per block: 256, 512 or 1024.")
    ] = 512,
    preset: Annotated[
        str | None,
        typer.Option("--preset", "-p", help="Initial preset (name or .yaml). Default: none."),
    ] = None,
) -> None:
    """Real-time voice changer. Keys 1-9 switch preset, 0 = passthrough, q or Ctrl+C quits."""
    from voicechange.presets import PresetError

    try:
        validate_pair(list_devices(), input_device, output_device, SAMPLERATE)
    except DeviceError as exc:
        _fail(str(exc))
        return

    try:
        keymap, voice = _load_voices(preset)
    except PresetError as exc:
        _fail(str(exc))
        return

    engine_cls = _load_engine()
    engine = engine_cls(
        input_device=input_device,
        output_device=output_device,
        blocksize=blocksize,
        samplerate=SAMPLERATE,
        effect=voice,
    )

    budget_ms = 1000 * blocksize / SAMPLERATE
    try:
        with engine, _key_reader() as keys:
            lat_in, lat_out = engine.latency
            typer.echo(
                f"Block: {blocksize} samples ({budget_ms:.1f} ms budget). "
                f"Reported latency: in {1000 * lat_in:.1f} ms, out {1000 * lat_out:.1f} ms, "
                f"total {1000 * (lat_in + lat_out):.1f} ms."
            )
            typer.echo("Keys: " + ", ".join(f"{k} {_describe(v)}" for k, v in keymap.items()))
            typer.echo("q or Ctrl+C to stop.")
            typer.echo(f"-> {_describe(voice)}")
            _control_loop(engine, keymap, keys)
    except KeyboardInterrupt:
        pass

    typer.echo(
        f"\nStopped. Input overflows: {engine.input_overflows}, "
        f"output underflows: {engine.output_underflows}."
    )


@app.command()
def bench(
    blocksize: Annotated[
        int, typer.Option(callback=_check_blocksize, help="Samples per block: 256, 512 or 1024.")
    ] = 512,
    seconds: Annotated[float, typer.Option(min=0.5, help="Seconds of test signal.")] = 5.0,
    preset: Annotated[
        list[str] | None, typer.Option("--preset", "-p", help="Preset(s) to measure. Default: all.")
    ] = None,
) -> None:
    """Time per block and real-time factor of each preset (synthetic voice, no devices)."""
    from voicechange.bench import bench_effect, format_results, synthetic_voice
    from voicechange.presets import PresetError, list_presets, load_preset

    names = preset or list_presets()
    audio = synthetic_voice(seconds)
    results = []
    for name in names:
        try:
            voice = load_preset(name)
        except PresetError as exc:
            _fail(str(exc))
            return
        results.append(bench_effect(voice.voice_name, voice, audio, blocksize))
    typer.echo(f"Block {blocksize} samples = {1000 * blocksize / SAMPLERATE:.2f} ms of audio.\n")
    typer.echo(format_results(results))
    if not all(r.ok for r in results):
        raise typer.Exit(code=1)


@app.command()
def process(
    input_file: Annotated[Path, typer.Argument(help="Input .wav (any rate and channels).")],
    output_file: Annotated[Path, typer.Argument(help="Output .wav (mono, 48 kHz).")],
    preset: Annotated[str, typer.Option("--preset", "-p", help="Preset name or .yaml path.")],
    blocksize: Annotated[
        int, typer.Option(callback=_check_blocksize, help="Samples per block: 256, 512 or 1024.")
    ] = 512,
) -> None:
    """Process a wav file with a preset, block by block as in real time."""
    import soundfile as sf

    from voicechange.audio.io import process_file
    from voicechange.presets import PresetError, load_preset

    if not input_file.is_file():
        _fail(f"input file not found: {input_file}")
        return
    try:
        voice = load_preset(preset)
    except PresetError as exc:
        _fail(str(exc))
        return
    try:
        out = process_file(input_file, output_file, voice, blocksize)
    except sf.LibsndfileError as exc:
        _fail(f"cannot read {input_file}: {exc}")
        return

    typer.echo(
        f"Wrote {output_file} ({len(out) / SAMPLERATE:.2f} s, preset {voice.voice_name}, "
        f"peak {float(abs(out).max(initial=0)):.2f})."
    )


@rvc_app.command("download")
def rvc_download() -> None:
    """Download the base weights RVC needs (ContentVec, RMVPE, ~560 MB) into models/."""
    from voicechange.rvc.weights import MODELS_DIR, WeightsError, download, missing

    todo = missing()
    if not todo:
        typer.echo(f"All base weights are already in {MODELS_DIR}.")
        return
    for weight in todo:
        typer.echo(f"Downloading {weight.remote} ({weight.size / 1e6:.0f} MB)...")
        last = [-1]

        def progress(done: int, total: int, last: list[int] = last) -> None:
            pct = 100 * done // total
            if pct // 10 != last[0] // 10:
                last[0] = pct
                typer.echo(f"  {pct}%")

        try:
            path = download(weight, progress=progress)
        except WeightsError as exc:
            _fail(str(exc))
            return
        typer.echo(f"  OK -> {path}")
    typer.echo("Done.")
