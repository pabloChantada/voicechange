"""Command-line interface: `voicechange devices | run | process`."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Annotated

import typer

from voicechange.audio.devices import (
    PREFERRED_HOSTAPI,
    DeviceError,
    DeviceInfo,
    list_devices,
    validate_pair,
)

SAMPLERATE = 48_000
BLOCKSIZES = (256, 512, 1024)

app = typer.Typer(help="Real-time voice changer.", no_args_is_help=True)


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
    """Import AudioEngine lazily: engine.py is hand-written and may not exist yet."""
    try:
        from voicechange.audio.engine import AudioEngine
    except ModuleNotFoundError as exc:
        if exc.name == "voicechange.audio.engine":
            _fail("audio/engine.py is not implemented yet.")
        raise
    return AudioEngine


def _wait_until_interrupted() -> None:
    while True:
        time.sleep(0.5)


@app.command()
def run(
    input_device: Annotated[int, typer.Option("--input", "-i", help="Input device index.")],
    output_device: Annotated[int, typer.Option("--output", "-o", help="Output device index.")],
    blocksize: Annotated[
        int, typer.Option(callback=_check_blocksize, help="Samples per block: 256, 512 or 1024.")
    ] = 512,
) -> None:
    """Passthrough from the input device to the output device. Ctrl+C to stop."""
    try:
        validate_pair(list_devices(), input_device, output_device, SAMPLERATE)
    except DeviceError as exc:
        _fail(str(exc))
        return

    engine_cls = _load_engine()
    engine = engine_cls(
        input_device=input_device,
        output_device=output_device,
        blocksize=blocksize,
        samplerate=SAMPLERATE,
    )

    budget_ms = 1000 * blocksize / SAMPLERATE
    try:
        with engine:
            lat_in, lat_out = engine.latency
            typer.echo(
                f"Block: {blocksize} samples ({budget_ms:.1f} ms budget). "
                f"Reported latency: in {1000 * lat_in:.1f} ms, out {1000 * lat_out:.1f} ms, "
                f"total {1000 * (lat_in + lat_out):.1f} ms."
            )
            typer.echo("Running passthrough. Press Ctrl+C to stop.")
            _wait_until_interrupted()
    except KeyboardInterrupt:
        pass

    typer.echo(
        f"\nStopped. Input overflows: {engine.input_overflows}, "
        f"output underflows: {engine.output_underflows}."
    )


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
