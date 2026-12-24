"""Command line: `voicechange devices | run | ui | latency | process | dataset | train | ...`."""

from __future__ import annotations

import signal
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, NoReturn

import typer

from voicechange.audio.devices import (
    PREFERRED_HOSTAPI,
    DeviceError,
    DeviceInfo,
    list_devices,
    validate_pair,
)
from voicechange.session import FailureWatch, Session, SessionError, load_converter, load_rvc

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
    # Redirected to a file, Windows uses cp1252: a Japanese name must not stop the program.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")


def _fail(message: str) -> NoReturn:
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


def _control_loop(
    session: Session,
    keymap: dict[str, Voice | None],
    keys,
    poll_s: float = 0.05,
    watch: FailureWatch | None = None,
) -> None:
    """Switch voices on key presses until q (or Ctrl+C). Tells when the voice fails."""
    watch = watch or FailureWatch()
    while True:
        error = watch.check(session.voice)
        if error is not None:
            # No automatic passthrough: it would send the real voice without warning.
            typer.echo(
                f"! {session.voice.voice_name} is failing ({error}). Those parts are silent; "
                "it keeps retrying. Press 0 for passthrough."
            )
        key = keys.poll()
        if key is None:
            time.sleep(poll_s)
            continue
        key = key.lower()
        if key in ("q", "\x03"):
            return
        if key in keymap:
            voice = keymap[key]
            if session.select(voice):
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
    model: Annotated[
        Path | None, typer.Option("--model", "-m", help="RVC model (.pth): start with this voice.")
    ] = None,
    index: IndexOpt = None,
    pitch: PitchOpt = 0.0,
    index_rate: IndexRateOpt = 0.75,
    protect: ProtectOpt = 0.33,
    device: DeviceOpt = "auto",
    block_ms: BlockMsOpt = 100,
    crossfade_ms: CrossfadeMsOpt = 30,
    extra_ms: ExtraMsOpt = 1500,
    lookahead_ms: LookaheadMsOpt = 50,
    margin_ms: MarginMsOpt = 80,
    gate_db: GateOpt = -55.0,
    awake_ms: AwakeMsOpt = 100,
    cuda_graphs: GraphsOpt = True,
) -> None:
    """Real-time voice changer. Keys 1-9 switch preset, m = RVC model, 0 = passthrough, q quits."""
    from voicechange.presets import PresetError

    if preset is not None and model is not None:
        _fail("use at most one of --preset or --model")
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

    rvc = None
    if model is not None:
        from voicechange.rvc.converter import ConversionParams

        stream = _stream_params(
            block_ms, crossfade_ms, extra_ms, lookahead_ms, margin_ms, gate_db, awake_ms
        )
        params = ConversionParams(pitch=pitch, index_rate=index_rate, protect=protect)
        try:
            rvc = load_rvc(model, index, device, params, stream, cuda_graphs, notify=typer.echo)
        except SessionError as exc:
            _fail(str(exc))
        keymap["m"] = voice = rvc

    session = Session(_load_engine(), input_device, output_device, blocksize, voice)
    engine = session.engine

    budget_ms = 1000 * blocksize / SAMPLERATE
    try:
        with session, _key_reader() as keys:
            lat_in, lat_out = engine.latency
            typer.echo(
                f"Block: {blocksize} samples ({budget_ms:.1f} ms budget). "
                f"Reported latency: in {1000 * lat_in:.1f} ms, out {1000 * lat_out:.1f} ms, "
                f"total {1000 * (lat_in + lat_out):.1f} ms."
            )
            if rvc is not None:
                typer.echo(_rvc_latency(rvc))
            typer.echo("Keys: " + ", ".join(f"{k} {_describe(v)}" for k, v in keymap.items()))
            typer.echo("q or Ctrl+C to stop.")
            typer.echo(f"-> {_describe(voice)}")
            _control_loop(session, keymap, keys)
    except KeyboardInterrupt:
        pass

    typer.echo(
        f"\nStopped. Input overflows: {engine.input_overflows}, "
        f"output underflows: {engine.output_underflows}."
    )
    if rvc is not None:
        typer.echo(_rvc_stats(rvc))


def _rvc_latency(rvc) -> str:
    s = rvc.converter.stream
    ms = 1000 / SAMPLERATE
    stitch = (rvc.converter.cf + rvc.converter.search) * ms
    return (
        f"RVC adds {rvc.latency_samples * ms:.0f} ms: block {1000 * s.block_s:.0f} "
        f"+ margin {1000 * s.margin_s:.0f} + crossfade/search {stitch:.0f} "
        f"+ lookahead {1000 * s.lookahead_s:.0f}. "
        "Measure the device part with `voicechange latency`."
    )


def _rvc_stats(rvc) -> str:
    stats = rvc.session_stats()
    margin = 1000 * rvc.converter.stream.margin_s
    text = (
        f"RVC: {stats.chunks} chunks ({stats.gated} silent), {stats.mean_ms:.1f} ms mean / "
        f"{stats.worst_ms:.1f} ms max per converted chunk, {stats.late} over the "
        f"{margin:.0f} ms margin, {stats.underruns} underruns, "
        f"{stats.overflows} overflows."
    )
    if stats.failed:
        text += f" {stats.failed} chunks failed, last error: {stats.error}."
    if stats.underruns or stats.worst_ms > margin:
        text += " The GPU was late at times: raise --margin-ms (or --block-ms)."
    return text


@app.command()
def ui() -> None:
    """Open the window: devices, voices, on/off, global key. Remembers your choices."""
    try:
        from voicechange.ui.window import run as run_window
    except ImportError as exc:
        _fail(f"the window needs Tkinter, which this Python does not have ({exc}).")
    try:
        run_window()
    except RuntimeError as exc:
        _fail(f"could not open the window: {exc}")


@app.command()
def latency(
    input_device: Annotated[int, typer.Option("--input", "-i", help="Input device index.")],
    output_device: Annotated[int, typer.Option("--output", "-o", help="Output device index.")],
    blocksize: Annotated[
        int, typer.Option(callback=_check_blocksize, help="Samples per block: 256, 512 or 1024.")
    ] = 512,
    repeats: Annotated[int, typer.Option(min=1, max=20, help="Probes to play.")] = 5,
) -> None:
    """Measure round-trip latency (output -> input). Loop the output back to the input first."""
    from voicechange.audio.latency import LatencyError, measure

    try:
        validate_pair(list_devices(), input_device, output_device, SAMPLERATE)
    except DeviceError as exc:
        _fail(str(exc))
        return
    typer.echo(f"Playing {repeats} probes on device {output_device}, recording {input_device}...")
    try:
        result = measure(input_device, output_device, SAMPLERATE, blocksize, repeats)
    except LatencyError as exc:
        _fail(str(exc))
        return
    ms = [1000 * d for d in result.delays]
    rep_in, rep_out = (1000 * x for x in result.reported)
    typer.echo(
        f"Round trip: {1000 * result.median:.1f} ms median "
        f"(min {min(ms):.1f}, max {max(ms):.1f}; {len(ms)}/{result.probes} probes found)."
    )
    typer.echo(
        f"Stream reports in {rep_in:.1f} + out {rep_out:.1f} = {rep_in + rep_out:.1f} ms; "
        f"the rest is buffering the stream does not report."
    )
    if result.missed_first:
        typer.echo(
            f"Warning: the first {result.missed_first} probe(s) were not found. If they were late, "
            f"not lost, the real round trip is {1000 * result.longest_median:.0f} ms."
        )
    if len(ms) < result.probes:
        typer.echo("Some probes were lost: raise the volume or use a digital loop (VB-Cable).")


@app.command()
def bench(
    blocksize: Annotated[
        int, typer.Option(callback=_check_blocksize, help="Samples per block: 256, 512 or 1024.")
    ] = 512,
    seconds: Annotated[float, typer.Option(min=0.5, help="Seconds of test signal.")] = 5.0,
    preset: Annotated[
        list[str] | None, typer.Option("--preset", "-p", help="Preset(s) to measure. Default: all.")
    ] = None,
    model: Annotated[
        Path | None, typer.Option("--model", "-m", help="Time real-time chunks of this RVC model.")
    ] = None,
    index: IndexOpt = None,
    device: DeviceOpt = "auto",
    block_ms: BlockMsOpt = 100,
    crossfade_ms: CrossfadeMsOpt = 30,
    extra_ms: ExtraMsOpt = 1500,
    lookahead_ms: LookaheadMsOpt = 50,
    margin_ms: MarginMsOpt = 80,
    cuda_graphs: GraphsOpt = True,
) -> None:
    """Time per block and real-time factor of each preset, or of an RVC model (no devices)."""
    from voicechange.bench import bench_effect, format_results, synthetic_voice
    from voicechange.presets import PresetError, list_presets, load_preset

    audio = synthetic_voice(seconds)
    if model is not None:
        from voicechange.bench import bench_rvc
        from voicechange.rvc.realtime import StreamingConverter

        # Gate off: the synthetic voice is loud anyway, but time every chunk regardless.
        stream = _stream_params(block_ms, crossfade_ms, extra_ms, lookahead_ms, margin_ms, -200.0)
        if len(audio) < stream.chunk:
            _fail(f"--seconds must be at least {stream.block_s:g}, the length of one chunk")
        sc = StreamingConverter(_load_converter(model, index, device), stream=stream)
        typer.echo(_torch_device_info(sc.vc.device))
        sc.warmup(graphs=cuda_graphs)
        if sc.vc.device.type == "cuda":
            typer.echo(sc.graph_status())
        result = bench_rvc(sc, audio)
        callback_ms = 1000 * blocksize / SAMPLERATE
        typer.echo(result.format(callback_ms))
        if not result.ok(callback_ms):
            raise typer.Exit(code=1)
        return

    names = preset or list_presets()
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


def _torch_device_info(device) -> str:
    import torch

    name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    return f"Device: {device} ({name}), torch {torch.__version__}."


def _load_converter(model: Path, index: Path | None, device: str):
    """Load an RVC model (+ index, ContentVec, RMVPE) or exit with a clear error."""
    try:
        return load_converter(model, index, device, notify=typer.echo)
    except SessionError as exc:
        _fail(str(exc))


def _stream_params(
    block_ms: int,
    crossfade_ms: int,
    extra_ms: int,
    lookahead_ms: int,
    margin_ms: int,
    gate_db: float,
    awake_ms: int = 100,
):
    from voicechange.rvc.realtime import StreamParams

    try:
        return StreamParams(
            block_s=block_ms / 1000,
            crossfade_s=crossfade_ms / 1000,
            extra_s=extra_ms / 1000,
            lookahead_s=lookahead_ms / 1000,
            margin_s=margin_ms / 1000,
            gate_db=gate_db,
            awake_s=awake_ms / 1000,
        )
    except ValueError as exc:
        _fail(str(exc))


# Shared RVC options for run / process / bench.
IndexOpt = Annotated[
    Path | None,
    typer.Option(help="RVC .index file. Default: the only .index next to the model, if any."),
]
PitchOpt = Annotated[
    float, typer.Option(min=-24, max=24, help="RVC: semitones to shift your pitch.")
]
IndexRateOpt = Annotated[
    float, typer.Option(min=0, max=1, help="RVC: how much to use the .index (0-1).")
]
ProtectOpt = Annotated[
    float, typer.Option(min=0, max=0.5, help="RVC: protect consonants/breaths (0-0.5).")
]
DeviceOpt = Annotated[str, typer.Option(help="RVC: auto, cuda or cpu.")]
BlockMsOpt = Annotated[
    int, typer.Option(help="RVC real time: new audio per chunk (ms, multiple of 10).")
]
CrossfadeMsOpt = Annotated[int, typer.Option(help="RVC real time: crossfade between chunks (ms).")]
ExtraMsOpt = Annotated[int, typer.Option(help="RVC real time: past audio used as context (ms).")]
LookaheadMsOpt = Annotated[
    int, typer.Option(help="RVC real time: future audio used as context (ms, adds latency).")
]
MarginMsOpt = Annotated[
    int, typer.Option(help="RVC real time: head start for processing time (ms).")
]
GraphsOpt = Annotated[
    bool,
    typer.Option(help="RVC real time: run the networks as CUDA graphs (much faster on Windows)."),
]
GateOpt = Annotated[
    float, typer.Option(help="RVC real time: chunks quieter than this (dBFS) are muted.")
]

AwakeMsOpt = Annotated[
    int,
    typer.Option(
        help="RVC real time: in silence, give the GPU work this often (ms), or it is late for "
        "the next phrase. More = less GPU use; 0 = never."
    ),
]


def _convert_with_model(
    input_file: Path,
    output_file: Path,
    model: Path,
    index: Path | None,
    params,
    device: str,
) -> None:
    from voicechange.audio.io import read_wav, write_wav

    converter = _load_converter(model, index, device)
    dev = converter.device
    audio = read_wav(input_file)
    start = time.perf_counter()
    out = converter.convert(audio, params)
    elapsed = time.perf_counter() - start
    write_wav(output_file, out)
    duration = len(out) / SAMPLERATE
    typer.echo(
        f"Wrote {output_file} ({duration:.2f} s, model {model.stem}, {dev.type}, "
        f"{elapsed:.1f} s to convert, peak {float(abs(out).max(initial=0)):.2f})."
    )


@app.command()
def process(
    input_file: Annotated[Path, typer.Argument(help="Input .wav (any rate and channels).")],
    output_file: Annotated[Path, typer.Argument(help="Output .wav (mono, 48 kHz).")],
    preset: Annotated[
        str | None, typer.Option("--preset", "-p", help="DSP preset name or .yaml path.")
    ] = None,
    model: Annotated[
        Path | None, typer.Option("--model", "-m", help="RVC model (.pth) for a character voice.")
    ] = None,
    index: IndexOpt = None,
    pitch: PitchOpt = 0.0,
    index_rate: IndexRateOpt = 0.75,
    protect: ProtectOpt = 0.33,
    device: DeviceOpt = "auto",
    stream: Annotated[
        bool,
        typer.Option("--stream", help="RVC: convert in real-time chunks, to hear the joins."),
    ] = False,
    block_ms: BlockMsOpt = 100,
    crossfade_ms: CrossfadeMsOpt = 30,
    extra_ms: ExtraMsOpt = 1500,
    lookahead_ms: LookaheadMsOpt = 50,
    gate_db: GateOpt = -55.0,
    blocksize: Annotated[
        int, typer.Option(callback=_check_blocksize, help="Samples per block: 256, 512 or 1024.")
    ] = 512,
) -> None:
    """Process a wav file with a DSP preset (block by block) or an RVC model."""
    import soundfile as sf

    from voicechange.audio.io import process_file
    from voicechange.presets import PresetError, load_preset

    if (preset is None) == (model is None):
        _fail("use exactly one of --preset or --model")
        return
    if not input_file.is_file():
        _fail(f"input file not found: {input_file}")
        return

    if model is not None:
        from voicechange.rvc.converter import ConversionParams

        params = ConversionParams(pitch=pitch, index_rate=index_rate, protect=protect)
        if stream:
            from voicechange.rvc.realtime import RVCEffect, StreamingConverter

            chunks = _stream_params(block_ms, crossfade_ms, extra_ms, lookahead_ms, 0, gate_db)
            converter = _load_converter(model, index, device)
            effect = RVCEffect(StreamingConverter(converter, params, chunks), threaded=False)
            try:
                out = process_file(input_file, output_file, effect, blocksize)
            except sf.LibsndfileError as exc:
                _fail(f"cannot read {input_file}: {exc}")
            mean, worst = effect.processing_ms()
            typer.echo(
                f"Wrote {output_file} ({len(out) / SAMPLERATE:.2f} s, model {model.stem}, "
                f"{effect.chunks} chunks of {block_ms} ms, {mean:.1f} ms mean / {worst:.1f} ms "
                f"max each, peak {float(abs(out).max(initial=0)):.2f})."
            )
            return
        try:
            _convert_with_model(input_file, output_file, model, index, params, device)
        except sf.LibsndfileError as exc:
            _fail(f"cannot read {input_file}: {exc}")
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


@app.command()
def dataset(
    input_dir: Annotated[Path, typer.Argument(help="Folder with audio you already have.")],
    output_dir: Annotated[Path, typer.Argument(help="New folder for the clips.")],
    min_s: Annotated[float, typer.Option(help="Shortest clip (s).")] = 3.0,
    max_s: Annotated[float, typer.Option(help="Longest clip (s).")] = 10.0,
    silence_db: Annotated[
        float, typer.Option(help="Silence: this many dB below the loud parts of the file.")
    ] = 30.0,
    max_background_db: Annotated[
        float,
        typer.Option(help="Reject if the quiet moments are above this (dB vs loud parts)."),
    ] = -22.0,
    max_steady: Annotated[
        float, typer.Option(help="Reject as music if tones stay still longer than this (0-1).")
    ] = 0.28,
    min_voiced: Annotated[
        float, typer.Option(help="Reject as no voice below this share of pitched sound (0-1).")
    ] = 0.25,
    join_files: Annotated[
        bool, typer.Option(help="Join short lines of the same folder into one clip.")
    ] = True,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Replace the clips of an earlier run.")
    ] = False,
) -> None:
    """Prepare clips to train an RVC voice. Never changes the input; check the result by ear."""
    from voicechange.dataset import DatasetError, DatasetParams, build_dataset

    try:
        params = DatasetParams(
            min_s=min_s,
            max_s=max_s,
            silence_db=silence_db,
            max_background_db=max_background_db,
            max_steady=max_steady,
            min_voiced=min_voiced,
        )
        summary = build_dataset(
            input_dir, output_dir, params, join_files, overwrite, notify=typer.echo
        )
    except (DatasetError, OSError) as exc:
        _fail(str(exc))
    typer.echo(_dataset_summary(summary, output_dir))
    if not summary.kept_clips:
        _fail("no usable voice was found.")


def _dataset_summary(summary, output_dir: Path) -> str:
    lines = [
        f"\nRead {summary.files} files ({summary.input_s / 60:.1f} min).",
        f"Kept: {summary.kept_clips} clips, {summary.kept_s / 60:.1f} min, "
        f"in {output_dir / 'clips'}",
    ]
    for reason, count in sorted(summary.rejected.items()):
        seconds = summary.rejected_s[reason]
        lines.append(f"Rejected ({reason}): {count} pieces, {seconds:.0f} s")
    lines += [f"Not used: {source} {why}" for source, why in summary.problems]
    if summary.ignored:
        lines.append(f"Ignored: {summary.ignored} files that are not audio.")
    lines.append(
        f"Reasons and times in {output_dir / 'report.csv'}. Detection makes mistakes: listen to "
        "the clips, and copy back from rejected/ what is good."
    )
    return "\n".join(lines)


@app.command()
def train(
    clips_dir: Annotated[Path, typer.Argument(help="Folder with the clips of one voice.")],
    name: Annotated[str, typer.Option("--name", "-n", help="Name of the new model.")],
    epochs: Annotated[
        int | None, typer.Option(help="Passes over all the clips, in total. Default: 200.")
    ] = None,
    batch_size: Annotated[
        int | None, typer.Option(help="Clips per step: less uses less GPU memory. Default: 4.")
    ] = None,
    save_every: Annotated[
        int | None, typer.Option(help="Save, and write a sample, every N epochs. Default: 10.")
    ] = None,
    precision: Annotated[
        str | None, typer.Option(help="auto, bf16 (faster) or fp32. Default: auto.")
    ] = None,
    low_memory: Annotated[
        bool | None,
        typer.Option("--low-memory/--no-low-memory", help="Use less GPU memory, but slower."),
    ] = None,
    from_scratch: Annotated[
        bool, typer.Option("--from-scratch", help="Without the base networks: much worse.")
    ] = False,
    resume: Annotated[
        bool, typer.Option("--resume", help="Go on with a training that was stopped.")
    ] = False,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Start again, replacing the model of that name.")
    ] = False,
    device: Annotated[str, typer.Option(help="auto, cuda or cpu.")] = "auto",
) -> None:
    """Train an RVC voice into models/NAME.pth. Ctrl+C stops and saves; --resume goes on."""
    from voicechange.rvc.training.config import Settings, Stopped, TrainingError
    from voicechange.rvc.training.run import Hooks
    from voicechange.rvc.training.run import train as train_voice

    settings = Settings(
        clips_dir=clips_dir,
        name=name,
        epochs=epochs,
        batch_size=batch_size,
        save_every=save_every,
        precision=precision,
        low_memory=low_memory,
        from_scratch=from_scratch,
        resume=resume,
        overwrite=overwrite,
        device=device,
    )
    line = _StatusLine()
    go_on = "To go on from the last save, repeat the command with --resume"
    go_on += " and without --overwrite." if overwrite else "."
    stop = [False]

    def on_ctrl_c(signum, frame) -> None:
        if stop[0]:
            raise KeyboardInterrupt
        stop[0] = True

    earlier = signal.signal(signal.SIGINT, on_ctrl_c)
    try:
        result = train_voice(
            settings,
            Hooks(
                notify=line.message,
                progress=lambda p: line.show(_training_progress(p), keep=p.epoch_done),
                analyzed=lambda done, total: line.show(f"  {done}/{total}", keep=done == total),
                should_stop=lambda: stop[0],
            ),
        )
    except Stopped as exc:
        how = "Stopped at once" if exc.at_once else "Stopped before training anything new"
        line.message(f"{how}. {go_on if exc.can_resume else 'Nothing new was saved.'}")
        raise typer.Exit(code=1) from None
    except TrainingError as exc:
        line.close()
        _fail(str(exc))
    finally:
        signal.signal(signal.SIGINT, earlier)
    state = "Done" if result.finished else "Stopped"
    line.message(
        f"{state}: {result.epochs} complete epochs. Model: {result.model}, index: {result.index}"
    )
    line.message(f"Listen to the samples in {result.samples}.")
    if not result.finished:
        line.message(go_on)


class _StatusLine:
    """One line that is rewritten; when the output is a file, only the lines to keep."""

    def __init__(self) -> None:
        self._live = sys.stdout.isatty()
        self._width = 0

    def show(self, text: str, keep: bool = False) -> None:
        if self._live:
            print("\r" + text.ljust(self._width), end="\n" if keep else "", flush=True)
            self._width = 0 if keep else len(text)
        elif keep:
            print(text, flush=True)

    def close(self) -> None:
        if self._width:
            print(flush=True)
            self._width = 0

    def message(self, text: str) -> None:
        self.close()
        print(text, flush=True)


def _training_progress(p) -> str:
    minutes = round(p.remaining_s / 60)
    left = f"{minutes // 60} h {minutes % 60:02} min" if minutes >= 60 else f"{minutes} min"
    shown = " ".join(f"{k} {p.losses[k]:.2f}" for k in ("total", "mel", "kl", "disc"))
    return (
        f"Epoch {p.epoch}/{p.epochs}, step {p.batch}/{p.batches} | {shown} | "
        f"{p.step_s:.2f} s/step, {left} left"
    )


@rvc_app.command("download")
def rvc_download(
    training: Annotated[
        bool,
        typer.Option("--training", help="Also the base networks that `voicechange train` needs."),
    ] = False,
) -> None:
    """Download the base weights RVC needs (ContentVec, RMVPE, ~560 MB) into models/."""
    from voicechange.rvc.weights import (
        MODELS_DIR,
        TRAINING_WEIGHTS,
        WEIGHTS,
        WeightsError,
        download,
        missing,
    )

    todo = missing(weights=WEIGHTS + (TRAINING_WEIGHTS if training else []))
    if not todo:
        typer.echo(f"All base weights are already in {MODELS_DIR}.")
        return
    for weight in todo:
        size = f" ({weight.size / 1e6:.0f} MB)" if weight.size else ""
        typer.echo(f"Downloading {weight.remote}{size}...")
        last = [-1]

        def progress(done: int, total: int, last: list[int] = last) -> None:
            pct = 100 * done // total
            if pct // 10 != last[0] // 10:
                last[0] = pct
                typer.echo(f"  {pct}%")

        try:
            path = download(weight, progress=progress, notify=lambda m: typer.echo(f"  {m}"))
        except WeightsError as exc:
            _fail(str(exc))
            return
        typer.echo(f"  OK -> {path}")
    typer.echo("Done.")
