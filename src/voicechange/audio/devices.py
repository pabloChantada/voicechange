"""List and validate audio devices.

`sounddevice` is imported lazily so the rest of the package (and the tests)
work on machines without PortAudio, e.g. WSL or CI.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import ModuleType
from typing import Any

PREFERRED_HOSTAPI = "Windows WASAPI"


class DeviceError(ValueError):
    """Invalid device selection or audio backend not available."""


@dataclass(frozen=True)
class DeviceInfo:
    index: int
    name: str
    hostapi: str
    max_input_channels: int
    max_output_channels: int
    default_samplerate: float

    @property
    def is_input(self) -> bool:
        return self.max_input_channels > 0

    @property
    def is_output(self) -> bool:
        return self.max_output_channels > 0


def load_sounddevice() -> ModuleType:
    """Import sounddevice, turning a missing PortAudio into a clear DeviceError."""
    try:
        import sounddevice
    except OSError as exc:  # PortAudio shared library not found
        raise DeviceError(
            f"Could not load the audio backend ({exc}). "
            "On Linux/WSL install it with `sudo apt install libportaudio2`."
        ) from exc
    return sounddevice


def parse_devices(
    devices: Sequence[Mapping[str, Any]], hostapis: Sequence[Mapping[str, Any]]
) -> list[DeviceInfo]:
    """Convert raw `sd.query_devices()` / `sd.query_hostapis()` output into DeviceInfo."""
    return [
        DeviceInfo(
            index=i,
            name=str(d["name"]),
            hostapi=str(hostapis[d["hostapi"]]["name"]),
            max_input_channels=int(d["max_input_channels"]),
            max_output_channels=int(d["max_output_channels"]),
            default_samplerate=float(d["default_samplerate"]),
        )
        for i, d in enumerate(devices)
    ]


def list_devices() -> list[DeviceInfo]:
    """Query the system for all audio devices."""
    sd = load_sounddevice()
    return parse_devices(sd.query_devices(), sd.query_hostapis())


def validate_pair(
    devices: Sequence[DeviceInfo],
    input_index: int,
    output_index: int,
    samplerate: int = 48_000,
) -> tuple[DeviceInfo, DeviceInfo]:
    """Check that the input/output pair can be opened as one duplex stream.

    PortAudio cannot mix host APIs in a single stream (e.g. WASAPI in + MME out),
    and WASAPI shared mode only opens at the rate set in Windows (see ADR 0001).
    """
    by_index = {d.index: d for d in devices}

    def get(index: int, kind: str) -> DeviceInfo:
        if index not in by_index:
            raise DeviceError(f"{kind} device {index} does not exist (see `voicechange devices`).")
        return by_index[index]

    inp = get(input_index, "Input")
    out = get(output_index, "Output")
    if not inp.is_input:
        raise DeviceError(f"Device {inp.index} ({inp.name}) has no input channels.")
    if not out.is_output:
        raise DeviceError(f"Device {out.index} ({out.name}) has no output channels.")
    if inp.hostapi != out.hostapi:
        raise DeviceError(
            f"Input uses {inp.hostapi} and output uses {out.hostapi}; "
            "both devices must use the same host API (preferably WASAPI)."
        )
    if inp.hostapi == PREFERRED_HOSTAPI:
        for d in (inp, out):
            if round(d.default_samplerate) != samplerate:
                raise DeviceError(
                    f"Device {d.index} ({d.name}) runs at {d.default_samplerate:.0f} Hz in "
                    f"Windows; WASAPI needs {samplerate} Hz. Change it in mmsys.cpl → "
                    "Properties → Advanced, or pick another device."
                )
    return inp, out
