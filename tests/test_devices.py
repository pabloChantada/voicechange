import pytest

from voicechange.audio.devices import DeviceError, parse_devices, validate_pair

HOSTAPIS = [{"name": "MME"}, {"name": "Windows WASAPI"}]
RAW_DEVICES = [
    {"name": "Mic (MME)", "hostapi": 0, "max_input_channels": 2, "max_output_channels": 0,
     "default_samplerate": 44100.0},
    {"name": "Mic", "hostapi": 1, "max_input_channels": 1, "max_output_channels": 0,
     "default_samplerate": 48000.0},
    {"name": "Speakers", "hostapi": 1, "max_input_channels": 0, "max_output_channels": 2,
     "default_samplerate": 48000.0},
    {"name": "CABLE Input", "hostapi": 1, "max_input_channels": 0, "max_output_channels": 2,
     "default_samplerate": 48000.0},
    {"name": "Steam Mic", "hostapi": 1, "max_input_channels": 1, "max_output_channels": 0,
     "default_samplerate": 44100.0},
    {"name": "Old Speakers", "hostapi": 1, "max_input_channels": 0, "max_output_channels": 2,
     "default_samplerate": 44100.0},
    {"name": "Speakers (MME)", "hostapi": 0, "max_input_channels": 0, "max_output_channels": 2,
     "default_samplerate": 44100.0},
]  # fmt: skip


@pytest.fixture
def devices():
    return parse_devices(RAW_DEVICES, HOSTAPIS)


def test_parse_devices_maps_index_and_hostapi(devices):
    assert [d.index for d in devices] == list(range(len(RAW_DEVICES)))
    assert devices[0].hostapi == "MME"
    assert devices[1].hostapi == "Windows WASAPI"
    assert devices[1].is_input and not devices[1].is_output
    assert devices[2].is_output and not devices[2].is_input
    assert devices[0].default_samplerate == 44100.0


def test_validate_pair_ok(devices):
    inp, out = validate_pair(devices, 1, 3)
    assert inp.name == "Mic"
    assert out.name == "CABLE Input"


@pytest.mark.parametrize(
    ("inp", "out", "match"),
    [
        (99, 2, "does not exist"),
        (1, 99, "does not exist"),
        (2, 3, "no input channels"),
        (1, 1, "no output channels"),
        (0, 2, "same host API"),
        (4, 2, "Steam Mic.*44100 Hz"),
        (1, 5, "Old Speakers.*44100 Hz"),
    ],
)
def test_validate_pair_errors(devices, inp, out, match):
    with pytest.raises(DeviceError, match=match):
        validate_pair(devices, inp, out)


def test_samplerate_only_checked_for_wasapi(devices):
    # MME resamples on its own, so 44.1 kHz devices are fine there
    inp, out = validate_pair(devices, 0, 6)
    assert (inp.hostapi, out.hostapi) == ("MME", "MME")
