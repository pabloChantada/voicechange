# 0002 — Effect interface, registry and preset validation

- Status: accepted
- Date: 2026-11-02
- Milestone: M1

## Context

M1 needs voices built from chains of effects declared in YAML presets (`SPEC.md` §2). The same chain must run in the real-time callback and offline, block by block, and give the same result. Some effects (`delay`, `ring_mod`) are hand-written by Chantada to learn, so the infrastructure must work while they do not exist yet, and writing one should need as little boilerplate as possible.

## Options

### Effect type

| Option | Pros | Cons |
|---|---|---|
| `typing.Protocol` (as sketched in SPEC) | No inheritance needed | Nowhere to put shared defaults (`reset`, `latency_samples`) or the registry name |
| **ABC base class** | Default `reset()` and `latency_samples = 0`; forgetting `process` fails at construction | Effects must inherit |

### Parameter validation

| Option | Pros | Cons |
|---|---|---|
| One pydantic model per effect | Explicit, ranges declarative | Extra class for every effect, duplicated with `__init__` |
| **pydantic model generated from the typed `__init__` signature** | Effect only needs a typed `__init__`; types, required/extra params checked with clear messages | Ranges are checked in `__init__` (`ValueError`), not declaratively |
| No validation | Simplest | Typos in YAML (`feedbak: 0.5`) silently ignored |

### Saturation

| Option | Pros | Cons |
|---|---|---|
| **Hard clip to [-1, 1] at the end of `Voice`** | Always safe for the output device and Discord | Hides saturation if relied on |
| Explicit `limiter` effect | Control per preset | A preset can forget it |
| Only calibrate gains | Nothing hidden | No protection |

## Decision

- `Effect` is an ABC with `process(block) -> block`, `reset()` and `latency_samples`. Extra contract, tested for every registered effect in `tests/test_effects_contract.py`: `process` does not modify its input, any block size works, streaming equals offline, `reset()` makes results reproducible, a 512-sample block takes < 2.7 ms.
- Effects register with `@register("name")`. `create_effect(name, params)` validates params against a pydantic model built from the `__init__` signature (`extra="forbid"`). `ValueError` raised in `__init__` becomes an `EffectError`.
- `effects/__init__.py` imports all effect modules; the hand-written ones are skipped if the file does not exist yet. Their tests skip too.
- `Voice` (a named preset) clips to [-1, 1]. The shipped-preset tests check the **chain before the clip** does not exceed 1.0 at −6 dBFS, so the clip stays a safety net and not part of the sound.
- Format conversion (downmix, resampling with `scipy.signal.resample_poly`) only happens in `audio/io.py::read_wav`. Output files are 48 kHz mono PCM 16.
- `process_audio` compensates `latency_samples` (pads the tail, drops the head) so offline output is aligned with the input. Needed for `pitch` later.

## Consequences

- Writing an effect = subclass `Effect`, typed `__init__` with range checks, `process`, `reset` if stateful, `@register`, add example params to the contract test.
- Error messages point to the file, the chain position and the parameter: `presets/radio.yaml: chain[1] (lowpass): cutoff_hz must be between 0 and 24000, got 99999.0`.
- `scipy.signal.sosfilt` allocates a small output array per block. Fine at 512 samples; revisit if `bench` (later in M1) shows callback pressure.
