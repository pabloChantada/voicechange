"""Effect interface, Chain and the effect registry.

Internal audio format: mono float32 at 48 kHz, shape (n, 1). See SPEC.md §2.
"""

from __future__ import annotations

import inspect
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from typing import Any, ClassVar, TypeVar

import numpy as np
import pydantic

SAMPLERATE = 48_000


class EffectError(ValueError):
    """Unknown effect or invalid effect parameters."""


class Effect(ABC):
    """Transforms one block of audio.

    Contract (checked in tests/test_effects_contract.py):
    - `block` is float32 with shape (n, 1), any n >= 1. Never assume a fixed size.
    - `process` returns float32 with the same shape and does not modify `block`.
    - Processing in blocks of any size gives the same result as one big block.
    - Effects with look-ahead declare it in `latency_samples`.
    - No I/O, logging, locks or large allocations in `process`: it runs in the audio callback.
    """

    name: ClassVar[str] = ""
    latency_samples: int = 0
    # For effects that can fail while running: failures since the last reset, and the last one.
    failed: int = 0
    error: str | None = None

    @abstractmethod
    def process(self, block: np.ndarray) -> np.ndarray: ...

    def reset(self) -> None:
        """Clear internal state (delay lines, filter memory...). Stateless effects do nothing."""
        return None

    def start(self) -> None:  # noqa: B027
        """Start background work, if the effect has any. Called before the stream uses it."""

    def close(self) -> None:  # noqa: B027
        """Stop background work. Called after the stream stops using it."""


class Chain(Effect):
    """Ordered list of effects, applied one after the other."""

    name = "chain"

    def __init__(self, effects: Sequence[Effect] = ()) -> None:
        self.effects = list(effects)

    @property
    def latency_samples(self) -> int:  # type: ignore[override]
        return sum(e.latency_samples for e in self.effects)

    def process(self, block: np.ndarray) -> np.ndarray:
        for effect in self.effects:
            block = effect.process(block)
        return block

    def reset(self) -> None:
        for effect in self.effects:
            effect.reset()


REGISTRY: dict[str, type[Effect]] = {}

E = TypeVar("E", bound=type[Effect])


def register(name: str) -> Callable[[E], E]:
    """Class decorator: make an effect available to presets under `name`."""

    def decorator(cls: E) -> E:
        if name in REGISTRY:
            raise EffectError(f"effect {name!r} is already registered")
        cls.name = name
        REGISTRY[name] = cls
        return cls

    return decorator


def available_effects() -> list[str]:
    return sorted(REGISTRY)


def _params_model(cls: type[Effect]) -> type[pydantic.BaseModel]:
    """Build a pydantic model from the typed signature of `cls.__init__`."""
    signature = inspect.signature(cls.__init__, eval_str=True)
    fields: dict[str, Any] = {}
    for param in list(signature.parameters.values())[1:]:  # skip self
        if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD):
            continue
        annotation = Any if param.annotation is param.empty else param.annotation
        default = ... if param.default is param.empty else param.default
        fields[param.name] = (annotation, default)
    return pydantic.create_model(
        f"{cls.__name__}Params",
        __config__=pydantic.ConfigDict(extra="forbid"),
        **fields,
    )


def format_validation_error(exc: pydantic.ValidationError) -> str:
    parts = []
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"])
        parts.append(f"{loc}: {err['msg']}" if loc else err["msg"])
    return "; ".join(parts)


def create_effect(name: str, params: Mapping[str, Any] | None = None) -> Effect:
    """Instantiate a registered effect, validating `params` against its __init__ signature."""
    cls = REGISTRY.get(name)
    if cls is None:
        raise EffectError(
            f"unknown effect {name!r}. Available: {', '.join(available_effects()) or 'none'}"
        )
    try:
        validated = _params_model(cls).model_validate(dict(params or {}))
        return cls(**validated.model_dump())
    except pydantic.ValidationError as exc:
        raise EffectError(format_validation_error(exc)) from None
    except ValueError as exc:
        raise EffectError(str(exc)) from None
