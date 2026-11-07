"""Effects. Importing this package registers every available effect."""

from importlib import import_module

from voicechange.effects.base import (
    REGISTRY,
    Chain,
    Effect,
    EffectError,
    available_effects,
    create_effect,
    register,
)

_MODULES = ["gain", "filters"]
# Hand-written by Chantada (see CLAUDE.md): optional until they exist.
HAND_WRITTEN = ["delay", "ring_mod"]

for _module in _MODULES:
    import_module(f"{__name__}.{_module}")

for _module in HAND_WRITTEN:
    try:
        import_module(f"{__name__}.{_module}")
    except ModuleNotFoundError as exc:
        if exc.name != f"{__name__}.{_module}":
            raise

__all__ = [
    "HAND_WRITTEN",
    "REGISTRY",
    "Chain",
    "Effect",
    "EffectError",
    "available_effects",
    "create_effect",
    "register",
]
