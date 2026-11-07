"""Effects. Importing this package registers every available effect."""

from voicechange.effects import delay, filters, gain, pitch, reverb, ring_mod  # noqa: F401
from voicechange.effects.base import (
    REGISTRY,
    Chain,
    Effect,
    EffectError,
    available_effects,
    create_effect,
    register,
)

__all__ = [
    "REGISTRY",
    "Chain",
    "Effect",
    "EffectError",
    "available_effects",
    "create_effect",
    "register",
]
