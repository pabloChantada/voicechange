# voicechange

Cambiador de voz en tiempo real para Windows (efectos DSP + modelos RVC). La especificación completa, los hitos y los criterios de verificación están en `SPEC.md`: léelo antes de planificar cualquier cambio.

## Entorno

- Windows nativo (no WSL: hace falta acceso directo al micro y baja latencia). Python 3.11 gestionado con `uv`.
- Formato de audio interno: **mono, float32, 48 000 Hz, shape `(n, 1)`**. Las conversiones solo en los bordes (`audio/engine.py`, `audio/io.py`).

## Comandos

```
uv sync                                   # instalar dependencias
uv run pytest -q                          # tests (sin dispositivos ni GPU)
uv run pytest -q -m "not audio_device and not gpu"   # lo mismo que CI
uv run ruff check . && uv run ruff format .
uv run voicechange devices                     # listar dispositivos
uv run voicechange process tests/fixtures/voice.wav out/<nombre>.wav --preset <preset>
uv run voicechange bench                       # rendimiento por preset
```

## Reglas de arquitectura (no negociables)

- **Callback de audio:** nada de I/O, prints, logging, locks bloqueantes ni reservas grandes de memoria dentro del callback ni en `Effect.process`. Preasigna en `__init__`.
- Todo efecto implementa `Effect` (`effects/base.py`): `process(block) -> block` con la misma shape y dtype, y `reset()`. No asumas tamaño de bloque fijo.
- Un efecto con estado debe dar el mismo resultado en streaming y offline (test obligatorio).
- Los efectos nuevos se registran en el registro de `effects/base.py` y se pueden usar desde YAML.
- No añadas dependencias sin proponerlo antes y explicar por qué.

## Archivos de aprendizaje  (importante)

Los archivos que empiezan con `# HAND-WRITTEN: Chantada` los escribe Chantada para aprender. En esos archivos:

- **No escribas la implementación**, aunque te lo pida otra tarea o esté vacío.
- Sí puedes: explicar conceptos, dar pistas, señalar bugs con su línea, escribir los tests que deben pasar y revisar su código.
- Si una tarea necesita uno de estos archivos y no está hecho, para y díselo.

Actualmente: `audio/engine.py` (callback), `effects/delay.py`, `effects/ring_mod.py`.

## Verificación

Tú no puedes oír el audio, así que:

1. Todo cambio en efectos o pipeline lleva tests objetivos (ver SPEC §6): formato, sin NaN, pico ≤ 1.0, duración, pitch con pyin, streaming = offline, rendimiento.
2. Usa las señales sintéticas de `tests/conftest.py` (f0 conocida) antes que audio real.
3. Al terminar algo audible, **genera los archivos de escucha** en `out/` (original y procesado) y **pide a Chantada que los escuche**. No des un efecto por terminado sin su confirmación.
4. Marca con `@pytest.mark.audio_device` o `@pytest.mark.gpu` los tests que necesiten hardware.

## Flujo

- Trabaja hito a hito según `SPEC.md`. No adelantes trabajo de hitos futuros.
- Para cualquier cambio que toque varios archivos, primero propón un plan.
- Si tomas una decisión de diseño no obvia, propón un ADR en `docs/decisions/NNNN-titulo.md` (contexto, opciones, decisión, consecuencias).
- Cuando cierres una tarea de un hito, marca su checkbox en `SPEC.md`.
- Commits pequeños en inglés (Conventional Commits) solo cuando Chantada lo pida (`/commit`).

## Límites

- `models/` y `out/` no se suben al repo. Nunca hagas commit de modelos ni de audio extraído de juegos.
- No descargues modelos ni datasets sin preguntar.