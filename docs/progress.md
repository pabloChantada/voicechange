# Progreso y memoria de trabajo

> Para Chantada y para los agentes. Se lee al empezar una sesión y se actualiza al cerrar cada hito.
> La especificación está en `SPEC.md` y las decisiones de diseño en `docs/decisions/`; aquí va qué se ha hecho, qué falta y qué se ha aprendido.

## Estado (2026-12-22)

Trabajo actual: cerrar M3 (RVC en tiempo real). El código está, falta validarlo.

| Hito | Qué es | Estado |
|---|---|---|
| V1 | Auditar M3 y buscar errores | En curso |
| V2 | Corregir los errores confirmados, con tests | Aprobado (2026-12-22); empieza al terminar V1 |
| V3 | Bajar la latencia de ~374 ms a < 300 ms | Plan hecho; falta medir en Windows |
| V4 | Prueba en la RTX 3060, escucha y cierre de M3 | Pendiente |

## Cambios implementados

Una fila por cambio, al cerrar cada hito. En «Tests» va el resultado real, también si falla o no se pudo ejecutar.

| Fecha | Hito | Cambio | Antes | Ahora | Tests | Qué tiene que probar Chantada | Commit |
|---|---|---|---|---|---|---|---|
| — | — | Ninguno todavía | — | — | — | — | — |

## Plan de latencia (V3)

Punto de partida: 124 ms de dispositivos (medidos) + 250 ms de RVC (por diseño) = ~374 ms (ADR 0005).

| Cambio | Ahorro | Fiabilidad |
|---|---|---|
| «Max Latency» de VB-Cable: 7168 → 4096 | ~32 ms | Hipótesis, sin medir |
| `--block-ms` 100 → 60 | 40 ms | Calculado; calidad sin comprobar |
| `--crossfade-ms` 30 → 20 | 10 ms | Calculado; calidad sin comprobar |

Total estimado: ~292 ms. La GPU pasaría del ~36 % al ~60 % de carga.

Pruebas en Windows (`IN` = CABLE Output, `OUT` = CABLE Input):

1. `uv run voicechange devices`
2. `uv run voicechange latency -i IN -o OUT --blocksize 512 --repeats 20` (se esperan ~124 ms)
3. Apuntar el «Max Latency» actual de VB-Cable, poner 4096, reiniciar y repetir 1 y 2. Si no baja, la hipótesis es falsa: volver al valor anterior.
4. `uv run voicechange bench -m models/MODEL.pth --seconds 60 --block-ms 60 --margin-ms 60 --crossfade-ms 20` (tiene que decir OK)
5. `uv run voicechange process tests/fixtures/voice.wav out/base.wav -m models/MODEL.pth --stream`
6. `uv run voicechange process tests/fixtures/voice.wav out/b60.wav -m models/MODEL.pth --stream --block-ms 60 --crossfade-ms 20`, y escuchar las dos salidas
7. `uv run voicechange run -i MIC -o OUT -m models/MODEL.pth --block-ms 60 --margin-ms 60 --crossfade-ms 20`: 5 minutos con Discord y el juego abiertos

## Memoria

- Los 124 ms no incluyen el retardo propio del micro ni el de Discord.
- Los tiempos de GPU del ADR 0005 con CUDA graphs se midieron en WSL: hay que repetirlos en Windows.
- No bajar el lookahead de 50 ms: con 20–30 ms se pierde toda la mejora de calidad (ADR 0005).
- En la nube no hay GPU ni micro, y la red bloqueó `download-r2.pytorch.org` (2026-12-22).
