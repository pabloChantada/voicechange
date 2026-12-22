# Progreso y memoria de trabajo

> Para Chantada y para los agentes. Se lee al empezar una sesión y se actualiza al cerrar cada hito.
> La especificación está en `SPEC.md` y las decisiones de diseño en `docs/decisions/`; aquí va qué se ha hecho, qué falta y qué se ha aprendido.

## Estado (2026-12-22)

Trabajo actual: cerrar M3 (RVC en tiempo real). El código está y los errores de la auditoría están corregidos; falta validarlo en el PC de Chantada. Para M4 hay una propuesta en `docs/decisions/0006-ui.md`, sin implementar.

| Hito | Qué es | Estado |
|---|---|---|
| V1 | Auditar M3 y buscar errores | Hecho (2026-12-22): 6 errores confirmados |
| V2 | Corregir los errores confirmados, con tests | Código hecho (2026-12-22): 6 de 6 corregidos; pendiente de la prueba de Chantada |
| V3 | Bajar la latencia de ~374 ms a < 300 ms | Plan hecho; falta medir en Windows |
| V4 | Prueba en la RTX 3060, escucha y cierre de M3 | Pendiente |
| M4 | Interfaz | Propuesta escrita (ADR 0006); falta que Chantada la apruebe |

## Cambios implementados

Una fila por cambio, al cerrar cada hito. En «Tests» va el resultado real, también si falla o no se pudo ejecutar.

| Fecha | Hito | Cambio | Antes | Ahora | Tests | Qué tiene que probar Chantada | Commit |
|---|---|---|---|---|---|---|---|
| 2026-12-22 | V2 | RVC se recupera tras un atasco largo de la GPU | Tras 0,7 s de atasco, cortes para siempre (RMS 0,19 en vez de 0,354; 429 cortes) | Vuelve a 0,354 y no hay más cortes (60, todos durante el atasco) | 6 nuevos, pasan | Con `run -m`, abrir algo que cargue la GPU: la voz vuelve sola y sin cortes | 7de7fe7 |
| 2026-12-22 | V2 | Un error de la GPU ya no mata la voz | El hilo moría: silencio total y culpaba a una GPU lenta | Solo se calla el trozo que falla, sigue intentándolo y `run` muestra el error. No pasa a tu voz real | 9 nuevos, pasan (error simulado) | Si sale «is failing», apuntar el mensaje | d37b84e, 148ac82 |
| 2026-12-22 | V2 | La puerta de silencio no corta finales | Se perdían hasta ~70 ms del final de una voz baja (tono sintético) | Primera versión: aún se perdían finales cortos y muy bajos (ver la fila de la revisión) | 21 nuevos, pasan; 1 adaptado al nuevo comportamiento | Escuchar finales de frase y si se cuela ruido tras hablar (se convierte ~100 ms más) | d7da84d |
| 2026-12-22 | V2 | `latency` avisa si el retardo puede pasar de 600 ms | 650 ms salía como 50, sin aviso | Avisa y da el valor posible (650) | 8 nuevos, pasan | Nada especial; con Bluetooth, mirar si sale «Warning» | a878af9 |
| 2026-12-22 | V2 | `bench -m` con muy pocos segundos | `IndexError` | Mensaje claro: «--seconds must be at least…» | 2 nuevos, pasan | Nada | fcd8ba0 |
| 2026-12-22 | V2 | El resumen de RVC cuenta toda la sesión | Al pulsar `0` y `m` se perdían los contadores | Suma todas las activaciones | 2 nuevos, pasan | Pulsar `0` y `m` varias veces y mirar el resumen al salir | dbd2cbc |
| 2026-12-22 | V2 (revisión) | La puerta mira los 10 ms más fuertes de lo que falta por sonar | Con un tono de −50 dBFS se perdían hasta 15 ms del final (63 y 159 ms con `--lookahead-ms` 200 y 500) | 0 ms perdidos en las 51 posiciones probadas de cada caso; las pausas de `voice.wav` siguen silenciadas | 16 nuevos, pasan | Lo mismo que arriba: finales de frase y ruido tras hablar | 458942e |
| 2026-12-22 | V2 (revisión) | Un fallo de la voz se vuelve a avisar | Solo se avisaba el primero: uno permanente posterior no se veía hasta salir | Avisa si vuelve tras 2 s sin fallos o si cambia el error, como mucho cada 10 s | 8 nuevos, pasan | Nada especial | ca4f5cc |
| 2026-12-22 | V2 (revisión) | El test de `bench --model` ya no depende de la carga del PC | Fallaba con la CPU ocupada | Reloj simulado; comprueba OK (21 ms) y SLOW (20 ms) | 1 cambiado, pasa | Nada | a21649c |

Resultados completos (nube, sin GPU ni micro, `-m "not audio_device and not gpu"`): antes de V2, 364 pasan, 7 saltados y 7 excluidos; después, 412 pasan, 7 saltados y 7 excluidos. Ruff sin avisos.

Pendiente de la prueba de Chantada: nada de esto se ha probado con un modelo RVC real, GPU, micro ni VB-Cable. Los números salen de un conversor «identidad» y de señales sintéticas. No hay archivos de escucha porque en la nube no están los pesos de RVC: se generan con los pasos 5 y 6 del plan de latencia.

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

- V2 la revisó otro agente en un clon aparte (2026-12-22): sin errores que bloqueen; sus tres avisos son las filas «V2 (revisión)».
- Los tests con torch van muy lentos si la CPU está ocupada: usar `OMP_NUM_THREADS=1`.
- Los 124 ms no incluyen el retardo propio del micro ni el de Discord.
- Los tiempos de GPU del ADR 0005 con CUDA graphs se midieron en WSL: hay que repetirlos en Windows.
- No bajar el lookahead de 50 ms: con 20–30 ms se pierde toda la mejora de calidad (ADR 0005).
- Un error de la GPU se avisa, pero nunca se pasa solo a la voz real: la oirían los demás sin que Chantada lo sepa (V2).
- Al volver a activar RVC hay ~250 ms de silencio; importa para el push-to-talk de M4 (ADR 0006).
- En la nube no hay GPU ni micro, y la red bloqueó `download-r2.pytorch.org` (2026-12-22).
