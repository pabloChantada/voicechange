# Progreso y memoria de trabajo

> Para Chantada y para los agentes. Se lee al empezar una sesión y se actualiza al cerrar cada hito.
> La especificación está en `SPEC.md` y las decisiones de diseño en `docs/decisions/`; aquí va qué se ha hecho, qué falta y qué se ha aprendido.

## Estado (2026-12-22)

**M6, paso 1 (entrenar desde la consola): funciona en la RTX 3060.** Primera voz entrenada entera con voicechange (Kayle, 110 clips, 8,3 min, 200 épocas, 2026-12-23). Chantada: «se escucha bien», con un poco de sonido robótico o cortado, casi imperceptible. El personaje se reconoce, tardó 1 h 30 (0,47 s por paso) y Ctrl+C guarda bien; no va a reentrenar. **Abierto:** en tiempo real su voz suena robótica en algunas frases, también sin cortes; ni las muestras ni su grabación convertida con `process --pitch 12` suenan así. Con `process --stream`, bloque 200 y lookahead 100 suena mejor que los valores por defecto; solo lookahead 100, igual. Pero en directo el bloque de 200 tarda 77 ms de media y 109 el peor: con 80 de margen, 29 cortes (necesita ~130). También hay palabras mal: «a ver» sale «a verz»; sin saber si es el índice, la protección o el modelo. Al oírse con retraso habla raro: juzgar con una grabación, no en directo.

| Hito | Qué es | Hecho | Revisado por otro agente | Falta |
|---|---|---|---|---|
| V1 | Auditar M3 | 6 errores confirmados | — | Nada |
| V2 | Corregir esos errores | 6 de 6 | Sí | Prueba en Windows |
| V3 | Latencia de ~394 a < 300 ms | Solo el plan | — | Medir en Windows |
| V4 | Cierre de M3 en la RTX 3060 | — | — | Todo: prueba y escucha |
| M4 | Ventana `voicechange ui` | Código, sin dependencias nuevas | Sí: lista para la prueba | Confirmar el ADR 0006 y probar en Windows |
| M5 | Modelos de personaje | `voicechange dataset`, README y ADR 0007 | Sí, hasta `3366a00` («se puede fusionar»); los tres arreglos de después, no | Confirmar el ADR 0007, audio real y entrenar un modelo |
| M6 | Entrenar modelos dentro de la app, sin Applio | Paso 1: `voicechange train`, `rvc download --training`, ADR 0008 | Sí, hasta `cdcd9af`; los arreglos de después (`fad158d` a `acbdbfd`), solo por el senior | Entrenar en la RTX 3060 y escuchar; después, pasos 2 y 3 (`docs/m6-training-brief.md`) |

Las casillas de M3, M4 y M5 en `SPEC.md` siguen abiertas hasta que Chantada lo pruebe.

### Por dónde seguir (2026-12-23)

- **Gangplank, por entrenar o entrenando:** `uv run voicechange train out\gangplank\clips --name gangplank --epochs 200`. Clips de tres vídeos, revisados a mano por Chantada. No tocar `clips/` hasta que acabe: `--resume` se negaría.
- **Al acabar:** elegir el tono con `in\yo.wav` (−5, −3, 0, 3) y probar en directo con `--block-ms 200 --margin-ms 130` (con Kayle: 0 cortes, 74 ms de media, 82 el peor).
- **Abierto, «a ver» sale «a verz» con Kayle:** con índice 0,3 y 0,75 suena mejor que con 0; `--protect 0.1` estropea las erres. Sin probar: a trozos (`--stream`) con y sin puerta (`--gate-db=-200`) y con `--protect 0.5`.
- **Abierto, `dataset` descarta de más las voces roncas:** con `--max-steady 0.4`, casi todo lo rechazado de Gangplank era su voz (158 trozos y 568 s como «no voice»), una parte con música. Revisar `--min-voiced`.
- **Dispositivos de Chantada:** 38 = micro, 30 = salida.

### Qué tiene que hacer Chantada en Windows

1. Probar la ventana: lista «Qué probar de M4 en Windows».
2. Medir la latencia y escuchar: pasos del «Plan de latencia (V3)».
3. Leer la política de Riot, pasar `voicechange dataset` por la carpeta de un personaje y escuchar `clips/` y `rejected/`.
4. Entrenar con `voicechange train`, primero con su propia voz: lista «Qué probar de M6 en Windows». Después, un personaje, y decidir si se reconoce.

### Decisiones abiertas

| Decisión | Ahora mismo | Dónde |
|---|---|---|
| Con el efecto apagado o la tecla suelta, ¿sale tu voz real o silencio? | Tu voz real | ADR 0006, pregunta 2 |
| Ventana: ¿basta la sencilla (Tkinter)? ¿Modo de la tecla y gasto de GPU en espera? | Sencilla; pulsar para cambiar; el modelo sigue en marcha | ADR 0006, preguntas 1, 3 y 4 |
| De dónde sale el audio y cuál es el primer personaje | Propuesta: archivos de tu propio juego; personaje sin elegir | ADR 0007, preguntas 1 y 2 |
| Fusionar la rama en `main` | Sin fusionar | Lo decide Chantada |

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
| 2026-12-22 | M4 | `Session`: `run` y la ventana comparten la carga y el cambio de voz | Todo dentro de `cli.py` | `session.py`; `run` se comporta igual | 11 nuevos, pasan; los de `run` pasan sin cambios | `run` como siempre | 97da929 |
| 2026-12-22 | M4 | Tecla global y ajustes guardados | No existían | Solo lee la tecla (sin hooks); ajustes en JSON, a prueba de archivos dañados | 24 nuevos, pasan (teclado simulado) | La tecla con el juego delante; ver si el anti-cheat protesta. Se puede dejar en «(none)» | 73e5ae3 |
| 2026-12-22 | M4 | Motor: apagar el efecto sin parar la voz, y nivel de entrada | `0` quitaba la voz | La voz sigue lista: al encender no hay silencio | 4 nuevos, pasan | Encender y apagar hablando | 87244f2, 6a7efb1 |
| 2026-12-22 | M4 | Ventana `voicechange ui` | Solo consola | Voz, tono, medidor, encendido, tecla y dispositivos recordados | 46 nuevos sin pantalla, pasan; 8 con la ventana real en una pantalla virtual de Linux, pasan (aparte: sin pantalla se saltan) | La lista de abajo | ddf4898 |
| 2026-12-22 | M4 (revisión) | La cola de «pulsar para hablar» cuenta el retardo del micro y dos bloques | Con 30 ms de retardo de entrada, el final salía con tu voz real | Cola = entrada + voz + 2 bloques | 1 nuevo y 1 ampliado, pasan | Soltar la tecla justo al acabar una palabra | 013ad1c |
| 2026-12-22 | M4 (revisión) | La cola de «pulsar para hablar» añade 70 ms de margen | Se fiaba del retardo que dice Windows: con 30 ms dichos y 80 reales, los últimos 20 ms salían con tu voz real | Cubre la diferencia medida en el ADR 0005 (124 ms reales, 55 dichos) | 1 nuevo y 1 cambiado, pasan | Soltar la tecla justo al acabar una palabra, con `radio` | d60e880 |
| 2026-12-22 | M4 (revisión) | Un dispositivo que falla al abrir se cierra | Tres intentos dejaban tres abiertos | Ninguno abierto | 1, pasa | Nada especial | e81776f |
| 2026-12-22 | M4 (revisión) | Encender y apagar el efecto sin chasquido | Saltos de hasta 0,85 | Fundido de 8 ms; al encender, tu voz real se oye, bajando, solo esos 8 ms | 9, pasan | Encender y apagar hablando | e81776f |
| 2026-12-22 | M4 (revisión) | La ventana no espera a la voz anterior al cambiar o parar | Se paraba (1,5 s simulados) y el cartel podía mentir | El cartel se lee del motor | 8, pasan | Cambiar de modelo hablando y pulsar la tecla a la vez | 013ad1c |
| 2026-12-22 | M4 (revisión) | Tono, dispositivos repetidos y aviso de fallo | Tono guardado en otro modelo; se elegía un dispositivo al azar; el aviso no se iba | Cada tono en su modelo; se pide elegir; el aviso se va y quedan contados los fallos | 3 nuevos y 1 ampliado, pasan | Elegir de nuevo si hay dos dispositivos con el mismo nombre | 013ad1c |
| 2026-12-22 | M4 (revisión) | Grabar los CUDA graphs de un modelo pausa la voz que suena | PyTorch lo da como error si otro hilo usa la GPU | Silencio mientras graba, nunca la voz real | 2 en CPU, pasan | **Sin probar en GPU**: elegir un segundo modelo hablando | 2f5f2bf |
| 2026-12-22 | M5 | `voicechange dataset` | Preparar los clips a mano | Quita silencios, hace clips de 3–10 s y aparta lo que parece música, ruido o sin voz, con el motivo. No toca los originales | 45 nuevos, pasan; detección medida abajo | Pasarlo a una carpeta de un personaje y escuchar `clips/` y `rejected/` | 94a2cf9 |
| 2026-12-22 | M5 (revisión) | `dataset --overwrite` solo borra lo que hizo él | Podía borrar archivos tuyos con nombre parecido, y hasta los originales si `clips/` era un enlace; con `report.csv` abierto en Excel se perdían los clips | Solo lo que lista su informe; ante la duda se para sin tocar nada. Escribe lo nuevo antes de quitar lo viejo | 29 nuevos y 1 cambiado, pasan (Windows simulado) | Repetir con `--overwrite` y `report.csv` abierto en Excel: avisa y no se pierde nada | 546c602 |
| 2026-12-22 | M5 (revisión) | `dataset` con archivos largos y nombres raros | 1239 MB con 11 min en estéreo; un nombre japonés paraba el programa al redirigir la salida | 171 MB y el mismo resultado, byte a byte; el nombre sale con `?` | 18 nuevos, pasan | Nada especial | 9091c30 |
| 2026-12-22 | M5 (revisión) | `dataset --overwrite` no pierde clips editados | Borraba un clip recortado a mano; un segundo Ctrl+C podía borrar clips; reemplazaba un `report.csv` tuyo creado durante la primera pasada | El informe guarda tamaño y SHA-256: si no coinciden, se para y dice qué archivo es. La carpeta temporal se queda hasta terminar de deshacer | 12 nuevos y 3 cambiados, pasan | Recortar un clip y repetir con `--overwrite`: se para | «fix: keep edited clips…» |
| 2026-12-22 | M6 | `voicechange train` | Había que entrenar en Applio | Entrena, para con Ctrl+C, sigue con `--resume` y deja `models/NOMBRE.pth` e `.index` | 123 nuevos en todo M6, pasan. Paridad con el código de Applio en CPU y fp32: diferencia 0 en lotes, pérdidas, pesos y `.pth` | La lista de abajo | a96aa04 |
| 2026-12-22 | M6 | `rvc download --training` | Solo pesos para convertir | Baja también los dos pesos base. Sin SHA-256 fijado: no hay fuente fiable; compara con el que manda Hugging Face y lo muestra | Pasan (servidor simulado) | Descargar y apuntar los dos SHA-256 | 0ced6b7 |
| 2026-12-22 | M6 (revisión) | Un modelo nunca usa el `.index` de otro | Al entrenar una voz, otra de `models/` sin índice cogía el suyo | Usa el de su nombre, o el único que no es de otro modelo | Pasan | Nada especial | fad158d |
| 2026-12-22 | M6 (revisión) | Parar, reanudar y archivos bloqueados | Un archivo bloqueado o un fallo en la muestra podían tirar el entrenamiento; el segundo Ctrl+C decía «disco lleno» | Se guarda igual y el mensaje es el correcto. 36 cortes simulados: todos se recuperan | Pasan; 14 errores introducidos a propósito, los 14 detectados | Ctrl+C una y dos veces | acbdbfd |
| 2026-12-23 | M6 | Entrenar sin `cudnn.benchmark` y con los segundos por paso a la vista | Pausas de ~3 s con cada longitud nueva | Sin ese ajuste; medido en la RTX 3060 con audio sintético: 0,46 s por paso y 3,4 GB | 2 nuevos; 773 pasan, 7 saltados | Mirar los «s/step»: la primera prueba real (Kayle, 2 épocas) iba a ~12 s por paso y **aún no se sabe por qué** | «perf: train without cudnn.benchmark…» |
| 2026-12-23 | M3 | El resumen de `run` dice el tiempo real por trozo | La media incluía los silencios: 19 ms cuando eran 51 | Media solo de lo convertido, y cuántos trozos pasan del margen | 2 nuevos, pasan | Primera sesión en vivo: 182 cortes y 228 ms el peor trozo, con 60 ms de margen. Probar `--margin-ms 200` y bajar | «fix: leave silent chunks out…» |
| 2026-12-23 | M3 | La GPU sigue trabajando en los silencios | Se dormía: el primer trozo tras callar tardaba ~240 ms y había ráfagas de cortes | Convierte y tira el resultado. Con la GPU siempre ocupada, medido por Chantada: 57 ms el peor y 0 cortes. Margen por defecto, 80 ms | 7 nuevos, pasan (GPU simulada). **Confirmado en la RTX 3060:** 328 trozos en silencio, 53 ms el peor, 0 cortes | Hecho. Opcional: probar `--awake-ms 500`, que gasta menos | «fix: keep the GPU awake…» |

Resultados completos (nube, sin GPU ni micro, `-m "not audio_device and not gpu"`): antes de V2, 364 pasan, 7 saltados y 7 excluidos; después de V2, 412 pasan, 7 saltados y 7 excluidos. Con la revisión de V2 y M4, 521 pasan, 8 saltados (el nuevo es la ventana, que se prueba aparte) y 7 excluidos. Con la revisión de M4, 543 pasan, 8 saltados y 7 excluidos; los 10 de la ventana pasan aparte, en una pantalla virtual. Con el margen y M5, 589 pasan, 8 saltados y 7 excluidos. Con la revisión de M5, 636 pasan, 8 saltados y 7 excluidos. Al cerrar la etapa, 648 pasan, 8 saltados y 7 excluidos. Con M6 paso 1, 771 pasan, 7 saltados y 7 excluidos. Ruff sin avisos.

Pendiente de la prueba de Chantada: nada de esto se ha probado con un modelo RVC real, GPU, micro, VB-Cable ni en Windows. Los números salen de un conversor «identidad» y de señales sintéticas. No hay archivos de escucha porque en la nube no están los pesos de RVC: se generan con los pasos 5 y 6 del plan de latencia.

### Qué probar de M4 en Windows

1. `uv run voicechange ui`: se abre y se ve bien (texto, tamaño, colores).
2. Elegir micro, `CABLE Input` y un preset, y pulsar «Start audio»: se oye en Discord y se mueve el medidor.
3. Apagar y encender el efecto: el rojo coincide con que se oye tu voz real.
4. Elegir un modelo con el audio en marcha: la ventana no se bloquea y la voz anterior sigue hasta que carga.
5. Cerrar y volver a abrir: recuerda todo. Cerrar también mientras carga un modelo.
6. Tecla global en los dos modos, primero fuera del juego y luego dentro.
7. Desconectar un dispositivo con el audio en marcha: tiene que pararse y avisar.
8. Con un modelo RVC sonando, elegir otro mientras hablas: puede haber un corte de silencio al final de la carga, sin errores y sin que salga tu voz real. Con `run`, `CUDA graphs` tiene que decir «on».

### Qué probar de M6 en Windows

1. `uv run voicechange rvc download --training`: baja dos archivos. Apuntar los dos SHA-256 que muestra.
2. Preparar 10 minutos o más de su propia voz: `uv run voicechange dataset in/me out/me`, y escuchar `out/me/clips`.
3. Prueba corta: `uv run voicechange train out/me/clips --name me --epochs 2 --save-every 1`. Apuntar el tiempo por época y la memoria de la GPU (Administrador de tareas).
4. Ctrl+C a mitad de época: tiene que decir que guarda. Seguir con `uv run voicechange train out/me/clips --name me --resume --epochs 200`.
5. Escuchar `out/training/me/` (cada 10 épocas) y comparar con `original.wav`.
6. `uv run voicechange process tests/fixtures/voice.wav out/me-test.wav -m models/me.pth`, y comparar con el modelo hecho en Applio (`my_voices_test`).
7. Si va muy lento o la memoria pasa de 12 GB: `--batch-size 2` o `--low-memory`. Windows puede usar RAM en vez de dar error.

### Detección de `voicechange dataset` (M5)

Medida con `scripts/measure_dataset.py`: sonidos sintéticos sobre `voice.wav` (tablas completas en el ADR 0007).

- Música y ruido con la voz hasta 10 dB por encima: 97–100 % detectado. A 15 dB, 60–100 %. A 20 dB o más, el ruido casi no se detecta y la música depende del tipo.
- Efectos cortos sueltos: detectados todos menos el láser (0 %). **Encima de la voz: 0 %**; hay que escuchar los clips.
- Voz limpia apartada por error: 5 % (28 % con la voz 5 semitonos más grave).

Antes de entrenar, Chantada tiene que leer la política de Riot: desde la nube no se pudo abrir.

## Plan de latencia (V3)

Punto de partida: 124 ms de dispositivos (medidos) + 250 ms de RVC (por diseño) = ~374 ms (ADR 0005). Desde el 2026-12-23 el margen es 80 y no 60: ~394 ms.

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
- En `run`, al volver a activar RVC hay ~250 ms de silencio. En la ventana no: el modelo sigue en marcha con el efecto apagado, y gasta GPU mientras hablas (ADR 0006).
- El Python 3.11 que instala `uv` trae Tkinter; el del sistema en la nube no. La ventana se prueba con ese Python y `xvfb-run`.
- `scripts/compare_applio_training.py --applio RUTA` compara nuestro entrenamiento con el código real de Applio (~1,5 min): pasarlo si se toca `rvc/training/`.
- `torch.jit.script` redondea distinto en sus primeras ejecuciones (~1e-6): los tests de reanudar lo calientan antes.
- Los pesos base de M6 no están probados: en la nube no se pueden descargar.
- En la nube no hay GPU ni micro, y la red bloqueó `download-r2.pytorch.org` (2026-12-22).
