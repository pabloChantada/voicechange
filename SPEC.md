# voicechange — Especificación

> Documento vivo: se actualiza al cerrar cada hito o al tomar una decisión de diseño (ver `docs/decisions/`).

## 1. Qué es

Un cambiador de voz en tiempo real para Windows: coge el micrófono, transforma la voz y la envía a una salida, bien audio directo o Discord.

Dos tipos de voces:

- **Voces sencillas (DSP):** cadenas de efectos clásicos (pitch, formantes, robot, eco, filtros...) definidas como presets en YAML. Baja latencia, sin GPU. Esto lo vamos a usar como demo sencilla; el objetivo principal es la replicación de voces.
- **Voces de personaje (ML):** conversión de voz con modelos RVC. Objetivo inicial: personajes de League of Legends. Requiere GPU.

### Objetivos del proyecto (además del producto)

1. Entender de verdad el audio en tiempo real (buffers, latencia, callbacks) y la conversión de voz.
2. Probar un flujo de desarrollo moderno con agentes (Claude Code), conmigo (Chantada) en el loop en diseño, verificación y las partes de aprendizaje.

### Fuera de alcance (por ahora)

- macOS/Linux. Windows es la plataforma objetivo; el código evita dependencias exclusivas de Windows donde no cueste nada.
- Entrenar con varias GPU, con otras arquitecturas que RVC v2 a 48 kHz, o sin una GPU NVIDIA.
- Publicar modelos entrenados con audio de LoL (ver §8).

---

## 2. Arquitectura

```
 Micrófono ──► AudioEngine (sounddevice / WASAPI)
                   │  callback: bloque float32 (n, 1)
                   ▼
               Voice (preset)
                   │  Chain de Effects:  e1 → e2 → … → en
                   ▼
               Salida ──► Altavoces / VB-Cable ──► Discord, juego…

 Offline (tests, escucha, depuración):
   in.wav ──► mismo Voice, procesado por bloques ──► out.wav
```

### Conceptos

| Concepto | Responsabilidad |
|---|---|
| `Effect` | Transforma un bloque de audio. Puede tener estado (filtros, delays). |
| `Chain` | Lista ordenada de efectos; también es un `Effect`. |
| `Voice` | Un preset con nombre: una `Chain` construida desde YAML. |
| `AudioEngine` | Abre los dispositivos, ejecuta el callback, mide latencia. No sabe nada de efectos concretos. |
| `process_file` | Ejecuta un `Voice` sobre un `.wav` **por bloques**, igual que en tiempo real. Base de tests y escucha. |

### Interfaz central

```python
class Effect(Protocol):
    name: str

    def process(self, block: np.ndarray) -> np.ndarray:
        """block: float32, shape (n_samples, 1), valores en [-1, 1].
        Devuelve un array con la misma shape y dtype."""

    def reset(self) -> None:
        """Vacía el estado interno (colas de delay, filtros...)."""
```

Reglas de la interfaz:

- **Formato interno fijo:** mono, float32, 48 000 Hz. La conversión de formato solo ocurre en los bordes (engine y lectura/escritura de archivos).
- **Tamaño de bloque variable:** un efecto no puede asumir un tamaño concreto.
- **Misma salida en streaming y offline:** procesar un archivo en bloques de 256 o de 1024 da un resultado equivalente. Se comprueba con tests.
- Si un efecto añade latencia propia (look-ahead), la declara en `latency_samples`.

### Reglas del callback de audio

El callback se ejecuta en un hilo de tiempo real. Dentro **no** se permite:

- I/O (prints, logs a archivo, lectura de disco)
- locks bloqueantes ni esperas
- reservas grandes de memoria o crear objetos pesados

Si se pasa del tiempo, hay cortes y clics. Para el trabajo pesado (RVC en M3) se usa un hilo aparte con buffers circulares.

### Presets (YAML)

```yaml
# presets/robot.yaml
name: robot
description: Voz metálica de robot
chain:
  - effect: pitch
    semitones: -2
  - effect: ring_mod
    freq_hz: 50
    mix: 0.7
  - effect: delay
    time_ms: 30
    feedback: 0.2
    mix: 0.3
```

---

## 3. Estructura del repo

```
voicechange/
├── SPEC.md
├── CLAUDE.md
├── pyproject.toml
├── src/voicechange/
│   ├── cli.py              # voicechange devices | run | process | bench
│   ├── audio/
│   │   ├── engine.py       # AudioEngine (stream, callback, medición de latencia)
│   │   ├── devices.py      # listar y elegir dispositivos
│   │   └── io.py           # leer/escribir wav, process_file por bloques
│   ├── effects/
│   │   ├── base.py         # Effect, Chain, registro de efectos
│   │   ├── gain.py
│   │   ├── delay.py
│   │   ├── ring_mod.py
│   │   ├── filters.py
│   │   ├── pitch.py        # Rubber Band (ADR 0003)
│   │   └── reverb.py       # pedalboard
│   ├── presets.py          # cargar y validar YAML → Voice
│   ├── keyboard.py         # teclas sin bloquear (cambio de preset en `run`)
│   ├── bench.py            # tiempo por bloque y RTF de cada preset
│   └── rvc/                # M2+; rvc/training/ en M6
├── presets/*.yaml
├── tests/
│   ├── conftest.py         # señales sintéticas (senos, armónicos a f0 conocida)
│   ├── fixtures/voice.wav  # 5–10 s de la voz de Chantada
│   └── test_*.py
├── scripts/                # utilidades: espectrogramas, A/B, benchmarks
├── out/                    # salidas de escucha (en .gitignore)
├── models/                 # modelos RVC (en .gitignore)
└── docs/decisions/         # ADRs: 0001-audio-backend.md, …
```

---

## 4. Stack

| Necesidad | Elección | Motivo |
|---|---|---|
| Python | 3.11 con `uv` | Compatibilidad amplia con torch y las dependencias de RVC |
| Audio I/O | `sounddevice` (PortAudio, WASAPI) | Callback de baja latencia, API simple |
| Archivos | `soundfile` | Lectura/escritura wav |
| Efectos | `numpy`/`scipy`; `pylibrb` (Rubber Band) para pitch, `pedalboard` para reverb | Lo sencillo propio; lo difícil con una librería probada. pedalboard `PitchShift` tarda ~1 s en streaming (ADR 0003) |
| Análisis en tests | `librosa` (pyin para f0) | Verificar pitch de forma objetiva |
| Config | `pydantic` + `PyYAML` | Validar presets con errores claros |
| CLI | `typer` | Rápido de escribir y autodocumentado |
| Tests | `pytest` | — |
| Lint/format | `ruff` | — |
| ML (M2+) | `torch` (CUDA), `transformers` (ContentVec), `faiss-cpu` (index); inferencia propia adaptada de Applio | ADR 0004. Entrenamiento propio, adaptado de Applio (ADR 0008) |
| Salida virtual | VB-Audio Virtual Cable (externo) | Enviar la voz a Discord o al juego |

---

## 5. Hitos

Cada hito se cierra cuando **pasan sus tests** y **Chantada lo ha escuchado y dado por bueno**.

### M0 — Passthrough en tiempo real

Micrófono → salida sin transformar, midiendo la latencia.

- [x] `voicechange devices` lista los dispositivos de entrada y salida con su índice y API (WASAPI/MME)
- [x] `voicechange run --input N --output M` hace passthrough; Ctrl+C sale limpio
- [x] Bloque configurable (`--blocksize 256|512|1024`); muestra la latencia que reporta el stream
- [x] Contador de *underruns/overflows* visible al salir
- [x] Funciona enviando a VB-Cable y se oye en Discord (prueba manual)
- ✋ **Chantada:** escribe el callback de `engine.py`; Claude hace el CLI y la gestión de dispositivos
- **Aprendizaje:** qué es un bloque, por qué bloques pequeños = menos latencia pero más riesgo de cortes, WASAPI frente a MME

### M1 — Voces sencillas (DSP)

- [x] `Effect`, `Chain`, registro de efectos, carga de presets con validación
- [x] `process_file` por bloques y `voicechange process in.wav out.wav --preset X`
- [x] Efectos: `gain`, `delay`, `ring_mod`, `lowpass`/`highpass`, `pitch` (Rubber Band, ADR 0003), `reverb` (pedalboard)
- [x] 4 presets: `robot`, `grave`, `ardilla`, `radio`
- [x] `voicechange run --preset X` en tiempo real, con cambio de preset por teclado sin cortar el stream
- [x] `voicechange bench`: tiempo medio por bloque y *real-time factor* de cada preset
- **Aprendizaje:** filtros IIR, estado entre bloques, por qué el pitch shift es difícil (y qué hacen PSOLA y los phase vocoders)

### M2 — Voces de personaje, offline

- [x] ADR: qué implementación de inferencia RVC usar → código propio adaptado de Applio; entrenamiento con Applio (ADR 0004; desde M6, propio: ADR 0008)
- [x] `voicechange process in.wav out.wav --model models/X.pth [--index X.index] --pitch N`
- [x] Funciona en GPU (CUDA) con fallback claro si no hay GPU
- [x] Validado con un modelo real (voz de Chantada, `my_voices_test`): suena igual que en Applio. El modelo de personaje pasa a M5
- **Aprendizaje:** pipeline de RVC (extractor de contenido tipo HuBERT/ContentVec → f0 → generador), por qué hay que remuestrear (16 kHz ↔ 40/48 kHz)

### M3 — Voces de personaje en tiempo real

- [ ] `voicechange latency`: mide la latencia de ida y vuelta (salida → entrada) para comprobar el objetivo con números
- [x] RVC en un hilo aparte con buffers circulares; el callback nunca espera
- [ ] Troceado con solape y crossfade para que no haya clics entre chunks
- [ ] Latencia total medida < 300 ms en la GPU de Chantada
- [ ] Mismo CLI: `voicechange run --model X`
- **Referencia:** estudiar cómo lo resuelve `w-okada/voice-changer` antes de diseñar

### M4 — Interfaz

- [ ] Selector de voz (presets + modelos), medidor de nivel y botón on/off
- [ ] Tecla global para activar o desactivar el efecto (push-to-talk / toggle)
- [ ] Recuerda los dispositivos y la última voz usada
- Tecnología por decidir en un ADR (PySide6, Tauri, app de bandeja...)

### M5 — Modelos de personaje

Independiente de M3 y M4: un modelo nuevo funciona en `process` y `run` sin tocar código.

- [ ] ADR: de dónde sale el audio de entrenamiento (archivos del juego o vídeos) y cómo se limpia
- [ ] `voicechange dataset`: convierte a wav, quita silencios, trocea en clips de 3–10 s y descarta los que tengan música o efectos
- [ ] Al menos un modelo de personaje entrenado (con `voicechange train`, M6) que suene reconocible (juicio de Chantada)
- [ ] README: cómo entrenar un modelo y pasarlo entre amigos sin publicarlo

### M6 — Entrenar modelos dentro de la app

Sin depender de Applio (ADR 0008). Un modelo se entrena con los clips de `voicechange dataset` y se usa como cualquier otro.

**Paso 1: consola**

- [x] ADR: entrenador propio mínimo, una sola GPU, adaptado de Applio (ADR 0008)
- [x] `voicechange train CLIPS_DIR --name NOMBRE` crea `models/NOMBRE.pth` y `NOMBRE.index`
- [ ] Se puede parar con Ctrl+C y seguir con `--resume` sin perder nada
- [x] `voicechange rvc download --training`: pesos base de entrenamiento
- [ ] Probado en la RTX 3060: cabe en memoria, tiempo razonable y calidad como la de Applio (primero, con la voz de Chantada)

**Paso 2:** muestras y avisos más cómodos, tras probar el paso 1. **Paso 3:** botón en la ventana.

- **Aprendizaje:** qué hacen el generador y el discriminador, qué mide cada pérdida, por qué se parte de un modelo base

---

## 6. Verificación

Los agentes no pueden oír el resultado. Por eso cada cosa tiene que poder comprobarse de dos formas.

**Objetiva (tests, la ejecuta el agente):**

| Propiedad | Cómo se comprueba |
|---|---|
| Formato | Salida float32, shape `(n, 1)`, sin NaN/inf |
| Sin saturar | Pico ≤ 1.0 con entrada a −6 dBFS |
| Duración | Igual a la de entrada (± la latencia declarada) |
| Pitch | Seno o señal armónica a f0 conocida → f0 de salida con pyin dentro de ±3 % de lo esperado |
| Streaming = offline | Procesar en bloques de 256 y de 1024 da resultados equivalentes (correlación > 0.99 o error pequeño) |
| Estado | Tras `reset()`, procesar dos veces lo mismo da lo mismo |
| Rendimiento | Tiempo medio por bloque de 512 muestras < 25 % del presupuesto (512/48000 s ≈ 10,7 ms → < 2,7 ms) |

**Subjetiva (la hace Chantada):**

- Cada cambio audible genera archivos en `out/` (original, procesado y, si sirve, espectrograma) con `voicechange process` o `scripts/`.
- Chantada los escucha y decide. El hito no se cierra sin esto.

---

## 7. Flujo de trabajo con agentes

1. **Un hito, o una parte de un hito, por sesión** de Claude Code. `/clear` entre sesiones.
2. **Plan mode primero.** Claude propone el plan, Chantada lo corrige y luego se implementa.
3. **Tests antes o a la vez** que la implementación, siguiendo §6.
4. **Chantada revisa el diff** y escucha la salida antes de cada commit.
5. **Subagente `code-reviewer`** antes de mergear a `main`.
6. **Agentes en paralelo** (git worktrees, una sesión por rama) solo cuando las interfaces estén estables, a partir de M1 avanzado. Ejemplo: `feat/pitch` y `feat/presets-cli` a la vez.
7. **ADR** en `docs/decisions/` para cada decisión que no sea obvia: qué opciones había, qué se eligió y por qué. Es lo que se defiende en una entrevista.
8. **CI** (GitHub Actions): ruff + pytest en cada push. Los tests de dispositivos de audio y GPU se marcan para no ejecutarse en CI.

---

## 8. Consideraciones

- **Voces de LoL:** el audio y los personajes son de Riot, y las voces son de actores reales. Los modelos entrenados con ese audio se pueden pasar **en privado a amigos**, pero **nunca** se suben al repo, a releases ni a ningún sitio público. Las demos públicas (README, vídeo) usan presets DSP o la voz de Chantada.
- **Uso responsable:** sin funciones pensadas para suplantar a personas reales.
- **Licencias:** la inferencia RVC está adaptada de Applio (MIT, aviso en `src/voicechange/rvc/NOTICE`). `pylibrb` (GPLv2) y `pedalboard` (GPLv3): al pasar el programa a otros, se pasa también el código (el repo).
- **Distribución:** voicechange se comparte con amigos (Windows + GPU NVIDIA para voces de personaje). Instalación con `uv sync` y README; `.exe` a decidir en M4.

---

## 9. Preguntas abiertas

- [x] Implementación de inferencia RVC (M2, ADR 0004)
- [ ] Tecnología de la interfaz (M4, ADR)
- [ ] ¿Detección de voz (VAD/noise gate) antes de los efectos para no procesar silencio y ruido de fondo?