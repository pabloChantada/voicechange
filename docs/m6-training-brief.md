# M6 — Entrenamiento dentro de la app: encargo

> Aprobado por Chantada el 2026-12-22: «vamos a integrar el entrenamiento, así la aplicación es completa y no dependemos de terceros». El paso 1 ya tiene código (ADR 0008) y espera la prueba en GPU. Borrar este archivo cuando M6 se cierre.

Esto cambia lo que dicen hoy `SPEC.md` §1 («entrenar fuera de la app») y los ADR 0004 y 0007 («entrenar en Applio»).

## Fuente

Applio, licencia MIT, commit `6d5d9511b7e719b1f613362bc767e841ad72fa72` (el mismo de `src/voicechange/rvc/vendor/`): sobre todo `rvc/train/` (~3.800 líneas) y los discriminadores. Nuestro `Synthesizer` ya incluye el `forward` de entrenamiento y el `PosteriorEncoder`.

## Paso 1: consola (lo siguiente)

1. **Documentos:** M6 y el alcance corregido en `SPEC.md`; ADR 0008 (entrenador propio mínimo, una sola GPU, adaptado de Applio).
2. **`voicechange train CLIPS_DIR --name NOMBRE`:** usa nuestros ContentVec y RMVPE; 48 kHz, RVC v2 con f0, HiFi-GAN NSF. Pérdidas, discriminadores, optimizadores y mel iguales a los de Applio, para que sirvan los pesos base. Precisión mixta donde sea seguro. Valores por defecto para una RTX 3060 de 12 GB.
3. **Robustez:** características en caché, checkpoints atómicos, Ctrl+C seguro, `--resume`, mensaje claro si falta memoria y no sobrescribir un modelo sin una opción explícita.
4. **Resultado:** `models/NOMBRE.pth` y `NOMBRE.index`, en el formato que ya cargamos y que también lee Applio. Progreso en una línea, registro de pérdidas y una muestra en `out/` cada N épocas.
5. **Pesos base** `f0G48k.pth` y `f0D48k.pth` (`pretrained_v2`): ampliar `rvc download`. Comprobar el hash solo si se obtiene de una fuente fiable; no inventarlo. Los descarga Chantada en su PC. Entrenar sin ellos exige una opción explícita y avisa de la mala calidad.
6. **Seguridad:** cargar los `.pth` con `weights_only`.
7. **Sin dependencias nuevas:** fuera TensorBoard, DDP y matplotlib. Si algo es imprescindible, preguntar antes.
8. **Vendor:** lo copiado va en `rvc/vendor/` con `NOTICE` al día y cambios mínimos.
9. **Tests en CPU con redes diminutas:** paridad numérica con Applio (como script, no como dependencia), la pérdida baja, reanudar equivale a no parar, el modelo exportado se carga y convierte, interrupción al guardar, clips malos o insuficientes.
10. **README:** flujo propio en vez del de Applio y lista de pruebas para Windows.

## Después

- **Paso 2:** muestras y avisos más cómodos, tras probar el paso 1 en la GPU.
- **Paso 3:** botón en la ventana.

## Sin comprobar

Calidad, tiempo y memoria en una GPU real. La primera prueba debería ser con la voz del propio Chantada.
