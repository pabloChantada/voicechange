# Orquestación de agentes

> Cómo se reparten el trabajo los agentes en voicechange. El estado de cada hito está en `docs/progress.md`. Si algo choca con `CLAUDE.md` o `SPEC.md`, mandan ellos.

## Roles

| Rol | Qué hace | Toca código |
|---|---|---|
| **Senior** | Divide el hito en tareas, las asigna, revisa cada resultado e informa | Solo para integrar |
| **Analista** | Investiga, compara opciones y propone el diseño (y el ADR si hace falta) | No |
| **Implementador** | Escribe primero el test que falla y luego el código | Sí |
| **Revisor** | Busca errores en un cambio que no ha escrito él, sobre todo en las reglas del callback | No |
| **Verificador** | Ejecuta tests, ruff y benchmarks, y da los resultados tal cual | No |

## Quién lanza a quién

- Un senior que ya es un subagente **no puede lanzar otros subagentes** (comprobado el 2026-12-22 en la sesión en la nube).
- Por eso la **sesión principal** lanza al revisor y al verificador, en un clon o worktree aparte, y pasa sus resultados al senior.
- El senior implementa y se revisa a sí mismo, pero eso no cuenta como revisión independiente: tiene que decirlo en su informe.

## Flujo de un hito

1. El senior lee `CLAUDE.md`, `SPEC.md` y `docs/progress.md`.
2. El analista propone el plan. **Chantada lo aprueba antes de implementar.**
3. El implementador trabaja en una rama, nunca en `main`.
4. El revisor y el verificador, lanzados por la sesión principal, comprueban el cambio. Si hay fallos, vuelve al paso 3.
5. El senior actualiza `docs/progress.md` y avisa a Chantada con la tabla de cambios.
6. Chantada prueba y escucha. Sin su confirmación, el hito no se cierra.

## Reglas

- Un solo implementador a la vez sobre los mismos archivos; en paralelo, cada uno en su worktree.
- Cada encargo lleva objetivo, archivos, criterio de aceptación y qué no se debe tocar.
- Un error solo cuenta como confirmado si se reproduce o se demuestra con un caso concreto.
- Lo que necesite GPU, micro u oído se marca como pendiente de Chantada, no como hecho.
- Commits, push, descargas de modelos y dependencias nuevas: solo con permiso de Chantada.

## Skills por rol

Ya disponibles en la sesión; no hace falta instalar nada. Si en otra sesión falta alguna, se sigue el flujo sin ella.

| Rol | Skills |
|---|---|
| Senior | `superpowers:writing-plans`, `superpowers:subagent-driven-development` |
| Analista | `superpowers:brainstorming`, `superpowers:systematic-debugging`, `engineering:architecture` (ADR) |
| Implementador | `superpowers:test-driven-development`, `superpowers:using-git-worktrees` |
| Revisor | `superpowers:requesting-code-review`, `code-review` |
| Verificador | `superpowers:verification-before-completion` |

## Reparto actual

| Hito | Analista | Implementador | Revisor | Verificador | Chantada |
|---|---|---|---|---|---|
| V1 Auditoría | Revisa casillas y código de M3 | — | — | Tests y ruff | — |
| V2 Correcciones | — | Errores confirmados en V1 | Callback, ring buffer, worker | Tests y ruff | Aprueba |
| V3 Latencia | Plan (hecho) | Solo si no basta con la configuración | Cambios en engine y bench | Interpreta las medidas | Mide en Windows |
| M4 Interfaz | ADR 0006 (senior) | Senior | Pendiente: lo lanza la sesión principal | Tests, ruff y ventana en pantalla virtual (senior) | Confirma el ADR y prueba en Windows |
| M6 Entrenamiento | Senior (ADR 0008) | Subagente | Subagente, en otro clon | Senior: tests, ruff y paridad con Applio | Entrena en la RTX 3060 y escucha |
| V4 Cierre | — | — | — | Repasa las casillas | Escucha y confirma |
