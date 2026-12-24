# 0004 — RVC inference: own minimal code adapted from Applio; train with Applio

- Status: accepted; the training part is replaced by ADR 0008
- Date: 2026-11-08
- Milestone: M2

## Context

M2 converts a voice offline with an RVC model (`.pth` + optional `.index`); M3 must do it in real time, in chunks, with the model kept loaded on the GPU. There is no character model yet: Chantada will train it with an external tool (training stays outside the app, `SPEC.md` §1). The app will also be shared with a few friends, so installing it must stay simple (`uv sync` + README), on Windows with an NVIDIA GPU (Chantada: RTX 3060 12 GB).

## Options (checked 2026-11-08)

| Option | Status | Problems for us |
|---|---|---|
| `rvc-python` (pip) | Last release Nov 2024 | Recommends torch 2.1 + cu118; file in / file out only, no chunked API for M3 |
| `inferrvc` (pip) | Single release Jan 2025, "only RMVPE tested" | Needs a fairseq fork on Python 3.11; whole-audio API only |
| Applio as a dependency | Maintained (MIT, commits Nov 2026), torch 2.11, numpy 2.4.6, no fairseq (ContentVec via `transformers`), Windows + CUDA | Not a pip package: must run from its repo folder (`sys.path` hack); `convert_audio` reloads the model and the FAISS index on every call; pulls Gradio, FastAPI, etc. |
| **Own minimal inference adapted from Applio** | Ours to maintain | More initial work: copy and trim the synthesizer, pipeline, RMVPE and ContentVec loading |

Training tools considered: **Applio** (maintained, Windows UI, 32k/40k/48k, MIT) and the original RVC WebUI (same model format, older dependencies, less maintained).

## Decision

- **Inference:** our own `src/voicechange/rvc/`, adapted from Applio's `rvc/infer` and `rvc/lib` (MIT; keep their copyright notice in `src/voicechange/rvc/NOTICE`). Only what we need:
  - synthesizer (RVC v2, HiFi-GAN vocoder) loaded once from the `.pth`;
  - ContentVec embedder via `transformers` (no fairseq);
  - RMVPE for f0 (the default in Applio and the most robust for voice);
  - FAISS index loaded once, `index_rate` blending;
  - numpy in / numpy out at 48 kHz in our internal format; resampling to 16 kHz (embedder, f0) and from the model rate (40k/48k) happens inside `rvc/`.
- **Training:** Applio, installed separately on Chantada's PC. Prefer 48 kHz models (no resampling at the output).
- **Weights** (ContentVec, RMVPE) come from Applio's Hugging Face repo (`IAHispano/Applio`, `Resources/`), are stored in `models/` (never in git) and are only downloaded by an explicit command, never implicitly.

## Consequences

- New dependencies: `torch`, `transformers`, `faiss-cpu`. On Windows `torch` is pulled from the PyTorch CUDA index via `[tool.uv.sources]`; on Linux/CI the CPU build. The CUDA wheel is ~2.5 GB.
- Models trained with Applio (or RVC WebUI, same format) work without conversion.
- Tests without GPU or downloads: a synthesizer built with random weights from a small config checks shapes, sample rates and the pipeline; real-model tests are marked `gpu`.
- M3 can reuse the loaded model and process chunks; Applio's `rvc/realtime/` and w-okada's voice-changer are references for chunking and crossfades.
- Friends need an NVIDIA GPU for character voices; DSP presets work everywhere.
