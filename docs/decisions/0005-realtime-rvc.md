# 0005 — Real-time RVC: worker thread, ring buffers, context window and SOLA

- Status: proposed (defaults to be tuned on Chantada's RTX 3060)
- Date: 2026-11-08
- Milestone: M3

## Context

M2 converts whole files. M3 must convert the microphone live with < 300 ms total latency (`SPEC.md` §5). One RVC pass (ContentVec + RMVPE + generator) takes tens of milliseconds on the GPU, several times the 10.7 ms callback budget (block 512), so it cannot run inside the audio callback. RVC also needs context: a 10 ms frame converted alone sounds broken.

References studied (2026-11-08):

- **Applio `rvc/realtime`** (from RVC WebUI's `gui_v1.py`). It uses a worker process fed by queues. The block is 0.25–0.5 s, with 0.5 s of extra context and a 0.1 s crossfade. `skip_head` synthesizes only the new part, so the context costs GPU time but adds no delay. f0 is computed incrementally. Chunks are joined with SOLA (10 ms search) and a sin² crossfade. There is an RMS gate.
- **w-okada voice-changer**. It recomputes the whole window on every call, synchronously in the caller's thread. Chunks are joined with SOLA (12 ms search) and a cos² crossfade.

## Decisions

### 1. A worker thread and two lock-free ring buffers

The callback only copies samples. It writes the input to one SPSC ring buffer and reads the output from another (`audio/ringbuffer.py`). A thread (`RVCEffect._worker`) takes fixed-size chunks and converts them.

- We use a thread, not a process like Applio. torch releases the GIL during GPU and heavy CPU work, and the Python code between those calls is short (< 2 ms). A process would need pickling and shared memory for no gain at this size.
- There are no locks. Each side owns one ever-growing counter and publishes it after copying the data.
- If the worker is late, the callback outputs silence and counts an underrun. It never waits. After an underrun it drops the same amount of late audio, so the latency does not grow.
- Input overflow (worker far behind) drops input and is counted.

### 2. Context window, lookahead and `skip_head`

Every chunk the converter runs on the window

```
| extra 1500 ms (context) | crossfade 30 | search 10 | block 100 | lookahead 50 |
```

`skip_head = extra` frames: the generator only synthesizes the last 190 ms. The last 50 ms (the lookahead) are synthesized and thrown away: that audio is played in the next chunk, once the models have also seen what comes after it. The first design had 500 ms of context and no lookahead, and Chantada heard malformed words. See "Quality" below for why these values were chosen. Our vendored `Synthesizer.infer` already supports it (no change to `vendor/`). ContentVec returns ~1 frame less than the window; the last frame is repeated so the newest audio is not lost (`VoiceConverter._prepare(frames=...)`). For now f0 is recomputed over the whole window. It is simpler, and incremental f0 can come later if `bench --model` shows it is needed.

### 3. Stitching: SOLA + sin² crossfade

The last 30 ms of each chunk's output (the *tail*) is held back. In the next chunk, SOLA finds the offset within 10 ms where the new audio best matches the tail (normalized cross-correlation, as Applio). The two are then blended with `sin²`/`cos²` weights, which sum to 1. A test with an "identity model" shows that the stitching gives back the input unchanged, delayed by exactly the declared latency, and that SOLA hides misaligned chunks (`tests/test_rvc_realtime.py`).

### 4. Silence gate

Chunks whose RMS is below `--gate-db` (default −55 dBFS) skip the GPU and the tail fades out. Without it the model turns background noise into voice-like noise. In Chantada's fixture, speech is −34…−48 dBFS per 120 ms chunk and room noise −63…−67, so −55 sits in between. The gate is adjustable per microphone. This closes the gate part of the open VAD question in `SPEC.md` §9; a real VAD is not needed yet.

### 5. Latency is fixed by design, not by luck

The output ring starts with `block + margin` samples of silence. Output sample *k* is then always played `block + margin + crossfade + search + lookahead` after input sample *k* (± the SOLA offset ≤ 10 ms), plus the device latency:

| Part | Default | How it is known |
|---|---|---|
| Device round trip | ~55 ms (block 512, WASAPI, ADR 0001) | `voicechange latency` (measured with a loopback) |
| Block (wait for a full chunk) | 100 ms | `--block-ms` |
| Margin (processing must finish within it) | 50 ms | `--margin-ms`; `bench --model` checks p99 + callback ≤ margin |
| Crossfade + SOLA search | 40 ms | `--crossfade-ms`, fixed 10 ms search |
| Lookahead | 50 ms | `--lookahead-ms` |
| **Total** | **~295 ms** | `run --model` prints the RVC part; the device part comes from `latency` |

This leaves only ~5 ms under the 300 ms target, and the device part is an estimate until it is measured on Chantada's PC. A test checks that the default RVC part stays ≤ 240 ms.

The total is computed from these parts rather than measured end to end. RVC transforms the probe, so cross-correlation does not work through the model. A real end-to-end measurement would need a second virtual cable. Chantada agreed to this on 2026-11-08.

### 6. Synchronous mode for files and tests

`RVCEffect(threaded=False)` converts inside `process` with a head start of exactly one block. Its output then does not depend on the callback block size (tested with 256 vs 1024). `voicechange process --model X --stream` uses it to listen to the joins without devices.

## Quality: stream vs offline (2026-11-08/09)

With the first defaults (block 120 ms, context 500 ms, no lookahead) Chantada heard malformed words in the stream output; the offline output of the same model was fine. We measured it on CPU with Chantada's test model and the fixture voice. The metric is the cosine similarity between the ContentVec features of the stream output and of the offline output, on voiced frames. Two offline runs with different seeds score 0.955, which is the ceiling.

| Configuration | Score |
|---|---|
| Block 120, context 500, no lookahead (first defaults) | 0.746 |
| Block 300, context 500 | 0.787 |
| Context 1500, no lookahead | ~0.81 |
| Block 100, context 1500, lookahead 50 | 0.845 |
| Context 3000, lookahead 50 | 0.834 |
| Lookahead 20–30 | no gain over none |
| Lookahead 500 | 0.847 |
| Block 1000, context 2000 | 0.873 |
| Whole file as one window through the stream path | 0.918 |

What it shows:

- The loss comes from ContentVec features computed on a short window. Its transformer needs long context, and above all some audio *after* the frames being converted. With features taken from the whole file, the same chunked synthesis scores 0.85–0.88 and its level matches offline.
- The same cause explains the lower level of the stream output: −4.5 dB per window with 500 ms of context, −1.7 dB with 1.5 s, −0.7 dB with 3 s.
- 50 ms of lookahead gets nearly all the gain; 500 ms adds nothing. 1.5 s of context is the knee; 3 s is not better.
- Ruled out by experiment (no change in the score): f0 computed on the window, alignment between chunks, SOLA vs a fixed offset vs a hard cut, the model's random noise, the phase of the NSF oscillator across chunks, the GroupNorm statistics of ContentVec, and extra left context for the flow and decoder.
- A gap remains between chunked (0.85) and single-window (0.92) that we could not explain.

Chantada also tried Applio's own real-time mode with the same model: it deforms and cuts words too. The test model is a quick training (loss ~15), so part of what is heard is the model, not our chunking. To be judged again with a properly trained model in M5.

## Consequences

- `voicechange run --model X` works with the same keys as before (`m` = model, `0` = passthrough, `1-9` = presets). The worker starts before the stream and stops after it.
- The quality/latency trade-off is in five flags (`--block-ms`, `--margin-ms`, `--crossfade-ms`, `--extra-ms`, `--lookahead-ms`), so it can be tuned per GPU without code changes.
- 1.5 s of context means ContentVec and RMVPE run on ~1.7 s of audio for every 100 ms chunk. Whether the RTX 3060 does that within the 50 ms margin is to be checked with `bench --model`. If not, lower `--extra-ms` first; incremental f0 is the next optimization.
- `RVCEffect` is not registered as a YAML effect: it needs a model and a GPU. Picking models from the UI comes in M4/M5.
