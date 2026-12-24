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
- Input overflow (worker far behind) drops input and is counted. The output of that input will never exist, so it is subtracted from the audio to drop after the underrun; otherwise the head start was lost for good (fixed 2026-12-22). For this to hold with any margin, the input ring is larger than the head start.
- If a chunk raises (e.g. CUDA out of memory), it comes out silent, the error is stored and the worker goes on with the next chunk (2026-12-22; before, the thread died). `run` prints the first error, a failure that comes back after 2 s without any, and a different error, at most every 10 s (`FailureWatch` in `session.py`), and sums them up at the end. It does not switch to passthrough by itself: that would send the real voice without warning.

### 2. Context window, lookahead and `skip_head`

Every chunk the converter runs on the window

```
| extra 1500 ms (context) | crossfade 30 | search 10 | block 100 | lookahead 50 |
```

`skip_head = extra` frames: the generator only synthesizes the last 190 ms. The last 50 ms (the lookahead) are synthesized and thrown away: that audio is played in the next chunk, once the models have also seen what comes after it. The first design had 500 ms of context and no lookahead, and Chantada heard malformed words. See "Quality" below for why these values were chosen. Our vendored `Synthesizer.infer` already supports it (no change to `vendor/`). ContentVec returns ~1 frame less than the window; the last frame is repeated so the newest audio is not lost (`VoiceConverter._prepare(frames=...)`). For now f0 is recomputed over the whole window. It is simpler, and incremental f0 can come later if `bench --model` shows it is needed.

### 3. Stitching: SOLA + sin² crossfade

The last 30 ms of each chunk's output (the *tail*) is held back. In the next chunk, SOLA finds the offset within 10 ms where the new audio best matches the tail (normalized cross-correlation, as Applio). The two are then blended with `sin²`/`cos²` weights, which sum to 1. A test with an "identity model" shows that the stitching gives back the input unchanged, delayed by exactly the declared latency, and that SOLA hides misaligned chunks (`tests/test_rvc_realtime.py`).

### 4. Silence gate

Chunks whose RMS is below `--gate-db` (default −55 dBFS) skip the GPU and the tail fades out. The audio of earlier chunks that is still unplayed (crossfade + search + lookahead, 90 ms) must be below it too, measured on its loudest 10 ms: an average would hide a short ending. Otherwise the gate cut the end of words (fixed 2026-12-22). In exchange, about one more chunk is converted after each phrase. Without it the model turns background noise into voice-like noise. In Chantada's fixture, speech is −34…−48 dBFS per 120 ms chunk and room noise −63…−67, so −55 sits in between. The gate is adjustable per microphone. This closes the gate part of the open VAD question in `SPEC.md` §9; a real VAD is not needed yet.

### 5. Latency is fixed by design, not by luck

The output ring starts with `block + margin` samples of silence. Output sample *k* is then always played `block + margin + crossfade + search + lookahead` after input sample *k* (± the SOLA offset ≤ 10 ms), plus the device latency:

| Part | Default | How it is known |
|---|---|---|
| Device round trip | 124 ms measured through VB-Cable (the stream reports 55) | `voicechange latency` (measured with a loopback) |
| Block (wait for a full chunk) | 100 ms | `--block-ms` |
| Margin (processing must finish within it) | 60 ms | `--margin-ms`; `bench --model` checks p99 + callback ≤ margin |
| Crossfade + SOLA search | 40 ms | `--crossfade-ms`, fixed 10 ms search |
| Lookahead | 50 ms | `--lookahead-ms` |
| **Total** | **~374 ms** | `run --model` prints the RVC part; the device part comes from `latency` |

This is over the 300 ms target of `SPEC.md`. The RVC part is 250 ms; the device part measured on Chantada's PC (2026-11-09, mic → VB-Cable loopback, block 512) is 124 ms, far more than the 55 ms the stream reports. With Bluetooth headphones as the output the round trip is 347 ms, but that only affects what Chantada hears, not what goes to Discord. How to get under 300 ms (VB-Cable buffer size, smaller block or lookahead) is still open.

The total is computed from these parts rather than measured end to end. RVC transforms the probe, so cross-correlation does not work through the model. A real end-to-end measurement would need a second virtual cable. Chantada agreed to this on 2026-11-08.

### 6. The networks run as CUDA graphs

First measurement on the RTX 3060 (Windows, 2026-11-09): **122 ms per 100 ms chunk**, so it could not keep up (438 underruns in a short `run`). The time barely changed with the context length (114 ms with 500 ms). `scripts/profile_rvc.py` showed why: the GPU itself only works ~29 ms per chunk. The rest is the CPU launching ~2 700 small GPU operations per chunk at ~22 µs each (`cudaLaunchKernel`). `cudnn.benchmark`, fp16 and removing weight norm did not help (124–144 ms): they cut computation, not launches.

A CUDA graph (`torch.cuda.graph`) records the operations of a network once and replays them with a single launch. It needs the same input shapes on every call, which real time has. `rvc/cudagraph.py` wraps the three networks (RMVPE, ContentVec, generator). `StreamingConverter.warmup()` records them for the current window size. Calls with other shapes (offline conversion) and CPU runs take the normal path. If recording fails, the network stays on the normal path and `run`/`bench` print the reason. `--no-cuda-graphs` turns it off.

Measured on the same RTX 3060 from WSL (CUDA build of torch in a separate environment):

| | Mean per chunk | p99 |
|---|---|---|
| Normal path | 109.5 ms | 201 ms |
| CUDA graphs | 36.2 ms (f0 12.3, features 13.2, synthesis 10.2) | 42.4 ms |

The output is bit-identical to the normal path with the same seed, and the model's noise still changes on every replay. fp16 inside the graphs only gains 3 ms more, so it is not used. Of the 36 ms, ~27 are GPU computation and ~4 the FAISS search on the CPU. The default margin went from 50 to 60 ms so that p99 + one callback block fits.

No changes to `vendor/`: `Rmvpe` swaps the predictor's `model` attribute for the wrapper.

### 6b. The GPU gets work in silence (2026-12-23)

First live sessions with a trained voice, RTX 3060 on Windows. Silence skipped the GPU, and now and then a chunk took ~240 ms:

| Margin | Silence | Mean | Slowest chunk | Underruns |
|---|---|---|---|---|
| 60 ms | skips the GPU | ~51 ms | 228 ms | 182 |
| 100 ms | skips the GPU | 49 ms | 355 ms | 31 |
| 200 ms | skips the GPU | 51 ms | 245 ms | 37 |
| 300 ms | skips the GPU | 50 ms | 242 ms | 0 |
| 100 ms | converted too (`--gate-db=-200`) | 42 ms | **57 ms** | **0** |
| 300 ms | converted too | 44 ms | 70 ms | 0 |
| 80 ms | with this change (328 silent chunks) | 45 ms | 53 ms | 0 |

The likely reason is that Windows lowers the speed of an idle GPU. So in silence the worker now converts too, after delivering the silent chunk, and throws the result away (`awake_s`, `--awake-ms`). It costs as much GPU as talking (~45 % of the time); doing it less often may be enough, but has not been measured. `--awake-ms 0` turns it off. The default margin goes from 60 to 80 ms, because the slowest chunk took 57-70 ms: the RVC part is now 270 ms, and the total ~394.

### 7. Synchronous mode for files and tests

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
- 1.5 s of context means ContentVec and RMVPE run on ~1.7 s of audio for every 100 ms chunk. With CUDA graphs the RTX 3060 does it in ~36 ms; 1.0 s of context takes ~32 ms. Incremental f0 is not worth it: f0 is 12 ms and mostly fixed cost.
- Testing on the GPU from WSL needs a CUDA build of torch outside the project environment (the project installs the CPU build on Linux, ADR 0004).
- `RVCEffect` is not registered as a YAML effect: it needs a model and a GPU. Picking models from the UI comes in M4/M5.
