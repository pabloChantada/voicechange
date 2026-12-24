# ADR 0008 — Train RVC models inside voicechange

- **Status:** accepted for step 1, the console (approved by Chantada, 2026-12-22). Not tried on a GPU yet
- **Milestone:** M6
- **Replaces:** the "train with Applio" part of ADR 0004 and step 2 of the README flow in ADR 0007

## Context

Until now a character voice needed a second program: `voicechange dataset` prepared the clips and Applio trained. Chantada wants the application to be complete and not to depend on others. The base models (`f0G48k.pth`, `f0D48k.pth`) are what makes 10-30 minutes of audio enough, and they only work if the networks and the training are the same as the ones that made them.

## Options

| Option | For | Against |
|---|---|---|
| Keep Applio, outside | Nothing to write | Two programs, two installs, names that change between versions |
| Applio as a dependency | Its code, untouched | Not a pip package; brings Gradio, TensorBoard, matplotlib |
| Copy all of `rvc/train` | Close to the original | ~3,800 lines written for several GPUs, scripts that talk through files, processes that do not close well on Windows |
| **Own small trainer, adapted from Applio** | One GPU, one process, no new dependencies, can be tested | Ours to maintain; has to be proved equal |

## Decision

`voicechange train CLIPS_DIR --name NAME`, in `rvc/training/`. The networks, losses and mel are Applio's files (`rvc/vendor/`); the loop, data and saving are ours.

**The same as Applio:** RVC v2 at 48 kHz with f0 and HiFi-GAN NSF, discriminators, losses and their weights, AdamW, learning rate and decay, slices of 3 s, normalization, grouping by length, two silent slices, format of the `.pth` and `.index`. `scripts/compare_applio_training.py` runs Applio's real code next to ours and compares the results: with a tiny generator and the real discriminator, 10 steps on the CPU in fp32, the difference is 0 in batches, losses, weights and `.pth`. It does not cover bf16, the index, or ContentVec and RMVPE.

**Different, on purpose:**

| What | Applio | Here | Why |
|---|---|---|---|
| Precision | fp16 with loss scaling | bf16 if the GPU has it (RTX 3060 does), else fp32; losses always in fp32 | bf16 does not overflow, so there is no scaling to go wrong |
| `cudnn.benchmark` | On in Windows | Off | On the RTX 3060 it stops ~3 s at each new audio length and the steps are not faster (0.48 s against 0.46 s) |
| Checkpoint | `G_*.pth` and `D_*.pth`, by epoch | One file, with the random state, at any step | They cannot get out of step, and going on gives the same as not having stopped (rounding apart: the first runs of a PyTorch process can differ by about 1e-6) |
| Slicing | Finds silences again | Clips from `voicechange dataset` are cut directly | They have no silences left |
| Index of more than 200,000 frames (~65 min) | k-means from scikit-learn | k-means from FAISS | scikit-learn is not one of our dependencies |
| Logs | TensorBoard | One line, `losses.csv` and an audio sample | No new dependencies |

### Files

```
models/NAME.pth, NAME.index           the voice: what is used and shared
models/training/NAME/checkpoint.pt    to go on with --resume
models/training/NAME/NAME_e0010.pth   the voice at each saved epoch, to choose the best
models/training/NAME/losses.csv, cache/
out/training/NAME/                    samples to listen to
```

`models/training/` is private like the clips, and git ignores it. Those voices do not appear in the window's list.

### Safety

- Nothing is replaced without `--resume` or `--overwrite`. `--resume` also refuses if `NAME.pth` or `NAME.index` were not made by this training, or if the clips changed.
- Every file is written apart and then renamed. A power cut or a full disk leaves the previous one.
- The same name cannot be trained twice at once.
- The first Ctrl+C finishes the step, saves and leaves a usable voice. The second one stops at once.
- `.pth` files are read with `weights_only=True`: they cannot run code.

### Base models

`voicechange rvc download --training` takes them from the same Applio repository as the other weights. **No trustworthy published SHA-256 was found** for them (looked in Applio, in the official RVC repository and on the web), and Hugging Face could not be opened from the development environment. So none is pinned: the download is compared with the hash that Hugging Face sends (or only with the size, if it sends no hash: it says which) and its SHA-256 is shown. This finds a broken download, not a file replaced at the source. When Chantada has downloaded them, the two hashes can be pinned.

Training without them needs `--from-scratch`, and sounds bad with the audio of one character.

## Not checked

- Quality, and the time of a whole training. Measured on the RTX 3060 (Windows, 2026-12-23) with synthetic audio, batches of 4 and bf16: 0.46 s per step and 3.4 GB (fp32: 0.52 s and 4.3 GB). The first real training, 2 epochs, worked with the real base models, but showed about 12 s per step: the cause is not known yet.
- Windows: Ctrl+C (some maths libraries can close the program at the first one: try it early), files open in other programs, sleep during a long training.

## Consequences

- Applio is not needed. Its models still work here, and ours should work there.
- First real test: Chantada's own voice, which can be compared with the model `my_voices_test` made in Applio.
- Step 2 (samples, notices) and step 3 (button in the window) come after that test.
