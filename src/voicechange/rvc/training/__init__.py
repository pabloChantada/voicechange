"""Train an RVC voice (ADR 0008): one GPU, 48 kHz, RVC v2 with pitch, HiFi-GAN.

The networks, losses, optimizers and order of the training step are Applio's, so that its
base networks can be used; `scripts/compare_applio_training.py` checks it against its code.
"""
