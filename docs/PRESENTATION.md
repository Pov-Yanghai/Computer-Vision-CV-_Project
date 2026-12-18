# Presentation outline (fill with measured outputs only)

1. Task and motivation: handwritten Khmer line recognition.
2. Dataset: CADT train 1,606 / validation 194 / test 217; writer-independent. Explain privacy and external-data admissions.
3. Dataset flow: original metadata → integrity/label checks → NFC normalization and provenance manifest → train-only vocabulary → padded batches.
4. SAR architecture: CNN spatial feature map → additive 2D attention per output step → context + previous grapheme embedding → LSTM → next grapheme/EOS.
5. Training: teacher forcing, cross entropy excluding PAD, AdamW, gradient clipping, validation CER selection; show `outputs/sar/history.json` after training.
6. Results: insert validation and final once-only CADT test results from generated reports. Do not fill estimates.
7. Attention examples: generate only after a real checkpoint; include original line, ground truth, prediction, and character attention sequence.
8. Error analysis, limitations, and next steps.

