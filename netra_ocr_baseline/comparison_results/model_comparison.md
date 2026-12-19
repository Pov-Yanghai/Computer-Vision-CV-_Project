# Model comparison

Only measured results are reported. `NA` means no comparable result is present; it is not a zero score.
CER/WER are corpus edit counts divided by corpus reference character/word counts after NFC normalization,
U+200B removal, and whitespace collapse. The metrics and predictions are in `output/`.

| Model | Lines | CER | WER | Exact | Khmer CER | Latin CER | Mixed CER | Mean ms/line | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SAR (ResNet-18 + attention + LSTM) | 217 | 233.88% | 1146.05% | 0.00% | 235.24% | NA | 95.71% | 35.87 | evaluated from existing test predictions |
| TrOCR | NA | NA | NA | NA | NA | NA | NA | NA | not evaluated |
| CNN + CTC | NA | NA | NA | NA | NA | NA | NA | NA | not evaluated |
| PARSeq | NA | NA | NA | NA | NA | NA | NA | NA | not evaluated |
| Fine-tuned Khmer OCR | NA | NA | NA | NA | NA | NA | NA | NA | not evaluated |
| Netra-OCR (zero-shot) | 217 | 50.92% | 155.88% | 1.38% | 50.81% | NA | 62.86% | 41.01 | evaluated; zero-shot official pretrained model |

Netra-OCR was evaluated zero-shot using the official published checkpoint; no CADT training or
validation data was used for adaptation. The existing SAR row is the saved ResNet-18 + SAR test
run. The original legacy SAR checkpoint is not included because its architecture is unavailable.
Latency is not directly apples-to-apples: SAR timing excludes file decode/preprocessing while Netra
timing covers the official path-based recognizer call.
