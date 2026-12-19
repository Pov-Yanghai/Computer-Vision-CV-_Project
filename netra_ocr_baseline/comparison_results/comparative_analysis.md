# Comparative analysis

## Scope

Netra-OCR and the existing ResNet-18 + SAR result were evaluated/reused on the same 217-line official CADT test split. Predictions were keyed by the original file IDs and checked against the test manifest. Ground truth and predictions were NFC-normalized, U+200B was removed, and whitespace was collapsed.

CER is total character edit distance divided by total reference code points; WER is total word edit distance divided by total whitespace-delimited reference words. Exact accuracy is the fraction of lines with identical normalized sequences. Script CER is corpus CER within the corresponding reference-script line group.

## Results available

- **SAR (ResNet-18 + attention + LSTM)**: CER 233.88%, WER 1146.05%, exact 0.00%; 217 lines.
- **TrOCR**: not evaluated; metrics are NA.
- **CNN + CTC**: not evaluated; metrics are NA.
- **PARSeq**: not evaluated; metrics are NA.
- **Fine-tuned Khmer OCR**: not evaluated; metrics are NA.
- **Netra-OCR (zero-shot)**: CER 50.92%, WER 155.88%, exact 1.38%; 217 lines.

The test set contains 215 Khmer-only lines, 2 mixed Khmer/Latin lines, and no Latin-only lines. Accordingly, Latin-only CER is NA (not zero); the mixed-script estimate uses only two lines.

## Comparability and limitations

The ResNet-18 + SAR figures are read from its pre-existing test predictions and were recomputed using the same aggregation and normalization rules. The original legacy SAR checkpoint cannot be included faithfully because its encoder implementation is unavailable. The project docs name TrOCR, CNN + CTC, PARSeq, and Fine-tuned Khmer OCR, but this workspace has no matching 217-line test predictions for them, so they remain explicitly unscored. Thus not all six models are ready for a complete comparison.

Latency values are descriptive, not strictly apples-to-apples: the recorded SAR inference timer excludes image decode/preprocessing, while the path-based Netra call includes its official preprocessing. No result was tuned against test labels, and Netra-OCR was not trained or fine-tuned on CADT.
