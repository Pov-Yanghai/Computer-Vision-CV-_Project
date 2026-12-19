# Netra-OCR zero-shot baseline

This directory adds the official pretrained Netra-OCR line recognizer without
changing the existing model code, checkpoints, data, or evaluation results.
It uses the published `Netra-Lab/Netra-OCR` blockwise recognition bundle at
revision `04cb751b95c3f26417bfd0220f822ea828b6e5cd`, through the official
`netra-ocr==1.4.0` package. The model is a 19M-parameter SE-CNN/Transformer
encoder, bidirectional LSTM seam merger, and Transformer decoder. Netra's
official line preprocessing resizes to 48 pixels high, preserves aspect ratio,
converts to grayscale, and chunks at 100 pixels with 16 pixels of overlap.

The evaluator checks the package version and pinned model revision, validates
the published bundle configuration and preprocessing/decoder architecture,
and verifies SHA-256 hashes for the official ONNX encoder, decoder, and
vocabulary before inference. It fails loudly if those checks or model loading
fail; it does not substitute another OCR engine.

## Install and run

Create a separate environment so the Netra package's Pillow constraint does not
change the existing experiment environment. From the project root in PowerShell:

```powershell
python -m venv "$env:TEMP\cv-project-netra"
& "$env:TEMP\cv-project-netra\Scripts\python.exe" -m pip install -r netra_ocr_baseline/requirements.txt
& "$env:TEMP\cv-project-netra\Scripts\python.exe" -m netra_ocr_baseline.evaluation.evaluate
```

The command reads only `data/manifests/cadt_test.csv`, requires exactly 217
unique entries whose `original_split` is `test`, preserves all source image
IDs, and writes predictions/metrics under `netra_ocr_baseline/output/`.
The baseline requirements include the project's normalization/metric-compatible
wrapper and do not install or import PyTorch. The first run downloads only the
pinned public Netra-OCR model files to the standard Hugging Face cache.
`--manifest` and `--output-dir` can override the
default paths, but the manifest must still identify the official 217-line
CADT test split. The existing SAR test predictions are read-only input for
comparison.

## Interactive demo

Install the UI requirements in a separate environment and start the additional
Netra-OCR app from the project root:

```powershell
python -m venv "$env:TEMP\cv-project-netra-ui"
& "$env:TEMP\cv-project-netra-ui\Scripts\python.exe" -m pip install -r netra_ocr_baseline/requirements-ui.txt
& "$env:TEMP\cv-project-netra-ui\Scripts\python.exe" -m streamlit run demo/netra_ocr_app.py
```

Install and launch with the same environment's Python executable. Running a
different `streamlit` command can select an environment that does not contain
`netra-ocr`, producing a missing-package error.

The app accepts one line image, runs the same verified official checkpoint,
and shows the prediction and per-line runtime. It does not report accuracy
without a reference transcription. The existing SAR demos are unchanged.

## Evaluation methodology

Ground truth and predictions use the same normalization as the project's
`normalize_text` helper: Unicode NFC, removal of U+200B, and whitespace
collapse. CER is the corpus sum of Levenshtein edits over Unicode code points divided by the total
reference code points. WER is the corpus sum over whitespace-delimited words
divided by total reference words. Exact-sequence accuracy is exact normalized
matches divided by evaluated lines. Khmer, Latin, and mixed CER are corpus CER
within line groups classified from the reference text. An empty script
category is `NA`, not zero. No test labels are used for tuning or adaptation.

The comparison outputs are generated under
`netra_ocr_baseline/comparison_results/`. Only existing complete predictions
with matching test IDs are compared; results missing for TrOCR, CNN + CTC,
PARSeq, or Fine-tuned Khmer OCR remain explicitly `NA`. The saved ResNet-18 +
SAR test output is reused without modification. Its inference timer excludes
image preprocessing; Netra's path-based timing includes its official
preprocessing, so latency is descriptive rather than directly comparable.

The original legacy SAR checkpoint is excluded from numerical comparisons
because its encoder implementation is unavailable in this checkout.
