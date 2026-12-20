# Netra-OCR baseline

## Purpose

This document records the reproducible, zero-shot Netra-OCR baseline used to
compare line recognition against other models in this project. Netra-OCR uses
its published pretrained checkpoint; it was not trained or fine-tuned on CADT.

## Model

| Property | Value |
| --- | --- |
| Model repository | `Netra-Lab/Netra-OCR` |
| Revision | `04cb751b95c3f26417bfd0220f822ea828b6e5cd` |
| Variant | `recognition-blockwise` |
| Python package | `netra-ocr==1.4.0` |
| Model bundle version | `1.0.0` |
| Runtime device | CPU |
| Source checkpoint | `khmerocr_cluster_blockwise.pth` |

The published recognizer is described as a 19M-parameter SE-CNN/Transformer
encoder, bidirectional LSTM seam merger, and Transformer decoder. The pinned
bundle contains ONNX encoder and decoder files and a vocabulary. Before loading
the model, the project checks the package version, revision, bundle
configuration, architecture/preprocessing metadata, and SHA-256 hashes of the
published artifacts. See [the configuration](../netra_ocr_baseline/config.py)
and [model loader](../netra_ocr_baseline/inference/netra_model.py).

## Input and preprocessing

Netra-OCR recognizes text lines rather than full pages. The demo accepts common
image formats and is intended for a single cropped line. It corrects EXIF
orientation and converts uploaded images to RGB before inference.

The official model preprocessing converts the line to grayscale, resizes it to
48 pixels high while preserving its aspect ratio, and chunks it at 100 pixels
with 16 pixels of overlap. The bundle also specifies a minimum width of 50
pixels and blockwise decoding with a maximum length of 512. The Streamlit demo
is available at [demo/netra_ocr_app.py](../demo/netra_ocr_app.py).

## Reproduce the evaluation

From the project root in PowerShell, create an isolated environment and run the
official test evaluation:

```powershell
python -m venv "$env:TEMP\cv-project-netra"
& "$env:TEMP\cv-project-netra\Scripts\python.exe" -m pip install -r netra_ocr_baseline/requirements.txt
& "$env:TEMP\cv-project-netra\Scripts\python.exe" -m netra_ocr_baseline.evaluation.evaluate
```

The first run downloads the pinned public model artifacts to the standard
Hugging Face cache. Evaluation reads `data/manifests/cadt_test.csv`, requires
217 unique rows marked as the original test split, preserves the source image
IDs, and writes predictions and metrics to
[`netra_ocr_baseline/output/`](../netra_ocr_baseline/output/). Optional
`--manifest` and `--output-dir` arguments override the default paths, but the
manifest must still contain the official 217-line CADT test split. The
evaluation implementation is in
[netra_ocr_baseline/evaluation/evaluate.py](../netra_ocr_baseline/evaluation/evaluate.py).

To run the interactive demo instead, install its separate requirements and
launch it with the same environment's Python:

```powershell
python -m venv "$env:TEMP\cv-project-netra-ui"
& "$env:TEMP\cv-project-netra-ui\Scripts\python.exe" -m pip install -r netra_ocr_baseline/requirements-ui.txt
& "$env:TEMP\cv-project-netra-ui\Scripts\python.exe" -m streamlit run demo/netra_ocr_app.py
```

The demo displays predictions and per-line runtime, but does not calculate
accuracy without reference transcriptions.

## Evaluation protocol and metrics

The evaluation uses the official 217-line CADT test split. Ground truth and
predictions are normalized identically: Unicode NFC normalization, removal of
U+200B, and whitespace collapse.

- **CER** is the total Levenshtein character edit distance divided by the total
  number of reference Unicode code points.
- **WER** is the total Levenshtein word edit distance divided by the total
  number of reference whitespace-delimited words.
- **Exact-sequence accuracy** is the fraction of lines whose normalized
  prediction exactly matches the normalized reference.
- **Script CER** is corpus CER grouped by the script present in each reference.

These are corpus-level edit-count ratios, not averages of per-line CER or WER.
The evaluation does not use test labels to tune or adapt the model.

## Recorded results

The values below are from
[`netra_ocr_baseline/output/test_metrics.json`](../netra_ocr_baseline/output/test_metrics.json)
and the comparison report
[`netra_ocr_baseline/comparison_results/model_comparison.md`](../netra_ocr_baseline/comparison_results/model_comparison.md).

| Model | Lines | CER | WER | Exact | Khmer CER | Mixed CER | Mean time per line |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Netra-OCR (zero-shot) | 217 | 50.92% | 155.88% | 1.38% | 50.81% | 62.86% | 41.01 ms |

The test set contains 215 Khmer-only lines, 2 mixed Khmer/Latin lines, and no
Latin-only lines. Latin-only CER is therefore not available (`NA`), rather
than zero. The mixed-script result is based on only two lines and should be
treated as a small-sample estimate.

For comparison, the existing ResNet-18 + SAR results on the same split are
CER 233.88%, WER 1146.05%, exact accuracy 0.00%, and mean time 35.87 ms per
line. These figures are included as existing project results, not a claim that
the two runtime measurements are directly comparable.

## Comparison notes and limitations

- Compare models using the same image IDs, reference text, train/validation/test
  boundaries, normalization, metric implementation, and aggregation method.
- Do not tune a model against the test references. Keep any adaptation or
  fine-tuning separate from this zero-shot baseline.
- Netra's timing measures a path-based recognizer call and includes official
  image preprocessing; the saved SAR timing excludes image decoding and
  preprocessing. Treat the displayed latency comparison as descriptive.
- TrOCR, CNN + CTC, PARSeq, and Fine-tuned Khmer OCR do not have matching
  predictions for all 217 test IDs in the current comparison output. Their
  scores are not available and should remain `NA`, not be interpreted as zero.
- The original legacy SAR checkpoint is not included in the numerical
  comparison because its encoder implementation is unavailable in this
  checkout.
- This is a line-recognition baseline; results do not establish full-page OCR
  performance.
