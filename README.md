# Khmer handwritten line OCR with SAR

This repository contains a PyTorch implementation of an autoregressive SAR recognizer: a spatial CNN encoder, two-dimensional additive attention, and an LSTM character decoder. The workspace includes trained checkpoint artifacts under `outputs/sar/` and `outputs/sar_resnet18/`; external data is not downloaded by the project.

## Private CADT data

The supplied course data lives at `khmer_hw_ocr_v1.0_gold/khmer_hw_ocr_v1.0_gold`. Keep it private and out of public commits. Preparation creates only local CSV manifests and does not move source images. The source metadata has 1,606 train, 194 val, and 217 test lines, split by writer. Test remains untouched for one final evaluation. The README accompanying the data contains a conflicting `tier` description; actual CSV metadata has no `tier`, so this project does not infer gold status.

## Setup and commands

Use Python 3.10+ and install `requirements.txt`. From repository root:

```powershell
python -m pip install -r requirements.txt
python scripts/prepare_data.py
python scripts/train.py --config configs/default.yaml
```

Preparation scans local images for missing/corrupt files, normalizes labels, records source/split provenance, and writes a report under `data/manifests`. `configs/default.yaml` selects experiment A (CADT train only). Training uses CADT val for CER-based checkpoint selection and early stopping.

To prepare local copies of external datasets, use `python scripts/import_external.py --thareah-root PATH --soyvitou-root PATH --lay-root PATH`. The importer supports Thareah-style ImageFolder splits, SoyVitou local split Parquet files, and LaySopanha `labels.csv` + `crops/`. It reads only local files and writes extracted Parquet images under `data/processed/external`; it does not download anything. Every candidate is unapproved initially. Inspect each image and transcription, then set `approved=yes` and `line_review=complete_line` only for confirmed handwritten text lines. Keep external validation/test rows out of training. LaySopanha has no source split, so its rows remain `unassigned`; only assign a training split after documenting a leakage-aware split. The importer writes `data/manifests/external_reviewed.csv`.

Run `python scripts/train.py --experiment B` for CADT + approved Thareah training rows, or `--experiment C` for CADT + approved Thareah, SoyVitou, and LaySopanha rows. The merger filters to original/assigned training rows, checks image paths, normalizes text, and removes exact SHA-256 duplicate training images. Experiment B is 3,917 lines only if all 2,311 Thareah training samples pass review with no duplicates; the actual final count is printed by the script. No external source is automatically trusted.

Experiments: A = CADT train; B = CADT + approved Thareah train; C = additionally approved SoyVitou and LaySopanha lines. The latter sources are mixed granularity and need image-level filtering; snippets that cannot be confirmed as full lines are excluded. The optional synthetic corpus is a separate future pretraining path and is not part of these real-data manifests. Large downloads require explicit user approval.

After selecting a checkpoint on validation, run the test evaluator once:

```powershell
python scripts/evaluate.py --checkpoint outputs/sar/best.pt
streamlit run demo/app.py
```

For a reproducible comprehensive evaluation of the ResNet-18 + SAR checkpoint, including full train/validation/test inference, reports, and plots, run from the repository root:

```powershell
python -m scripts.evaluate_comprehensive
```

Results are written under `outputs/sar_resnet18/evaluation/` without replacing checkpoints or training history. Use `--skip-train` to omit the full training-set inference. If `outputs/sar/best.pt` exists, the evaluator checks whether its architecture is still available before attempting a same-method test comparison; incompatible legacy checkpoints are reported as not comparable rather than assigned fabricated metrics.

## Tokenization and metrics

Tokenizer uses Unicode extended grapheme clusters (`regex` `\X`) so Khmer base characters and attached marks remain together; a documented fallback uses Unicode code points. Text is NFC normalized, zero-width spaces removed, and runs of whitespace collapsed. CER uses normalized Unicode code points for compatibility with common OCR reporting; WER uses whitespace-delimited words. Script-specific and error breakdowns can be derived from the prediction CSV; no result is populated before execution.

## Reproducibility and limitations

Seed, configs, vocabulary, optimizer/model state, best and latest checkpoints, and epoch history are saved. Variable-width images are right-padded, height-resized with aspect ratio preserved, and never cropped. The ResNet-18 configuration enables ImageNet-pretrained encoder weights. The demo refuses to present OCR output until a compatible checkpoint exists.

External dataset notes are in `docs/DATASETS.md`; presentation and comparison templates are in `docs/`.

