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



# Khmer handwritten line OCR with Fine-tuned Khmer OCR

This repository contains a PyTorch fine-tuning pipeline for **Fine-tuned Khmer OCR**: the pretrained MengHeang CRNN + BiLSTM + CTC recognizer (`mengheang/khmer-handwritten-ocr` on Hugging Face), fine-tuned on the Khmer handwritten line dataset. The model is a convolutional feature extractor, a bidirectional LSTM, and a CTC output layer, so it predicts the text of a line without attention or an autoregressive decoder. The architecture code and pretrained weights come from the base model's repository; this project adds label normalization, image preprocessing, data checks, the train/validation/test pipeline, the fine-tuning loop, and evaluation. Apart from that one pretrained-model download, the project does not fetch external data.

All files for this model are new and use the prefix `finetuned_khmer_ocr_` (or live in `src/models/finetuned_khmer_ocr/`), so they do not overlap with the other models in the project: `src/models/finetuned_khmer_ocr/`, `src/data/`, `src/evaluation/`, `src/training/`, `scripts/`, and the notebook `notebooks/Fine-tuned_Khmer_OCR.ipynb`.

## Private CADT data

The supplied course data lives in `khmer_hw_ocr_v1.0_gold`, with `train`, `val`, and `test` folders. Each folder holds the line images and a `metadata.csv` with `file_name`, `text`, `script`, and `legibility` columns. Keep it private and out of public commits. Preprocessing only reads the source images and writes a separate processed copy; it does not move or change them. The train split updates the model weights, the val split gives the CER used to select the best checkpoint, and the test split stays untouched until one final evaluation. The scripts print the number of samples actually used in each split.

## Setup and commands

Use Python 3.10+ and install `requirements_finetuned_khmer_ocr.txt`. A GPU is recommended; the notebook was developed on Google Colab. The pretrained model is downloaded from Hugging Face the first time training or evaluation runs, so internet access is needed once. From the repository root:

```powershell
python -m pip install -r requirements_finetuned_khmer_ocr.txt
python scripts/finetuned_khmer_ocr_preprocess.py --raw_dir PATH_TO/khmer_hw_ocr_v1.0_gold --processed_dir PATH_TO/processed
python scripts/finetuned_khmer_ocr_train.py --processed_dir PATH_TO/processed --output_dir PATH_TO/outputs
```

Preprocessing normalizes labels, converts images to grayscale, resizes them to a height of 64 pixels with the aspect ratio preserved, and writes a `metadata.csv` per split with `text_normalized`, `processed_file_name`, and `processed_width` columns. Training fine-tunes the pretrained weights with CTC loss, uses the val split for CER-based checkpoint selection, and saves the best checkpoint. Paths default to the Colab locations in `src/models/finetuned_khmer_ocr/config.py`; they can be changed there or with the options above, and training also accepts `--epochs`, `--lr`, and `--batch_size`. The defaults follow the notebook: 10 epochs, batch size 4, AdamW with learning rate 1e-5 and weight decay 1e-4, gradient clipping at 5.0, and `CTCLoss` with the blank at index 0 and `zero_infinity=True`.

To compare against the model before fine-tuning, run the baseline first, then evaluate the selected checkpoint on the test split once:

```powershell
python scripts/finetuned_khmer_ocr_evaluate.py --processed_dir PATH_TO/processed --output_dir PATH_TO/outputs --baseline
python scripts/finetuned_khmer_ocr_evaluate.py --processed_dir PATH_TO/processed --output_dir PATH_TO/outputs
```

The evaluator writes predictions and metrics for each run, and once both have been run it also writes `model_comparison.csv` with the rows `Khmer OCR (pretrained baseline)` and `Fine-tuned Khmer OCR`. Training outputs are `best_khmer_ocr_model.pth`, `training_history.csv`, and `training_curves.png`; evaluation outputs are `fine_tuned_test_predictions.csv`, `fine_tuned_test_metrics.csv`, `pretrained_baseline_test_predictions.csv`, and `pretrained_baseline_test_metrics.csv`. The notebook `notebooks/Fine-tuned_Khmer_OCR.ipynb` runs the same pipeline end to end and adds dataset exploration and duplicate checks. Checkpoints and data are large and private, so keep `.pth` files and the dataset out of Git.

## Tokenization and metrics

The vocabulary is the pretrained model's character set, with index 0 reserved for the CTC blank and characters numbered from 1. It is not extended, because adding symbols to the config alone would not resize the output layer. Tokenization is per Unicode code point. Text is NFC normalized, zero-width characters and the Khmer inherent vowels are removed, curly quotes and dashes are mapped to plain ones, and runs of whitespace are collapsed; this must stay identical to the pretrained model's own normalization. Characters outside the vocabulary (for example `→` and `÷`) are removed from the labels, and samples whose label becomes empty are skipped. The baseline evaluation uses the same filtering, so both models are scored on the same samples with the same labels. Before training, every image is checked to confirm it is wide enough for its label under CTC, and training stops with an error if not.

CER uses the character-level edit distance over normalized Unicode code points, divided by the number of reference characters. WER uses whitespace-delimited words, and exact match is the share of predictions identical to the reference. All metrics are computed over the whole set rather than averaged per sample. Decoding is greedy CTC. No result is populated in this README before execution; the numbers come from `model_comparison.csv`.

## Reproducibility and limitations

The vocabulary, optimizer and model state, best epoch, and validation CER are saved in the best checkpoint, the per-epoch history is saved to `training_history.csv`, and the checkpoint is rejected at load time if its character set does not match the current one. Random seeds are not fixed, so repeated runs can differ slightly. Variable-width images are right-padded with white to a width divisible by 4, resized by height with the aspect ratio preserved, and never cropped; each image's CTC input length is its own width divided by 4 because the network reduces the width by a factor of 4. Only greedy decoding is used, with no beam search or language model. Symbols outside the pretrained vocabulary cannot be recognized. The model reads one text line per image and does not find or split lines in a full page. Results depend on the pretrained base model and the size of the training split.

Base model and architecture credit: MengHeang, `mengheang/khmer-handwritten-ocr` on Hugging Face.

# Khmer handwritten line OCR with CNN + CTC

This notebook contains a PyTorch implementation of a CNN + CTC line recognizer for Khmer handwritten text, structured as a faster Google Colab workflow (Khmer Handwritten Line OCR: CNN + CTC (Colab, faster version)). Splits are enforced strictly: train fits the model, val drives CER-based checkpoint selection and early stopping, and test is reserved for final evaluation.

## Private CADT data

The course dataset is expected from a local archive (khmer_hw_ocr_v1.0_gold.zip, extracted to /content/khmer_ocr_data/khmer_hw_ocr_v1.0_gold by default, or optionally loaded from Google Drive via USE_DRIVE = True). Keep raw data private and out of public commits.

In the notebook run, the dataset contains 1,606 train, 194 val, and 217 test lines. Split-integrity assertions verify that no path, writer_id, or page_id is shared across train, val, and test.

## Setup and commands

The notebook assumes a Google Colab environment with PyTorch preinstalled (no pip install torch step) and expects a CUDA GPU runtime (Runtime -> Change runtime type -> T4 GPU). Run the cells sequentially from top to bottom:

1. Runtime & seed check: Verifies torch.cuda.is_available(), sets SEED = 42, and selects DEVICE.
2. Archive extraction: Extracts khmer_hw_ocr_v1.0_gold.zip once per session and validates train/val/test/metadata.csv.
3. Hyperparameters & width scaling: Configures IMG_H = 64, MAX_W = 1024, BATCH_SIZE = 16, LR = 1e-3, WEIGHT_DECAY = 1e-2, TARGET_CER = 0.10, and RESUME = True. If no GPU is detected, CH_SCALE falls back from 1.0 to 0.5 and MAX_EPOCHS is capped to 150 (with MIN_EPOCHS = 30 and STOP_PATIENCE = 20).
4. Split loading & vocabulary: Normalizes transcriptions with Unicode NFC, checks split disjointness, builds the character vocabulary from train only (BLANK = 0, NUM_CLASSES = 157 in the observed run), and reports any unseen characters in val/test.
5. Caching, normalization & batching: Decodes, height-resizes, and normalizes images once into RAM as uint8, then trains with width-bucketed batches (BucketBatchSampler) and GPU CTC loss.
6. Self-test & training loop: Runs a quick memorization check (64 lines) before full training with warmup, plateau LR halving, target-CER stopping, and checkpoint saving under CKPT_DIR.

During training, two checkpoints are maintained in CKPT_DIR:
1. best_cnn_ctc.pt — best validation CER checkpoint
2. last_cnn_ctc.pt — latest epoch checkpoint for resuming (RESUME = True)

## Image preprocessing, augmentation, and decoding

Images are converted to grayscale (L), resized with aspect ratio preserved to IMG_H = 64 (capped at MAX_W = 1024), background-flattened via morphological closing (grey_closing) and Gaussian smoothing, contrast-stretched, and inverted so ink is near 1.0 and paper is near 0.0. Cached uint8 lines reduce repeated disk and resize overhead; BucketBatchSampler groups lines of similar width, and collate pads batch widths to a multiple of 4.

During training, images undergo random horizontal scaling (0.85x–1.15x), RandomAffine (rotation, translation, scale, and shear with fill=0), light GaussianBlur, and contrast scaling (0.75x–1.25x).

For tokenization and decoding, text is NFC-normalized and encoded per character against char2idx built from the training split only (any characters absent from train are dropped during target encoding). Inference uses greedy CTC collapse (decode_greedy) to merge repeated non-blank labels and strip BLANK = 0. Model selection is driven by validation CER.

## Reproducibility and limitations

SEED = 42, hyperparameters, and both best (best_cnn_ctc.pt) and latest (last_cnn_ctc.pt) checkpoints are saved in CKPT_DIR to support reproducible runs and resumption via RESUME = True.
1. CPU fallback: Running without CUDA shrinks model width (CH_SCALE = 0.5) and slows epochs substantially; GPU execution is strongly recommended.
2. Vocabulary coverage: Because encode filters to char2idx built from train only, any unseen characters in val or test are omitted during target encoding.
3. Pipeline scope: Unlike multi-experiment repository pipelines, this notebook operates directly on the three CADT split CSVs (metadata.csv) and does not include external dataset importers (import_external.py), multi-experiment manifests (A/B/C), or separate CLI evaluation scripts (evaluate.py / evaluate_comprehensive.py). Exact final test metrics and post-training cells are not populated in this excerpt.
