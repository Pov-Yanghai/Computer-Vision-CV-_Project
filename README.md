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

# Khmer handwritten line OCR with PARSeq

This notebook contains a PyTorch implementation of **PARSeq** (Bautista and Atienza, ECCV 2022) for Khmer handwritten text lines: a Vision Transformer encoder, a permuted autoregressive decoder trained over several reading orders, and an iterative refinement step at inference. The encoder is ViT-Small with patch size 16 (`vit_small_patch16_224.augreg_in21k_ft_in1k` from `timm`), pretrained on ImageNet; the one-layer decoder is trained from scratch. The model has about 24.2 million parameters. Everything runs in one Google Colab notebook, `khmer_parseq_v3.ipynb`, with no separate scripts.

Because the training split is small, the model is first pre-trained on synthetic Khmer lines drawn on the fly, then fine-tuned on the real handwriting with synthetic lines still mixed in. A first run trained on the real lines alone memorised them (train CER 0.05, val CER 0.91); the synthetic data and two-stage schedule were added to fix that.

## Private CADT data

The course data is `khmer_hw_ocr_v1.0_gold`, with `train`, `val`, and `test` folders, each holding the line images and a `metadata.csv` with the text and `legibility` columns. Keep it private and out of public commits. The notebook expects it in Google Drive, either as the folder or as `khmer_hw_ocr_v1.0_gold.zip`, anywhere up to two folders deep in My Drive. It copies or unzips the data to Colab's local disk (`/content/khmer_hw_ocr_v1.0_gold`) and never changes the source files. The notebook loads 1,606 train, 194 val, and 217 test lines; the splits use different writers.

The train split updates the model weights and is the only source of the character set and of the synthetic text. The val split selects the best checkpoint and the number of refinement passes. The test split is evaluated once at the end, and the test cell does nothing unless `RUN_TEST = True`, so running all cells cannot use it by accident.

## Setup and commands

The notebook assumes Google Colab with PyTorch preinstalled and a GPU runtime (Runtime → Change runtime type → T4 GPU). The only extra install is:

```powershell
pip install timm uharfbuzz freetype-py
```

`timm` provides the pretrained ViT, and `uharfbuzz` with `freetype-py` shape and draw Khmer text correctly (subscripts below the base, vowels such as `េ` to the left) for the synthetic data. Internet access is needed at the start of each session: the ViT weights come from the Hugging Face Hub and 19 Khmer fonts are downloaded from the Google Fonts GitHub repository.

Run the cells in order from top to bottom. All settings are in Step 3. Setting `QUICK_TEST = True` runs a tiny version in a few minutes to check that nothing is broken; its numbers mean nothing, and it writes to a separate `_quicktest` folder. For the real run, set it back to `False`. Checkpoints and results are written to `/content/drive/MyDrive/khmer_parseq_v3` in Google Drive, so they survive a Colab disconnect.

Training has two stages. Stage 1 pre-trains for 20 epochs on 8,000 new synthetic lines per epoch (160,000 in total). Stage 2 fine-tunes for 80 epochs on the 1,606 real lines mixed with 3,200 new synthetic lines per epoch. Both use AdamW with a OneCycle schedule, a learning rate of 1e-4 for the encoder and 5e-4 for the decoder, weight decay 0.05, batch size 16, gradient clipping at 1.0, label smoothing 0.1, and mixed precision. On a T4 the full run takes roughly four hours. After every epoch the notebook prints the training loss, the CER on a fixed set of 200 training lines, and the val CER, and saves `best.pt` whenever the val CER improves. If Colab disconnects, rerun the setup cells and then both stage cells: a finished stage is skipped and an unfinished one resumes from its last saved epoch. The epoch settings must not be changed in the middle of a run, because the learning-rate schedule depends on them.

After training, Step 12 loads `best.pt`, tries 0 to 3 refinement passes on val, and keeps the best. Step 12b compares train and val CER as an overfitting check. Step 13 runs the test evaluation once, and Step 14 reads any uploaded line image.

The outputs in the Drive folder are `best.pt` (model weights, character set, stage, epoch, val CER, image size, and maximum length), `pretrain_last.pt` and `finetune_last.pt` for resuming, `training_curves.png`, `epoch_results.csv` with the per-epoch history, and, after the test run, `test_predictions.csv` (reference, prediction, edit count, and legibility per line) and `test_results.json`.

## Image preprocessing, augmentation, and synthetic data

Every image is converted to grayscale, auto-contrasted (1% cutoff) so pale pencil and dark pen look alike, resized to a height of 80 pixels with the aspect ratio preserved, and padded on the right with the paper colour (the 90th-percentile pixel value) to 960 pixels. Lines that would be wider than 960 pixels are squeezed horizontally rather than cropped. Pixel values are scaled to −1..1 and the single channel is repeated three times for the ViT. The 80×960 input gives 5 × 60 = 300 patches.

Training images, real and synthetic, are augmented at random each time they are used: thicker or thinner strokes, a small affine transform (rotation, translation, scale, and shear), occasional perspective distortion, brightness and contrast jitter, and occasional Gaussian blur. Validation and test images are not augmented.

Each synthetic line has new text built only from training labels, either by recombining whole words or by joining random Khmer character clusters, and cut at a cluster boundary. It is drawn in one of 19 Khmer fonts, including handwriting-style ones such as Fasthand and Freehand, at a random size, on notebook-style paper with noise, optional ruled or grid lines, blue, black, or purple ink, parts of neighbouring lines at the top and bottom, and an elastic distortion that makes the strokes wobble like handwriting. Every synthetic line is generated on the fly, so none is seen twice.

## Model, tokenization, and metrics

The decoder follows PARSeq: position queries ask "what is character *i*?", attend to the allowed characters through self-attention and to the image patches through cross-attention, and predict through a linear head. During training each line is decoded in six reading orders (left-to-right, right-to-left, and random permutations with their mirrors), and attention masks restrict each position to the characters that come before it in that order. At inference the model first decodes greedily from left to right, stopping once every line has produced the end token, then refines the whole sequence using context on both sides for the number of passes chosen on val.

Tokenization is per Unicode code point. Labels are NFC normalized. The character set has 156 characters, taken from the training labels only, with index 0 for the end token `[E]` and two extra tokens, `[B]` (begin) and `[P]` (padding), which the model never outputs. Characters not in the training set are dropped when labels are encoded, and labels are capped at 100 characters (the longest training line has 97).

CER is the edit distance between prediction and reference over Unicode code points, summed over the whole set and divided by the total number of reference characters. Line accuracy is the share of lines predicted exactly. The test cell also reports CER separately for each legibility level. WER is not computed. No result is populated in this README; the numbers come from `test_results.json` and `test_predictions.csv`.

## Reproducibility and limitations

`SEED = 42` is applied to Python, NumPy, and PyTorch, each data-loader worker gets its own seed, and all settings sit in one cell. Runs are still not bit-for-bit repeatable, because synthetic lines are generated on the fly in parallel workers and GPU kernels are not set to deterministic mode. The best checkpoint, the per-stage last checkpoints, and the epoch history are saved to Google Drive.

The notebook depends on Colab and Google Drive (`google.colab.drive`), and on downloading the ViT weights and fonts each session. Every line is fitted into a fixed 80×960 input, so very long lines are compressed and lose detail. The model can only output characters seen in the training labels and at most 100 characters per line. Synthetic text comes from the training labels, so it adds new arrangements of known words and clusters but no new vocabulary, and font-rendered strokes still differ from real handwriting. With 1,606 real lines the model still shows a clear gap between train and val CER. More than one refinement pass made val CER worse, so the number of passes must be chosen on val. The model reads one text line per image and does not find or split lines in a full page.

Method credit: Bautista and Atienza, "Scene Text Recognition with Permuted Autoregressive Sequence Models", ECCV 2022. This notebook is an independent reimplementation, not the authors' code.
