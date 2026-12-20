# Fine-tuned Khmer OCR

**Fine-tuned Khmer OCR** = the pretrained MengHeang CRNN + BiLSTM + CTC recognizer
(`mengheang/khmer-handwritten-ocr` on Hugging Face), fine-tuned on our Khmer handwritten dataset.

Base model credit: https://huggingface.co/mengheang/khmer-handwritten-ocr
Our work: label normalization, image preprocessing, train/val/test pipeline, fine-tuning, evaluation.

Every file below is NEW and prefixed with `finetuned_khmer_ocr_` (or lives in `src/models/finetuned_khmer_ocr/`),
so nothing from the other models (SAR, TrOCR, CNN + CTC, PARSeq) is overwritten.

```
src/
├── models/finetuned_khmer_ocr/     finetuned_khmer_ocr_model.py, tokenizer.py, decoder.py, config.py
├── data/                 finetuned_khmer_ocr_preprocessing.py, finetuned_khmer_ocr_dataset.py, finetuned_khmer_ocr_inspection.py
├── evaluation/           finetuned_khmer_ocr_metrics.py, finetuned_khmer_ocr_normalization.py, finetuned_khmer_ocr_plots.py
└── training/             finetuned_khmer_ocr_engine.py
scripts/                  finetuned_khmer_ocr_preprocess.py, finetuned_khmer_ocr_train.py, finetuned_khmer_ocr_evaluate.py
notebooks/                Fine-tuned_Khmer_OCR.ipynb
docs/                     FINETUNED_KHMER_OCR_README.md
requirements_finetuned_khmer_ocr.txt
```

## Run (from repo root)
```bash
pip install -r requirements_finetuned_khmer_ocr.txt
python scripts/finetuned_khmer_ocr_preprocess.py --raw_dir <raw> --processed_dir <processed>
python scripts/finetuned_khmer_ocr_train.py      --processed_dir <processed> --output_dir <out>
python scripts/finetuned_khmer_ocr_evaluate.py   --processed_dir <processed> --output_dir <out> --baseline
python scripts/finetuned_khmer_ocr_evaluate.py   --processed_dir <processed> --output_dir <out>
```
The last two commands also write `model_comparison.csv`
(`Khmer OCR (pretrained baseline)` vs `Fine-tuned Khmer OCR`).

| Split | Used for |
|-------|----------|
| train | updating model weights |
| val   | per-epoch CER, choosing the best checkpoint |
| test  | final evaluation only (run once, never for tuning) |

Fair comparison: labels are restricted to the pretrained model's vocabulary for BOTH
rows (symbols such as `→` and `÷` are not in the vocabulary and cannot be recognized).

## Interactive demo

The Streamlit demo uses the saved checkpoint at
`outputs/fine_tuning/best_khmer_ocr_model.pth` and displays the training history
from `outputs/fine_tuning/training_history.csv`. From the repository root:

```powershell
python -m pip install -r requirements_finetuned_khmer_ocr.txt
python -m streamlit run demo/finetuned_khmer_ocr_app.py
```

The first recognition may download the base MengHeang model from Hugging Face
to load its architecture and tokenizer. The demo accepts a single line crop,
uses the project preprocessing and greedy CTC decoder, and optionally reports
CER/WER against a typed reference. The best validation CER in the current
history is 13.66% at epoch 9; this is validation performance, not a held-out
test result.

## Notebook -> file
| Notebook | File |
|---|---|
| Khmer Unicode Normalization | src/evaluation/finetuned_khmer_ocr_normalization.py |
| Image Preprocessing | src/data/finetuned_khmer_ocr_preprocessing.py |
| Missing/duplicate checks, STEP 8 CTC length | src/data/finetuned_khmer_ocr_inspection.py |
| STEP 7 Dataset/DataLoader | src/data/finetuned_khmer_ocr_dataset.py |
| STEP 9 load pretrained CRNN | src/models/finetuned_khmer_ocr/finetuned_khmer_ocr_model.py |
| char_to_index / blank | src/models/finetuned_khmer_ocr/tokenizer.py |
| STEP 10 greedy decode | src/models/finetuned_khmer_ocr/decoder.py |
| CER / edit distance | src/evaluation/finetuned_khmer_ocr_metrics.py |
| STEP 10-11 validation + training | src/training/finetuned_khmer_ocr_engine.py |
| STEP 12 curves | src/evaluation/finetuned_khmer_ocr_plots.py |
| Part A baseline / STEP 13 test / comparison | scripts/finetuned_khmer_ocr_evaluate.py |
