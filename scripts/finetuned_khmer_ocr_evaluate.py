"""Step 3: evaluate on the held-out TEST split (run once, after training).

Usage:
  python scripts/finetuned_khmer_ocr_evaluate.py                 # fine-tuned checkpoint
  python scripts/finetuned_khmer_ocr_evaluate.py --baseline      # pretrained model, no fine-tuning
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from src.models.finetuned_khmer_ocr.config import Config

import os

import pandas as pd
import torch
import torch.nn as nn

from src.data.finetuned_khmer_ocr_dataset import build_dataloader
from src.evaluation.finetuned_khmer_ocr_metrics import calculate_cer, calculate_wer, exact_match_accuracy
from src.models.finetuned_khmer_ocr.finetuned_khmer_ocr_model import download_pretrained, load_pretrained_crnn, load_pretrained_ocr
from src.training.finetuned_khmer_ocr_engine import evaluate, load_checkpoint


def run_baseline(cfg, model_dir, tokenizer):
    """Pretrained model, no fine-tuning. Labels are filtered to the model vocabulary
    (same as the fine-tuning dataset) so the comparison is fair."""
    ocr = load_pretrained_ocr(model_dir)
    df = pd.read_csv(os.path.join(cfg.processed_data_dir, "test", "metadata.csv"))
    from src.evaluation.finetuned_khmer_ocr_normalization import normalize_text
    refs, preds = [], []
    for _, row in df.iterrows():
        raw = "" if pd.isna(row["text_normalized"]) else row["text_normalized"]
        ref = tokenizer.clean(normalize_text(raw))
        if not ref.strip():
            continue  # fine-tuning dataset skips these too
        path = os.path.join(cfg.processed_data_dir, "test", "images", str(row["processed_file_name"]))
        try:
            pred = normalize_text(ocr.read(path))
        except Exception:
            pred = ""
        refs.append(ref); preds.append(pred)
    return {"cer": calculate_cer(refs, preds), "wer": calculate_wer(refs, preds),
            "exact_match": exact_match_accuracy(refs, preds),
            "references": refs, "predictions": preds}


def write_comparison(cfg):
    """Build model_comparison.csv from the two saved metric files (if both exist)."""
    base = os.path.join(cfg.output_dir, "pretrained_baseline_test_metrics.csv")
    ft = os.path.join(cfg.output_dir, "fine_tuned_test_metrics.csv")
    if not (os.path.isfile(base) and os.path.isfile(ft)):
        return
    rows = {}
    for name, path in [(cfg.baseline_name, base), (cfg.model_name, ft)]:
        m = pd.read_csv(path).iloc[0]
        rows[name] = {"Test samples": int(m["test_samples"]),
                      "CER (%)": m["test_cer_percent"],
                      "WER (%)": m["test_wer"] * 100,
                      "Exact match (%)": m["exact_match_accuracy_percent"]}
    table = pd.DataFrame(rows).T
    table.to_csv(os.path.join(cfg.output_dir, "model_comparison.csv"), encoding="utf-8-sig")
    print("\n" + table.round(2).to_string())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--processed_dir"); p.add_argument("--output_dir")
    p.add_argument("--baseline", action="store_true")
    a = p.parse_args()

    cfg = Config()
    if a.processed_dir: cfg.processed_data_dir = a.processed_dir
    if a.output_dir: cfg.output_dir = a.output_dir
    os.makedirs(cfg.output_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = download_pretrained(cfg.model_id)
    model, tokenizer = load_pretrained_crnn(model_dir, device)

    if a.baseline:
        result, tag = run_baseline(cfg, model_dir, tokenizer), "pretrained_baseline"
    else:
        ckpt = load_checkpoint(os.path.join(cfg.output_dir, "best_khmer_ocr_model.pth"),
                               model, tokenizer, device)
        test_loader = build_dataloader(cfg.processed_data_dir, "test", tokenizer, cfg)
        criterion = nn.CTCLoss(blank=tokenizer.blank_index, zero_infinity=True)
        result = evaluate(model, test_loader, criterion, device, tokenizer)
        result["best_epoch"] = ckpt["epoch"]; result["best_val_cer"] = ckpt["val_cer"]
        tag = "fine_tuned"

    print(f"[{cfg.baseline_name if a.baseline else cfg.model_name}] CER {result['cer']*100:.2f}% | WER {result['wer']*100:.2f}% | "
          f"Exact match {result['exact_match']*100:.2f}%")

    pd.DataFrame({"reference": result["references"], "prediction": result["predictions"]}
                 ).assign(exact_match=lambda d: d.reference == d.prediction
                 ).to_csv(os.path.join(cfg.output_dir, f"{tag}_test_predictions.csv"),
                          index=False, encoding="utf-8-sig")
    n = len(result["references"])
    if a.baseline:
        metrics = {"test_samples": n, "test_cer": result["cer"],
                   "test_cer_percent": result["cer"] * 100, "test_wer": result["wer"],
                   "exact_match_accuracy": result["exact_match"],
                   "exact_match_accuracy_percent": result["exact_match"] * 100}
    else:  # same columns as notebook STEP 13
        metrics = {"test_samples": n, "test_loss": result["loss"],
                   "test_cer": result["cer"], "test_cer_percent": result["cer"] * 100,
                   "test_wer": result["wer"],
                   "exact_match_accuracy": result["exact_match"],
                   "exact_match_accuracy_percent": result["exact_match"] * 100,
                   "best_epoch": result["best_epoch"],
                   "best_validation_cer": result["best_val_cer"]}
    pd.DataFrame([metrics]).to_csv(os.path.join(cfg.output_dir, f"{tag}_test_metrics.csv"),
                                   index=False, encoding="utf-8-sig")
    write_comparison(cfg)


if __name__ == "__main__":
    main()
