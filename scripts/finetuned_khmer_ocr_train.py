"""Step 2: Fine-tuned Khmer OCR - fine-tune pretrained CRNN on train split, select best on val split.

Usage: python scripts/finetuned_khmer_ocr_train.py --epochs 10 --lr 1e-5
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from src.models.finetuned_khmer_ocr.config import Config

import os

import torch
import torch.nn as nn

from src.data.finetuned_khmer_ocr_dataset import build_dataloader
from src.data.finetuned_khmer_ocr_inspection import find_ctc_length_problems
from src.evaluation.finetuned_khmer_ocr_plots import plot_training_curves
from src.models.finetuned_khmer_ocr.finetuned_khmer_ocr_model import download_pretrained, load_pretrained_crnn
from src.training.finetuned_khmer_ocr_engine import fit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--processed_dir"); p.add_argument("--output_dir")
    p.add_argument("--epochs", type=int); p.add_argument("--lr", type=float)
    p.add_argument("--batch_size", type=int)
    a = p.parse_args()

    cfg = Config()
    if a.processed_dir: cfg.processed_data_dir = a.processed_dir
    if a.output_dir: cfg.output_dir = a.output_dir
    if a.epochs: cfg.epochs = a.epochs
    if a.lr: cfg.lr = a.lr
    if a.batch_size: cfg.batch_size = a.batch_size

    print("Model:", cfg.model_name)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = download_pretrained(cfg.model_id)
    model, tokenizer = load_pretrained_crnn(model_dir, device)

    train_loader = build_dataloader(cfg.processed_data_dir, "train", tokenizer, cfg, shuffle=True)
    val_loader = build_dataloader(cfg.processed_data_dir, "val", tokenizer, cfg)
    print("Train samples:", len(train_loader.dataset), "| Val samples:", len(val_loader.dataset))

    for name, loader in [("train", train_loader), ("val", val_loader)]:
        problems = find_ctc_length_problems(loader.dataset, cfg.width_reduction)
        if problems:
            raise ValueError(f"{name}: {len(problems)} samples too narrow for CTC. e.g. {problems[:3]}")

    criterion = nn.CTCLoss(blank=tokenizer.blank_index, zero_infinity=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

    history_df, best_path = fit(model, train_loader, val_loader, criterion,
                                optimizer, device, tokenizer, cfg)
    plot_training_curves(history_df, os.path.join(cfg.output_dir, "training_curves.png"))
    print("Best checkpoint:", best_path)


if __name__ == "__main__":
    main()
