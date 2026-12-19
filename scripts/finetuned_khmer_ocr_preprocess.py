"""Step 1: normalize labels + resize images -> processed dataset.

Usage: python scripts/finetuned_khmer_ocr_preprocess.py --raw_dir ... --processed_dir ...
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # repo root

from src.models.finetuned_khmer_ocr.config import Config

from src.data.finetuned_khmer_ocr_preprocessing import preprocess_all


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw_dir"); p.add_argument("--processed_dir")
    a = p.parse_args()
    cfg = Config()
    if a.raw_dir: cfg.raw_data_dir = a.raw_dir
    if a.processed_dir: cfg.processed_data_dir = a.processed_dir
    preprocess_all(cfg)


if __name__ == "__main__":
    main()
