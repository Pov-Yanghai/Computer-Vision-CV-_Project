"""Dataset sanity checks (missing / corrupted / duplicate / CTC length)."""
import hashlib
import os

import pandas as pd
from PIL import Image

from src.evaluation.finetuned_khmer_ocr_normalization import normalize_text


def check_split(raw_dir: str, split: str) -> dict:
    split_dir = os.path.join(raw_dir, split)
    df = pd.read_csv(os.path.join(split_dir, "metadata.csv"))
    missing, corrupted, empty = [], [], []
    for _, row in df.iterrows():
        name = str(row["file_name"])
        path = os.path.join(split_dir, name)
        if not os.path.isfile(path):
            missing.append(name)
        else:
            try:
                with Image.open(path) as im:
                    im.verify()
            except Exception:
                corrupted.append(name)
        if pd.isna(row["text"]) or not str(row["text"]).strip():
            empty.append(name)
    return {"rows": len(df), "missing": missing, "corrupted": corrupted, "empty_labels": empty}


def find_cross_split_duplicates(raw_dir: str, splits=("train", "val", "test")):
    """Return image hashes that appear in more than one split (data leakage)."""
    seen = {}
    for split in splits:
        df = pd.read_csv(os.path.join(raw_dir, split, "metadata.csv"))
        for name in df["file_name"].astype(str):
            with open(os.path.join(raw_dir, split, name), "rb") as f:
                h = hashlib.sha256(f.read()).hexdigest()
            seen.setdefault(h, []).append((split, name))
    return {h: v for h, v in seen.items() if len({s for s, _ in v}) > 1}


def minimum_ctc_timesteps(label: str) -> int:
    repeated = sum(label[i] == label[i - 1] for i in range(1, len(label)))
    return len(label) + repeated


def find_ctc_length_problems(dataset, width_reduction: int = 4):
    problems = []
    for path, label in dataset.samples:
        with Image.open(path) as im:
            available = im.width // width_reduction
        required = minimum_ctc_timesteps(label)
        if available < required:
            problems.append({"image": os.path.basename(path), "label": label,
                             "available": available, "required": required})
    return problems


def find_unsupported_chars(processed_dir: str, tokenizer, splits=("train", "val", "test")):
    from collections import Counter
    counts = Counter()
    for split in splits:
        df = pd.read_csv(os.path.join(processed_dir, split, "metadata.csv"))
        for text in df["text_normalized"].fillna("").astype(str):
            counts.update(c for c in text if c not in tokenizer.char_to_index)
    return counts
