"""Label normalization + image preprocessing (grayscale, height 64)."""
import os
from pathlib import Path

import pandas as pd
from PIL import Image

from src.evaluation.finetuned_khmer_ocr_normalization import normalize_text


def preprocess_image(img: Image.Image, target_height=64, min_width=16, max_width=1800):
    """Grayscale -> resize to fixed height keeping aspect ratio (width clamped)."""
    img = img.convert("L")
    w, h = img.size
    new_w = round(w * target_height / h)
    new_w = min(max_width, max(min_width, new_w))
    return img.resize((new_w, target_height), Image.Resampling.BILINEAR)


def preprocess_split(raw_dir, out_dir, split, cfg) -> pd.DataFrame:
    in_split = os.path.join(raw_dir, split)
    out_split = os.path.join(out_dir, split)
    image_out = os.path.join(out_split, "images")
    os.makedirs(image_out, exist_ok=True)

    df = pd.read_csv(os.path.join(in_split, "metadata.csv"))
    df["text_normalized"] = df["text"].apply(normalize_text)  # keep original `text`

    processed, widths = [], []
    for filename in df["file_name"].astype(str):
        with Image.open(os.path.join(in_split, filename)) as img:
            out_img = preprocess_image(
                img, cfg.target_height, cfg.min_width, cfg.max_width
            )
        rel = Path(filename).with_suffix(".png")
        out_path = os.path.join(image_out, str(rel))
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        out_img.save(out_path, format="PNG")
        processed.append(str(rel))
        widths.append(out_img.width)

    df["processed_file_name"] = processed
    df["processed_width"] = widths
    df.to_csv(os.path.join(out_split, "metadata.csv"), index=False, encoding="utf-8-sig")
    return df


def preprocess_all(cfg) -> None:
    for split in cfg.splits:
        df = preprocess_split(cfg.raw_data_dir, cfg.processed_data_dir, split, cfg)
        print(f"[{split}] processed {len(df)} images | "
              f"width {df['processed_width'].min()}-{df['processed_width'].max()}")
