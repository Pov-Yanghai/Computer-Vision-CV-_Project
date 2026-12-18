from __future__ import annotations

import unicodedata
from pathlib import Path

import torch
from PIL import Image, ImageEnhance, ImageOps


def normalize_text(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).replace("\u200b", "")
    return " ".join(text.split())


def load_line_image(path: str | Path, height: int = 96, max_width: int = 2048,
                    augment: bool = False) -> torch.Tensor:
    image = ImageOps.grayscale(Image.open(path)).convert("L")
    width = max(1, round(image.width * height / image.height))
    image = image.resize((width, height), Image.Resampling.LANCZOS)
    if augment:
        import random
        if random.random() < 0.35:
            image = ImageEnhance.Contrast(image).enhance(random.uniform(0.8, 1.2))
        if random.random() < 0.25:
            image = ImageEnhance.Brightness(image).enhance(random.uniform(0.9, 1.1))
    if image.width > max_width:
        raise ValueError(f"Resized line width {image.width} exceeds max_width={max_width}; refusing to crop handwriting")
    tensor = torch.from_numpy(__import__("numpy").array(image, dtype="float32").copy()).unsqueeze(0) / 255.0
    return (1.0 - tensor) * 2.0 - 1.0  # dark ink becomes positive, background negative


def pad_images(images: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
    heights = {im.shape[-2] for im in images}
    if len(heights) != 1:
        raise ValueError("All images in a batch must have the configured common height")
    widths = torch.tensor([im.shape[-1] for im in images], dtype=torch.long)
    out = images[0].new_full((len(images), 1, images[0].shape[-2], int(widths.max())), -1.0)
    for i, im in enumerate(images):
        out[i, :, :, :im.shape[-1]] = im
    return out, widths

