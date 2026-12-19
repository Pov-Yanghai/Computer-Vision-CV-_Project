"""PyTorch Dataset / collate / DataLoader for CTC training."""
import os

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset


class KhmerOCRDataset(Dataset):
    def __init__(self, processed_dir, split, tokenizer):
        self.tokenizer = tokenizer
        image_dir = os.path.join(processed_dir, split, "images")
        df = pd.read_csv(os.path.join(processed_dir, split, "metadata.csv"))

        self.samples = []
        for _, row in df.iterrows():
            path = os.path.join(image_dir, str(row["processed_file_name"]))
            if not os.path.isfile(path):
                raise FileNotFoundError(path)
            raw = str(row["text_normalized"]) if pd.notna(row["text_normalized"]) else ""
            label = tokenizer.clean(raw)  # unsupported chars are filtered
            if not label.strip():
                continue
            self.samples.append((path, label))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as img:
            arr = np.asarray(img.convert("L"), dtype=np.float32) / 255.0
        if arr.ndim != 2 or arr.shape[0] != 64:
            raise ValueError(f"Expected height 64, got {arr.shape}: {path}")
        image = torch.from_numpy(arr).unsqueeze(0)  # (1, 64, W)
        target = torch.tensor(self.tokenizer.encode(label), dtype=torch.long)
        return image, target, label


def make_collate_fn(width_reduction: int = 4):
    def ctc_collate_fn(batch):
        images, targets, labels = zip(*batch)
        widths = [im.shape[-1] for im in images]
        padded = ((max(widths) + width_reduction - 1) // width_reduction) * width_reduction

        batch_images = torch.ones(len(images), 1, 64, padded, dtype=torch.float32)  # white pad
        for i, im in enumerate(images):
            batch_images[i, :, :, : im.shape[-1]] = im

        return (
            batch_images,
            torch.cat(targets),
            torch.tensor([w // width_reduction for w in widths], dtype=torch.long),
            torch.tensor([len(t) for t in targets], dtype=torch.long),
            list(labels),
        )
    return ctc_collate_fn


ctc_collate_fn = make_collate_fn(4)


def build_dataloader(processed_dir, split, tokenizer, cfg, shuffle=False):
    dataset = KhmerOCRDataset(processed_dir, split, tokenizer)
    return DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=make_collate_fn(cfg.width_reduction),
    )
