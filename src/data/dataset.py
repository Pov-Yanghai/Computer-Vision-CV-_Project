from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset

from .preprocessing import load_line_image, normalize_text


class LineDataset(Dataset):
    def __init__(self, manifest, tokenizer, height=96, max_width=2048, augment=False):
        self.frame = pd.read_csv(manifest, keep_default_na=False)
        self.tokenizer, self.height, self.max_width, self.augment = tokenizer, height, max_width, augment

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        path = Path(row["image_path"])
        image = load_line_image(path, self.height, self.max_width, self.augment)
        text = normalize_text(row["text"])
        return image, torch.tensor(self.tokenizer.encode(text), dtype=torch.long), row.to_dict()


def collate_lines(batch):
    from .preprocessing import pad_images
    images, labels, rows = zip(*batch)
    padded, widths = pad_images(list(images))
    max_len = max(len(x) for x in labels)
    targets = torch.zeros((len(labels), max_len), dtype=torch.long)
    for i, ids in enumerate(labels):
        targets[i, :len(ids)] = ids
    return padded, widths, targets, rows

