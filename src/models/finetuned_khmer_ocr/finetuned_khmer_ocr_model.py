"""Load the pretrained MengHeang CRNN + BiLSTM + CTC recognizer.

The architecture code (`khmer_ocr.py`) ships inside the Hugging Face repo,
so we download it and import `CRNN` / `KhmerOCR` from there.
"""
import sys

import torch
from huggingface_hub import snapshot_download

from .tokenizer import CTCTokenizer


def download_pretrained(model_id: str) -> str:
    return snapshot_download(repo_id=model_id)


def _add_to_path(model_dir: str) -> None:
    if str(model_dir) not in sys.path:
        sys.path.insert(0, str(model_dir))


def load_pretrained_ocr(model_dir: str):
    """Official inference wrapper (used for the pretrained baseline)."""
    _add_to_path(model_dir)
    from khmer_ocr import KhmerOCR
    return KhmerOCR(model_dir)


def load_pretrained_crnn(model_dir: str, device):
    """Return (trainable CRNN with pretrained weights, tokenizer)."""
    _add_to_path(model_dir)
    from khmer_ocr import CRNN

    tokenizer = CTCTokenizer.from_model_dir(model_dir)
    ocr = load_pretrained_ocr(model_dir)

    model = CRNN(num_classes=tokenizer.num_classes).to(device)
    model.load_state_dict(ocr.model.state_dict(), strict=True)
    return model, tokenizer
