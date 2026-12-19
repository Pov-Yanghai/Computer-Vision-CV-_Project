"""Central configuration (all paths and hyper-parameters in one place)."""
from dataclasses import dataclass


@dataclass
class Config:
    # ---- paths (Colab defaults, change when running locally) ----
    raw_data_dir: str = "/content/khmer_hw_ocr_v1.0_gold"
    processed_data_dir: str = "/content/khmer_hw_ocr_v1.0_preprocessed"
    output_dir: str = "/content/drive/MyDrive/Khmer_OCR_Project/training_outputs"

    # ---- model ----
    model_name: str = "Fine-tuned Khmer OCR"
    baseline_name: str = "Khmer OCR (pretrained baseline)"
    model_id: str = "mengheang/khmer-handwritten-ocr"

    # ---- image preprocessing ----
    target_height: int = 64
    min_width: int = 16
    max_width: int = 1800

    # ---- training ----
    batch_size: int = 4
    num_workers: int = 2
    epochs: int = 10
    lr: float = 1e-5
    weight_decay: float = 1e-4
    grad_clip: float = 5.0
    width_reduction: int = 4  # CRNN reduces width by 4 (used for CTC input lengths)

    splits: tuple = ("train", "val", "test")
